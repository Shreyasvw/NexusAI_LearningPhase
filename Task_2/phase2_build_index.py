
import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = Path("data")
DB_DIR = Path("chroma_db")
COLLECTION = "multihop_chunks"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# bge models are trained to see this prefix on QUERIES (not on documents). Other models differ.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

CHUNK_SIZE = 1200      # characters (~200 words)
CHUNK_OVERLAP = 200    # characters shared between neighbouring chunks


# ---------------------------------------------------------------------------
# 1. Cleaning
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = re.sub(r"(Table of Contents\s*)+", "", text)   # scraped page navigation (seen in the data)
    text = re.sub(r"[ \t]+", " ", text)                    # runs of spaces -> one space
    text = re.sub(r"\n{3,}", "\n\n", text)                 # many blank lines -> one
    return text.strip()


def clean_author(author) -> str:
    # The dataset stores missing authors as the STRING 'None'. Chroma can't store real None either.
    return "" if author in (None, "None", "") else str(author)


def to_date_int(published_at: str) -> int:
    """'2023-10-07T20:15:26' -> 20231007. Chroma can only compare numbers ($gte/$lte),
    so a sortable integer lets the agent filter by date later."""
    return int(datetime.fromisoformat(str(published_at)).strftime("%Y%m%d"))


# ---------------------------------------------------------------------------
# 2. Chunking: one article -> many chunks, each carrying its parent's metadata
# ---------------------------------------------------------------------------
def make_chunks(corpus: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],   # try paragraph, then line, then sentence, then word
        keep_separator="end",                         # keep the "." with the sentence it ends
    )
    chunks = []
    for i, article in enumerate(corpus):
        doc_id = f"doc{i:04d}"          # the corpus has no ID field, so we mint one (stable: file order)
        body = clean_text(str(article.get("body", "")))
        for j, piece in enumerate(splitter.split_text(body)):
            chunks.append({
                "id": f"{doc_id}-c{j:02d}",
                "text": piece,
                "title": str(article.get("title", "")),
                "metadata": {
                    "doc_id": doc_id,
                    "chunk_index": j,
                    "title": str(article.get("title", "")),
                    "source": str(article.get("source", "")),
                    "author": clean_author(article.get("author")),
                    "category": str(article.get("category", "")),
                    "url": str(article.get("url", "")),
                    "published_at": str(article.get("published_at", "")),
                    "date_int": to_date_int(article.get("published_at")),
                },
            })
    return chunks


# ---------------------------------------------------------------------------
# 3. Embedding + storing
# ---------------------------------------------------------------------------
def build_index(corpus, embed_fn, db_dir=DB_DIR, title_prefix=False):
    """embed_fn: list[str] -> list of vectors. Passed in so we can test without downloading a model."""
    chunks = make_chunks(corpus)
    print(f"{len(corpus)} articles -> {len(chunks)} chunks")

    client = chromadb.PersistentClient(path=str(db_dir))
    try:
        client.delete_collection(COLLECTION)      # rebuild from scratch every run
    except Exception:
        pass
    # cosine distance: compares the ANGLE between vectors, ignoring their length
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    # What we EMBED can differ from what we STORE/return. With --title-prefix the vector
    # is computed from "title + chunk", but the stored text stays the plain chunk.
    to_embed = [f"{c['title']}\n\n{c['text']}" if title_prefix else c["text"] for c in chunks]

    B = 256
    for s in range(0, len(chunks), B):
        batch = chunks[s:s + B]
        col.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
            embeddings=embed_fn(to_embed[s:s + B]),
        )
        print(f"  stored {min(s + B, len(chunks))}/{len(chunks)}", end="\r")
    print()
    return col


def sanity_check(col, embed_fn, query: str, k: int = 3) -> None:
    """Does retrieval work at all? Embed a query the SAME way and ask for the nearest chunks."""
    qvec = embed_fn([QUERY_PREFIX + query])
    res = col.query(query_embeddings=qvec, n_results=k)
    print(f"\nSanity check: {query!r}")
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        print(f"  dist={dist:.3f} | {meta['source']} | {meta['published_at'][:10]} | {meta['title'][:60]}")
        print(f"     {doc[:160]!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--title-prefix", action="store_true")
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer   # imported here: slow import + big download
    model = SentenceTransformer(EMBED_MODEL)

    def embed(texts):
        # normalize_embeddings=True -> unit-length vectors, standard for cosine search
        return model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).tolist()

    corpus = json.loads((DATA_DIR / "corpus.json").read_text(encoding="utf-8"))
    col = build_index(corpus, embed, title_prefix=args.title_prefix)
    sanity_check(col, embed, "Who faced a criminal fraud trial after the collapse of the FTX crypto exchange?")
