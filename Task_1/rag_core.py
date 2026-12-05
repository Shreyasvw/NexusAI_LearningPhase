
import json
from pathlib import Path

import faiss
import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_model(name: str = DEFAULT_MODEL):
    # Imported here so tests can swap this function for a stand-in embedder.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def chunk_to_embed_text(chunk: dict, with_title: bool) -> str:
    return f"{chunk['title']}. {chunk['text']}" if with_title else chunk["text"]


def build_index(chunks_path="chunks.json", index_dir="index", model_name=DEFAULT_MODEL, with_title=True):
    chunks = json.loads(Path(chunks_path).read_text(encoding="utf-8"))
    model = get_model(model_name)

    texts = [chunk_to_embed_text(c, with_title) for c in chunks]
    # normalize_embeddings=True -> every vector has length 1.
    # For unit vectors, inner product == cosine similarity.
    vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    vecs = np.asarray(vecs, dtype="float32")

    index = faiss.IndexFlatIP(vecs.shape[1])  # exact search, inner product
    index.add(vecs)

    out = Path(index_dir)
    out.mkdir(exist_ok=True)
    faiss.write_index(index, str(out / "faiss.index"))
    (out / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    (out / "config.json").write_text(
        json.dumps({"model": model_name, "with_title": with_title, "n_chunks": len(chunks), "dim": int(vecs.shape[1])})
    )
    return len(chunks), int(vecs.shape[1])


class Retriever:
    def __init__(self, index_dir="index"):
        d = Path(index_dir)
        self.index = faiss.read_index(str(d / "faiss.index"))
        self.chunks = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
        self.config = json.loads((d / "config.json").read_text())
        self.model = get_model(self.config["model"])

    def search(self, query: str, k: int = 5):
        """Return the k most similar chunks as dicts with 'score' (cosine) and 'rank'."""
        q = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)
        scores, ids = self.index.search(np.asarray(q, dtype="float32"), k)
        results = []
        for rank, (s, i) in enumerate(zip(scores[0], ids[0]), start=1):
            if i == -1:
                continue
            results.append({**self.chunks[i], "score": float(s), "rank": rank})
        return results
