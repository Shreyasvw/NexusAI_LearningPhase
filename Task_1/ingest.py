
import argparse
import csv
import json
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = Path(__file__).parent / "NexusAI_Task1_Dataset"


# ---------- 1. LOAD ----------
def load_metadata():
    
    with open(DATA_DIR / "metadata.csv", encoding="utf-8") as f:
        return {row["document_id"]: row for row in csv.DictReader(f)}


def load_documents():
    
    docs = []
    for path in sorted((DATA_DIR / "documents").glob("*.txt")):
        docs.append({"filename": path.name, "raw": path.read_text(encoding="utf-8")})
    return docs


# ---------- 2. CLEAN ----------
HEADER_RE = re.compile(r"^(Document ID|Title|Document Type|Reference Date):.*$", re.M)
# Docs end with a footer in one of two styles: "Source: ...\n\nSource URLs:\n<urls>"
# or "Sources:\n- name: <url>". Cut from the first such line to the end of the file.
FOOTER_RE = re.compile(r"^Sources?(?: URLs)?:.*\Z", re.M | re.S)


def clean(raw: str) -> str:

    text = HEADER_RE.sub("", raw)
    text = FOOTER_RE.sub("", text)
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)          # collapse spaces/tabs
    text = re.sub(r"\n{3,}", "\n\n", text)       # collapse blank lines
    return text.strip()


# ---------- 3. CHUNK ----------
def build_chunks(chunk_size=500, overlap=80):
    meta = load_metadata()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],  # try paragraph -> line -> sentence -> word
    )
    chunks = []
    for d in load_documents():
        doc_id = d["filename"][:6]               # 'doc001'
        m = meta[doc_id]
        body = clean(d["raw"])
        for i, piece in enumerate(splitter.split_text(body)):
            chunks.append(
                {
                    "chunk_id": f"{doc_id}_c{i:02d}",
                    "doc_id": doc_id,
                    "title": m["title"],
                    "document_type": m["document_type"],
                    "reference_date": m["reference_date"],
                    "source_urls": [u.strip() for u in m["source_urls"].split("|")],
                    "filename": d["filename"],
                    "chunk_index": i,
                    "text": piece,
                }
            )
    return chunks


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=80)
    ap.add_argument("--out", default="chunks.json")
    a = ap.parse_args()

    chunks = build_chunks(a.chunk_size, a.overlap)
    Path(a.out).write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")

    lens = [len(c["text"]) for c in chunks]
    n_docs = len({c["doc_id"] for c in chunks})
    print(f"docs: {n_docs} | chunks: {len(chunks)} | chunk_size={a.chunk_size} overlap={a.overlap}")
    print(f"chars/chunk  min={min(lens)}  avg={sum(lens)//len(lens)}  max={max(lens)}")
    print(f"saved -> {a.out}")
