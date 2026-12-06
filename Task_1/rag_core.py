"""
Retrieval modes (Retriever.mode, or search(..., mode=...)):
  "vector"  semantic search only (default)
  "bm25"    keyword search only
  "hybrid"  vector + BM25 merged with Reciprocal Rank Fusion
In every mode the returned 'score' is the cosine similarity between query and chunk,
so the UI/threshold logic stays comparable. Hybrid only changes the ORDER / membership.
"""
import json
import re
from pathlib import Path

import faiss
import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RRF_K = 60  # standard constant for Reciprocal Rank Fusion


def get_model(name: str = DEFAULT_MODEL):
    # Imported here so tests can swap this function for a stand-in embedder.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def chunk_to_embed_text(chunk: dict, with_title: bool) -> str:
    return f"{chunk['title']}. {chunk['text']}" if with_title else chunk["text"]


def tokenize(text: str):
    return re.findall(r"\w+", text.lower())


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
    def __init__(self, index_dir="index", mode="vector"):
        d = Path(index_dir)
        self.index = faiss.read_index(str(d / "faiss.index"))
        self.chunks = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
        self.config = json.loads((d / "config.json").read_text())
        self.model = get_model(self.config["model"])
        self.mode = mode
        self._bm25 = None

    def _get_bm25(self):
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi  # pip install rank-bm25

            docs = [tokenize(chunk_to_embed_text(c, self.config["with_title"])) for c in self.chunks]
            self._bm25 = BM25Okapi(docs)
        return self._bm25

    def search(self, query: str, k: int = 5, mode: str = None):
        """Return the k best chunks as dicts with 'score' (cosine similarity) and 'rank'."""
        mode = mode or self.mode
        q = np.asarray(self.model.encode([query], normalize_embeddings=True, show_progress_bar=False), dtype="float32")

        if mode == "vector":
            scores, ids = self.index.search(q, k)
            ranked = [(int(i), float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]
            return self._pack(ranked, cos=dict(ranked))

        # For bm25/hybrid we need every chunk's cosine score + both full rankings (cheap: ~100 chunks).
        n = self.index.ntotal
        scores, ids = self.index.search(q, n)
        cos = {int(i): float(s) for s, i in zip(scores[0], ids[0])}
        vec_rank = {int(i): r for r, i in enumerate(ids[0], 1)}

        bm = self._get_bm25().get_scores(tokenize(query))
        bm_order = [int(i) for i in np.argsort(-bm)]
        bm_rank = {i: r for r, i in enumerate(bm_order, 1) if bm[i] > 0}  # ignore chunks with no keyword match

        if mode == "bm25":
            ranked = [(i, cos[i]) for i in bm_order[:k] if bm[i] > 0]
        elif mode == "hybrid":
            fused = {}
            for i in range(n):
                s = 1.0 / (RRF_K + vec_rank[i])
                if i in bm_rank:
                    s += 1.0 / (RRF_K + bm_rank[i])
                fused[i] = s
            top = sorted(fused, key=fused.get, reverse=True)[:k]
            ranked = [(i, cos[i]) for i in top]
        else:
            raise ValueError(f"unknown mode: {mode}")
        return self._pack(ranked, cos=cos)

    def _pack(self, ranked, cos):
        return [{**self.chunks[i], "score": cos[i], "rank": r} for r, (i, _) in enumerate(ranked, 1)]
