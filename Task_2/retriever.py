
import argparse
import re
from datetime import datetime

import chromadb
from rank_bm25 import BM25Okapi

from phase2_build_index import COLLECTION, DB_DIR, EMBED_MODEL, QUERY_PREFIX

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60   # standard constant in Reciprocal Rank Fusion; damps the influence of top ranks


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def date_to_int(d: str | int | None) -> int | None:
    """'2023-10-07' -> 20231007 (same format the index stores as date_int)."""
    if d is None:
        return None
    if isinstance(d, int):
        return d
    return int(datetime.fromisoformat(d).strftime("%Y%m%d"))


class HybridRetriever:
    def __init__(self, embed_fn, rerank_fn=None, db_dir=DB_DIR):
        """embed_fn: list[str] -> vectors.  rerank_fn: (query, list[str]) -> list[float] scores."""
        self.col = chromadb.PersistentClient(path=str(db_dir)).get_collection(COLLECTION)
        data = self.col.get(include=["documents", "metadatas"])   # BM25 needs all the text in memory
        self.ids, self.docs, self.metas = data["ids"], data["documents"], data["metadatas"]
        self.id_to_idx = {cid: i for i, cid in enumerate(self.ids)}
        self.bm25 = BM25Okapi([tokenize(d) for d in self.docs])
        self.sources = sorted({m["source"] for m in self.metas})
        self.embed_fn, self.rerank_fn = embed_fn, rerank_fn

    # -- filters ------------------------------------------------------------
    def resolve_source(self, name: str) -> str:
        """Forgiving source lookup: 'techcrunch' -> 'TechCrunch', 'cnbc' -> 'Cnbc | World Business News Leader'."""
        n = name.strip().lower()
        exact = [s for s in self.sources if s.lower() == n]
        if exact:
            return exact[0]
        partial = [s for s in self.sources if n in s.lower()]
        if len(partial) == 1:
            return partial[0]
        if partial:
            raise ValueError(f"Ambiguous source {name!r}; did you mean one of {partial}?")
        raise ValueError(f"Unknown source {name!r}. Known sources: {self.sources}")

    def _passes(self, meta, source, d_from, d_to) -> bool:
        return ((source is None or meta["source"] == source)
                and (d_from is None or meta["date_int"] >= d_from)
                and (d_to is None or meta["date_int"] <= d_to))

    # -- the two retrievers ---------------------------------------------------
    def _dense(self, query, n, source, d_from, d_to) -> list[str]:
        conds = []
        if source:
            conds.append({"source": {"$eq": source}})
        if d_from:
            conds.append({"date_int": {"$gte": d_from}})
        if d_to:
            conds.append({"date_int": {"$lte": d_to}})
        where = None if not conds else conds[0] if len(conds) == 1 else {"$and": conds}
        res = self.col.query(query_embeddings=self.embed_fn([QUERY_PREFIX + query]), n_results=n, where=where)
        return res["ids"][0]

    def _bm25(self, query, n, source, d_from, d_to) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in ranked:
            if scores[i] <= 0:
                break
            if self._passes(self.metas[i], source, d_from, d_to):
                out.append(self.ids[i])
                if len(out) == n:
                    break
        return out

    @staticmethod
    def _rrf(rank_lists: list[list[str]]) -> list[str]:
        """Reciprocal Rank Fusion: score(chunk) = sum over lists of 1/(RRF_K + rank).
        Uses RANKS, not raw scores, because cosine distances and BM25 scores live on different scales."""
        score: dict[str, float] = {}
        for ranking in rank_lists:
            for rank, cid in enumerate(ranking, start=1):
                score[cid] = score.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        return sorted(score, key=score.get, reverse=True)

    # -- public API -----------------------------------------------------------
    def search(self, query: str, k: int = 5, mode: str = "hybrid", rerank: bool = False,
               source: str | None = None, date_from=None, date_to=None, candidates: int = 30,
               max_per_doc: int | None = 1) -> list[dict]:
        """Defaults (hybrid, no rerank, 1 chunk per article) come from our Phase 2 evaluation.
        max_per_doc: at most this many chunks from any one article in the results, so a single
        long article can't fill every slot and crowd out the other articles we need. None = no cap."""
        source = self.resolve_source(source) if source else None
        d_from, d_to = date_to_int(date_from), date_to_int(date_to)
        n = candidates if (rerank and self.rerank_fn) else max(k, 10)
        if max_per_doc:
            n = max(n, k * 4)   # fetch extra candidates so we can still fill k slots after skipping repeats

        lists = []
        if mode in ("dense", "hybrid"):
            lists.append(self._dense(query, n, source, d_from, d_to))
        if mode in ("bm25", "hybrid"):
            lists.append(self._bm25(query, n, source, d_from, d_to))
        ranked = self._rrf(lists)[:n]

        if rerank and self.rerank_fn and ranked:
            scores = self.rerank_fn(query, [self.docs[self.id_to_idx[c]] for c in ranked])
            ranked = [c for _, c in sorted(zip(scores, ranked), reverse=True)]

        results, per_doc = [], {}
        for cid in ranked:
            if len(results) == k:
                break
            i = self.id_to_idx[cid]
            m = self.metas[i]
            if max_per_doc and per_doc.get(m["doc_id"], 0) >= max_per_doc:
                continue
            per_doc[m["doc_id"]] = per_doc.get(m["doc_id"], 0) + 1
            results.append({"chunk_id": cid, "doc_id": m["doc_id"], "title": m["title"], "source": m["source"],
                            "published_at": m["published_at"], "url": m["url"], "text": self.docs[i]})
        return results


def format_results(results: list[dict]) -> str:
    """How results look to the LLM. Phase 3's tool returns exactly this."""
    if not results:
        return "No matching passages found."
    return "\n\n".join(
        f"[{r['chunk_id']}] {r['title']} ({r['source']}, {r['published_at'][:10]})\n{r['text']}" for r in results
    )


def make_models(with_reranker: bool = True):
    """Load the real embedding model and (optionally) the reranker. Downloads on first use."""
    from sentence_transformers import CrossEncoder, SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL)
    cross = CrossEncoder(RERANK_MODEL) if with_reranker else None

    def embed(texts):
        return model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).tolist()

    def rerank(query, texts):
        return cross.predict([(query, t) for t in texts]).tolist()

    return embed, (rerank if with_reranker else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--mode", default="hybrid", choices=["dense", "bm25", "hybrid"])
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--max-per-doc", type=int, default=1, help="0 = no cap")
    ap.add_argument("--source")
    ap.add_argument("--date-from")
    ap.add_argument("--date-to")
    a = ap.parse_args()

    embed, rerank = make_models()
    r = HybridRetriever(embed, rerank)
    print(format_results(r.search(a.query, k=a.k, mode=a.mode, rerank=a.rerank,
                                  max_per_doc=a.max_per_doc or None,
                                  source=a.source, date_from=a.date_from, date_to=a.date_to)))
