
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from retriever import HybridRetriever, make_models

DATA_DIR = Path("data")
TYPES = ["inference_query", "comparison_query", "temporal_query"]   # null queries have no gold evidence
CONFIGS = {                                  # name: search() kwargs
    # max_per_doc=None is explicit: the library default is now 1, and these rows are the "no cap" baselines
    "dense":           dict(mode="dense", rerank=False, max_per_doc=None),
    "bm25":            dict(mode="bm25", rerank=False, max_per_doc=None),
    "hybrid":          dict(mode="hybrid", rerank=False, max_per_doc=None),
    "hybrid cap2":     dict(mode="hybrid", rerank=False, max_per_doc=2),   # new: max 2 chunks per article
    "hybrid cap1":     dict(mode="hybrid", rerank=False, max_per_doc=1),   # new: max 1 chunk per article
    "hybrid+rerank":   dict(mode="hybrid", rerank=True, max_per_doc=None),
}


def norm(title: str) -> str:
    return re.sub(r"\s+", " ", str(title)).strip().lower()


def evaluate(retriever, corpus, queries, n_per_type=25, ks=(5, 10), seed=0):
    # Gold evidence has titles but no IDs, so map title -> doc_id(s) (same IDs the index minted)
    title_to_docs = defaultdict(set)
    for i, a in enumerate(corpus):
        title_to_docs[norm(a["title"])].add(f"doc{i:04d}")

    rng = random.Random(seed)
    sample = []
    for t in TYPES:
        pool = [q for q in queries if q["question_type"] == t]
        sample += rng.sample(pool, min(n_per_type, len(pool)))

    unmatched = total_titles = 0
    gold = []
    for q in sample:
        groups = []   # one set of acceptable doc_ids per piece of evidence
        for ev in q["evidence_list"]:
            total_titles += 1
            docs = title_to_docs.get(norm(ev["title"]))
            if docs:
                groups.append(docs)
            else:
                unmatched += 1
        gold.append(groups)
    print(f"Evaluating {len(sample)} queries. Gold titles not found in corpus: {unmatched}/{total_titles}")

    results = {}
    for name, kwargs in CONFIGS.items():
        stats = defaultdict(lambda: defaultdict(list))   # stats[type][metric] -> list
        for q, groups in zip(sample, gold):
            if not groups:
                continue
            hits = retriever.search(q["query"], k=max(ks), **kwargs)
            for k in ks:
                got = {h["doc_id"] for h in hits[:k]}
                found = [bool(g & got) for g in groups]
                stats[q["question_type"]][f"recall@{k}"].append(sum(found) / len(found))
                stats[q["question_type"]][f"all@{k}"].append(all(found))
        results[name] = stats

    # print a table
    cols = [f"{m}@{k}" for k in ks for m in ("recall", "all")]
    print(f"\n{'config':<15}{'type':<18}" + "".join(f"{c:>11}" for c in cols))
    for name, stats in results.items():
        for t in TYPES:
            row = "".join(f"{sum(stats[t][c]) / max(len(stats[t][c]), 1):>11.2f}" for c in cols)
            print(f"{name:<15}{t.replace('_query', ''):<18}{row}")
        print()
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    a = ap.parse_args()
    corpus = json.loads((DATA_DIR / "corpus.json").read_text(encoding="utf-8"))
    queries = json.loads((DATA_DIR / "queries.json").read_text(encoding="utf-8"))
    embed, rerank = make_models()
    evaluate(HybridRetriever(embed, rerank), corpus, queries, n_per_type=a.n)
