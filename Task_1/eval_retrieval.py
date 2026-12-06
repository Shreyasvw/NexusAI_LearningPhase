"""
  python eval_retrieval.py --index-dir index
  python eval_retrieval.py --index-dir index_400 --ks 1 3 5 8
  python eval_retrieval.py --index-dir index_500_mpnet --mode hybrid     # vector | bm25 | hybrid
"""
import argparse
import csv
import statistics as st
from pathlib import Path

from rag_core import Retriever

BENCH = Path(__file__).parent / "NexusAI_Task1_Dataset" / "benchmark_questions.csv"

ap = argparse.ArgumentParser()
ap.add_argument("--index-dir", default="index")
ap.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 8])
ap.add_argument("--show-misses-at", type=int, default=5)
ap.add_argument("--mode", choices=["vector", "bm25", "hybrid"], default="vector")
a = ap.parse_args()

rows = list(csv.DictReader(open(BENCH, encoding="utf-8")))
ans = [r for r in rows if r["expected_document_ids"].strip() != "NONE"]
unans = [r for r in rows if r["expected_document_ids"].strip() == "NONE"]

R = Retriever(a.index_dir, mode=a.mode)
kmax = max(a.ks)
cfg = R.config
print(f"mode={a.mode}  index={a.index_dir}  model={cfg['model']}  with_title={cfg['with_title']}  chunks={cfg['n_chunks']}")
print(f"answerable={len(ans)}  unanswerable={len(unans)}\n")

hit = {k: [] for k in a.ks}
rec = {k: [] for k in a.ks}
rr, top1_ans, misses = [], [], []
for r in ans:
    exp = set(r["expected_document_ids"].split(";"))
    res = R.search(r["question"], kmax)
    docs = [x["doc_id"] for x in res]
    top1_ans.append(res[0]["score"])
    first = next((i for i, d in enumerate(docs, 1) if d in exp), None)
    rr.append(1 / first if first else 0.0)
    for k in a.ks:
        found = set(docs[:k]) & exp
        hit[k].append(1.0 if found else 0.0)
        rec[k].append(len(found) / len(exp))
    if not (set(docs[: a.show_misses_at]) & exp):
        misses.append((r["question_id"], r["question"], sorted(exp), docs[: a.show_misses_at]))

print("k    Hit@k   Recall@k")
for k in a.ks:
    print(f"{k:<4} {st.mean(hit[k]):.2f}    {st.mean(rec[k]):.2f}")
print(f"\nMRR = {st.mean(rr):.3f}\n")

top1_un = [Retriever.search(R, r["question"], 1)[0]["score"] for r in unans]
print(f"top-1 score, answerable questions:   mean={st.mean(top1_ans):.3f}  min={min(top1_ans):.3f}")
print(f"top-1 score, unanswerable questions: mean={st.mean(top1_un):.3f}  max={max(top1_un):.3f}")
for r, s in zip(unans, top1_un):
    print(f"   {r['question_id']}  {s:.3f}  {r['question'][:70]}")

if misses:
    print(f"\nQuestions with NO correct doc in top-{a.show_misses_at}:")
    for qid, q, exp, got in misses:
        print(f"  {qid} expected={exp} got={got}\n      {q}")
else:
    print(f"\nEvery answerable question has a correct doc in the top-{a.show_misses_at}.")
