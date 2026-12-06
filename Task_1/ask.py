"""
  python ask.py "Why did the Icelandic prime minister resign?"
  python ask.py "What exact bank account number did Wintris use?"      # should abstain
  python ask.py --benchmark --index-dir index_500 --out results_500.csv
"""
import argparse
import csv
import time
from pathlib import Path

from generate import answer_question, format_result
from rag_core import Retriever

BENCH = Path(__file__).parent / "NexusAI_Task1_Dataset" / "benchmark_questions.csv"

ap = argparse.ArgumentParser()
ap.add_argument("question", nargs="?")
ap.add_argument("-k", type=int, default=5)
ap.add_argument("--index-dir", default="index")
ap.add_argument("--benchmark", action="store_true", help="run all benchmark questions and save a CSV")
ap.add_argument("--out", default="benchmark_results.csv")
ap.add_argument("--delay", type=float, default=4.0, help="seconds between benchmark calls (free-tier rate limits)")
a = ap.parse_args()

R = Retriever(a.index_dir)

if not a.benchmark:
    if not a.question:
        ap.error("give a question, or use --benchmark")
    print(format_result(answer_question(a.question, R, k=a.k)))
    raise SystemExit

rows = list(csv.DictReader(open(BENCH, encoding="utf-8")))
out_rows, abst_ok, abst_n, cite_ok, cite_n = [], 0, 0, 0, 0
for r in rows:
    exp = set() if r["expected_document_ids"].strip() == "NONE" else set(r["expected_document_ids"].split(";"))
    res = answer_question(r["question"], R, k=a.k)
    cited_docs = sorted({c["doc_id"] for c in res["cited"]})
    retrieved_docs = [c["doc_id"] for c in res["retrieved"]]
    if not exp:                                   # unanswerable: correct = abstain
        abst_n += 1
        ok = not res["sufficient_evidence"]
        abst_ok += ok
    else:                                         # answerable: correct = answered AND cites an expected doc
        cite_n += 1
        ok = res["sufficient_evidence"] and bool(set(cited_docs) & exp)
        cite_ok += ok
    out_rows.append({
        "question_id": r["question_id"], "type": r["question_type"], "question": r["question"],
        "expected_docs": ";".join(sorted(exp)) or "NONE", "retrieved_docs": ";".join(retrieved_docs),
        "cited_docs": ";".join(cited_docs), "sufficient_evidence": res["sufficient_evidence"],
        "auto_check_pass": ok, "warnings": ";".join(res["warnings"]),
        "answer": res["answer"], "reference_answer": r["reference_answer"], "manual_accuracy_1to5": "",
    })
    print(f"{r['question_id']}  {'PASS' if ok else 'CHECK'}  sufficient={res['sufficient_evidence']}  cited={cited_docs}")
    time.sleep(a.delay)

with open(a.out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
    w.writeheader()
    w.writerows(out_rows)

print(f"\nAnswerable: {cite_ok}/{cite_n} answered AND cited an expected document")
print(f"Unanswerable: {abst_ok}/{abst_n} correctly abstained")
print(f"Saved -> {a.out}  (fill 'manual_accuracy_1to5' by comparing answer vs reference_answer)")
