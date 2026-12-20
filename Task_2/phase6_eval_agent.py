
import argparse
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
TYPES = ["inference_query", "comparison_query", "temporal_query", "null_query"]

BASELINE_PROMPT = """\
Answer the question using ONLY the passages provided. Do not use outside knowledge.
Cite chunk ids in square brackets, e.g. [doc0042-c03], and back each claim with a short
VERBATIM quote (under 25 words) in double quotes.
Format: first line = the direct answer (an entity name, Yes/No, Before/After, or
"Insufficient information" if the passages do not contain what is needed). Then a short
evidence list with source, date, citation and quote.
"""


# ---------------------------------------------------------------------------
# Scoring: gold answers are short, so we can grade automatically (no LLM judge)
# ---------------------------------------------------------------------------
def first_line(answer: str) -> str:
    for line in answer.splitlines():
        if line.strip():
            return line.strip()
    return ""


def norm(s: str) -> str:
    s = s.lower().replace("-", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


def score(gold: str, qtype: str, answer: str) -> bool:
    """Judge only the FIRST LINE of the answer (the prompt makes it the direct answer)."""
    pred = re.sub(r"^(final )?answer\s*", "", norm(first_line(answer)))
    g = norm(gold)
    if qtype == "null_query" or "insufficient" in g:
        return "insufficient" in pred                     # correct = refused to answer
    if "insufficient" in pred or not pred:
        return False                                      # refused an answerable question
    if g in {"yes", "no", "before", "after"}:
        return pred.split()[0] == g                       # "Yes, both..." counts; "Not sure" does not
    return len(pred) >= 3 and (g in pred or pred in g)    # entity answers: containment either way


# ---------------------------------------------------------------------------
# Running a method with caching + retries
# ---------------------------------------------------------------------------
def with_retry(fn, tries: int = 4):
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            msg = str(e).lower()
            transient = any(x in msg for x in ("429", "rate", "quota", "resource_exhausted", "503", "unavailable", "timeout"))
            if transient and attempt < tries:
                wait = 20 * attempt
                print(f"    rate-limit/transient error, waiting {wait}s (attempt {attempt}/{tries})")
                time.sleep(wait)
                continue
            print(f"    ERROR (not cached, will retry next run): {str(e)[:200]}")
            return None


def run_method(name: str, answer_fn, sample, cache_path: Path, sleep: float = 0.0):
    RESULTS_DIR.mkdir(exist_ok=True)
    done = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r
    todo = [(i, q) for i, q in sample if i not in done]
    print(f"\n[{name}] {len(done)} cached, {len(todo)} to run")
    with cache_path.open("a", encoding="utf-8") as f:
        for n, (i, q) in enumerate(todo, 1):
            out = with_retry(lambda: answer_fn(q["query"]))
            if out is None:
                continue
            rec = {"id": i, "type": q["question_type"], "question": q["query"], "gold": q["answer"],
                   "correct": score(q["answer"], q["question_type"], out["answer"]), **out}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[i] = rec
            print(f"  [{n}/{len(todo)}] {'OK ' if rec['correct'] else 'BAD'} {q['question_type'][:-6]:<10} "
                  f"gold={str(q['answer'])[:25]!r:<28} pred={first_line(out['answer'])[:40]!r}")
            time.sleep(sleep)
    return [done[i] for i, _ in sample if i in done]


# ---------------------------------------------------------------------------
# The two methods
# ---------------------------------------------------------------------------
def make_agent_fn(agent, session, max_steps):
    from agent import ask
    return lambda question: ask(agent, session, question, max_steps=max_steps, verbose=False)


def make_baseline_fn(llm, retriever):
    from agent import DECISION_RULES, check_citations, check_quotes
    from agent_tools import Session
    from retriever import format_results

    def baseline(question: str) -> dict:
        hits = retriever.search(question, k=10)          # one shot: whole question, top 10 chunks
        reply = llm.invoke([("system", BASELINE_PROMPT + "\n" + DECISION_RULES),
                            ("human", f"Passages:\n{format_results(hits)}\n\nQuestion: {question}")])
        s = Session()                                    # reuse the same citation/quote checks as the agent
        for h in hits:
            s.seen_chunks.add(h["chunk_id"]); s.seen_docs.add(h["doc_id"]); s.seen_text.append(h["text"])
        valid, invalid = check_citations(reply.text, s)
        q_ok, q_bad = check_quotes(reply.text, s)
        return {"answer": reply.text, "valid_citations": valid, "invalid_citations": invalid,
                "quotes_verified": len(q_ok), "quotes_unverified": q_bad, "n_searches": 1, "steps": 0,
                "seen_docs": sorted({h["doc_id"] for h in hits}), "trace": []}
    return baseline


# ---------------------------------------------------------------------------
# Diagnosis: was a wrong answer a RETRIEVAL problem or a REASONING problem?
# ---------------------------------------------------------------------------
def make_title_map(corpus):
    t2d = defaultdict(set)
    for i, a in enumerate(corpus):
        t2d[norm(a["title"])].add(f"doc{i:04d}")
    return t2d


def gold_coverage(rec, queries, t2d):
    """(gold articles the method saw, gold articles total), or None for old results without seen_docs."""
    if "seen_docs" not in rec:
        return None
    groups = [t2d.get(norm(ev["title"])) for ev in queries[rec["id"]]["evidence_list"]]
    groups = [g for g in groups if g]
    seen = set(rec["seen_docs"])
    return sum(bool(g & seen) for g in groups), len(groups)


def diagnose(recs, queries, t2d) -> str:
    out = []
    for name, rs in recs.items():
        bad = [r for r in rs if not r["correct"] and r["type"] != "null_query"]
        cov = [(r, gold_coverage(r, queries, t2d)) for r in bad]
        cov = [(r, c) for r, c in cov if c]
        if not cov:
            continue
        missed = sum(c[0] < c[1] for _, c in cov)
        out.append(f"**{name}** wrong answers on answerable questions: {len(cov)} | "
                   f"evidence NOT fully retrieved (retrieval problem): {missed} | "
                   f"all evidence retrieved but still wrong (reasoning problem): {len(cov) - missed}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def report(results: dict[str, list[dict]]) -> str:
    lines = ["| type | n | " + " | ".join(results) + " |", "|---|---|" + "---|" * len(results)]
    for t in TYPES + ["ALL"]:
        row, n = [], 0
        for name, recs in results.items():
            sel = [r for r in recs if t == "ALL" or r["type"] == t]
            n = len(sel)
            row.append(f"{sum(r['correct'] for r in sel) / n:.0%}" if n else "-")
        lines.append(f"| {t.replace('_query', '')} | {n} | " + " | ".join(row) + " |")
    lines.append("")
    for name, recs in results.items():
        if not recs:
            continue
        answerable = [r for r in recs if r["type"] != "null_query"]
        false_refusals = sum("insufficient" in norm(first_line(r["answer"])) for r in answerable)
        q_tot = sum(r["quotes_verified"] + len(r["quotes_unverified"]) for r in recs)
        lines.append(f"**{name}**: avg searches {sum(r['n_searches'] for r in recs) / len(recs):.1f} | "
                     f"answers with all citations real {sum(not r['invalid_citations'] for r in recs) / len(recs):.0%} | "
                     f"quotes verified {sum(r['quotes_verified'] for r in recs)}/{q_tot} | "
                     f"false refusals on answerable questions {false_refusals}/{len(answerable)}")
    return "\n".join(lines)


def print_failures(recs: list[dict], queries=None, t2d=None, limit: int = 8):
    bad = [r for r in recs if not r["correct"]]
    print(f"\nAgent failures ({len(bad)}); showing {min(limit, len(bad))}. READ THESE: they show what to fix.")
    for r in bad[:limit]:
        cov = gold_coverage(r, queries, t2d) if queries is not None else None
        seen = f" | gold articles seen: {cov[0]}/{cov[1]}" if cov else ""
        print(f"- [{r['type'][:-6]}] {r['question'][:110]}\n    gold: {r['gold']!r} | agent said: {first_line(r['answer'])[:80]!r} "
              f"| searches: {r['n_searches']}{seen}")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5, help="questions per type")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds to pause between questions (rate limits)")
    ap.add_argument("--methods", default="agent,baseline")
    ap.add_argument("--tag", default="", help='label for this run, e.g. "v2": keeps results of different prompt versions apart')
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()

    from agent import DEFAULT_MODEL
    import os
    model_name = a.model or os.environ.get("LLM_MODEL", DEFAULT_MODEL)
    slug = re.sub(r"[^a-z0-9]+", "_", model_name.lower())

    queries = json.loads((DATA_DIR / "queries.json").read_text(encoding="utf-8"))
    corpus = json.loads((DATA_DIR / "corpus.json").read_text(encoding="utf-8"))
    t2d = make_title_map(corpus)
    rng = random.Random(a.seed)
    sample = []
    for t in TYPES:
        pool = [(i, q) for i, q in enumerate(queries) if q["question_type"] == t]
        sample += rng.sample(pool, min(a.n, len(pool)))
    methods = a.methods.split(",")

    answer_fns = {}
    if not a.report_only:
        from agent import build_agent, make_llm
        from agent_tools import Session
        from retriever import HybridRetriever, make_models

        embed, _ = make_models(with_reranker=False)
        retriever = HybridRetriever(embed)
        if "agent" in methods:
            session = Session()
            answer_fns["agent"] = make_agent_fn(build_agent(model_name, retriever, corpus, session), session, a.max_steps)
        if "baseline" in methods:
            answer_fns["baseline"] = make_baseline_fn(make_llm(model_name), retriever)

    results = {}
    for m in methods:
        path = RESULTS_DIR / f"eval_{m}_{slug}{'_' + a.tag if a.tag else ''}.jsonl"
        if a.report_only:
            recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []
            wanted = {i for i, _ in sample}
            results[m] = [r for r in recs if r["id"] in wanted]
        else:
            results[m] = run_method(m, answer_fns[m], sample, path, a.sleep)

    table = report(results)
    diag = diagnose(results, queries, t2d)
    print("\n" + table + ("\n\n" + diag if diag else ""))
    RESULTS_DIR.mkdir(exist_ok=True)
    out_md = RESULTS_DIR / f"summary{'_' + a.tag if a.tag else ''}.md"
    out_md.write_text(f"Model: {model_name} | {a.n} questions per type | seed {a.seed} | tag: {a.tag or '-'}\n\n"
                      f"{table}\n\n{diag}\n", encoding="utf-8")
    if results.get("agent"):
        print_failures(results["agent"], queries, t2d)
    print(f"\nSaved {out_md} (paste this table into your README).")
