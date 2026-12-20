
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

DATA_DIR = Path("data")
HF_NAME = "yixuantt/MultiHopRAG"

def _json_default(o):
    # JSON can't store datetimes; save them as ISO text like "2023-10-01T10:00:00"
    return o.isoformat() if hasattr(o, "isoformat") else str(o)

def download() -> None:
    from datasets import load_dataset  # imported here so --no-download needs no install

    corpus = load_dataset(HF_NAME, "corpus", split="train")
    queries = load_dataset(HF_NAME, "MultiHopRAG", split="train")
    DATA_DIR.mkdir(exist_ok=True)
    # utf-8 explicitly: news text has curly quotes etc., and Windows defaults to cp1252
    (DATA_DIR / "corpus.json").write_text(json.dumps(list(corpus), ensure_ascii=False, default=_json_default), encoding="utf-8")
    (DATA_DIR / "queries.json").write_text(json.dumps(list(queries), ensure_ascii=False, default=_json_default), encoding="utf-8")
    print(f"Saved {len(corpus)} articles and {len(queries)} queries to {DATA_DIR}/\n")


def load() -> tuple[list[dict], list[dict]]:
    corpus = json.loads((DATA_DIR / "corpus.json").read_text(encoding="utf-8"))
    queries = json.loads((DATA_DIR / "queries.json").read_text(encoding="utf-8"))
    return corpus, queries


def summarize(corpus: list[dict], queries: list[dict]) -> None:
    print("=" * 60, "\nCORPUS (what the agent searches)\n" + "=" * 60)
    print("Fields:", list(corpus[0].keys()))
    print("Articles:", len(corpus))
    words = [len(str(a.get("body", "")).split()) for a in corpus]
    print(f"Words per article: min={min(words)}  median={int(statistics.median(words))}  max={max(words)}")
    print("Top sources:", Counter(a.get("source") for a in corpus).most_common(8))
    dates = sorted(str(a.get("published_at", "")) for a in corpus if a.get("published_at"))
    if dates:
        print("Date range:", dates[0], "->", dates[-1])
    ex = corpus[0]
    print("\nExample article:")
    for k, v in ex.items():
        print(f"  {k}: {str(v)[:200]!r}")

    print("\n" + "=" * 60, "\nQUERIES (our test set, not the agent's knowledge)\n" + "=" * 60)
    print("Fields:", list(queries[0].keys()))
    print("Queries:", len(queries))
    print("By type:", dict(Counter(q.get("question_type") for q in queries)))
    n_ev = Counter(len(q.get("evidence_list") or []) for q in queries)
    print("Pieces of gold evidence per query:", dict(sorted(n_ev.items())))

    for qtype in ("inference_query", "comparison_query", "temporal_query", "null_query"):
        sample = next((q for q in queries if q.get("question_type") == qtype), None)
        if not sample:
            continue
        print(f"\n--- example [{qtype}] ---")
        print("Q:", sample.get("query"))
        print("A:", sample.get("answer"))
        for ev in (sample.get("evidence_list") or [])[:4]:
            print("  evidence:", str(ev.get("title"))[:70], "|", ev.get("source"), "|", ev.get("published_at"))
            print("           fact:", str(ev.get("fact"))[:150])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()
    if not args.no_download:
        download()
    summarize(*load())
