
import argparse
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

from agent_tools import Session, make_tools
from retriever import HybridRetriever, make_models

load_dotenv()
if hasattr(sys.stdout, "reconfigure"):   # Windows consoles choke on curly quotes etc. in news text
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATA_DIR = Path("data")
DEFAULT_MODEL = "google_genai:gemini-3.5-flash-lite"

SYSTEM_PROMPT = """\
You are a research agent investigating questions about a collection of news articles
(published September-December 2023). You can only learn facts by using your tools.

How to work:
1. Break the question into sub-questions. Questions often name news outlets and dates
   ("the TechCrunch article of October 7"): use the source/date filters for those.
2. Search with SHORT, focused queries (names, companies, events) - not the whole question.
   Run a separate search for each entity or article you need, then search again with names
   or facts you discovered. Do not repeat a search you already ran.
3. If a snippet is cut off or you need more context, read the article with get_document.
4. To compare things or order events in time, note each article's source and publication
   date from the search result headers.

Rules for answering:
- Use ONLY information from tool results. Never use outside knowledge, even if you know the answer.
- Support every claim with a citation of the chunk id in square brackets, e.g. [doc0042-c03].
  Cite only ids that actually appeared in tool results.
- Back each claim with a short VERBATIM quote (under 25 words) copied exactly from the
  retrieved text, in double quotes. Never paraphrase inside quotes. Use "..." to skip words.
- If, after a reasonable search effort (several different searches), the articles do not
  contain what is needed, answer "Insufficient information" and say what was missing.
  Do not guess.

Answer format: first line = the direct answer (an entity name, Yes/No, Before/After,
or "Insufficient information"). Then a short evidence list with ONE line per article:
- Source (date) [chunk-id]: "verbatim quote"
"""

# Shared by the agent AND the evaluation baseline, so both are told the same thing.
DECISION_RULES = """\
How to choose the first-line answer:
- A Yes/No question asks whether a claim about the articles is true. Check EACH part of the
  claim (who, what, which outlet, which date) against the quotes you found. Answer "Yes" only
  if the articles support every part. Answer "No" if the articles contradict the claim, report
  different or opposite things, or fail to support one of its parts. Do not say "Yes" just
  because the topics are similar.
- "Insufficient information" means the articles needed to judge the claim are NOT in the
  collection (you could not find them). If you found the relevant articles but they do not
  support the claim, the answer is "No", not "Insufficient information".
- Before/After questions: compare the publication dates in the search result headers.
"""
SYSTEM_PROMPT = SYSTEM_PROMPT + "\n" + DECISION_RULES


def make_llm(model_name: str):
    """The chat model, shared by the agent AND the evaluation baseline so the comparison is fair."""
    provider = model_name.split(":")[0]
    # langchain-google-genai looks for GOOGLE_API_KEY; many people name theirs GEMINI_API_KEY.
    if provider == "google_genai" and os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]
    # Some newer models (e.g. Gemini 3.x) ignore temperature and warn, so only set it where it works.
    llm = init_chat_model(model_name) if provider == "google_genai" else init_chat_model(model_name, temperature=0)
    return llm


def build_agent(model_name: str, retriever, corpus, session):
    return create_agent(make_llm(model_name), make_tools(retriever, corpus, session), system_prompt=SYSTEM_PROMPT)


def check_citations(answer: str, session: Session):
    """Don't trust the LLM's references: verify each cited id against what it actually saw."""
    valid, invalid = [], []
    for cid in dict.fromkeys(re.findall(r"doc\d{4}(?:-c\d{2})?", answer)):
        doc = cid[:7]
        ok = (cid in session.seen_chunks) if "-c" in cid else (doc in session.seen_docs)
        ok = ok or doc in session.read_docs     # opening an article in full makes any of its chunks citable
        (valid if ok else invalid).append(cid)
    return valid, invalid


def _norm(t: str) -> str:
    t = t.lower().replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    t = re.sub(r"[\u2013\u2014]", "-", t)
    return re.sub(r"\s+", " ", t).strip()


def check_quotes(answer: str, session: Session):
    """Every quoted passage in the answer must literally appear in text the agent retrieved.
    '...' inside a quote means words were skipped, so each fragment is checked separately."""
    haystack = _norm(" ".join(session.seen_text))
    ok, bad = [], []
    for q in re.findall(r'["\u201c]([^"\u201d]{15,})["\u201d]', answer):
        fragments = [_norm(f).strip(" .,;:") for f in re.split(r"\.\.\.|\u2026", q)]
        fragments = [f for f in fragments if f]
        (ok if fragments and all(f in haystack for f in fragments) else bad).append(q)
    return ok, bad


def ask(agent, session: Session, question: str, max_steps: int = 12, verbose: bool = True) -> dict:
    """Run one question. Streams each step so you can WATCH the investigation."""
    from langgraph.errors import GraphRecursionError

    session.reset()
    answer, steps = "", 0
    trace = []   # saved with each evaluation result, so failures can be diagnosed afterwards
    try:
        # one "step" = a model turn + a tools turn, so the graph needs about 2 * max_steps + 1 turns
        for update in agent.stream({"messages": [{"role": "user", "content": question}]},
                                   config={"recursion_limit": 2 * max_steps + 1}, stream_mode="updates"):
            for node, payload in update.items():
                for msg in payload.get("messages", []):
                    if msg.type == "ai" and msg.tool_calls:
                        steps += 1
                        for call in msg.tool_calls:
                            trace.append({"tool": call["name"], "args": call["args"]})
                            if verbose:
                                print(f"\n[step {steps}] {call['name']}({json.dumps(call['args'], ensure_ascii=False)})")
                    elif msg.type == "tool":
                        body = str(msg.content)
                        heads = re.findall(r"^\[doc\d{4}[^\n]*", body, flags=re.M)   # one line per returned article
                        if trace:
                            trace[-1]["returned"] = heads or [body[:200]]            # saved even when not printing
                        if verbose:
                            print("   -> " + ("\n      ".join(heads) if heads else body[:250].replace("\n", " ")))
                    elif msg.type == "ai":
                        answer = msg.text
    except GraphRecursionError:
        answer = "Stopped: step limit reached before the agent produced a final answer."

    valid, invalid = check_citations(answer, session)
    q_ok, q_bad = check_quotes(answer, session)
    if verbose:
        print("\n" + "=" * 60 + f"\nANSWER\n{answer}\n" + "=" * 60)
        print(f"searches: {session.n_searches} | citations verified: {len(valid)}"
              + (f" | NOT FOUND IN RETRIEVED TEXT: {invalid}" if invalid else "")
              + f" | quotes verified: {len(q_ok)}/{len(q_ok) + len(q_bad)}")
        for q in q_bad:
            print(f"   UNVERIFIED QUOTE: {q!r}")
    return {"answer": answer, "valid_citations": valid, "invalid_citations": invalid,
            "quotes_verified": len(q_ok), "quotes_unverified": q_bad, "n_searches": session.n_searches, "steps": steps,
            "seen_docs": sorted(session.seen_docs), "trace": trace}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL", DEFAULT_MODEL),
                    help='"provider:model", e.g. google_genai:gemini-3.5-flash-lite or groq:llama-3.3-70b-versatile')
    ap.add_argument("--max-steps", type=int, default=12)
    a = ap.parse_args()

    corpus = json.loads((DATA_DIR / "corpus.json").read_text(encoding="utf-8"))
    embed, _ = make_models(with_reranker=False)      # the agent doesn't use the reranker
    retriever = HybridRetriever(embed)
    session = Session()
    agent = build_agent(a.model, retriever, corpus, session)

    if a.question:
        ask(agent, session, a.question, a.max_steps)
    else:
        while (q := input("\nQuestion (empty to quit): ").strip()):
            ask(agent, session, q, a.max_steps)
