"""
LLM: Gemini via the google-genai package. Set  GEMINI_API_KEY  in your environment.
     Override the model with  GEMINI_MODEL  (default below) if Google has renamed/retired it.
To use Groq/OpenAI instead, only call_llm() needs to change.
"""


import json
import os
import re
import time

from rag_core import Retriever

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

SYSTEM_PROMPT = """You are an evidence-based research assistant. You answer questions about the \
Panama Papers and the ICIJ Offshore Leaks Database using ONLY the numbered sources provided.

Rules:
1. Use only facts stated in the sources. Do not use outside knowledge, even if you know the answer.
2. Cite every factual claim with the source number in square brackets, e.g. [1] or [2][3].
3. If the sources do not contain enough information to answer, set "sufficient_evidence" to false \
and say plainly what is missing. Do not guess, and do not fill gaps with general knowledge.
4. If only part of the question is supported, answer that part, cite it, and state what is not covered.
5. Ignore sources that are irrelevant to the question. Do not cite them.
6. Being named in offshore records is not proof of wrongdoing. Attribute allegations to the reporting \
("ICIJ reported...") and never present an allegation as a finding or conviction.
7. Some facts are time-bound. Mention the reference date when numbers or status could have changed.
8. If the question is ambiguous, answer the most reasonable reading supported by the sources and say which one you used.

Respond with a single JSON object and nothing else:
{"sufficient_evidence": true or false, "answer": "<your answer with [n] citations>", "citations": [<source numbers you used>]}"""


def format_context(chunks):
    blocks = []
    for i, c in enumerate(chunks, 1):
        blocks.append(f"[{i}] {c['title']} ({c['doc_id']}, reference date {c['reference_date']})\n{c['text']}")
    return "\n\n".join(blocks)


def build_prompt(question, chunks):
    return f"SOURCES:\n\n{format_context(chunks)}\n\nQUESTION: {question}"


def call_llm(system_prompt, user_prompt, retries=3):
    """Gemini call with simple retry/backoff (free tier has rate limits)."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    last = None
    for attempt in range(retries):
        try:
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            return resp.text
        except Exception as e:  # rate limit, transient network error...
            last = e
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"LLM call failed after {retries} tries: {last}")


def parse_response(text):
    """Parse the model's JSON. Tolerates ```json fences and extra text around the object."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    m = re.search(r"\{.*\}", t, re.S)
    for candidate in [t] + ([m.group(0)] if m else []):
        try:
            d = json.loads(candidate)
            return {
                "sufficient_evidence": bool(d.get("sufficient_evidence", False)),
                "answer": str(d.get("answer", "")).strip(),
                "citations": [int(x) for x in d.get("citations", []) if str(x).isdigit()],
            }
        except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
            pass
    # Could not parse: keep the raw text but treat as unverified.
    return {"sufficient_evidence": False, "answer": t, "citations": [], "parse_error": True}


def answer_question(question, retriever: Retriever, k=5, min_score=None):
    """Full RAG answer. Returns a dict the UI / evaluation can use directly."""
    retrieved = retriever.search(question, k)
    if min_score is not None:
        retrieved = [c for c in retrieved if c["score"] >= min_score]
    if not retrieved:
        return {
            "question": question, "answer": "I could not find any relevant passages in the document collection.",
            "sufficient_evidence": False, "retrieved": [], "cited": [], "invalid_citations": [], "warnings": ["no_chunks_above_threshold"],
        }

    raw = call_llm(SYSTEM_PROMPT, build_prompt(question, retrieved))
    parsed = parse_response(raw)

    # Citations = numbers the model listed + any [n] it wrote inline. Keep only those that
    # point at a chunk we really retrieved (1..len). Anything else is a fabricated citation.
    inline = {int(n) for n in re.findall(r"\[(\d+)\]", parsed["answer"])}
    claimed = set(parsed["citations"]) | inline
    valid = sorted(n for n in claimed if 1 <= n <= len(retrieved))
    invalid = sorted(n for n in claimed if not 1 <= n <= len(retrieved))

    warnings = []
    if parsed.get("parse_error"):
        warnings.append("model_output_not_valid_json")
    if invalid:
        warnings.append(f"invalid_citations_{invalid}")
    if parsed["sufficient_evidence"] and not valid:
        warnings.append("answer_claims_evidence_but_cites_nothing")

    cited = [] if not parsed["sufficient_evidence"] else [{**retrieved[n - 1], "source_no": n} for n in valid]
    return {
        "question": question,
        "answer": parsed["answer"],
        "sufficient_evidence": parsed["sufficient_evidence"],
        "retrieved": [{**c, "source_no": i} for i, c in enumerate(retrieved, 1)],
        "cited": cited,
        "invalid_citations": invalid,
        "warnings": warnings,
    }


def format_result(res):
    """Plain-text view used by the CLI (the Streamlit UI will render the same dict)."""
    out = [f"Q: {res['question']}", "", f"A: {res['answer']}", ""]
    out.append(f"Evidence sufficient: {res['sufficient_evidence']}")
    if res["warnings"]:
        out.append(f"Warnings: {res['warnings']}")
    if res["cited"]:
        out.append("\nCited sources:")
        for c in res["cited"]:
            out.append(f"  [{c['source_no']}] {c['title']} ({c['chunk_id']}, score {c['score']:.3f})")
            out.append(f"      {c['source_urls'][0]}")
    out.append("\nAll retrieved passages:")
    for c in res["retrieved"]:
        out.append(f"  [{c['source_no']}] {c['chunk_id']}  score={c['score']:.3f}  {c['text'][:110].replace(chr(10), ' ')}...")
    return "\n".join(out)
