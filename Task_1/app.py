"""Streamlit UI for the Evidence-Based AI Research Assistant.
  streamlit run app.py
"""
import csv
import html
import math
import os
import re
import time
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

import streamlit as st

import generate
from generate import answer_question
from rag_core import Retriever

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "NexusAI_Task1_Dataset"
HAS_MODES = hasattr(Retriever, "_get_bm25")  # updated rag_core with vector/bm25/hybrid

st.set_page_config(page_title="Evidence-Based Research Assistant", page_icon="🔎", layout="wide")

# ------------------------------------------------------------------ styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,500;8..60,600&display=swap');
:root{--bg:#050812;--card:rgba(255,255,255,.045);--ink:#E8ECF8;--muted:#8E98B8;--line:rgba(255,255,255,.09);
--accent:#5B8CFF;--accent2:#7AD7FF;--accent-soft:rgba(91,140,255,.16);--ok:#6EE7B7;--ok-soft:rgba(52,211,153,.14);
--warn:#FBBF77;--warn-soft:rgba(251,146,60,.14);}
.stApp{background:
 radial-gradient(1100px 620px at 12% -8%,rgba(59,110,255,.34),transparent 62%),
 radial-gradient(900px 540px at 100% 4%,rgba(24,64,170,.30),transparent 58%),
 radial-gradient(800px 500px at 50% 112%,rgba(20,50,140,.26),transparent 60%),
 linear-gradient(180deg,#04060e 0%,#070c1c 52%,#03050b 100%)!important;background-attachment:fixed!important;
 color:var(--ink);font-family:'Inter',system-ui,sans-serif;}
html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]{background:transparent!important;}
#MainMenu,footer,[data-testid="stAppDeployButton"],.stDeployButton{display:none!important;}
.block-container{max-width:960px;padding-top:2.4rem;padding-bottom:4rem;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(12,22,56,.70),rgba(5,8,22,.82))!important;border-right:1px solid var(--line);}
[data-testid="stSidebar"] *{color:var(--ink);}
h1,h2,h3,.serif{font-family:'Source Serif 4',Georgia,serif!important;font-weight:500!important;letter-spacing:-0.01em;color:var(--ink)!important;}
[data-testid="stText"],[data-testid="stText"] *,[data-testid="stExpander"] summary,[data-testid="stExpander"] p,[data-testid="stExpander"] a{color:var(--ink)!important;}
[data-testid="stExpander"] a{color:var(--accent2)!important;}
[data-testid="stTextArea"] textarea{background:rgba(255,255,255,.05)!important;border:1px solid var(--line)!important;border-radius:14px!important;
 font-size:1.02rem;color:var(--ink)!important;padding:14px 16px;backdrop-filter:blur(8px);}
[data-testid="stTextArea"] textarea::placeholder{color:var(--muted)!important;}
[data-testid="stTextArea"] textarea:focus{border-color:var(--accent)!important;box-shadow:0 0 0 1px var(--accent),0 0 28px rgba(91,140,255,.28)!important;}
button[data-testid="stBaseButton-primary"]{background:linear-gradient(135deg,#5B8CFF,#3A55D6)!important;border:none!important;color:#fff!important;
 border-radius:10px!important;font-weight:500;box-shadow:0 6px 22px rgba(70,110,255,.38);}
button[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.12);}
button[data-testid="stBaseButton-secondary"]{background:rgba(255,255,255,.05)!important;border:1px solid var(--line)!important;color:var(--ink)!important;
 border-radius:999px!important;font-size:.82rem;}
button[data-testid="stBaseButton-secondary"]:hover{border-color:var(--accent)!important;color:var(--accent2)!important;background:var(--accent-soft)!important;}
div[data-baseweb="select"]>div{background:rgba(255,255,255,.06)!important;border-color:var(--line)!important;border-radius:10px!important;color:var(--ink)!important;}
[data-testid="stExpander"]{border:1px solid var(--line)!important;border-radius:12px!important;background:var(--card);}
button[data-baseweb="tab"]{font-family:'Inter',sans-serif;color:var(--muted);}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--ink);}
[data-baseweb="tab-highlight"]{background:linear-gradient(90deg,var(--accent),var(--accent2))!important;}
[data-baseweb="tab-border"]{background:var(--line)!important;}
.hero{margin:0 0 .2rem 0;font-family:'Source Serif 4',Georgia,serif;font-size:2.25rem;font-weight:500;letter-spacing:-0.02em;color:var(--ink);}
.hero span{background:linear-gradient(90deg,#9DBBFF,#5B8CFF 55%,#7AD7FF);-webkit-background-clip:text;background-clip:text;color:transparent;}
.hero-sub{color:var(--muted);margin:0 0 1.4rem 0;font-size:1rem;max-width:42rem;}
.eyebrow{font-size:.72rem;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin:1.8rem 0 .6rem 0;font-weight:600;}
.answer-card{background:linear-gradient(180deg,rgba(255,255,255,.07),rgba(255,255,255,.025));border:1px solid var(--line);border-radius:18px;
 padding:22px 26px;margin:.4rem 0 .6rem 0;box-shadow:0 14px 44px rgba(0,0,0,.40),inset 0 1px 0 rgba(255,255,255,.07);backdrop-filter:blur(10px);}
.answer-text{font-family:'Source Serif 4',Georgia,serif;font-size:1.13rem;line-height:1.72;margin-top:12px;color:#EEF2FF;}
.badge{display:inline-block;font-size:.76rem;font-weight:600;padding:3px 11px;border-radius:999px;}
.badge.ok{background:var(--ok-soft);color:var(--ok);} .badge.warn{background:var(--warn-soft);color:var(--warn);}
.cite{display:inline-block;min-width:1.35em;text-align:center;font-family:'Inter',sans-serif;font-size:.68rem;font-weight:600;
 background:var(--accent-soft);color:#A9C3FF;border:1px solid rgba(91,140,255,.35);border-radius:6px;padding:0 5px;margin:0 2px;vertical-align:.15em;}
.cite.bad{background:rgba(248,113,113,.16);color:#FCA5A5;border-color:rgba(248,113,113,.4);text-decoration:line-through;}
.chip{display:inline-block;font-size:.72rem;padding:2px 9px;border-radius:999px;border:1px solid var(--line);color:var(--muted);background:rgba(255,255,255,.04);margin-left:8px;}
.chip.ok{background:var(--accent-soft);color:#A9C3FF;border-color:rgba(91,140,255,.35);font-weight:600;}
.note{font-size:.82rem;color:var(--muted);margin:.2rem 0;}
.pipeline{display:flex;gap:10px;flex-wrap:wrap;}
.step{flex:1 1 150px;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px 14px;position:relative;backdrop-filter:blur(8px);}
.step-n{width:22px;height:22px;border-radius:50%;background:linear-gradient(135deg,#5B8CFF,#7AD7FF);color:#04122e;font-size:.72rem;font-weight:700;
 display:flex;align-items:center;justify-content:center;margin-bottom:6px;box-shadow:0 0 14px rgba(91,140,255,.55);}
.step-t{font-weight:600;font-size:.86rem;margin-bottom:2px;color:var(--ink);} .step-d{font-size:.78rem;color:var(--muted);line-height:1.4;}
.ev{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 18px;margin:.55rem 0 .15rem 0;backdrop-filter:blur(8px);}
.ev.cited{border-left:3px solid var(--accent);background:linear-gradient(90deg,rgba(91,140,255,.12),rgba(91,140,255,.03));
 box-shadow:0 8px 30px rgba(40,80,200,.14);}
.ev-head{display:flex;align-items:center;gap:8px;} .ev-title{font-weight:600;font-size:.95rem;color:var(--ink);}
.ev-meta{font-size:.75rem;color:var(--muted);margin:4px 0 6px 0;}
.bar{height:5px;background:rgba(255,255,255,.08);border-radius:99px;overflow:hidden;margin-bottom:9px;}
.bar i{display:block;height:100%;background:linear-gradient(90deg,#4F7DFF,#7AD7FF);border-radius:99px;box-shadow:0 0 10px rgba(91,140,255,.6);}
.ev-text{font-size:.93rem;line-height:1.6;color:#C9D1EA;}
table.cmp{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden;font-size:.86rem;color:var(--ink);}
table.cmp th{background:rgba(255,255,255,.05);text-align:left;padding:9px 12px;font-weight:600;font-size:.76rem;color:var(--muted);}
table.cmp td{padding:9px 12px;border-top:1px solid var(--line);vertical-align:top;}
table.cmp tr.sel td{background:var(--accent-soft);}
.mono{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:.78rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------ helpers
PRETTY = {
    "all-MiniLM-L6-v2": "MiniLM-L6 (baseline)",
    "all-mpnet-base-v2": "MPNet-base",
    "multi-qa-MiniLM-L6-cos-v1": "multi-qa MiniLM",
    "bge-small-en-v1.5": "BGE-small",
}
MODE_LABELS = {"vector": "Semantic", "hybrid": "Hybrid", "bm25": "Keyword"}
EXAMPLES = [
    ("Why did Iceland's PM resign?", "Why did Iceland's prime minister resign?"),
    ("Size of the leak", "How many files were in the Panama Papers leak?"),
    ("Does a listing prove guilt?", "Does being listed in the Offshore Leaks Database prove wrongdoing?"),
    ("Try an unanswerable one", "What exact bank account number did Wintris use?"),
]


def pretty_model(name: str) -> str:
    return PRETTY.get(name.split("/")[-1], name.split("/")[-1])


def esc(text: str) -> str:
    """HTML-escape model/document text; &#36; keeps '$' from being read as LaTeX."""
    return html.escape(text).replace("$", "&#36;").replace("\n", "<br>")


def infer_chunk_size(dirname: str, chunks: list, cfg: dict) -> int:
    if cfg.get("chunk_size"):
        return int(cfg["chunk_size"])
    m = re.search(r"(?<!\d)(\d{3,4})(?!\d)", dirname)
    if m:
        return int(m.group(1))
    return int(math.ceil(max(len(c["text"]) for c in chunks) / 50) * 50)


@st.cache_data
def discover_indexes():
    import json

    found = []
    for p in sorted(ROOT.glob("index*")):
        if not (p / "faiss.index").exists():
            continue
        cfg = json.loads((p / "config.json").read_text())
        chunks = json.loads((p / "chunks.json").read_text(encoding="utf-8"))
        size = infer_chunk_size(p.name, chunks, cfg)
        found.append(
            {"dir": p.name, "model": cfg["model"], "chunk": size, "with_title": cfg.get("with_title", True),
             "n": cfg["n_chunks"], "dim": cfg.get("dim", "?")}
        )
    return found


@st.cache_resource
def load_retriever(index_dir: str) -> Retriever:
    return Retriever(str(ROOT / index_dir))


@st.cache_data
def benchmark():
    try:
        with open(DATA / "benchmark_questions.csv", encoding="utf-8") as f:
            return {r["question"]: r["expected_document_ids"] for r in csv.DictReader(f)}
    except FileNotFoundError:
        return {}


def read_document(filename: str) -> str:
    try:
        return (DATA / "documents" / filename).read_text(encoding="utf-8")
    except FileNotFoundError:
        return "(source file not found)"


def render_answer(text: str, valid: set) -> str:
    out = esc(text)
    return re.sub(
        r"\[(\d+)\]",
        lambda m: f'<span class="cite{"" if int(m.group(1)) in valid else " bad"}">{m.group(1)}</span>',
        out,
    )


def evidence_card(c: dict, cited: bool) -> str:
    pct = int(max(0.0, min(1.0, c["score"])) * 100)
    badge = '<span class="chip ok">cited</span>' if cited else '<span class="chip">retrieved</span>'
    return (
        f'<div class="ev{" cited" if cited else ""}"><div class="ev-head"><span class="cite">{c["source_no"]}</span>'
        f'<span class="ev-title">{html.escape(c["title"])}</span>{badge}</div>'
        f'<div class="ev-meta">{c["chunk_id"]} · reference date {c["reference_date"]} · similarity {c["score"]:.3f}</div>'
        f'<div class="bar"><i style="width:{pct}%"></i></div><div class="ev-text">{esc(c["text"])}</div></div>'
    )


def pipeline_html(steps) -> str:
    return '<div class="pipeline">' + "".join(
        f'<div class="step"><div class="step-n">{n}</div><div class="step-t">{t}</div><div class="step-d">{d}</div></div>'
        for n, t, d in steps
    ) + "</div>"


# ------------------------------------------------------------------ sidebar
catalog = discover_indexes()
st.sidebar.markdown("### Retrieval settings")
if not catalog:
    st.sidebar.error("No index folder found. Run build_index.py first.")
    st.stop()

models = sorted({e["model"] for e in catalog}, key=lambda m: (m != "sentence-transformers/all-mpnet-base-v2", m))
model = st.sidebar.selectbox("Embedding model", models, format_func=pretty_model)
options = sorted([e for e in catalog if e["model"] == model], key=lambda e: (e["chunk"], not e["with_title"]))
label_of = {e["dir"]: f'{e["chunk"]} chars' + ("" if e["with_title"] else " · no title") + f' · {e["n"]} chunks' for e in options}
entry_dir = st.sidebar.selectbox("Chunk size", [e["dir"] for e in options], format_func=label_of.get)
entry = next(e for e in options if e["dir"] == entry_dir)

if HAS_MODES:
    mode = st.sidebar.radio("Retrieval method", list(MODE_LABELS), format_func=MODE_LABELS.get)
else:
    mode = "vector"
    st.sidebar.caption("Update rag_core.py to enable keyword / hybrid retrieval.")
k = st.sidebar.slider("Passages given to the LLM (top-k)", 1, 10, 5)

st.sidebar.markdown(
    f'<div class="note"><b>Active index</b><br><span class="mono">{entry["dir"]}</span><br>'
    f'{entry["n"]} chunks · {entry["dim"]}-dim vectors</div>',
    unsafe_allow_html=True,
)
sizes = sorted({e["chunk"] for e in catalog})
missing = [(m, s) for m in models for s in sizes if not any(e["model"] == m and e["chunk"] == s for e in catalog)]
if missing:
    with st.sidebar.expander("Combinations not built yet"):
        for m, s in missing:
            ov = {400: 60, 500: 80}.get(s, round(s * 0.15))
            st.code(
                f"python ingest.py --chunk-size {s} --overlap {ov} --out chunks_{s}.json\n"
                f"python build_index.py --chunks chunks_{s}.json --model {m} --index-dir index_{s}_{pretty_model(m).split()[0].lower()}",
                language="bash",
            )
if not os.environ.get("GEMINI_API_KEY"):
    st.sidebar.error("GEMINI_API_KEY is not set.")

# ------------------------------------------------------------------ main
st.markdown('<div class="hero">Evidence-based <span>research assistant</span></div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Ask about the Panama Papers collection. Answers are built only from retrieved passages, '
    "every claim is cited, and the assistant says so when the documents are not enough.</div>",
    unsafe_allow_html=True,
)


def pick(q: str):
    st.session_state["q"] = q
    st.session_state["go"] = True


cols = st.columns(len(EXAMPLES))
for col, (label, q) in zip(cols, EXAMPLES):
    col.button(label, key=f"ex_{label}", on_click=pick, args=(q,), use_container_width=True)

question = st.text_area("Your question", key="q", height=88, label_visibility="collapsed",
                        placeholder="Ask a question about the documents...")
ask = st.button("Ask", type="primary")
run = (ask or st.session_state.pop("go", False)) and question.strip()

if run:
    with st.spinner(f"Retrieving with {pretty_model(model)} and generating a grounded answer..."):
        try:
            retr = load_retriever(entry_dir)
            retr.mode = mode
            t0 = time.time()
            res = answer_question(question.strip(), retr, k=k)
            st.session_state["out"] = {"res": res, "dt": time.time() - t0, "entry": entry, "mode": mode, "k": k,
                                       "llm": generate.GEMINI_MODEL}
            st.session_state["err"] = None
        except Exception as e:
            st.session_state["out"] = None
            st.session_state["err"] = str(e)

tab_answer, tab_compare = st.tabs(["Answer & evidence", "Compare configurations"])

with tab_answer:
    if st.session_state.get("err"):
        st.error(f"Could not generate an answer: {st.session_state['err']}")
    out = st.session_state.get("out")
    if not out:
        st.markdown('<div class="note" style="margin-top:1rem">Pick an example or type a question to see retrieval, '
                    "context building and cited generation step by step.</div>", unsafe_allow_html=True)
    else:
        res, e = out["res"], out["entry"]
        cited_nos = {c["source_no"] for c in res["cited"]}
        valid = {c["source_no"] for c in res["retrieved"]}
        badge = ('<span class="badge ok">● Supported by retrieved evidence</span>' if res["sufficient_evidence"]
                 else '<span class="badge warn">● Insufficient evidence in the documents</span>')
        st.markdown(f'<div class="answer-card">{badge}<div class="answer-text">{render_answer(res["answer"], valid)}</div></div>',
                    unsafe_allow_html=True)
        for w in res["warnings"]:
            st.markdown(f'<div class="note">⚠ {html.escape(w)}</div>', unsafe_allow_html=True)

        # --- the RAG trace
        st.markdown('<div class="eyebrow">How this answer was made</div>', unsafe_allow_html=True)
        n_ret = len(res["retrieved"])
        steps = [
            (1, "Embed the question", f'{pretty_model(e["model"])} · {e["dim"]}-dim vector'),
            (2, "Search the index", f'{MODE_LABELS.get(out["mode"], out["mode"])} over {e["n"]} chunks ({e["chunk"]}-char)'),
            (3, "Build the context", f"top {n_ret} passages numbered [1]–[{n_ret}]"),
            (4, "Generate", f'{out["llm"]}, told to answer only from the sources'),
            (5, "Verify citations",
             f'{len(cited_nos)} verified' + (f', {len(res["invalid_citations"])} rejected' if res["invalid_citations"] else "")
             + f' · {out["dt"]:.1f}s total'),
        ]
        st.markdown(pipeline_html(steps), unsafe_allow_html=True)

        # --- evidence
        st.markdown('<div class="eyebrow">Retrieved evidence — everything the model was shown</div>', unsafe_allow_html=True)
        st.markdown('<div class="note">Highlighted cards were cited in the answer. The bar is the cosine similarity '
                    "between the question and the passage.</div>", unsafe_allow_html=True)
        for c in res["retrieved"]:
            st.markdown(evidence_card(c, c["source_no"] in cited_nos), unsafe_allow_html=True)
            with st.expander(f'Source document · {c["doc_id"]}'):
                st.markdown("  \n".join(f"[{u}]({u})" for u in c["source_urls"]))
                st.text(read_document(c["filename"]))

with tab_compare:
    st.markdown('<div class="note">Runs retrieval only (no LLM call) for the question above on every built index, using the '
                "retrieval method and top-k from the sidebar. If the question is one of the benchmark questions, it also "
                "checks whether the expected document was found.</div>", unsafe_allow_html=True)
    if st.button("Compare all indexes") and question.strip():
        expected_raw = benchmark().get(question.strip(), "")
        expected = set() if expected_raw in ("", "NONE") else set(expected_raw.split(";"))
        rows = []
        with st.spinner("Loading models and searching every index (the first run downloads/loads each model)..."):
            for ent in sorted(catalog, key=lambda x: (x["model"], x["chunk"])):
                r = load_retriever(ent["dir"])
                r.mode = mode
                hits = r.search(question.strip(), k)
                docs = [h["doc_id"] for h in hits]
                ok = "✓" if expected and set(docs) & expected else ("✗" if expected else "–")
                sel = " class=\"sel\"" if ent["dir"] == entry_dir else ""
                rows.append(
                    f'<tr{sel}><td>{html.escape(pretty_model(ent["model"]))}</td><td>{ent["chunk"]}'
                    f'{"" if ent["with_title"] else " · no title"}</td><td class="mono">{" ".join(docs)}</td>'
                    f'<td>{hits[0]["score"]:.3f}</td><td>{ok}</td></tr>'
                )
        head = ("<tr><th>Embedding model</th><th>Chunk size</th><th>Top-k documents (in rank order)</th>"
                "<th>Top-1 similarity</th><th>Expected doc found</th></tr>")
        st.markdown(f'<table class="cmp">{head}{"".join(rows)}</table>', unsafe_allow_html=True)
        if expected:
            st.markdown(f'<div class="note">Expected document(s): <span class="mono">{" ".join(sorted(expected))}</span></div>',
                        unsafe_allow_html=True)
