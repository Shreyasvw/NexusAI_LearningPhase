
import html
import json
import os
import re
from pathlib import Path

import streamlit as st

from agent import DEFAULT_MODEL, build_agent, check_citations, check_quotes
from agent_tools import Session
from retriever import HybridRetriever, make_models

DATA_DIR = Path("data")
EXAMPLES = [
    ("Multi-hop with two outlets", "Who is the individual associated with the cryptocurrency industry facing a criminal trial "
     "on fraud and conspiracy charges, as reported by both The Verge and TechCrunch?"),
    ("Comparison across outlets", "Do the TechCrunch article on software companies and the Hacker News article on The Epoch "
     "Times both report an increase in revenue related to payment and subscription models, respectively?"),
    ("Not in the collection", "What did Tesla announce about its Roadster in January 2024?"),
]

THEME = dict(bg="#0D1218", surface="#141B24", surface2="#1A2330", border="#26323F", text="#E8ECF2",
             muted="#8A97A8", accent="#F2B04B", good="#3DD6B0", bad="#F27474", info="#7AB2FF")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
:root{--bg:%(bg)s;--surface:%(surface)s;--surface2:%(surface2)s;--border:%(border)s;--text:%(text)s;--muted:%(muted)s;
--accent:%(accent)s;--good:%(good)s;--bad:%(bad)s;--info:%(info)s;}
html, body, .stApp, .stMarkdown, .stButton button, textarea {font-family:'Inter',system-ui,sans-serif;}
.stApp{background:radial-gradient(1200px 500px at 15%% -10%%, #1b2735 0%%, var(--bg) 55%%);}
.block-container{padding-top:2.2rem;max-width:1100px;}
header[data-testid="stHeader"]{background:transparent;}
h1,h2,h3{font-family:'Fraunces',Georgia,serif !important;letter-spacing:-.01em;}
.kicker{font-size:.72rem;letter-spacing:.22em;text-transform:uppercase;color:var(--accent);font-weight:600;}
.hero h1, .stMarkdown .hero h1{font-family:'Fraunces',Georgia,serif !important;font-size:2.7rem;margin:.15rem 0 .3rem;line-height:1.05;color:var(--text);}
.hero p{color:var(--muted);max-width:46rem;font-size:1.02rem;margin:0 0 1rem;}
.flow{display:flex;flex-wrap:wrap;gap:.45rem;align-items:center;margin:.2rem 0 1.4rem;}
.flow span{border:1px solid var(--border);background:var(--surface);color:var(--muted);padding:.28rem .7rem;border-radius:999px;font-size:.78rem;}
.flow i{color:var(--border);font-style:normal;}
.stTextArea textarea{background:var(--surface) !important;border:1px solid var(--border) !important;border-radius:14px !important;
  color:var(--text) !important;font-size:1.02rem !important;line-height:1.5;}
.stTextArea textarea:focus{border-color:var(--accent) !important;box-shadow:0 0 0 3px rgba(242,176,75,.15) !important;}
.stButton>button[kind="primary"]{background:var(--accent);color:#1a1205;border:0;border-radius:12px;font-weight:600;padding:.55rem 1.4rem;}
.stButton>button[kind="primary"]:hover{filter:brightness(1.08);}
section[data-testid="stSidebar"]{background:var(--surface);border-right:1px solid var(--border);}
section[data-testid="stSidebar"] .stButton>button{text-align:left;background:var(--surface2);border:1px solid var(--border);
  border-radius:12px;color:var(--text);font-size:.85rem;}
section[data-testid="stSidebar"] .stButton>button:hover{border-color:var(--accent);}
.sec{font-family:'Fraunces',Georgia,serif;font-size:1.35rem;margin:1.6rem 0 .6rem;color:var(--text);}
.step{display:flex;gap:.9rem;margin-top:.9rem;}
.rail{display:flex;flex-direction:column;align-items:center;}
.num{width:30px;height:30px;border-radius:50%%;background:var(--accent);color:#1a1205;font-weight:700;font-size:.85rem;
  display:flex;align-items:center;justify-content:center;flex:none;}
.line{flex:1;width:2px;background:var(--border);margin-top:4px;}
.stepbody{flex:1;min-width:0;padding-bottom:.4rem;}
.tool{font-family:'JetBrains Mono',monospace;font-size:.82rem;color:var(--info);}
.q{font-size:1.02rem;color:var(--text);margin:.15rem 0 .35rem;}
.chip{display:inline-block;border:1px solid var(--border);background:var(--surface2);color:var(--muted);border-radius:8px;
  padding:.12rem .5rem;font-size:.74rem;margin:0 .3rem .3rem 0;font-family:'JetBrains Mono',monospace;}
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:.6rem .8rem;margin:.35rem 0;}
.card .t{font-weight:600;font-size:.92rem;color:var(--text);}
.card .m{color:var(--muted);font-size:.78rem;margin-top:.15rem;}
.badge{display:inline-block;background:rgba(122,178,255,.14);color:var(--info);border-radius:6px;padding:.05rem .45rem;
  font-size:.72rem;font-weight:600;margin-right:.4rem;}
.mono{font-family:'JetBrains Mono',monospace;font-size:.72rem;color:var(--muted);}
.thinking{display:flex;align-items:center;gap:.6rem;color:var(--muted);margin:1rem 0 0 .2rem;font-size:.92rem;}
.dot{width:10px;height:10px;border-radius:50%%;background:var(--accent);animation:pulse 1.1s ease-in-out infinite;}
@keyframes pulse{0%%,100%%{opacity:.25;transform:scale(.8)}50%%{opacity:1;transform:scale(1.15)}}
.finding{background:linear-gradient(160deg,var(--surface2),var(--surface));border:1px solid var(--border);border-radius:18px;padding:1.3rem 1.5rem;}
.verdict{display:inline-block;font-family:'Fraunces',Georgia,serif;font-size:1.9rem;font-weight:700;padding:.1rem .9rem;border-radius:12px;margin-bottom:.5rem;}
.v-yes{background:rgba(61,214,176,.14);color:var(--good);} .v-no{background:rgba(242,116,116,.14);color:var(--bad);}
.v-none{background:rgba(242,176,75,.14);color:var(--accent);} .v-other{background:rgba(122,178,255,.14);color:var(--info);}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:.8rem;margin:1rem 0;}
.tile{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:.8rem 1rem;}
.tile .l{color:var(--muted);font-size:.72rem;letter-spacing:.1em;text-transform:uppercase;}
.tile .v{font-family:'Fraunces',Georgia,serif;font-size:1.8rem;font-weight:700;}
.tile .s{color:var(--muted);font-size:.74rem;}
.good{color:var(--good);} .bad{color:var(--bad);}
.passage{background:var(--bg);border-left:3px solid var(--border);border-radius:6px;padding:.6rem .8rem;margin-top:.5rem;
  color:#c4cdd9;font-size:.86rem;line-height:1.55;white-space:pre-wrap;}
mark{background:rgba(242,176,75,.28);color:var(--text);border-radius:3px;padding:0 .1rem;}
.warn{border:1px solid rgba(242,116,116,.45);background:rgba(242,116,116,.08);border-radius:12px;padding:.6rem .8rem;margin:.4rem 0;color:#f3b4b4;font-size:.86rem;}
div[data-testid="stExpander"]{border:1px solid var(--border);border-radius:12px;background:var(--surface);}
</style>
""" % THEME

st.set_page_config(page_title="Investigation Agent", page_icon="\U0001F50E", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def esc(text) -> str:
    """Escape for HTML. '$' is escaped too, or Streamlit would turn '$76 million ... $7 million' into LaTeX."""
    return html.escape(str(text)).replace("$", "&#36;")


HEAD = re.compile(r"^\[(?P<id>doc\d{4}(?:-c\d{2})?)\]\s+(?P<title>.*?)\s+\((?P<src>[^()]*),\s*(?P<date>\d{4}-\d{2}-\d{2})\)"
                  r"(?:\s+-\s+part\s+(?P<part>\d+)\s+of\s+(?P<parts>\d+))?\s*$")


def parse_articles(body: str) -> list[dict]:
    """Turn a tool result ('[id] Title (Source, date)' + text blocks) back into structured articles."""
    out = []
    for block in re.split(r"(?m)^(?=\[doc\d{4})", body):
        block = block.strip("\n")
        if not block.startswith("[doc"):
            continue
        head, _, text = block.partition("\n")
        m = HEAD.match(head.strip())
        out.append({**m.groupdict(), "text": text.strip()} if m
                   else {"id": head[:14], "title": head, "src": "", "date": "", "text": text.strip()})
    return out


def article_card(a: dict) -> str:
    part = f" &middot; part {esc(a['part'])}/{esc(a['parts'])}" if a.get("part") else ""
    return (f"<div class='card'><div class='t'>{esc(a['title'])}</div>"
            f"<div class='m'><span class='badge'>{esc(a['src'] or 'source')}</span>{esc(a['date'])}{part} "
            f"&nbsp;<span class='mono'>{esc(a['id'])}</span></div></div>")


def step_html(n: int, step: dict, last: bool) -> str:
    args = dict(step["args"])
    query = args.pop("query", None)
    chips = "".join(f"<span class='chip'>{esc(k)}: {esc(v)}</span>" for k, v in args.items())
    main = f"<div class='q'>&ldquo;{esc(query)}&rdquo;</div>" if query else ""
    arts = step.get("articles")
    cards = ("".join(article_card(a) for a in arts) if arts
             else f"<div class='card'><div class='m'>{esc(step.get('raw', '')[:200])}</div></div>" if arts is not None else "")
    return (f"<div class='step'><div class='rail'><div class='num'>{n}</div>{'' if last else '<div class=line></div>'}</div>"
            f"<div class='stepbody'><div class='tool'>{esc(step['tool'])}</div>{main}{chips}{cards}</div></div>")


def render_timeline(steps: list[dict]):
    for i, s in enumerate(steps):
        st.markdown(step_html(i + 1, s, last=i == len(steps) - 1 and s.get("articles") is not None), unsafe_allow_html=True)
        if s.get("articles"):
            _, right = st.columns([0.06, 0.94])
            with right, st.expander("Read the retrieved passages"):
                for a in s["articles"]:
                    st.markdown(f"<span class='mono'>{esc(a['id'])}</span> &nbsp;<b>{esc(a['title'])}</b>"
                                f"<div class='passage'>{esc(a['text'])}</div>", unsafe_allow_html=True)


def verdict_class(first: str) -> str:
    f = first.lower().lstrip("*# ").strip()
    return ("v-yes" if f.startswith("yes") else "v-no" if f.startswith("no") and not f.startswith("not ")
            else "v-none" if f.startswith("insufficient") else "v-other")


def tile(label: str, value: str, sub: str = "", tone: str = "") -> str:
    return f"<div class='tile'><div class='l'>{label}</div><div class='v {tone}'>{value}</div><div class='s'>{sub}</div></div>"


def highlight(text: str, quotes: list[str]) -> str:
    out = esc(text)
    for q in quotes:
        for frag in re.split(r"\.\.\.|\u2026", q):
            frag = frag.strip(" .,;:")
            if len(frag) >= 8:
                out = re.sub(re.escape(esc(frag)), lambda m: f"<mark>{m.group(0)}</mark>", out, count=1, flags=re.I)
    return out


@st.cache_resource(show_spinner="Loading index and model...")
def load_agent():
    corpus = json.loads((DATA_DIR / "corpus.json").read_text(encoding="utf-8"))
    embed, _ = make_models(with_reranker=False)
    retriever = HybridRetriever(embed)
    session = Session()
    return build_agent(os.environ.get("LLM_MODEL", DEFAULT_MODEL), retriever, corpus, session), session


agent, session = load_agent()

# ---------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<div class='kicker'>Try an example</div>", unsafe_allow_html=True)
    for i, (label, text) in enumerate(EXAMPLES):
        if st.button(label, key=f"ex{i}", use_container_width=True):
            st.session_state["question"] = text
    max_steps = st.slider("Max agent steps", 3, 20, 12)
    st.markdown("---")
    st.markdown("<div class='kicker'>How it works</div>", unsafe_allow_html=True)
    st.caption("The agent plans, searches the articles (hybrid keyword + semantic search), reads full articles when "
               "needed, and answers only from what it found. Code then checks that every citation and quote is real.")
    st.caption(f"Model: `{os.environ.get('LLM_MODEL', DEFAULT_MODEL)}`")

st.markdown("""
<div class='hero'>
  <div class='kicker'>NexusAI &middot; Task 2</div>
  <h1>Investigation Agent</h1>
  <p>Ask a question that spans several news articles. The agent works out what it needs, searches step by step,
  and shows its evidence, or tells you when the articles don't have the answer.</p>
  <div class='flow'><span>Question</span><i>&rarr;</i><span>Search</span><i>&rarr;</i><span>Read</span><i>&rarr;</i>
  <span>Cross-check</span><i>&rarr;</i><span>Verified answer</span></div>
</div>""", unsafe_allow_html=True)

question = st.text_area("Your question", key="question", height=100, label_visibility="collapsed",
                        placeholder="e.g. Who faced a criminal trial reported by both The Verge and TechCrunch?")
go = st.button("Investigate", type="primary")

if go and question.strip():
    from langgraph.errors import GraphRecursionError

    session.reset()
    steps, articles_by_id, answer = [], {}, ""
    st.markdown("<div class='sec'>Investigation</div>", unsafe_allow_html=True)
    timeline = st.empty()
    thinking = st.empty()
    thinking.markdown("<div class='thinking'><span class='dot'></span>Deciding what to look for first...</div>", unsafe_allow_html=True)
    try:
        for update in agent.stream({"messages": [{"role": "user", "content": question}]},
                                   config={"recursion_limit": 2 * max_steps + 1}, stream_mode="updates"):
            for _node, payload in update.items():
                for msg in payload.get("messages", []):
                    if msg.type == "ai" and msg.tool_calls:
                        for call in msg.tool_calls:
                            steps.append({"tool": call["name"], "args": call["args"], "articles": None})
                    elif msg.type == "tool" and steps:
                        arts = parse_articles(str(msg.content))
                        steps[-1].update(articles=arts, raw=str(msg.content))
                        for a in arts:
                            articles_by_id[a["id"]] = a
                    elif msg.type == "ai":
                        answer = msg.text
                with timeline.container():
                    render_timeline(steps)
                thinking.markdown("<div class='thinking'><span class='dot'></span>Reading the results and deciding the next move...</div>",
                                  unsafe_allow_html=True)
    except GraphRecursionError:
        answer = "Stopped: step limit reached before the agent produced a final answer."
    thinking.empty()

    valid, invalid = check_citations(answer, session)
    q_ok, q_bad = check_quotes(answer, session)
    lines = [l for l in answer.strip().splitlines() if l.strip()]
    first = re.sub(r"[*#]", "", lines[0]).strip() if lines else "No answer"
    rest = "\n".join(lines[1:])

    st.markdown("<div class='sec'>Finding</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='finding'><span class='verdict {verdict_class(first)}'>{esc(first)}</span></div>", unsafe_allow_html=True)
    if rest:
        st.markdown("<div class='kicker' style='margin-top:1rem'>Evidence given by the agent</div>", unsafe_allow_html=True)
        st.markdown(rest.replace("$", "\\$"))

    n_c, n_q = len(valid) + len(invalid), len(q_ok) + len(q_bad)
    st.markdown("<div class='tiles'>" + tile("Searches", str(session.n_searches), "tool calls the agent made")
                + tile("Citations verified", f"{len(valid)}/{n_c}", "ids really returned by a search", "bad" if invalid else "good")
                + tile("Quotes verified", f"{len(q_ok)}/{n_q}", "found word-for-word in retrieved text", "bad" if q_bad else "good")
                + "</div>", unsafe_allow_html=True)
    for bad_id in invalid:
        st.markdown(f"<div class='warn'>Cited <b>{esc(bad_id)}</b>, but no search ever returned it.</div>", unsafe_allow_html=True)
    for q in q_bad:
        st.markdown(f"<div class='warn'>Quote not found in the retrieved text: &ldquo;{esc(q)}&rdquo;</div>", unsafe_allow_html=True)

    cited = [articles_by_id.get(c) or next((a for k, a in articles_by_id.items() if k.startswith(c)), None) for c in valid]
    cited = [a for a in cited if a]
    if cited:
        st.markdown("<div class='sec'>Cited sources</div>", unsafe_allow_html=True)
        for a in cited:
            st.markdown(article_card(a) + f"<div class='passage'>{highlight(a['text'], q_ok)}</div>", unsafe_allow_html=True)
