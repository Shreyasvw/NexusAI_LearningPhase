# Task 2: A research agent that investigates questions over news articles

A single AI agent (LangChain `create_agent`, running on LangGraph) that answers multi-hop questions about a collection of news articles. Unlike plain RAG (retrieve once, answer once), the agent decides what it needs, searches several times, reads articles in full when a snippet is not enough, and answers **only from what it retrieved**. Every answer comes with citations and verbatim quotes, and code checks that both are real. If the articles do not contain the answer, the agent says so.

- **Dataset:** [MultiHop-RAG](https://github.com/yixuantt/MultiHop-RAG) (Tang & Yang, COLM 2024): 609 news articles (Sep-Dec 2023) and 2,556 multi-hop questions with gold answers and gold evidence. License: ODC-BY. The data is downloaded by a script and is not stored in this repo.
- **LLM:** Gemini (`gemini-3.5-flash-lite`) by default; any LangChain chat model works via `--model provider:model`.
- **Retrieval:** ChromaDB (dense, `BAAI/bge-small-en-v1.5`) + BM25, merged with Reciprocal Rank Fusion.
- **Demo video:** https://drive.google.com/drive/folders/1BHAzCB51JlqzR9cMhPi1QhbKGh5Dja0g?usp=drive_link

## Setup

Requires Python 3.10+.

```bash
git clone <this repo> && cd <repo>/Task-2
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env                 # then put your Gemini API key in .env
python phase2_load_data.py           # downloads MultiHop-RAG into data/ and prints a summary
python phase2_build_index.py         # cleans, chunks, embeds, stores in chroma_db/ (a few minutes on CPU)
```

## Run

```bash
python agent.py "Who is the individual associated with the cryptocurrency industry facing a criminal trial on fraud and conspiracy charges, as reported by both The Verge and TechCrunch?"
python agent.py                      # interactive mode
streamlit run app.py                 # optional web UI that shows each search live
python phase6_eval_agent.py --n 5    # agent vs one-shot baseline on 20 sampled questions
```

To use another provider: `python agent.py --model groq:llama-3.3-70b-versatile "..."` (after `pip install langchain-groq` and setting `GROQ_API_KEY`).

## How the agent works

```mermaid
flowchart LR
    Q[Question] --> M{LLM decides}
    M -- tool call --> T["Tools: search_documents, get_document, list_sources"]
    T -- passages --> M
    M -- final answer --> V["Checks: citations real? quotes verbatim?"]
```

An agent is a loop: the LLM reads the conversation, either asks for a tool or answers, the code runs the tool and feeds the result back, and this repeats until the LLM answers. I first wrote this loop by hand with no framework (`phase1_agent_loop.py`) to understand it; `create_agent` builds the same loop as a LangGraph graph with a model node and a tools node. The LLM never executes anything: it only names a tool and arguments, and `agent.py` runs it.

**Tools** (`agent_tools.py`)

| Tool | What it does |
|---|---|
| `search_documents(query, source?, date_from?, date_to?, k)` | Hybrid search. Returns at most one passage per article, each labelled with its chunk id, title, source and date. Source and date filters let the agent act on questions like "the TechCrunch article of October 7". |
| `get_document(doc_id, part)` | Reads a full article in parts of about 700 words, for when a snippet is cut off. |
| `list_sources()` | Exact outlet names. Source names are irregular (e.g. `Cnbc \| World Business News Leader`). |

**Behaviour designed into the agent**

- **Multi-step investigation.** The system prompt tells the agent to break the question into sub-questions, search each entity with short focused queries, and search again using names found in earlier results.
- **Grounding.** The agent may use only retrieved text. Each claim must carry a chunk-id citation and a short verbatim quote.
- **Verification in code, not trust.** After every answer, `check_citations` confirms every cited id was actually returned by a tool, and `check_quotes` confirms each quote literally appears in retrieved text. Invented references are flagged.
- **Honest refusal.** If the articles needed are not in the collection, the answer is "Insufficient information", with decision rules separating that from "No" (the articles were found but do not support the claim).
- **Robustness.** Tool errors come back to the model as text so it can correct itself (for example a wrong source name). Identical repeated searches are blocked. A step limit stops runaway loops.

## Retrieval design and the experiments behind it

Retrieval was evaluated on its own, before any LLM was involved (`phase2_eval_retrieval.py`). Each question was used as a single query, and I measured whether the gold evidence articles appear in the top 10. 75 questions (25 each of inference, comparison and temporal). *All-found@10* is the fraction of questions where every gold article was retrieved:

| config | inference | comparison | temporal |
|---|---|---|---|
| dense only | 0.16 | 0.40 | 0.40 |
| BM25 only | 0.08 | 0.64 | 0.56 |
| hybrid (dense + BM25) | 0.20 | 0.64 | 0.64 |
| hybrid, max 2 chunks per article | 0.28 | 0.68 | 0.60 |
| **hybrid, max 1 chunk per article (chosen)** | **0.32** | **0.80** | **0.68** |
| hybrid + cross-encoder reranker | 0.16 | 0.56 | 0.36 |

What I learned and decided:
- **BM25 beats dense on comparison and temporal questions**, which name outlets and articles explicitly. Hybrid is the most robust.
- **Long articles crowded the top-k with several chunks each.** Allowing one chunk per article improved every metric.
- **The reranker hurt** on whole-question queries (a hypothesis: the cross-encoder is built for short, single-topic queries). It is therefore off by default. I did not re-test it with the agent's focused sub-queries.
- One-shot retrieval finds all the evidence for only about a third of inference questions at best, which is the case for an agent that can search once per hop.

Indexing details: articles are cleaned (scraped page navigation removed), split into about 1,200-character chunks with 200 characters of overlap on paragraph and sentence boundaries, and stored with title, source, date and URL as metadata.

## Evaluation: agent vs one-shot RAG baseline

`phase6_eval_agent.py` runs the same questions, LLM and retriever through (a) the agent and (b) a baseline that retrieves once with the whole question (top 10 chunks) and answers once. Answers are graded automatically on the first line (gold answers are short: Yes/No, an entity, or "Insufficient information").

**Headline (final prompt, 20 fresh questions the prompt was never tuned on): the agent answered 85% correctly vs 70% for the one-shot baseline, and wrongly refused only 1 of 15 answerable questions vs 4 of 15.** These are small samples, so read them as directional. Full tables follow: first prompt (v1), final prompt on the questions it was tuned on (v2), and the held-out check.

**v1 (first prompt), 5 questions per type, 20 total, seed 0:**

| type | n | agent | baseline |
|---|---|---|---|
| inference | 5 | 100% | 80% |
| comparison | 5 | 40% | 20% |
| temporal | 5 | 40% | 40% |
| null (unanswerable) | 5 | 100% | 100% |
| **all** | 20 | **70%** | **60%** |

| | agent | baseline |
|---|---|---|
| average searches per question | 3.4 | 1.0 |
| answers whose citations were all real | 100% | 100% |
| quotes verified in retrieved text | 31/38 | 28/42 |
| false refusals on answerable questions | 3/15 | 8/15 |

**Reading the results honestly**
- With 5 questions per type the overall gap is only 2 questions, so it is not statistically meaningful. The clearer signal is that the baseline wrongly refuses answerable questions far more often (8/15 vs 3/15): one-shot retrieval often misses the evidence, while the agent searches again and finds it.
- **Failure pattern:** the agent leaned towards "Yes". Of the 5 questions whose gold answer was "no", it got 1 right (three times it said "Yes", once "Insufficient information"). It confirmed the question's premise when the articles were merely on a similar topic.
- **Change made (v2):** the prompt now has explicit decision rules (Yes needs every part of the claim supported; No means the articles differ or do not support it; Insufficient means the articles were not found), shared with the baseline so the comparison stays fair.

**v2 (decision rules added to both the agent and the baseline), same 20 questions, seed 0:**

| type | n | agent | baseline |
|---|---|---|---|
| inference | 5 | 100% | 20% |
| comparison | 5 | 60% | 80% |
| temporal | 5 | 60% | 60% |
| null (unanswerable) | 5 | 100% | 100% |
| **all** | 20 | **80%** | **65%** |

| | agent | baseline |
|---|---|---|
| average searches per question | 3.0 | 1.0 |
| answers whose citations were all real | 100% | 100% |
| quotes verified in retrieved text | 34/37 | 24/29 |
| false refusals on answerable questions | 2/15 | 6/15 |

**Where the wrong answers came from.** For each wrong answer on an answerable question, the harness checks whether the gold evidence articles were ever retrieved:

| | wrong answers | evidence not fully retrieved (retrieval problem) | all evidence retrieved, still wrong (reasoning problem) |
|---|---|---|---|
| agent | 4 | 1 | 3 |
| baseline | 7 | 6 | 1 |

**Reading the v2 results honestly**
- The agent went from 70% to 80% and the "no" questions improved (it now answers 3 of the 5 gold-"no" questions correctly, up from 1 of 5), but **the prompt was tuned on these same 20 questions**, and with 5 questions per type a single question moves a type by 20 points. This is a development-set result, not evidence that the change generalises.
- The baseline's score also moved, and unevenly: the shared rules made it refuse 4 of 5 inference questions ("Insufficient information") because one-shot retrieval often misses the evidence, while its comparison score rose. This is why both versions are reported.
- **The two methods fail differently.** The baseline's mistakes are almost all retrieval misses (6 of 7): one search with the whole question does not surface every needed article. The agent retrieved all the gold articles in 3 of its 4 errors, so its remaining mistakes are judgement errors: it said "Yes" where the gold answer was "no" (Deft question) and "Insufficient information" where it had the articles but was too cautious (Barbie and Steam Deck questions).
- One temporal question has the single word "Consistency" as its gold answer rather than Yes/No, and both methods missed it; the grader counts it as wrong.
- The agent's quotes were verified 34/37 times; the 3 unverified quotes were not found literally in the retrieved text.

**Held-out check: final prompt (v2) on 20 fresh questions (seed 1, no overlap with the questions used for tuning):**

| type | n | agent | baseline |
|---|---|---|---|
| inference | 5 | 100% | 60% |
| comparison | 5 | 100% | 80% |
| temporal | 5 | 40% | 40% |
| null (unanswerable) | 5 | 100% | 100% |
| **all** | 20 | **85%** | **70%** |

| | agent | baseline |
|---|---|---|
| average searches per question | 3.2 | 1.0 |
| answers whose citations were all real | 100% | 100% |
| quotes verified in retrieved text | 39/47 | 25/39 |
| false refusals on answerable questions | 1/15 | 4/15 |

| | wrong answers | evidence not fully retrieved | all evidence retrieved, still wrong |
|---|---|---|---|
| agent | 3 | 0 | 3 |
| baseline | 6 | 2 | 4 |

**Reading the held-out results honestly**
- The improvement held on questions the prompt had never seen (85% vs 70%, similar to the 80% vs 65% on the tuning questions), and the baseline again refused answerable questions more often. With 20 questions each, the gap is 3 questions, so this is consistent evidence, not a proof.
- **Temporal questions are the weak spot for both methods (40%).** All three agent errors were temporal questions where it had retrieved every gold article (2 said "No" where the gold answer was "Yes", 1 said "Insufficient information" where it was "no"). These ask whether reporting changed between two dated articles, which needs a judgement about stance over time, not just finding facts.
- Not every quote is verbatim: 8 of the agent's 47 quotes (17%) were not found literally in the retrieved text. They are flagged in the output rather than trusted.
- The retrieval settings were chosen in the separate retrieval-only evaluation above, which may share some questions with these samples.

**Limitations**
- Small evaluation sample; results can vary between runs (the Gemini model ignores `temperature=0`).
- Returning one chunk per article means the passage shown may not be the one containing the needed fact; the agent can call `get_document` to read the rest, but may not always do so.
- Quote checking proves a quote exists in retrieved text, not that the agent interpreted it correctly.
- Temporal comparison questions ("did the reporting change between article A and article B?") are the weakest category (40% in both evaluation runs).

**Future work:** give the agent an explicit step for ordering evidence by date and comparing stances for temporal questions; re-test the reranker with the agent's focused sub-queries; evaluate on more questions (the full benchmark has 2,556).

## Sample queries and outputs

**1. Multi-hop with source filters** (answer: *Sam Bankman-Fried*, 1 search). Output from an early version, before quote checking was added:
```
[step 1] search_documents({"query": "cryptocurrency criminal trial fraud conspiracy TechCrunch Verge"})
   -> [doc0175-c00] The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28)
ANSWER
Sam Bankman-Fried
* The Verge, 2023-09-28 [doc0175-c00]
* TechCrunch, 2023-10-02 [doc0030-c00]
searches: 1 | citations verified: 2
```

**2. Comparison across two outlets** (gold answer: Yes; 4 searches, with source filters):
```
[step 1] search_documents({"query": "software companies revenue payment", "source": "TechCrunch"})
[step 2] search_documents({"source": "TechCrunch", "query": "Rainforest Stripe rival software companies TechCrunch"})
[step 3] search_documents({"query": "Epoch Times Hacker News"})
[step 4] search_documents({"query": "Epoch Times subscription revenue millions Hacker News", "source": "Hacker News"})
ANSWER
Yes
* TechCrunch, 2023-10-08 [doc0075-c01]: "They really just want to be able to accept payments and generate more revenue from being able to do so."
* Hacker News, 2023-10-16 [doc0076-c10]: "The group reported $76 million in subscription revenue in 2021, compared to nearly $7 million in 2019."
searches: 4 | citations verified: 2 | quotes verified: 2/2
```

**3. Insufficient evidence** (the collection ends in December 2023):
```
Q: What did Tesla announce about its Roadster in January 2024?
[step 1] search_documents({"query": "Tesla Roadster January 2024"})
[step 2] search_documents({"query": "Roadster"})
ANSWER
Insufficient information. The collection of articles (published between September and December 2023) does not contain information about any announcements made by Tesla regarding its Roadster in January 2024.
searches: 2 | citations verified: 0
```

## Repository layout

| File | Purpose |
|---|---|
| `phase1_agent_loop.py` | The agent loop written by hand, no framework (learning step; runs with a fake LLM, no key needed) |
| `phase2_load_data.py` | Download and inspect MultiHop-RAG |
| `phase2_build_index.py` | Clean, chunk, embed, store in ChromaDB |
| `retriever.py` | Dense, BM25 and hybrid search with source and date filters |
| `phase2_eval_retrieval.py` | Retrieval-only evaluation against the gold evidence |
| `agent_tools.py` | The agent's three tools |
| `agent.py` | The agent: prompt, `create_agent`, streaming trace, citation and quote checks |
| `app.py` | Optional Streamlit UI |
| `phase6_eval_agent.py` | Agent vs baseline evaluation with automatic grading and failure diagnosis |
| `results/` | Saved evaluation results |
