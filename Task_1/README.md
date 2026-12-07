# Evidence-Based AI Research Assistant (NexusAI Task 1)

A document-based Retrieval-Augmented Generation (RAG) assistant over a 25-document Panama Papers / ICIJ Offshore Leaks corpus. It retrieves evidence first, answers only from that evidence, cites every claim, and refuses when the documents do not contain the answer.

```
Document → Chunking → Embeddings → FAISS retrieval → Context → LLM → Grounded answer with citations
```

## Results at a glance

**Final configuration:** `all-mpnet-base-v2` embeddings · 500-character chunks with 80 overlap · hybrid retrieval (semantic + BM25) · top 5 passages · Gemini Flash.

| Measure (33-question benchmark) | Result |
| --- | --- |
| Hybrid retrieval: correct document in the top 3 (Hit@3) | 29 / 29 answerable questions |
| Hybrid retrieval: mean reciprocal rank (MRR) | 0.914 |
| End-to-end: answered with a citation to an expected document | 28 / 29 |
| End-to-end: unanswerable questions correctly refused | 4 / 4 |
| Invalid citations or malformed model output | 0 / 33 |

The end-to-end run used vector retrieval; hybrid was evaluated for retrieval quality only (see [Limitations](#9-limitations-and-future-work)). Sections 6 and 7 show how each choice was made, with the original evaluation output as screenshots.

## 1. Architecture

```
OFFLINE (once)
  Documents (25 .txt) → Clean and chunk (500 / 80) → Embed chunks (MPNet, 768-d) → FAISS index + chunk metadata
                                                                                          │
QUERY TIME                                                                                ▼
  Question → Retrieve top 5 (semantic + BM25, merged by RRF) → Numbered context [1]–[5]
           → Gemini (JSON: sufficient_evidence, answer, citations) → Verify citations → Answer or refusal
```

## 2. Dataset

- 25 short summary documents (`doc001`–`doc025`), about 170 words each (~4,200 words in total), summarising [ICIJ reporting](https://www.icij.org/investigations/panama-papers/). Each has a header (Document ID, Title, Document Type, Reference Date) and a source-URL footer in one of two formats.
- The dataset's own README says 15 documents; the folder holds 25 (the expanded edition, `doc016`–`doc025`).
- `benchmark_questions.csv`: 33 questions with expected document IDs and reference answers — 29 answerable and 4 unanswerable (Q15, Q16, Q30, Q31, marked `NONE`).

## 3. Setup and run

```bash
pip install -r requirements.txt
```

Put the dataset in `data/NexusAI_Task1_Dataset/` (it contains `documents/`, `metadata.csv`, `benchmark_questions.csv`). Create a `.env` file (see `.env.example`) with your own key — **do not submit or commit your real `.env`**:

```
GEMINI_API_KEY=your-key-here
```

```bash
# 1. Load, clean, chunk (500 chars, 80 overlap) -> chunks.json
python ingest.py --chunk-size 500 --overlap 80

# 2. Embed and build a FAISS index
python build_index.py --chunks chunks.json --model sentence-transformers/all-mpnet-base-v2 --index-dir index_500_mpnet

# 3. Ask a question from the terminal
python ask.py "Why did the Icelandic prime minister resign?" --index-dir index_500_mpnet

# 4. Web interface
streamlit run app.py
```

### Reproduce the experiments

```bash
# Chunk size (MiniLM)
python ingest.py --chunk-size 400 --overlap 60 --out chunks_400.json
python build_index.py --chunks chunks_400.json --index-dir index_400
python build_index.py --chunks chunks.json     --index-dir index_500
python eval_retrieval.py --index-dir index_400
python eval_retrieval.py --index-dir index_500

# Embedding model (500/80 chunks)
python build_index.py --chunks chunks.json --model sentence-transformers/multi-qa-MiniLM-L6-cos-v1 --index-dir index_500_multiqa
python eval_retrieval.py --index-dir index_500_multiqa
python eval_retrieval.py --index-dir index_500_mpnet

# Retrieval method (MPNet)
python eval_retrieval.py --index-dir index_500_mpnet --mode vector
python eval_retrieval.py --index-dir index_500_mpnet --mode bm25
python eval_retrieval.py --index-dir index_500_mpnet --mode hybrid

# End-to-end: answers, citations and refusals for all 33 questions
python ask.py --benchmark --index-dir index_500_mpnet --out results_500_mpnet.csv
```

## 4. Implementation

- **Cleaning.** Files are read with plain Python. The header and the source footer are cut from the body and kept as metadata, so repeated header text does not distort the embeddings.
- **Chunking.** LangChain `RecursiveCharacterTextSplitter` (paragraph → line → sentence → word). At 500/80 it gives 75 chunks. Each chunk keeps `chunk_id` (e.g. `doc007_c01`), `doc_id`, title, document type, reference date, source URLs, filename and chunk index.
- **Embeddings.** Sentence Transformers, normalised vectors (inner product = cosine similarity). The document title is prepended to each chunk before embedding so short chunks keep their subject; the stored and displayed text is unchanged.
- **Vector store.** FAISS `IndexFlatIP` (exact search). Each index folder holds `faiss.index`, `chunks.json` and `config.json`, which records the embedding model so queries always use the model that built the chunks.
- **Retrieval.** Semantic (FAISS), keyword (BM25 over title + text) or hybrid, which merges both rankings with Reciprocal Rank Fusion (constant 60). The similarity shown is always the cosine similarity.
- **Generation.** The top 5 chunks are numbered `[1]`–`[5]` with title, document ID and reference date. Gemini Flash (temperature 0) must return JSON with `sufficient_evidence`, `answer` and `citations`. The prompt allows only the sources, requires a citation for every claim, requires a refusal when evidence is missing, asks for allegations to be attributed, and forbids inferring guilt from a name or listing.
- **Citation checking.** Every number the model cites (JSON list and inline) is compared with the chunks actually retrieved; a citation to a chunk that was not retrieved is dropped and flagged.
- **Interface.** Streamlit app with sidebar toggles for embedding model, chunk size, retrieval method (semantic / hybrid / keyword) and top-k. It shows the answer with citation badges, a five-step trace of how the answer was made, every retrieved passage with its similarity, the full source documents, and a *Compare configurations* tab that runs retrieval on every built index for one question. Put `.streamlit/config.toml` next to `app.py` for the dark theme.

## 5. How the experiments are scored

Retrieval is scored at **document level** on the 29 answerable questions: a retrieved chunk is a hit when its `doc_id` is one of the question's expected documents.

- **Hit@k** — share of questions with at least one hit in the top k.
- **Recall@k** — average share of the expected documents found in the top k.
- **MRR** — mean of 1 / rank of the first hit (higher means correct evidence ranks earlier).

One question is worth 0.034, so differences of one or two questions are not conclusive. The screenshots below are the raw output of `eval_retrieval.py`; the tables copy their numbers.

## 6. Why these choices

### 6.1 Chunk size: 500 / 80

500/80 and 400/60 perform almost identically, so 500/80 was kept: slightly higher Hit@3 (one question) and MRR, fewer chunks (75 vs 86), and more context per chunk for the model. Both use all-MiniLM-L6-v2 with the title prepended.

| Chunk size / overlap | Chunks | Hit@1 | Hit@3 | Hit@5 | Hit@8 | Recall@5 | MRR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 400 / 60 | 86 | 0.66 | 0.93 | 0.97 | 0.97 | 0.80 | 0.790 |
| **500 / 80** | 75 | 0.66 | **0.97** | 0.97 | 0.97 | 0.79 | **0.799** |

**400 / 60** (`index_400`):

![Retrieval metrics for 400/60 chunks with all-MiniLM-L6-v2: Hit@3 0.93, MRR 0.790](docs/images/chunk_400_60_minilm.png)

**500 / 80** (`index_500`):

![Retrieval metrics for 500/80 chunks with all-MiniLM-L6-v2: Hit@3 0.97, MRR 0.799](docs/images/chunk_500_80_minilm.png)

### 6.2 Embedding model: all-mpnet-base-v2

MPNet ranks the correct evidence highest of the three models: Hit@1 rises from 0.66 to 0.79 and MRR from 0.799 to 0.868, while Hit@5 is 0.97 for all three. The cost is 768-dimensional vectors and a larger model, which is negligible for 75 chunks. All three use 500/80 chunks and vector search.

| Embedding model | Dimensions | Hit@1 | Hit@3 | Hit@5 | Recall@5 | Recall@8 | MRR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all-MiniLM-L6-v2 | 384 | 0.66 | 0.97 | 0.97 | 0.79 | 0.85 | 0.799 |
| multi-qa-MiniLM-L6-cos-v1 | 384 | 0.76 | 0.90 | 0.97 | 0.76 | 0.83 | 0.841 |
| **all-mpnet-base-v2** | 768 | **0.79** | 0.97 | 0.97 | 0.79 | **0.89** | **0.868** |

**all-MiniLM-L6-v2** (baseline, same run as the 500/80 screenshot in 6.1):

![Retrieval metrics for all-MiniLM-L6-v2: Hit@1 0.66, MRR 0.799](docs/images/chunk_500_80_minilm.png)

**multi-qa-MiniLM-L6-cos-v1:**

![Retrieval metrics for multi-qa-MiniLM-L6-cos-v1: Hit@1 0.76, Hit@3 0.90, MRR 0.841](docs/images/model_multiqa_500.png)

**all-mpnet-base-v2:**

![Retrieval metrics for all-mpnet-base-v2: Hit@1 0.79, Hit@3 0.97, MRR 0.868](docs/images/model_mpnet_500.png)

### 6.3 Retrieval method: hybrid

Hybrid retrieval is best on every metric and recovers the one failure of each single method. It reaches Hit@1 = 0.86 (25 of 29) against 0.79 (23 of 29), and Hit@3 = 1.00. These runs use MPNet with 500/80 chunks.

| Retrieval method | Hit@1 | Hit@3 | Hit@5 | Recall@3 | Recall@5 | Recall@8 | MRR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Vector (semantic) | 0.79 | 0.97 | 0.97 | 0.72 | 0.79 | 0.89 | 0.868 |
| BM25 (keyword) | 0.79 | 0.97 | 0.97 | 0.78 | 0.87 | 0.88 | 0.874 |
| **Hybrid (RRF)** | **0.86** | **1.00** | **1.00** | 0.78 | **0.89** | **0.92** | **0.914** |

The two single methods fail on different questions. Vector search misses **Q03** ("What types of records were included?", expected doc002 and doc011): its top results were database documents doc025, doc017 and doc015. BM25 misses **Q01** ("What is the Panama Papers investigation?", expected doc001), likely because those words occur throughout the corpus and keyword matching has no clear winner. With hybrid retrieval, every answerable question has a correct document in its top 5.

**Vector** (the output lists Q03 as the miss):

![Vector retrieval metrics: Hit@1 0.79, Hit@3 0.97, MRR 0.868; Q03 missed](docs/images/retrieval_vector.png)

**BM25** (the output lists Q01 as the miss):

![BM25 retrieval metrics: Hit@1 0.79, Hit@3 0.97, MRR 0.874; Q01 missed](docs/images/retrieval_bm25.png)

**Hybrid** (no misses in the top 5):

![Hybrid retrieval metrics: Hit@1 0.86, Hit@3 1.00, MRR 0.914; every answerable question has a correct document in the top 5](docs/images/retrieval_hybrid.png)

### 6.4 Similarity scores cannot decide when to refuse

The top-1 cosine similarity of unanswerable questions overlaps that of answerable ones (it is printed at the bottom of each screenshot above). Under vector retrieval Q16 scores 0.726, above the answerable mean of 0.712, and a cutoff of 0.45 would catch only Q15 (0.429). Refusal is therefore left to the language model's `sufficient_evidence` judgement.

| Retrieval method | Answerable top-1: mean (min) | Unanswerable top-1: mean (max) |
| --- | --- | --- |
| Vector | 0.712 (0.451) | 0.575 (0.726) |
| BM25 | 0.614 (0.232) | 0.485 (0.628) |
| Hybrid | 0.679 (0.406) | 0.525 (0.628) |

## 7. End-to-end evaluation

The full pipeline answered 28 of 29 answerable questions with a citation to an expected document and refused all 4 unanswerable questions. The run used all-mpnet-base-v2, 500/80 chunks, **vector** retrieval, top 5 passages and Gemini, over all 33 questions with `ask.py --benchmark` (results in `results_500_mpnet.csv`).

An answerable question passes the automatic check when the model reports sufficient evidence and cites at least one expected document; an unanswerable question passes when it reports insufficient evidence.

| Check | Result |
| --- | --- |
| Answerable questions answered with a citation to an expected document | 28 / 29 |
| Unanswerable questions correctly refused | 4 / 4 |
| Answers with invalid citations or malformed model output | 0 / 33 |
| Answers that claim support but cite nothing | 0 / 33 |

Comparing each answer with its reference answer, 31 of the 33 match in substance; one is incorrect (Q03) and one incomplete (Q21).

### Failure analysis

- **Q03 — retrieval miss, confident wrong answer.** Vector retrieval returned only database documents (doc025, doc017, doc015) and missed doc002 and doc011, so the model described the public database and what it omits instead of listing emails, memos, contracts, spreadsheets and banking records. Hybrid retrieval ranks a correct document in the top 3 for this question, but the end-to-end run was not repeated with hybrid.
- **Q21 — incomplete.** The answer gave the 214,000 entities and the selective release but omitted that bank-account details, emails and transaction records were not published. Only one doc017 chunk reached the top 5.
- **Q30 and Q31 — refused but added partial information.** Q30 declined to list the complete archive and then added what the corpus does say, with citations (11.5 million files, about 2.6 terabytes, the record types). Because these answers are flagged as insufficient, the interface does not highlight their passages as cited.
- **Q22 — `[1, 5]` citation style.** The inline parser reads only `[n]`, but the JSON citation list captured both sources, so the check was unaffected.

## 8. Demonstration

Three queries in the interface (MPNet · 500-character chunks · hybrid retrieval · top 5). Below each answer the interface lists the retrieved passages with their similarity, marks the ones the answer cited, and links to the full source documents.

**Supported answer** — "Why did Iceland's prime minister resign?" (cites sources 1, 2 and 3):

![Streamlit interface: supported answer about Iceland's prime minister](docs/images/ui_iceland.png)

**Supported answer** — "Does being listed in the Offshore Leaks Database prove wrongdoing?" (cites sources 1 and 4):

![Streamlit interface: being listed is not proof of wrongdoing](docs/images/ui_not_proof.png)

**Insufficient evidence** — "What exact bank account number did Wintris use?" (the corpus has no account number, so the amber status appears and the assistant refuses):

![Streamlit interface: insufficient evidence for the Wintris bank account question](docs/images/ui_insufficient.png)

## 9. Limitations and future work

- **Small benchmark, no held-out split.** The same 33 questions guided every choice and scored the result, so the figures may be optimistic.
- **Document-level metrics.** A hit means a chunk from the right document was retrieved, not that the chunk contains the answer.
- **Citation checking verifies existence, not support.** It confirms a cited source was retrieved; whether the passage backs the claim was judged by reading the answers.
- **Refusal depends on the prompt.** Similarity scores do not separate answerable from unanswerable questions (6.4), and Q03 shows the model can answer a different question from related text when retrieval misses.
- **End-to-end results use vector retrieval.** Hybrid was evaluated for retrieval quality only.
- **The corpus is a set of short summaries.** Some figures are time-bound, so the reference date matters.

Next steps: (1) rerun the end-to-end benchmark with hybrid retrieval; (2) add a cross-encoder reranker to lift Hit@1 beyond 0.86; (3) add query reformulation for vague questions such as Q03; (4) label the exact supporting passage per question for passage-level recall; (5) check each citation against its claim and keep a held-out question set.

## 10. Repository layout

| File | Purpose |
| --- | --- |
| `ingest.py` | Load, clean and chunk the documents with metadata |
| `rag_core.py` | Embeddings, FAISS index, vector / keyword / hybrid retrieval |
| `build_index.py` | Build an index for any chunk file and embedding model |
| `generate.py` | Grounded prompt, Gemini call, citation validation, refusal handling |
| `ask.py` | Ask one question or run the full benchmark |
| `eval_retrieval.py` | Hit@k, Recall@k and MRR against the benchmark (`--mode vector\|bm25\|hybrid`) |
| `app.py` | Streamlit interface (dark blue theme) |
| `.streamlit/config.toml` | Theme settings for the interface |
| `docs/images/` | Evaluation and interface screenshots used in this README |
| `.env.example` | Template for the API key (never commit the real `.env`) |

Video Demo : https://drive.google.com/drive/folders/1BHAzCB51JlqzR9cMhPi1QhbKGh5Dja0g?usp=sharing

## Attribution

Documents are original summaries prepared for this task from ICIJ reporting and an IMF country report; cite the [International Consortium of Investigative Journalists](https://www.icij.org/) and the linked source pages when reusing them. The ICIJ Offshore Leaks Database is under the Open Database License, with contents under Creative Commons Attribution-ShareAlike.
