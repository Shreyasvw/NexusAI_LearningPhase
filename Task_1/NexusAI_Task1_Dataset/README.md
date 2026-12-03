# NexusAI Task 1 — Starter Corpus

## What this is
A small beginner-friendly corpus of 25 curated text documents about the Panama Papers and the ICIJ Offshore Leaks Database. The documents are **original summaries written for this learning task**, not copies of source articles. Each document includes source URLs so learners can verify claims and cite the original reporting.

## Intended use
Use this corpus to implement document loading, chunking, embeddings, vector search, retrieval, context-grounded generation, source citation, and refusal when evidence is missing.

## Files
- `documents/`: 15 TXT documents (plain text for easy parsing).
- `metadata.csv`: document IDs, titles, types, dates and source URLs.
- `benchmark_questions.csv`: 33 evaluation questions, expected supporting document IDs, and reference answers. `NONE` marks deliberately unanswerable questions.

## Recommended test
Split benchmark questions into development and final evaluation. For each answer, inspect the retrieved chunks and check: (1) relevance, (2) whether the cited document is actually supporting the claim, (3) factual accuracy, and (4) whether the system abstains on unanswerable questions.

## Dataset limitations
This is intentionally a small, curated starter corpus, not a comprehensive offshore-finance knowledge base. Some documents are related and share facts by design. The benchmark answers are guidance for evaluation, not a required exact wording. Learners should not infer guilt or wrongdoing from offshore-entity mentions.

## Attribution and source access
All documents are synthesized summaries based on the source links included within them. Cite the International Consortium of Investigative Journalists (ICIJ) and the linked source pages when using these materials. This ZIP does not redistribute full copyrighted articles. For source text, visit the URLs.

## License / use note
The summaries in this package were created for this educational assignment. Source articles and database pages remain subject to their own terms and rights. The ICIJ Offshore Leaks Database states that its database is under Open Database License and its contents under Creative Commons Attribution-ShareAlike; cite ICIJ when using that database. This package does not contain the raw ICIJ database.


## Expanded corpus additions

This expanded edition includes 10 additional original summaries (doc016–doc025), based on ICIJ reporting and an IMF country report. New topics include global scope and jurisdictions, the public database release, collaborative journalism, Africa follow-up reporting, allegations versus legal findings, reported tax recoveries, public reaction, investigation provenance, and identity-verification cautions. Benchmark questions Q19–Q33 were added.

All added documents are summaries—not reproductions of articles—and include source URLs at the end. Some facts are time-bound; learners should preserve the source date when answering. The benchmark contains unanswerable questions that should be handled by abstention.
