
import math
import re

from langchain_core.tools import tool

from phase2_build_index import clean_text
from retriever import format_results

DOC_PART_CHARS = 4000   # get_document returns an article in pieces of about this size


class Session:
    """Bookkeeping for ONE question: what the agent searched and what text it actually saw.
    The citation check at the end uses this to catch invented references."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.searches = set()       # (query, filters) already run, to stop pointless repeats
        self.seen_chunks = set()    # chunk ids returned by search_documents
        self.seen_docs = set()      # doc ids seen via search or get_document
        self.read_docs = set()      # doc ids the agent opened with get_document
        self.n_searches = 0
        self.seen_text = []         # every passage / article part shown to the agent (for quote checking)


def make_tools(retriever, corpus, session: Session):
    """Build the tools. They are closures so they can reach the retriever, corpus and session."""

    @tool(parse_docstring=True)
    def search_documents(query: str, source: str | None = None, date_from: str | None = None,
                         date_to: str | None = None, k: int = 5) -> str:
        """Search the news-article collection for passages relevant to a query.

        Returns up to k passages, at most one per article. Each starts with its [chunk_id],
        then the article title, source and publication date. Use short, focused queries
        (names, companies, events), NOT the user's whole question. To follow a connection,
        search for each entity separately, then search again using names found in earlier results.

        Args:
            query: Keywords or a short phrase, e.g. "Flexport Dave Clark ousted".
            source: Optional. Only return articles from this outlet, e.g. "TechCrunch". Case-insensitive; partial names work.
            date_from: Optional. Earliest publication date, format YYYY-MM-DD.
            date_to: Optional. Latest publication date, format YYYY-MM-DD.
            k: How many passages to return (1-10, default 5).
        """
        k = max(1, min(int(k), 10))
        key = (query.strip().lower(), source, date_from, date_to, k)
        if key in session.searches:
            return ("You already ran this exact search. Try different keywords or filters, "
                    "or read a promising article in full with get_document.")
        session.searches.add(key)
        session.n_searches += 1
        try:
            results = retriever.search(query, k=k, source=source, date_from=date_from, date_to=date_to)
        except ValueError as e:
            # Return errors AS TEXT so the agent can read them and fix its call (e.g. a wrong source name).
            return f"Error: {e}. Use list_sources to see valid source names; dates must be YYYY-MM-DD."
        for r in results:
            session.seen_chunks.add(r["chunk_id"])
            session.seen_docs.add(r["doc_id"])
            session.seen_text.append(r["text"])
        return format_results(results)

    @tool(parse_docstring=True)
    def get_document(doc_id: str, part: int = 1) -> str:
        """Read the full text of one article, in parts of about 700 words.

        Use this when a search passage is cut off or you need surrounding context.
        Accepts a doc id like "doc0042" or a chunk id like "doc0042-c03".

        Args:
            doc_id: The article's id, taken from a search result's [chunk_id].
            part: Which part to read, starting at 1. The result tells you if more parts exist.
        """
        m = re.match(r"(doc\d{4})", doc_id.strip())
        if not m or int(m.group(1)[3:]) >= len(corpus):
            return "Error: unknown document id. Use an id from a search result, like doc0042 or doc0042-c03."
        doc_id = m.group(1)
        article = corpus[int(doc_id[3:])]
        text = clean_text(str(article.get("body", "")))
        parts = max(1, math.ceil(len(text) / DOC_PART_CHARS))
        if not 1 <= part <= parts:
            return f"Error: this article has {parts} part(s); choose part between 1 and {parts}."
        session.seen_docs.add(doc_id)
        session.read_docs.add(doc_id)
        body = text[(part - 1) * DOC_PART_CHARS: part * DOC_PART_CHARS]
        session.seen_text.append(body)
        header = f"[{doc_id}] {article['title']} ({article['source']}, {str(article['published_at'])[:10]}) - part {part} of {parts}"
        footer = f"\n(Continues: call get_document with part={part + 1}.)" if part < parts else "\n(End of article.)"
        return f"{header}\n{body}{footer}"

    @tool
    def list_sources() -> str:
        """List the exact names of all news outlets in the collection, plus the covered date range.
        Use this if a source filter is rejected or you are unsure how an outlet is named."""
        dates = sorted(m["published_at"][:10] for m in retriever.metas)
        return (f"Sources: {', '.join(retriever.sources)}\n"
                f"Articles are dated {dates[0]} to {dates[-1]}.")

    return [search_documents, get_document, list_sources]
