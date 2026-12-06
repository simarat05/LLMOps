"""Plain-code citation check. No model is involved."""


def corpus_pages(collection):
    """Return {paper_id: set of pages} for everything that is indexed."""
    pages = {}
    for meta in collection.get(include=["metadatas"])["metadatas"]:
        pages.setdefault(meta["paper_id"], set()).add(meta["page"])
    return pages


def check_citations(citations, corpus, retrieved=None):
    """Check each citation against the indexed corpus.

    invalid        -> the paper or page does not exist. This is a fabricated citation.
    not_retrieved  -> the page exists, but the bot was never shown it for this question.
    """
    shown = {(c["paper_id"], c["page"]) for c in (retrieved or [])}
    invalid = []
    not_retrieved = []

    for citation in citations:
        paper_id, page = citation["paper_id"], citation["page"]
        if paper_id not in corpus:
            invalid.append({**citation, "problem": "unknown_paper"})
        elif page not in corpus[paper_id]:
            invalid.append({**citation, "problem": "page_not_in_paper"})
        elif retrieved is not None and (paper_id, page) not in shown:
            not_retrieved.append(citation)

    return {
        "total": len(citations),
        "has_citations": len(citations) > 0,
        "invalid": invalid,
        "not_retrieved": not_retrieved,
        "all_valid": len(invalid) == 0,
    }