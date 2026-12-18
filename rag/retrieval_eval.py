"""Retrieval accuracy, scored in plain code (no judge), as defined in docs/rubric.md.

For each answerable golden question:
- page hit: at least one retrieved chunk comes from the gold paper AND the gold page.
- quote hit: at least one retrieved chunk contains the gold quote (source_snippet), after
  the same normalisation the golden-set check uses. Stricter: a quote split across two
  chunks misses here.
Unanswerable questions have no gold passage, so both are None (N/A), never 0, and they are
left out of the averages. The summary states the denominator.
"""

from rag.golden import normalize


def score_retrieval(item, retrieved):
    """Score one question. item is a golden-set entry, retrieved is the bot's chunk list."""
    if not item["answerable"]:
        return {"id": item["id"], "applicable": False, "page_hit": None, "quote_hit": None}
    gold = (item["paper_id"], item["page"])
    quote = normalize(item["source_snippet"])
    page_hit = any((c["paper_id"], c["page"]) == gold for c in retrieved)
    quote_hit = any(quote in normalize(c["text"]) for c in retrieved)
    return {"id": item["id"], "applicable": True, "page_hit": page_hit, "quote_hit": quote_hit}


def summarize_retrieval(golden_items, scores):
    """Average page hit and quote hit over the answerable questions.

    scores maps question ID to the result of score_retrieval. A question with no score
    (failed or skipped) makes the summary incomplete, and then no average is given:
    averaging over only the successes would inflate the result.
    """
    applicable = [item["id"] for item in golden_items if item["answerable"]]
    not_applicable = [item["id"] for item in golden_items if not item["answerable"]]
    missing = [qid for qid in applicable + not_applicable if qid not in scores]
    summary = {
        "applicable": len(applicable),
        "not_applicable": len(not_applicable),
        "missing": missing,
        "complete": not missing,
        "page_hit_rate": None,
        "quote_hit_rate": None,
    }
    if missing or not applicable:
        return summary
    summary["page_hit_rate"] = sum(scores[q]["page_hit"] for q in applicable) / len(applicable)
    summary["quote_hit_rate"] = sum(scores[q]["quote_hit"] for q in applicable) / len(applicable)
    return summary
