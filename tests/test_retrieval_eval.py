from rag.retrieval_eval import score_retrieval, summarize_retrieval

ANSWERABLE = {
    "id": "q01", "answerable": True, "paper_id": "ragas", "page": 1,
    "source_snippet": "We introduce Ragas (Retrieval Augmented Generation Assessment)",
}
UNANSWERABLE = {"id": "q47", "answerable": False, "paper_id": None, "page": None,
                "source_snippet": None}


def chunk(paper_id, page, text="unrelated text"):
    return {"paper_id": paper_id, "page": page, "text": text}


def test_gold_page_and_quote_retrieved_is_a_hit_on_both():
    text = "Abstract. We intro-\nduce Ragas (Retrieval Augmented Generation Assessment), a framework"
    result = score_retrieval(ANSWERABLE, [chunk("ares", 3), chunk("ragas", 1, text)])
    assert result["page_hit"] is True and result["quote_hit"] is True


def test_gold_page_without_the_quote_is_a_page_hit_only():
    result = score_retrieval(ANSWERABLE, [chunk("ragas", 1, "Other text on the same page.")])
    assert result["page_hit"] is True and result["quote_hit"] is False


def test_right_page_number_in_the_wrong_paper_is_a_miss():
    result = score_retrieval(ANSWERABLE, [chunk("ares", 1), chunk("ragas", 2)])
    assert result["page_hit"] is False and result["quote_hit"] is False


def test_unanswerable_question_is_not_applicable_not_zero():
    result = score_retrieval(UNANSWERABLE, [chunk("ares", 1)])
    assert result == {"id": "q47", "applicable": False, "page_hit": None, "quote_hit": None}


def test_summary_averages_over_answerable_questions_and_states_the_denominator():
    second = {**ANSWERABLE, "id": "q02"}
    items = [ANSWERABLE, second, UNANSWERABLE]
    scores = {
        "q01": score_retrieval(ANSWERABLE, [chunk("ragas", 1)]),
        "q02": score_retrieval(second, [chunk("ares", 4)]),
        "q47": score_retrieval(UNANSWERABLE, []),
    }
    summary = summarize_retrieval(items, scores)
    assert summary["complete"] is True
    assert summary["applicable"] == 2 and summary["not_applicable"] == 1
    assert summary["page_hit_rate"] == 0.5
    assert summary["quote_hit_rate"] == 0.0


def test_a_missing_question_makes_the_summary_incomplete_with_no_average():
    second = {**ANSWERABLE, "id": "q02"}
    scores = {"q01": score_retrieval(ANSWERABLE, [chunk("ragas", 1)])}   # q02 failed
    summary = summarize_retrieval([ANSWERABLE, second], scores)
    assert summary["complete"] is False
    assert summary["missing"] == ["q02"]
    assert summary["page_hit_rate"] is None and summary["quote_hit_rate"] is None


def test_a_missing_unanswerable_question_also_makes_it_incomplete():
    scores = {"q01": score_retrieval(ANSWERABLE, [chunk("ragas", 1)])}
    summary = summarize_retrieval([ANSWERABLE, UNANSWERABLE], scores)
    assert summary["complete"] is False and summary["missing"] == ["q47"]
