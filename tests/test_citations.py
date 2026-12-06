from rag.citations import check_citations, corpus_pages

CORPUS = {"ragas": {1, 2, 3}, "ares": {1, 2}}


class StubCollection:
    def get(self, include):
        return {"metadatas": [
            {"paper_id": "ragas", "page": 1}, {"paper_id": "ragas", "page": 1},
            {"paper_id": "ragas", "page": 2}, {"paper_id": "ares", "page": 5},
        ]}


def test_corpus_pages_groups_pages_by_paper():
    assert corpus_pages(StubCollection()) == {"ragas": {1, 2}, "ares": {5}}


def test_real_citation_passes():
    result = check_citations([{"paper_id": "ragas", "page": 2}], CORPUS)
    assert result["all_valid"] and result["invalid"] == []


def test_wrong_paper_is_detected():
    result = check_citations([{"paper_id": "made_up_paper", "page": 1}], CORPUS)
    assert not result["all_valid"]
    assert result["invalid"][0]["problem"] == "unknown_paper"


def test_wrong_page_is_detected():
    result = check_citations([{"paper_id": "ragas", "page": 999}], CORPUS)
    assert not result["all_valid"]
    assert result["invalid"][0]["problem"] == "page_not_in_paper"


def test_wrong_citation_is_caught_even_when_the_answer_text_is_right():
    # The PRD acceptance test: the answer text is identical and correct,
    # only the citation is changed, and the check must still fail it.
    answer_text = "Faithfulness measures whether claims are supported by the context."
    good = check_citations([{"paper_id": "ragas", "page": 2}], CORPUS)
    bad = check_citations([{"paper_id": "ragas", "page": 40}], CORPUS)
    assert answer_text  # same text in both cases; only the citation differs
    assert good["all_valid"] and not bad["all_valid"]


def test_one_bad_citation_among_good_ones_still_fails():
    citations = [{"paper_id": "ragas", "page": 1}, {"paper_id": "ares", "page": 77}]
    result = check_citations(citations, CORPUS)
    assert result["total"] == 2
    assert len(result["invalid"]) == 1
    assert not result["all_valid"]


def test_real_page_that_was_not_retrieved_is_flagged_but_not_invalid():
    retrieved = [{"paper_id": "ragas", "page": 1}]
    result = check_citations([{"paper_id": "ragas", "page": 3}], CORPUS, retrieved)
    assert result["all_valid"]
    assert result["not_retrieved"] == [{"paper_id": "ragas", "page": 3}]


def test_answer_with_no_citations_is_reported_not_hidden():
    result = check_citations([], CORPUS)
    assert result["has_citations"] is False
    assert result["total"] == 0