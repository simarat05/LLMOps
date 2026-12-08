import copy
from pathlib import Path

import pytest

from rag.chunking import PAPERS
from rag.golden import (check_snippets, load_golden, load_page_texts, normalize,
                        summary, validate_structure)

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "golden" / "golden_set.json"
DATA = ROOT / "data"


@pytest.fixture
def data():
    return load_golden(GOLDEN)


def test_real_golden_set_is_structurally_valid(data):
    assert validate_structure(data) == []


def test_real_golden_set_size_and_spread(data):
    info = summary(data)
    assert info["total"] == 50
    assert info["by_paper"]["(unanswerable)"] == 5
    assert all(info["by_paper"][paper] >= 9 for paper in PAPERS)


def test_snippets_appear_on_the_stated_pages_of_the_real_pdfs(data):
    if not all((DATA / f"{paper}.pdf").exists() for paper in PAPERS):
        pytest.skip("PDFs not downloaded; run download_papers.py")
    assert check_snippets(data, load_page_texts(DATA)) == []


def test_normalize_ignores_line_break_hyphens_and_ligatures():
    assert normalize("DeBERTa-v3- Large") == normalize("deberta-v3-large")
    assert normalize("ﬁne-tuned") == normalize("fine-tuned")


def test_missing_field_is_detected(data):
    broken = copy.deepcopy(data)
    del broken["questions"][0]["answer_key"]
    assert any("missing answer_key" in p for p in validate_structure(broken))


def test_duplicate_id_is_detected(data):
    broken = copy.deepcopy(data)
    broken["questions"][1]["id"] = broken["questions"][0]["id"]
    assert any("duplicate id" in p for p in validate_structure(broken))


def test_answerable_question_without_snippet_is_detected(data):
    broken = copy.deepcopy(data)
    broken["questions"][0]["source_snippet"] = None
    assert any("no source_snippet" in p for p in validate_structure(broken))


def test_unanswerable_question_with_a_page_is_detected(data):
    broken = copy.deepcopy(data)
    unanswerable = [q for q in broken["questions"] if not q["answerable"]][0]
    unanswerable["page"] = 3
    assert any("must not have a page" in p for p in validate_structure(broken))


def test_snippet_on_the_wrong_page_is_detected():
    small = {"questions": [{"id": "q01", "paper_id": "ragas", "page": 2, "answerable": True,
                            "source_snippet": "faithfulness is grounded in the context"}]}
    pages = {("ragas", 1): normalize("Faithfulness is grounded in the context."),
             ("ragas", 2): normalize("Something else entirely.")}
    assert any("snippet not found" in p for p in check_snippets(small, pages))
    small["questions"][0]["page"] = 1
    assert check_snippets(small, pages) == []


def test_page_that_does_not_exist_is_detected():
    small = {"questions": [{"id": "q01", "paper_id": "ragas", "page": 99, "answerable": True,
                            "source_snippet": "anything"}]}
    assert any("has no page 99" in p for p in check_snippets(small, {("ragas", 1): "x"}))


def test_spot_check_sample_is_20_real_answerable_questions(data):
    from rag.golden import SPOT_CHECK_IDS
    by_id = {item["id"]: item for item in data["questions"]}
    assert len(SPOT_CHECK_IDS) == len(set(SPOT_CHECK_IDS)) == 20
    assert all(by_id[qid]["answerable"] for qid in SPOT_CHECK_IDS)
    papers = [by_id[qid]["paper_id"] for qid in SPOT_CHECK_IDS]
    assert all(papers.count(paper) == 4 for paper in PAPERS)