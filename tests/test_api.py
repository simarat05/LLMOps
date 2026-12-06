import chromadb
import httpx
import pytest
from fastapi.testclient import TestClient

from rag.api import create_app
from rag.ingest import index_chunks
from test_bot import GOOD, WordEmbedding, chunk, fake_ollama


@pytest.fixture
def collection(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "db"))
    chunks = [
        chunk("ragas", 3, "faithfulness faithfulness measures support"),
        chunk("ares", 5, "retrieval retrieval quality of context"),
        chunk("llm_as_judge", 7, "judge judge agreement with humans"),
    ]
    return index_chunks(client, WordEmbedding(), chunks)


def make_client(collection, replies):
    ollama, _ = fake_ollama(replies)
    return TestClient(create_app(collection, http_client=ollama, retry_pause=0))


def test_health_reports_chunks_and_model(collection):
    response = make_client(collection, [GOOD]).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "chunks": 3, "model": "llama3.2:3b"}


def test_ask_returns_answer_citations_and_check(collection):
    response = make_client(collection, [GOOD]).post("/ask", json={"question": "what is faithfulness"})
    body = response.json()
    assert response.status_code == 200
    assert body["answer"].startswith("It checks support")
    assert body["citations"] == [{"paper_id": "ragas", "page": 3}]
    assert body["citation_check"]["all_valid"] is True
    assert body["prompt_tokens"] == 120


def test_fabricated_citation_is_flagged_in_the_response(collection):
    fake = (200, {"message": {"content": "Yes [ragas, p.99] and [made_up, p.1]."},
                  "prompt_eval_count": 10, "eval_count": 5})
    body = make_client(collection, [fake]).post("/ask", json={"question": "faithfulness"}).json()
    check = body["citation_check"]
    assert check["all_valid"] is False
    assert {c["problem"] for c in check["invalid"]} == {"page_not_in_paper", "unknown_paper"}


def test_blank_question_is_rejected(collection):
    response = make_client(collection, [GOOD]).post("/ask", json={"question": "   "})
    assert response.status_code == 422


def test_top_k_out_of_range_is_rejected(collection):
    response = make_client(collection, [GOOD]).post("/ask", json={"question": "hi", "top_k": 500})
    assert response.status_code == 422


def test_model_failure_is_a_clear_502_not_an_empty_answer(collection):
    response = make_client(collection, [(500, {})]).post("/ask", json={"question": "faithfulness"})
    assert response.status_code == 502
    assert "failed after 3 attempts" in response.json()["detail"]
    