import chromadb
import httpx
import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings

from rag.bot import (AnswerError, answer_question, ask_ollama, build_prompt,
                     extract_citations, retrieve)
from rag.ingest import index_chunks

VOCAB = ["faithfulness", "retrieval", "judge", "chunk"]


class WordEmbedding(EmbeddingFunction):
    """Counts a few key words, so similar texts are close. No model download."""

    def __init__(self):
        pass

    def __call__(self, input: Documents) -> Embeddings:
        return [[float(text.lower().count(w)) + 0.01 for w in VOCAB] for text in input]

    @staticmethod
    def name():
        return "word-embedding"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return WordEmbedding()


def chunk(paper_id, page, text):
    return {"chunk_id": f"{paper_id}-p{page:03d}-c00", "paper_id": paper_id, "title": "T",
            "page": page, "chunk_index": 0, "text": text}


@pytest.fixture
def collection(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "db"))
    chunks = [
        chunk("ragas", 3, "faithfulness faithfulness measures support"),
        chunk("ares", 5, "retrieval retrieval quality of context"),
        chunk("llm_as_judge", 7, "judge judge agreement with humans"),
    ]
    return index_chunks(client, WordEmbedding(), chunks)


def fake_ollama(replies):
    """An httpx client whose server answers from a list of (status, json) replies."""
    calls = []

    def handler(request):
        calls.append(request)
        status, body = replies[min(len(calls) - 1, len(replies) - 1)]
        return httpx.Response(status, json=body)

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


GOOD = (200, {"message": {"content": "It checks support [ragas, p.3]."},
              "prompt_eval_count": 120, "eval_count": 15})


def test_retrieve_finds_the_matching_chunk(collection):
    chunks = retrieve(collection, "what is faithfulness", top_k=2)
    assert len(chunks) == 2
    assert chunks[0]["paper_id"] == "ragas"
    assert chunks[0]["page"] == 3


def test_prompt_contains_labelled_passages_and_question(collection):
    chunks = retrieve(collection, "what is faithfulness", top_k=1)
    prompt = build_prompt("what is faithfulness", chunks)
    assert "[ragas, p.3]" in prompt
    assert "Question: what is faithfulness" in prompt


def test_extract_citations_dedupes_and_parses():
    text = "A [ragas, p.3] and B [ares, p.5] and again [ragas, p.3] and [rag_survey,p. 12]."
    assert extract_citations(text) == [
        {"paper_id": "ragas", "page": 3},
        {"paper_id": "ares", "page": 5},
        {"paper_id": "rag_survey", "page": 12},
    ]


def test_extract_citations_ignores_other_brackets():
    assert extract_citations("see [1] and [note] only") == []


def test_ask_ollama_returns_text_and_tokens():
    client, _ = fake_ollama([GOOD])
    reply = ask_ollama("hi", http_client=client)
    assert reply["text"] == "It checks support [ragas, p.3]."
    assert (reply["prompt_tokens"], reply["answer_tokens"]) == (120, 15)


def test_ask_ollama_retries_then_succeeds():
    client, calls = fake_ollama([(500, {}), (500, {}), GOOD])
    reply = ask_ollama("hi", http_client=client, pause=0)
    assert reply["text"].startswith("It checks")
    assert len(calls) == 3


def test_ask_ollama_gives_up_after_retries():
    client, calls = fake_ollama([(500, {})])
    with pytest.raises(AnswerError):
        ask_ollama("hi", http_client=client, pause=0)
    assert len(calls) == 3


def test_garbled_reply_is_an_error_not_an_empty_answer():
    client, _ = fake_ollama([(200, {"unexpected": "shape"})])
    with pytest.raises(AnswerError):
        ask_ollama("hi", http_client=client, pause=0)


def test_answer_question_returns_everything(collection):
    client, _ = fake_ollama([GOOD])
    result = answer_question(collection, "what is faithfulness", top_k=2,
                             http_client=client, pause=0)
    assert result["citations"] == [{"paper_id": "ragas", "page": 3}]
    assert len(result["retrieved"]) == 2
    assert result["prompt_tokens"] == 120
    assert result["model"] == "llama3.2:3b"
    assert result["latency_seconds"] >= 0