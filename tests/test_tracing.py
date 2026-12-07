import uuid

import chromadb
import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from rag import tracing
from rag.bot import AnswerError, answer_question
from rag.citations import corpus_pages
from rag.ingest import index_chunks
from test_bot import GOOD, WordEmbedding, chunk, fake_ollama


@pytest.fixture
def collection(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "db"))
    chunks = [chunk("ragas", 3, "faithfulness faithfulness measures support"),
              chunk("ares", 5, "retrieval retrieval quality of context")]
    return index_chunks(client, WordEmbedding(), chunks)


@pytest.fixture
def exporter():
    """A real Langfuse client that records spans in memory instead of sending them.

    The SDK reuses one client per public key, so every test gets its own key.
    """
    memory = InMemorySpanExporter()
    client = Langfuse(public_key=f"pk-test-{uuid.uuid4()}", secret_key="sk-test",
                      base_url="http://localhost:9", span_exporter=memory)
    tracing.set_client(client)
    yield memory
    client.shutdown()


def finished_spans(memory):
    tracing.flush()
    return {span.name: span for span in memory.get_finished_spans()}


def test_works_with_tracing_off(collection):
    http, _ = fake_ollama([GOOD])
    result = answer_question(collection, "faithfulness", http_client=http, pause=0)
    assert result["trace_id"] is None
    assert result["answer"].startswith("It checks support")


def test_one_trace_with_three_steps(collection, exporter):
    http, _ = fake_ollama([GOOD])
    result = answer_question(collection, "faithfulness", http_client=http, pause=0,
                             corpus=corpus_pages(collection))
    spans = finished_spans(exporter)
    assert set(spans) == {"ask", "retrieve", "generate"}
    assert len({s.context.trace_id for s in spans.values()}) == 1
    assert result["trace_id"] == format(spans["ask"].context.trace_id, "032x")


def test_trace_records_prompt_chunks_tokens_and_model(collection, exporter):
    http, _ = fake_ollama([GOOD])
    answer_question(collection, "faithfulness", http_client=http, pause=0)
    spans = finished_spans(exporter)
    generate = " ".join(f"{k}={v}" for k, v in spans["generate"].attributes.items())
    assert "llama3.2:3b" in generate
    assert "Question: faithfulness" in generate          # the prompt
    assert "120" in generate and "15" in generate        # token counts
    retrieve = " ".join(str(v) for v in spans["retrieve"].attributes.values())
    assert "ragas" in retrieve and "faithfulness" in retrieve   # the retrieved chunks


def test_model_failure_is_marked_as_error_in_the_trace(collection, exporter):
    http, _ = fake_ollama([(500, {})])
    with pytest.raises(AnswerError):
        answer_question(collection, "faithfulness", http_client=http, pause=0)
    spans = finished_spans(exporter)
    for name in ("ask", "generate"):
        attributes = " ".join(f"{k}={v}" for k, v in spans[name].attributes.items())
        assert "ERROR" in attributes, name


def test_fabricated_citation_is_visible_on_the_trace(collection, exporter):
    fake = (200, {"message": {"content": "Yes [ragas, p.99]."},
                  "prompt_eval_count": 10, "eval_count": 5})
    http, _ = fake_ollama([fake])
    answer_question(collection, "faithfulness", http_client=http, pause=0,
                    corpus=corpus_pages(collection))
    attributes = " ".join(f"{k}={v}" for k, v in finished_spans(exporter)["ask"].attributes.items())
    assert "WARNING" in attributes and "fabricated citation" in attributes