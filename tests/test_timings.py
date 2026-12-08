import pytest

from rag.bot import AnswerError, answer_question, ask_ollama, ollama_timings, warm_up
from test_bot import GOOD, collection, fake_ollama  # noqa: F401  (collection is a fixture)

NS = 1_000_000_000

TIMED = (200, {
    "message": {"content": "ok [ragas, p.3]."},
    "prompt_eval_count": 100, "eval_count": 10,
    "load_duration": 61 * NS, "prompt_eval_duration": 2 * NS // 2,
    "eval_duration": 3 * NS, "total_duration": 65 * NS,
})


def test_ollama_timings_converts_nanoseconds_to_seconds():
    t = ollama_timings(TIMED[1])
    assert t == {"load_seconds": 61.0, "prompt_eval_seconds": 1.0,
                 "eval_seconds": 3.0, "total_seconds": 65.0}


def test_missing_timing_fields_stay_none_never_zero():
    t = ollama_timings({})
    assert all(value is None for value in t.values())


def test_ask_ollama_returns_timings():
    client, _ = fake_ollama([TIMED])
    assert ask_ollama("hi", http_client=client)["timings"]["load_seconds"] == 61.0


def test_answer_question_exposes_timings(collection):  # noqa: F811
    client, _ = fake_ollama([TIMED])
    result = answer_question(collection, "what is faithfulness", top_k=2,
                             http_client=client, pause=0)
    assert result["ollama_timings"]["load_seconds"] == 61.0
    assert result["ollama_timings"]["eval_seconds"] == 3.0


def test_warm_up_returns_timings_and_sends_one_request():
    client, calls = fake_ollama([TIMED])
    timings = warm_up(http_client=client)
    assert timings["load_seconds"] == 61.0
    assert len(calls) == 1


def test_warm_up_failure_raises_not_silent():
    client, _ = fake_ollama([(500, {})])
    with pytest.raises(AnswerError):
        warm_up(http_client=client, pause=0)