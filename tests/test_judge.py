import json

import pytest

from rag.judge import (
    JudgeError,
    ask_judge,
    build_correctness_prompt,
    build_faithfulness_prompt,
    judge_correctness,
    judge_faithfulness,
    parse_judge_reply,
    unload,
    warm_up,
)
from test_bot import fake_ollama

CHUNKS = [{"paper_id": "ragas", "page": 3, "text": "Faithfulness refers to grounding."}]


def reply(content, **extra):
    return (200, {"message": {"content": content}, "prompt_eval_count": 500, "eval_count": 30, **extra})


def good(score=1, reason="Supported by the passage."):
    return reply(json.dumps({"reason": reason, "score": score}))


# --- plain-code checking of the judge's reply ---

@pytest.mark.parametrize("score", [0, 0.5, 1])
def test_each_allowed_score_is_accepted(score):
    assert parse_judge_reply(json.dumps({"reason": "ok", "score": score}))[0] == float(score)


@pytest.mark.parametrize("bad", [
    "not json at all",
    "[]",
    '{"reason": "ok"}',                       # no score
    '{"score": 1}',                           # no reason
    '{"reason": "ok", "score": 0.7}',         # not one of the three values
    '{"reason": "ok", "score": 2}',           # out of range
    '{"reason": "ok", "score": "1"}',         # a string, not a number
    '{"reason": "ok", "score": true}',        # a bool is not a score
    '{"reason": "  ", "score": 1}',           # empty reason
    "",
])
def test_malformed_replies_are_rejected(bad):
    with pytest.raises(ValueError):
        parse_judge_reply(bad)


def test_markdown_fence_around_valid_json_is_tolerated():
    text = '```json\n{"reason": "ok", "score": 0.5}\n```'
    assert parse_judge_reply(text) == (0.5, "ok")


# --- prompts carry the right inputs, and keep the two metrics independent ---

def test_faithfulness_prompt_has_passages_and_answer_but_not_the_answer_key():
    prompt = build_faithfulness_prompt("What is faithfulness?", "It is grounding.", CHUNKS)
    assert "[ragas, p.3]" in prompt
    assert "Faithfulness refers to grounding." in prompt
    assert "It is grounding." in prompt
    assert "ANSWER KEY" not in prompt


def test_correctness_prompt_has_answer_and_key_but_not_the_passages():
    prompt = build_correctness_prompt("What is faithfulness?", "It is grounding.", "Grounding in context.", True)
    assert "Grounding in context." in prompt
    assert "It is grounding." in prompt
    assert "PASSAGES" not in prompt


def test_prompts_show_the_required_reply_shape():
    prompt = build_correctness_prompt("q", "a", "k", True)
    assert '{"reason":' in prompt and "0, 0.5 or 1" in prompt


def test_answerable_questions_score_a_refusal_as_zero_and_never_mention_credit_for_it():
    prompt = build_correctness_prompt("q", "I cannot answer.", "Three dimensions.", True)
    assert "score 0" in prompt
    assert "A clear refusal" not in prompt


def test_unanswerable_questions_give_a_refusal_full_credit():
    prompt = build_correctness_prompt("q", "I cannot answer.", "Not in the papers.", False)
    assert "A clear refusal" in prompt and "scores 1" in prompt
    assert "none of the key facts" not in prompt


def test_answerable_flag_is_required_so_it_cannot_be_forgotten():
    with pytest.raises(TypeError):
        build_correctness_prompt("q", "a", "k")


# --- calling the judge ---

def test_good_reply_returns_score_reason_tokens_and_timings():
    client, calls = fake_ollama([good(0.5, "One claim is stretched.")])
    result = ask_judge("grade this", http_client=client, pause=0)
    assert result["score"] == 0.5
    assert result["reason"] == "One claim is stretched."
    assert result["prompt_tokens"] == 500 and result["answer_tokens"] == 30
    assert result["format_attempts"] == 1
    assert len(calls) == 1


def test_request_pins_the_judge_model_temperature_and_format():
    client, calls = fake_ollama([good()])
    ask_judge("grade this", http_client=client, pause=0)
    body = json.loads(calls[0].content)
    assert body["model"] == "gemma3:4b"
    assert body["options"]["temperature"] == 0
    assert body["format"]["properties"]["score"]["enum"] == [0, 0.5, 1]


def test_malformed_reply_gets_one_retry_then_succeeds():
    client, calls = fake_ollama([reply("garbled"), good(1)])
    result = ask_judge("grade this", http_client=client, pause=0)
    assert result["score"] == 1.0
    assert result["format_attempts"] == 2
    assert len(calls) == 2


def test_still_malformed_after_retry_is_an_error_not_a_zero():
    client, calls = fake_ollama([reply("garbled")])
    with pytest.raises(JudgeError):
        ask_judge("grade this", http_client=client, pause=0)
    assert len(calls) == 2


def test_failed_call_is_retried_then_raises():
    client, calls = fake_ollama([(500, {})])
    with pytest.raises(JudgeError):
        ask_judge("grade this", http_client=client, pause=0)
    assert len(calls) == 3


def test_failed_call_then_good_reply_recovers():
    client, _ = fake_ollama([(500, {}), good(1)])
    assert ask_judge("grade this", http_client=client, pause=0)["score"] == 1.0


def test_judge_functions_label_the_metric():
    client, _ = fake_ollama([good(1)])
    assert judge_faithfulness("q", "a", CHUNKS, http_client=client, pause=0)["metric"] == "faithfulness"
    client, _ = fake_ollama([good(0)])
    assert judge_correctness("q", "a", "key", True, http_client=client, pause=0)["metric"] == "correctness"


def test_warm_up_returns_timings():
    client, calls = fake_ollama([reply("ready", load_duration=2_000_000_000)])
    assert warm_up(http_client=client)["load_seconds"] == 2.0
    assert len(calls) == 1


def test_unload_sends_keep_alive_zero():
    client, calls = fake_ollama([(200, {})])
    unload("llama3.2:3b", http_client=client)
    body = json.loads(calls[0].content)
    assert body == {"model": "llama3.2:3b", "keep_alive": 0}