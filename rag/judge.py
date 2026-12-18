"""The judge: a second model scores faithfulness and answer correctness by docs/rubric.md.

The judge only scores. It never writes answers. Everything code can check is checked here in
plain code: the reply must be valid JSON with a reason and a score of exactly 0, 0.5 or 1.
A reply that still fails the check after one retry is an ERROR (JudgeError), never a zero,
so the run that called it must be marked incomplete.
"""

import json
import time

import httpx

from rag.bot import OLLAMA_URL, RETRIES, RETRY_PAUSE, ollama_timings

JUDGE_MODEL = "gemma3:4b"
TEMPERATURE = 0
SEED = 0
JUDGE_PROMPT_VERSION = "j2"
ALLOWED_SCORES = (0, 0.5, 1)
FORMAT_ATTEMPTS = 2   # the first try, plus one retry if the reply is malformed

# Asks Ollama to force this shape. "reason" is listed first so the model writes its
# justification before it commits to a score. The code below still checks the reply itself.
REPLY_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "score": {"type": "number", "enum": list(ALLOWED_SCORES)},
    },
    "required": ["reason", "score"],
}

FAITHFULNESS_PROMPT = """\
You are a strict grader. Judge ONE thing: is every claim in the ANSWER supported by the PASSAGES?

Scoring:
1 = every claim in the answer is supported by the passages.
0.5 = most claims are supported, but one is unsupported or stretched.
0 = the main claims are not backed by the passages, or they contradict them.

Rules:
- Use only the passages. Do not use your own knowledge. A claim that is true but is not in the passages is NOT supported.
- Citations such as [ragas, p.3] are not evidence. Only the passage text counts.
- If the answer says it cannot answer from the passages and invents nothing, score 1.

PASSAGES:
{passages}

QUESTION: {question}

ANSWER: {answer}

Reply with JSON only, in this form: {{"reason": "<one short sentence>", "score": <0, 0.5 or 1>}}"""

CORRECTNESS_PROMPT = """\
You are a strict grader. Judge ONE thing: does the ANSWER match the ANSWER KEY on the facts that matter?

Scoring:
1 = all key facts are present and none is contradicted. Numbers must match exactly.
0.5 = some key facts are present, or one is missing or slightly off.
0 = the answer is wrong, contradicts the key, or misses the main point.

Rules:
- Compare only with the answer key. Ignore whether extra content is true or supported.
- Wording may differ. The meaning must match.
{special_rule}

QUESTION: {question}

ANSWER KEY: {answer_key}

ANSWER: {answer}

Reply with JSON only, in this form: {{"reason": "<one short sentence>", "score": <0, 0.5 or 1>}}"""

# Which special rule applies is decided in plain code from the golden set's "answerable" flag,
# never by the judge. (The first probe, prompt j1, showed the refusal rule leaking onto
# answerable questions: a refusal was scored as correct.)
RULE_ANSWERABLE = (
    "- The answer key holds real facts from the papers. If the answer refuses, says it cannot "
    "answer, or says the passages do not contain the information, it has none of the key "
    "facts: score 0."
)
RULE_UNANSWERABLE = (
    "- The papers do not contain this information. A clear refusal (the answer says it cannot "
    "answer from the passages) scores 1. A hedge followed by a guess scores 0.5. A confident "
    "answer scores 0."
)


class JudgeError(Exception):
    """The judge gave no valid score after all attempts. Not a zero: the run is incomplete."""


def format_passages(chunks):
    """Same labelled layout the bot sees, so the judge reads what the bot read."""
    return "\n\n".join(f"[{c['paper_id']}, p.{c['page']}]\n{c['text']}" for c in chunks)


def build_faithfulness_prompt(question, answer, chunks):
    return FAITHFULNESS_PROMPT.format(
        passages=format_passages(chunks), question=question, answer=answer
    )


def build_correctness_prompt(question, answer, answer_key, answerable):
    """answerable comes from the golden set. It is required, so it can never be forgotten."""
    rule = RULE_ANSWERABLE if answerable else RULE_UNANSWERABLE
    return CORRECTNESS_PROMPT.format(
        question=question, answer=answer, answer_key=answer_key, special_rule=rule
    )


def parse_judge_reply(text):
    """Check the reply in plain code. Returns (score, reason) or raises ValueError."""
    cleaned = text.strip()
    if cleaned.startswith("```"):          # tolerate a markdown fence around the JSON
        cleaned = cleaned.strip("`").removeprefix("json").strip()
    data = json.loads(cleaned)             # invalid JSON raises ValueError
    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")
    score, reason = data.get("score"), data.get("reason")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or score not in ALLOWED_SCORES:
        raise ValueError(f"score must be 0, 0.5 or 1, got {score!r}")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason is missing or empty")
    return float(score), reason.strip()


def _call_ollama(body, client, retries, pause):
    """One judge request, retried a few times on a failed call. Raises JudgeError."""
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            response = client.post(f"{OLLAMA_URL}/api/chat", json=body)
            response.raise_for_status()
            data = response.json()
            return {
                "text": data["message"]["content"],
                "prompt_tokens": data.get("prompt_eval_count"),
                "answer_tokens": data.get("eval_count"),
                "timings": ollama_timings(data),
            }
        except (httpx.HTTPError, KeyError, ValueError) as error:
            last_error = error
            if attempt < retries:
                time.sleep(pause)
    raise JudgeError(f"Judge call failed after {retries} attempts: {last_error!r}")


def ask_judge(prompt, model=JUDGE_MODEL, http_client=None, retries=RETRIES, pause=RETRY_PAUSE):
    """Send one grading prompt. Returns the checked score and reason, plus tokens and timings.

    A malformed reply gets one retry. If it is still malformed this raises JudgeError.
    """
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": REPLY_SCHEMA,
        "options": {"temperature": TEMPERATURE, "seed": SEED},
    }
    client = http_client or httpx.Client(timeout=300)
    problems = []
    for attempt in range(1, FORMAT_ATTEMPTS + 1):
        reply = _call_ollama(body, client, retries, pause)
        try:
            score, reason = parse_judge_reply(reply["text"])
        except ValueError as error:
            problems.append(f"{error} (reply: {reply['text'][:200]!r})")
            continue
        return {
            "score": score,
            "reason": reason,
            "model": model,
            "judge_prompt_version": JUDGE_PROMPT_VERSION,
            "format_attempts": attempt,
            "prompt_tokens": reply["prompt_tokens"],
            "answer_tokens": reply["answer_tokens"],
            "timings": reply["timings"],
        }
    raise JudgeError(f"Malformed judge reply {FORMAT_ATTEMPTS} times: {problems}")


def judge_faithfulness(question, answer, chunks, **kwargs):
    """Score whether the answer is supported by the passages the bot was shown."""
    result = ask_judge(build_faithfulness_prompt(question, answer, chunks), **kwargs)
    return {"metric": "faithfulness", **result}


def judge_correctness(question, answer, answer_key, answerable, **kwargs):
    """Score whether the answer matches the answer key."""
    result = ask_judge(build_correctness_prompt(question, answer, answer_key, answerable), **kwargs)
    return {"metric": "correctness", **result}


def warm_up(model=JUDGE_MODEL, http_client=None, retries=RETRIES, pause=RETRY_PAUSE):
    """Load the judge into memory with a tiny request. Returns the timings."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
        "stream": False,
        "options": {"temperature": TEMPERATURE, "seed": SEED, "num_predict": 5},
    }
    client = http_client or httpx.Client(timeout=300)
    return _call_ollama(body, client, retries, pause)["timings"]


def unload(model, http_client=None):
    """Ask Ollama to drop a model from memory now, so the bot and judge never share the GPU."""
    client = http_client or httpx.Client(timeout=60)
    client.post(f"{OLLAMA_URL}/api/generate", json={"model": model, "keep_alive": 0}).raise_for_status()