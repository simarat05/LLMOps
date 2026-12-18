from datetime import datetime, timezone

import pytest

from rag import bot, judge
from rag.evaluate import (
    EvaluationError,
    build_manifest,
    check_records,
    evaluate,
    percentile,
    select_questions,
    write_run,
)

Q1 = {"id": "q01", "question": "What does Ragas stand for?", "answer_key": "Retrieval Augmented Generation Assessment.",
      "paper_id": "ragas", "page": 1, "source_snippet": "We introduce Ragas",
      "type": "fact", "difficulty": "easy", "answerable": True, "spot_checked": False}
Q2 = {**Q1, "id": "q02", "question": "What is ARES?", "paper_id": "ares", "page": 2,
      "source_snippet": "ARES is an automated framework"}
Q47 = {"id": "q47", "question": "Which Python version?", "answer_key": "Not in the papers.",
       "paper_id": None, "page": None, "source_snippet": None,
       "type": "unanswerable", "difficulty": "medium", "answerable": False, "spot_checked": False}
GOLDEN = {"version": "v1", "questions": [Q1, Q2, Q47]}
CHECK_OK = {"all_valid": True, "has_citations": True, "invalid": [], "not_retrieved": []}


def bot_result(paper_id="ragas", page=1, text="We introduce Ragas here.", check=CHECK_OK, latency=2.0):
    return {"answer": "An answer [ragas, p.1].",
            "retrieved": [{"paper_id": paper_id, "page": page, "chunk_id": f"{paper_id}-{page}-0", "text": text}],
            "citation_check": check, "latency_seconds": latency,
            "prompt_tokens": 500, "answer_tokens": 40, "trace_id": None}


def scored(score):
    return {"score": score, "reason": "ok", "format_attempts": 1, "timings": {"total_seconds": 2.5}}


def fake_bot(results):
    def answer(question):
        outcome = results[question]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    return answer


def by_question(**by_id):
    ids = {item["id"]: item["question"] for item in GOLDEN["questions"]}
    return {ids[k]: v for k, v in by_id.items()}


def run(bot_by_id, faith=1, correct=1, correctness_fn=None):
    calls = []

    def faithfulness_fn(question, answer, chunks):
        calls.append(("faithfulness", question))
        return scored(faith)

    def default_correctness(question, answer, key, answerable):
        calls.append(("correctness", question, answerable))
        return scored(correct)

    records, summary = evaluate(GOLDEN["questions"], fake_bot(by_question(**bot_by_id)),
                                faithfulness_fn, correctness_fn or default_correctness)
    return records, summary, calls


ALL_GOOD = {"q01": bot_result(), "q02": bot_result("ares", 9, "other"), "q47": bot_result("ares", 1, "x")}


# --- a complete run ---

def test_complete_run_gives_averages_and_breakdowns():
    records, summary, _ = run(ALL_GOOD, faith=1, correct=0.5)
    assert summary["complete"] is True
    assert len(records) == 3
    assert summary["faithfulness"]["all"] == {"mean": 1.0, "count": 3}
    assert summary["correctness"]["answerable"] == {"mean": 0.5, "count": 2}
    assert summary["correctness"]["unanswerable"] == {"mean": 0.5, "count": 1}


def test_retrieval_is_scored_in_plain_code_with_unanswerable_as_na():
    _, summary, _ = run(ALL_GOOD)
    r = summary["retrieval"]
    assert r["applicable"] == 2 and r["not_applicable"] == 1
    assert r["page_hit_rate"] == 0.5          # q01 hit, q02 retrieved the wrong page
    assert r["quote_hit_rate"] == 0.5


def test_correctness_gets_the_answerable_flag_from_the_golden_set():
    _, _, calls = run(ALL_GOOD)
    flags = {c[1]: c[2] for c in calls if c[0] == "correctness"}
    assert flags == {Q1["question"]: True, Q2["question"]: True, Q47["question"]: False}


def test_all_bot_answers_come_before_any_judge_call():
    order = []

    def answer(question):
        order.append("bot")
        return bot_result()

    def judge_call(*args):
        order.append("judge")
        return scored(1)

    evaluate(GOLDEN["questions"], answer, judge_call, judge_call,
             between_phases=lambda: order.append("unload"))
    assert order == ["bot"] * 3 + ["unload"] + ["judge"] * 6


# --- failures never inflate scores ---

def test_a_bot_failure_makes_the_run_incomplete_with_no_averages():
    results = {**ALL_GOOD, "q02": bot.AnswerError("timeout")}
    records, summary, calls = run(results)
    assert summary["complete"] is False
    assert summary["failed_questions"] == ["q02"]
    assert summary["faithfulness"]["all"]["mean"] is None
    assert summary["retrieval"]["page_hit_rate"] is None
    assert not any(c[1] == Q2["question"] for c in calls)      # the judge never saw it
    assert len(records) == 3                                    # still one record per question


def test_a_judge_error_makes_the_run_incomplete_not_a_zero():
    def correctness_fn(question, answer, key, answerable):
        if question == Q1["question"]:
            raise judge.JudgeError("malformed twice")
        return scored(1)

    records, summary, _ = run(ALL_GOOD, correctness_fn=correctness_fn)
    q01 = next(r for r in records if r["id"] == "q01")
    assert q01["correctness"] is None
    assert summary["complete"] is False
    assert summary["correctness"]["all"]["mean"] is None


# --- plain-code checks ---

def test_fabricated_citations_are_listed():
    bad = {**CHECK_OK, "all_valid": False, "invalid": [{"paper_id": "ragas", "page": 99}]}
    _, summary, _ = run({**ALL_GOOD, "q02": bot_result(check=bad)})
    assert summary["fabricated_citation_questions"] == ["q02"]


def test_answerable_question_without_citations_is_flagged():
    none = {**CHECK_OK, "has_citations": False}
    _, summary, _ = run({**ALL_GOOD, "q01": bot_result(check=none), "q47": bot_result(check=none)})
    assert summary["answerable_without_citations"] == ["q01"]


def test_check_records_catches_a_missing_or_duplicate_result():
    items = GOLDEN["questions"]
    records = [{"id": "q01"}, {"id": "q01"}, {"id": "q47"}]
    assert check_records(items, records)


def test_check_records_catches_an_out_of_range_score():
    records = [{"id": "q01", "faithfulness": {"score": 0.7}, "correctness": None}]
    problems = check_records([Q1], records)
    assert any("0.7" in p for p in problems)


def test_select_questions_rejects_unknown_ids_and_a_broken_golden_set():
    with pytest.raises(EvaluationError):
        select_questions(GOLDEN, ["q99"])
    with pytest.raises(EvaluationError):
        select_questions({"version": "v1", "questions": [{**Q1, "answer_key": ""}]})


def test_select_questions_keeps_golden_order():
    assert [q["id"] for q in select_questions(GOLDEN, ["q47", "q01"])] == ["q01", "q47"]


def test_percentile_is_nearest_rank():
    values = list(range(1, 21))      # 1..20
    assert percentile(values, 95) == 19
    assert percentile([5.0], 95) == 5.0
    assert percentile([], 95) is None


# --- manifest and files ---

def test_manifest_records_every_required_field():
    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    meta = {"embedding_model": "all-MiniLM-L6-v2", "chunk_size": 800, "chunk_overlap": 150}
    m = build_manifest("run-1", now, GOLDEN, ["q01"], meta, git=("abc123", False))
    for field in ("run_id", "timestamp", "git_commit", "prompt_version", "bot", "judge", "top_k",
                  "embedding_model", "chunk_size", "chunk_overlap", "golden_set_version"):
        assert m[field] is not None, field
    assert m["judge"]["prompt_version"] == judge.JUDGE_PROMPT_VERSION
    assert m["bot"]["model"] == bot.ANSWER_MODEL and m["bot"]["temperature"] == 0


def test_manifest_records_missing_collection_settings_as_missing():
    now = datetime(2026, 12, 18, tzinfo=timezone.utc)
    m = build_manifest("run-1", now, GOLDEN, ["q01"], None, git=(None, None))
    assert m["embedding_model"] is None and m["chunk_size"] is None and m["git_commit"] is None


def test_write_run_saves_manifest_and_results(tmp_path):
    records, summary, _ = run(ALL_GOOD)
    now = datetime(2026, 12, 18, tzinfo=timezone.utc)
    manifest = build_manifest("run-1", now, GOLDEN, ["q01", "q02", "q47"], {}, git=("abc", False))
    run_dir = write_run(manifest, records, summary, runs_dir=tmp_path)
    assert (run_dir / "manifest.json").exists() and (run_dir / "results.json").exists()
    with pytest.raises(FileExistsError):          # a run is never overwritten
        write_run(manifest, records, summary, runs_dir=tmp_path)
