"""Evaluation runner: run the bot on golden questions, score every answer, write a manifest.

Phase 1: the bot (Llama) answers every question. Phase 2: the bot is unloaded, then the judge
(Gemma) scores every answer. The two models never share the GPU.

Plain code does everything code can check: golden-set structure, citation validity, retrieval
accuracy, scores in range, exactly one result per question. The judge is only used for
faithfulness and correctness.

A failed or skipped question makes the run INCOMPLETE. An incomplete run reports no averages,
because averaging over only the successes would inflate the scores.

Usage:  python -m rag.evaluate              (all golden questions)
        python -m rag.evaluate q01 q10      (only these question IDs)
Writes runs/<run_id>/manifest.json and runs/<run_id>/results.json.
Exits 0 if the run is complete, 1 if it is incomplete or a check failed.
"""

import json
import statistics
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from rag import bot, judge
from rag.golden import load_golden, validate_structure
from rag.retrieval_eval import score_retrieval, summarize_retrieval

RUNS_DIR = Path("runs")
JUDGE_METRICS = ("faithfulness", "correctness")


class EvaluationError(Exception):
    """A plain-code check failed. The run stops with a clear message."""


# --- manifest ---

def new_run_id(now):
    return now.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]


def git_state():
    """Return (commit, dirty). dirty is True if tracked files have uncommitted changes.

    Either value is None if git cannot tell us (recorded as missing, never guessed).
    """
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True, check=True).stdout.strip()
        return commit, bool(status)
    except (OSError, subprocess.CalledProcessError):
        return None, None


def build_manifest(run_id, now, golden, question_ids, collection_metadata, git=None):
    """Everything needed to know what produced a run. Missing values stay None."""
    commit, dirty = git if git is not None else git_state()
    meta = collection_metadata or {}
    return {
        "run_id": run_id,
        "timestamp": now.isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "prompt_version": bot.PROMPT_VERSION,
        "bot": {"model": bot.ANSWER_MODEL, "temperature": bot.TEMPERATURE, "seed": bot.SEED},
        "judge": {"model": judge.JUDGE_MODEL, "temperature": judge.TEMPERATURE,
                  "seed": judge.SEED, "prompt_version": judge.JUDGE_PROMPT_VERSION},
        "top_k": bot.TOP_K,
        # Read from the collection itself, so the manifest records what was really indexed.
        "embedding_model": meta.get("embedding_model"),
        "chunk_size": meta.get("chunk_size"),
        "chunk_overlap": meta.get("chunk_overlap"),
        "golden_set_version": golden.get("version"),
        "question_ids": list(question_ids),
        "question_count": len(question_ids),
    }


# --- selecting questions ---

def select_questions(golden, wanted_ids=None):
    """Return the golden items to run, in golden-set order. Unknown IDs are an error."""
    problems = validate_structure(golden)
    if problems:
        raise EvaluationError("golden set failed its checks: " + "; ".join(problems))
    items = golden["questions"]
    if not wanted_ids:
        return list(items)
    known = {item["id"] for item in items}
    unknown = [qid for qid in wanted_ids if qid not in known]
    if unknown:
        raise EvaluationError(f"unknown question IDs: {unknown}")
    if len(set(wanted_ids)) != len(wanted_ids):
        raise EvaluationError("a question ID is listed twice")
    return [item for item in items if item["id"] in set(wanted_ids)]


# --- the two phases ---

def run_bot_phase(items, answer_fn):
    """answer_fn(question_text) -> bot result. Returns {id: result or {"error": text}}."""
    answers = {}
    for item in items:
        try:
            answers[item["id"]] = answer_fn(item["question"])
        except bot.AnswerError as error:
            answers[item["id"]] = {"error": f"bot failed: {error}"}
    return answers


def run_judge_phase(items, answers, faithfulness_fn=None, correctness_fn=None):
    """Score each answer. Returns {id: {metric: judge result or {"error": text}}}."""
    faithfulness_fn = faithfulness_fn or judge.judge_faithfulness
    correctness_fn = correctness_fn or judge.judge_correctness
    scores = {}
    for item in items:
        answer = answers[item["id"]]
        if "error" in answer:
            scores[item["id"]] = {m: {"error": "not scored: the bot failed"} for m in JUDGE_METRICS}
            continue
        calls = {
            "faithfulness": lambda: faithfulness_fn(item["question"], answer["answer"],
                                                    answer["retrieved"]),
            "correctness": lambda: correctness_fn(item["question"], answer["answer"],
                                                  item["answer_key"], item["answerable"]),
        }
        scores[item["id"]] = {}
        for metric, call in calls.items():
            try:
                scores[item["id"]][metric] = call()
            except judge.JudgeError as error:
                scores[item["id"]][metric] = {"error": f"judge failed: {error}"}
    return scores


# --- one record per question ---

def build_record(item, answer, scores):
    """Join the bot result, plain-code checks and judge scores for one question."""
    record = {"id": item["id"], "paper_id": item.get("paper_id"),
              "answerable": item["answerable"], "errors": []}
    if "error" in answer:
        record["errors"].append(answer["error"])
        record.update(answer=None, retrieved=None, citation_check=None, retrieval=None,
                      latency_seconds=None, prompt_tokens=None, answer_tokens=None,
                      trace_id=None)
    else:
        check = answer["citation_check"]
        record.update(
            answer=answer["answer"],
            retrieved=[{"paper_id": c["paper_id"], "page": c["page"], "chunk_id": c["chunk_id"]}
                       for c in answer["retrieved"]],
            citation_check={"all_valid": check["all_valid"], "has_citations": check["has_citations"],
                            "invalid": check["invalid"], "not_retrieved": check["not_retrieved"]},
            retrieval=score_retrieval(item, answer["retrieved"]),
            latency_seconds=answer["latency_seconds"],
            prompt_tokens=answer["prompt_tokens"],
            answer_tokens=answer["answer_tokens"],
            trace_id=answer.get("trace_id"),
        )
    for metric in JUDGE_METRICS:
        result = scores[metric]
        if "error" in result:
            record[metric] = None
            record["errors"].append(f"{metric}: {result['error']}")
        else:
            record[metric] = {"score": result["score"], "reason": result["reason"],
                              "format_attempts": result["format_attempts"],
                              "seconds": result["timings"]["total_seconds"]}
    return record


def check_records(items, records):
    """Plain-code checks on the finished records. Returns a list of problems."""
    problems = []
    wanted = [item["id"] for item in items]
    got = [record["id"] for record in records]
    if sorted(got) != sorted(wanted) or len(got) != len(set(got)):
        problems.append(f"expected exactly one result per question; wanted {wanted}, got {got}")
    for record in records:
        for metric in JUDGE_METRICS:
            value = record.get(metric)
            if value is None:
                continue
            score = value["score"]
            if isinstance(score, bool) or score not in judge.ALLOWED_SCORES:
                problems.append(f"{record['id']}: {metric} score {score!r} is not 0, 0.5 or 1")
    return problems


# --- summary ---

def _mean(values):
    return round(sum(values) / len(values), 4) if values else None


def percentile(values, percent):
    """Nearest-rank percentile (percent is a whole number, e.g. 95). None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, -(-percent * len(ordered) // 100))   # ceiling of percent% of n, in integers
    return ordered[rank - 1]


def summarize(items, records, problems):
    """Run-level numbers. Averages are given only for a complete run."""
    failed = [r["id"] for r in records if r["errors"]]
    complete = not failed and not problems
    fabricated = [r["id"] for r in records if r["citation_check"] and not r["citation_check"]["all_valid"]]
    summary = {
        "complete": complete,
        "questions": len(items),
        "failed_questions": failed,
        "check_problems": problems,
        "fabricated_citation_questions": fabricated,
        "not_retrieved_citation_questions": [
            r["id"] for r in records if r["citation_check"] and r["citation_check"]["not_retrieved"]],
        "answerable_without_citations": [
            r["id"] for r in records
            if r["answerable"] and r["citation_check"] and not r["citation_check"]["has_citations"]],
        "retrieval": summarize_retrieval(
            items, {r["id"]: r["retrieval"] for r in records if r["retrieval"] is not None}),
    }
    latencies = [r["latency_seconds"] for r in records if r["latency_seconds"] is not None]
    summary["latency_seconds"] = {
        "median": statistics.median(latencies) if latencies else None,
        "p95": percentile(latencies, 95),
        "count": len(latencies),
    }
    for metric in JUDGE_METRICS:
        groups = {"all": records,
                  "answerable": [r for r in records if r["answerable"]],
                  "unanswerable": [r for r in records if not r["answerable"]]}
        summary[metric] = {
            name: {"mean": _mean([r[metric]["score"] for r in group]) if complete else None,
                   "count": len(group)}
            for name, group in groups.items()
        }
    return summary


# --- putting it together ---

def evaluate(items, answer_fn, faithfulness_fn=None, correctness_fn=None, between_phases=None):
    """Run both phases on items and return (records, summary). No files, no models loaded here."""
    answers = run_bot_phase(items, answer_fn)
    if between_phases:
        between_phases()
    scores = run_judge_phase(items, answers, faithfulness_fn, correctness_fn)
    records = [build_record(item, answers[item["id"]], scores[item["id"]]) for item in items]
    problems = check_records(items, records)
    return records, summarize(items, records, problems)


def write_run(manifest, records, summary, runs_dir=RUNS_DIR):
    run_dir = Path(runs_dir) / manifest["run_id"]
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (run_dir / "results.json").write_text(
        json.dumps({"run_id": manifest["run_id"], "summary": summary, "results": records},
                   indent=2), encoding="utf-8")
    return run_dir


def print_summary(summary):
    print(f"\nRun complete: {summary['complete']}  ({summary['questions']} questions)")
    if summary["failed_questions"]:
        print("FAILED questions (run is incomplete):", summary["failed_questions"])
    for problem in summary["check_problems"]:
        print("CHECK PROBLEM:", problem)
    print("Fabricated citations:", summary["fabricated_citation_questions"] or "none")
    for metric in JUDGE_METRICS:
        parts = [f"{name} {v['mean']} (n={v['count']})" for name, v in summary[metric].items()]
        print(f"{metric:13s}", " | ".join(parts))
    r = summary["retrieval"]
    print(f"retrieval     page hit {r['page_hit_rate']} | quote hit {r['quote_hit_rate']} "
          f"(n={r['applicable']} answerable, {r['not_applicable']} N/A)")
    lat = summary["latency_seconds"]
    print(f"bot latency   median {lat['median']} s | p95 {lat['p95']} s (n={lat['count']})")


def main(argv=None):
    import chromadb
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    from rag import tracing
    from rag.citations import corpus_pages
    from rag.ingest import CHROMA_DIR, COLLECTION_NAME

    argv = sys.argv[1:] if argv is None else argv
    golden = load_golden()
    try:
        items = select_questions(golden, argv)
    except EvaluationError as error:
        print("STOPPED:", error)
        return 1

    collection = chromadb.PersistentClient(path=CHROMA_DIR).get_collection(
        COLLECTION_NAME, embedding_function=DefaultEmbeddingFunction())
    corpus = corpus_pages(collection)
    now = datetime.now(timezone.utc)
    manifest = build_manifest(new_run_id(now), now, golden, [i["id"] for i in items],
                              collection.metadata)

    print(f"Run {manifest['run_id']}: {len(items)} questions")
    print(f"Phase 1: bot {bot.ANSWER_MODEL}. Warm-up timings:", bot.warm_up())

    def between_phases():
        judge.unload(bot.ANSWER_MODEL)
        print(f"Phase 2: judge {judge.JUDGE_MODEL}. Warm-up timings:", judge.warm_up())

    records, summary = evaluate(
        items,
        answer_fn=lambda question: bot.answer_question(collection, question, corpus=corpus),
        between_phases=between_phases,
    )
    judge.unload(judge.JUDGE_MODEL)
    run_dir = write_run(manifest, records, summary)
    tracing.flush()

    print_summary(summary)
    print(f"\nWritten to {run_dir}")
    return 0 if summary["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
