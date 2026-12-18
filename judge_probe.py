"""Probe the custom judge on a few golden questions. A throwaway experiment, not the final runner.

Phase 1: the bot (Llama) answers each question.
Phase 2: the bot is unloaded from memory, then the judge (Gemma) scores each answer.
The two models never share the GPU.

Usage:  python judge_probe.py            (one question per paper, plus two unanswerable)
        python judge_probe.py q01 q46    (your own choice of golden question IDs)
"""

import sys

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from rag import bot, judge, tracing
from rag.citations import corpus_pages
from rag.golden import load_golden
from rag.ingest import CHROMA_DIR, COLLECTION_NAME


def pick_questions(data, wanted_ids):
    questions = data["questions"]
    if wanted_ids:
        by_id = {q["id"]: q for q in questions}
        return [by_id[i] for i in wanted_ids]
    picked, seen_papers = [], set()
    for q in questions:                       # the first answerable question of each paper
        if q["answerable"] and q["paper_id"] not in seen_papers:
            seen_papers.add(q["paper_id"])
            picked.append(q)
    picked += [q for q in questions if q["id"] in ("q46", "q48")]   # two unanswerable
    return picked


def short(text, n=2000):
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + "..."


def main():
    data = load_golden()
    questions = pick_questions(data, sys.argv[1:])

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(COLLECTION_NAME, embedding_function=DefaultEmbeddingFunction())
    corpus = corpus_pages(collection)

    print(f"\n=== PHASE 1: bot ({bot.ANSWER_MODEL}) answers {len(questions)} questions ===")
    print("bot warm-up timings:", bot.warm_up())
    answers = {}
    for q in questions:
        try:
            answers[q["id"]] = bot.answer_question(collection, q["question"], corpus=corpus)
            print(f"  {q['id']} answered in {answers[q['id']]['latency_seconds']}s")
        except bot.AnswerError as error:
            answers[q["id"]] = None
            print(f"  {q['id']} FAILED: {error}")

    print(f"\n=== PHASE 2: judge ({judge.JUDGE_MODEL}) scores the answers ===")
    judge.unload(bot.ANSWER_MODEL)
    print("judge warm-up timings:", judge.warm_up())

    errors, call_seconds = [], []
    for q in questions:
        result = answers[q["id"]]
        print(f"\n--- {q['id']} ({q['paper_id']}) answerable={q['answerable']}")
        print("QUESTION:   ", q["question"])
        print("ANSWER KEY: ", short(q["answer_key"]))
        if result is None:
            print("ANSWER:      (bot failed, not scored)")
            errors.append(q["id"])
            continue
        print("ANSWER:     ", short(result["answer"]))
        print("RETRIEVED:  ", [(c["paper_id"], c["page"]) for c in result["retrieved"]],
              "| gold:", (q["paper_id"], q["page"]))
        print("CITATIONS OK:", result["citation_check"]["all_valid"])
        for name, call in (
            ("faithfulness", lambda: judge.judge_faithfulness(q["question"], result["answer"], result["retrieved"])),
            ("correctness", lambda: judge.judge_correctness(q["question"], result["answer"], q["answer_key"], q["answerable"])),
        ):
            try:
                scored = call()
            except judge.JudgeError as error:
                print(f"{name.upper():13s} ERROR: {error}")
                errors.append(f"{q['id']}:{name}")
                continue
            call_seconds.append(scored["timings"]["total_seconds"])
            print(f"{name.upper():13s} {scored['score']}  | {scored['reason']}  "
                  f"({scored['timings']['total_seconds']}s, format attempts {scored['format_attempts']})")

    judge.unload(judge.JUDGE_MODEL)
    print("\n=== SUMMARY ===")
    print("judge calls scored:", len(call_seconds))
    if call_seconds:
        print(f"judge seconds per call: mean {sum(call_seconds) / len(call_seconds):.1f}, "
              f"max {max(call_seconds):.1f}")
    print("errors / unscored:", errors or "none")
    tracing.flush()


if __name__ == "__main__":
    main()