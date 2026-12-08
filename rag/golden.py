"""Load and check the golden test set. Everything here is plain code, no model."""

import json
import re
import sys
import unicodedata
from pathlib import Path

from rag.chunking import PAPERS, clean_text, read_pages

GOLDEN_PATH = Path("golden/golden_set.json")
DATA_DIR = Path("data")

TYPES = {"fact", "number", "list", "comparison", "explanation", "unanswerable"}
DIFFICULTIES = {"easy", "medium", "hard"}
REQUIRED = ["id", "question", "answer_key", "type", "difficulty", "answerable", "spot_checked"]


def normalize(text):
    """Keep only letters and digits, lower-case. Makes quotes robust to PDF line-break
    hyphens, ligatures and odd spacing."""
    return re.sub(r"[^0-9a-z]+", "", unicodedata.normalize("NFKC", text).lower())


def load_golden(path=GOLDEN_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_structure(data):
    """Return a list of problems (empty list = fine)."""
    problems = []
    questions = data.get("questions", [])
    if not data.get("version"):
        problems.append("golden set has no version")
    if not questions:
        problems.append("golden set has no questions")

    seen = set()
    for item in questions:
        label = item.get("id", "<no id>")
        for field in REQUIRED:
            if field not in item or item[field] in ("", None):
                problems.append(f"{label}: missing {field}")
        if item.get("id") in seen:
            problems.append(f"{label}: duplicate id")
        seen.add(item.get("id"))
        if item.get("type") not in TYPES:
            problems.append(f"{label}: unknown type {item.get('type')!r}")
        if item.get("difficulty") not in DIFFICULTIES:
            problems.append(f"{label}: unknown difficulty {item.get('difficulty')!r}")

        if item.get("answerable") is True:
            if item.get("paper_id") not in PAPERS:
                problems.append(f"{label}: paper_id must be one of the five papers")
            if not isinstance(item.get("page"), int) or item["page"] < 1:
                problems.append(f"{label}: page must be a whole number from 1")
            if not item.get("source_snippet"):
                problems.append(f"{label}: answerable question has no source_snippet")
            if item.get("type") == "unanswerable":
                problems.append(f"{label}: answerable question has type unanswerable")
        elif item.get("answerable") is False:
            if item.get("type") != "unanswerable":
                problems.append(f"{label}: unanswerable question must have type unanswerable")
            if item.get("page") is not None or item.get("source_snippet") is not None:
                problems.append(f"{label}: unanswerable question must not have a page or snippet")
        else:
            problems.append(f"{label}: answerable must be true or false")
    return problems


def load_page_texts(data_dir=DATA_DIR):
    """Return {(paper_id, page): normalized page text} read from the real PDFs."""
    texts = {}
    for paper_id in PAPERS:
        pdf_path = Path(data_dir) / f"{paper_id}.pdf"
        if not pdf_path.exists():
            raise FileNotFoundError(f"{pdf_path} is missing. Run download_papers.py first.")
        for number, text in read_pages(pdf_path):
            texts[(paper_id, number)] = normalize(clean_text(text))
    return texts


def check_snippets(data, page_texts):
    """Every source snippet must appear on the page the question says it is on."""
    problems = []
    for item in data.get("questions", []):
        if not item.get("answerable"):
            continue
        key = (item["paper_id"], item["page"])
        if key not in page_texts:
            problems.append(f"{item['id']}: {item['paper_id']} has no page {item['page']}")
        elif normalize(item["source_snippet"]) not in page_texts[key]:
            problems.append(f"{item['id']}: snippet not found on {item['paper_id']} p.{item['page']}")
    return problems


def summary(data):
    questions = data["questions"]
    by_paper = {}
    for item in questions:
        by_paper[item.get("paper_id") or "(unanswerable)"] = by_paper.get(item.get("paper_id") or "(unanswerable)", 0) + 1
    return {"total": len(questions), "by_paper": by_paper}


# Fixed sample for the owner's spot-check: 4 per paper, favouring numbers and harder questions.
SPOT_CHECK_IDS = ["q03", "q05", "q08", "q09", "q12", "q13", "q17", "q18", "q22", "q25",
                  "q26", "q27", "q28", "q31", "q32", "q36", "q39", "q42", "q43", "q44"]


def print_spot_check(data):
    """Print each spot-check question with its page and quote, to compare with the PDF."""
    by_id = {item["id"]: item for item in data["questions"]}
    for number, qid in enumerate(SPOT_CHECK_IDS, 1):
        item = by_id[qid]
        print(f"[{number}/20] {qid}  {item['paper_id']}  page {item['page']}")
        print(f"  QUESTION: {item['question']}")
        print(f"  ANSWER KEY: {item['answer_key']}")
        print(f"  QUOTE ON THAT PAGE: {item['source_snippet']}")
        print()


def main():
    data = load_golden()
    if "--spot" in sys.argv:
        print_spot_check(data)
        return
    problems = validate_structure(data)
    try:
        problems += check_snippets(data, load_page_texts())
    except FileNotFoundError as error:
        problems.append(str(error))

    print(f"Golden set {data.get('version')}: {summary(data)}")
    if problems:
        print("PROBLEMS:")
        for problem in problems:
            print("  -", problem)
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()