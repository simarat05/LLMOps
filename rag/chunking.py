"""Read PDFs page by page and split each page into chunks with metadata."""

from pathlib import Path

from pypdf import PdfReader

# paper ID (the PDF file name without .pdf) -> short title
PAPERS = {
    "rag_original": "Original RAG",
    "rag_survey": "RAG Survey",
    "ragas": "RAGAS",
    "ares": "ARES",
    "llm_as_judge": "LLM-as-a-Judge",
}

CHUNK_SIZE = 800      # characters; a starting value, not yet tuned
CHUNK_OVERLAP = 150   # characters; a starting value, not yet tuned


def clean_text(text):
    """Drop characters that are not valid UTF-8 and collapse whitespace."""
    text = text.encode("utf-8", "ignore").decode("utf-8")
    return " ".join(text.split())


def split_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into pieces of at most `size` characters, cutting at spaces."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")

    pieces = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end + 1)
            if space > start:
                end = space
        pieces.append(text[start:end].strip())
        if end == len(text):
            break

        # Step back by `overlap`, then move forward to the start of a word.
        next_start = max(end - overlap, start + 1)
        space = text.find(" ", next_start - 1, end)
        if space != -1:
            next_start = space + 1
        start = next_start

    return [piece for piece in pieces if piece]


def make_chunks(paper_id, page_number, text):
    """Turn one page of text into chunk records with stable IDs."""
    if paper_id not in PAPERS:
        raise ValueError(f"Unknown paper: {paper_id}")

    return [
        {
            "chunk_id": f"{paper_id}-p{page_number:03d}-c{index:02d}",
            "paper_id": paper_id,
            "title": PAPERS[paper_id],
            "page": page_number,
            "chunk_index": index,
            "text": piece,
        }
        for index, piece in enumerate(split_text(clean_text(text)))
    ]


def read_pages(pdf_path):
    """Yield (page_number, text) for every page. Page numbers start at 1."""
    reader = PdfReader(pdf_path)
    for number, page in enumerate(reader.pages, start=1):
        yield number, page.extract_text() or ""


def chunk_paper(pdf_path):
    """Return (chunks, pages_without_text) for one PDF."""
    paper_id = Path(pdf_path).stem
    chunks = []
    empty_pages = []
    for page_number, text in read_pages(pdf_path):
        page_chunks = make_chunks(paper_id, page_number, text)
        if not page_chunks:
            empty_pages.append(page_number)
        chunks.extend(page_chunks)
    return chunks, empty_pages