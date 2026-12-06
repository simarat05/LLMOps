from pathlib import Path

from rag.chunking import PAPERS, chunk_paper

total = 0
for paper_id in PAPERS:                          # the five known papers
    pdf_path = Path("data") / f"{paper_id}.pdf"
    chunks, empty_pages = chunk_paper(pdf_path)  # read, clean and split
    total += len(chunks)
    print(f"{paper_id}: {len(chunks)} chunks, empty pages: {empty_pages}")

print("total chunks:", total)
print("\nSample chunk:")
print(chunks[0])                                 # one full record, to inspect by eye