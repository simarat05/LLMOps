"""Load the papers, chunk them and store the chunks in ChromaDB."""

from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from rag.chunking import CHUNK_OVERLAP, CHUNK_SIZE, PAPERS, chunk_paper

DATA_DIR = Path("data")
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "papers"

# Recorded with the collection. If any value changes, the collection is rebuilt.
SETTINGS = {
    "embedding_model": "all-MiniLM-L6-v2",
    "chunk_size": CHUNK_SIZE,
    "chunk_overlap": CHUNK_OVERLAP,
}


def load_all_chunks(data_dir=DATA_DIR):
    """Chunk all five papers. Returns (chunks, {paper_id: empty_pages})."""
    chunks = []
    empty_pages = {}
    for paper_id in PAPERS:
        pdf_path = Path(data_dir) / f"{paper_id}.pdf"
        if not pdf_path.exists():
            raise FileNotFoundError(f"{pdf_path} is missing. Run download_papers.py first.")
        paper_chunks, empty = chunk_paper(pdf_path)
        chunks.extend(paper_chunks)
        empty_pages[paper_id] = empty
    return chunks, empty_pages


def open_collection(client, embedding_function, settings=SETTINGS):
    """Open the collection. If the saved settings differ, wipe it and start fresh."""
    names = [c.name if hasattr(c, "name") else c for c in client.list_collections()]
    if COLLECTION_NAME in names:
        existing = client.get_collection(COLLECTION_NAME, embedding_function=embedding_function)
        saved = {key: (existing.metadata or {}).get(key) for key in settings}
        if saved != settings:
            print(f"Settings changed ({saved} -> {settings}). Wiping and rebuilding.")
            client.delete_collection(COLLECTION_NAME)

    return client.get_or_create_collection(
        COLLECTION_NAME, embedding_function=embedding_function, metadata=dict(settings)
    )


def index_chunks(client, embedding_function, chunks, settings=SETTINGS):
    """Store chunks under their stable IDs. Returns the collection."""
    collection = open_collection(client, embedding_function, settings)

    for start in range(0, len(chunks), 200):
        batch = chunks[start:start + 200]
        collection.upsert(
            ids=[c["chunk_id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[
                {
                    "paper_id": c["paper_id"],
                    "title": c["title"],
                    "page": c["page"],
                    "chunk_index": c["chunk_index"],
                }
                for c in batch
            ],
        )

    # Remove chunks that no longer exist in the input (for example, a changed PDF).
    new_ids = {c["chunk_id"] for c in chunks}
    stale = [i for i in collection.get(include=[])["ids"] if i not in new_ids]
    if stale:
        collection.delete(ids=stale)

    return collection


def main():
    chunks, empty_pages = load_all_chunks()
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = index_chunks(client, DefaultEmbeddingFunction(), chunks)

    print(f"Chunks read from PDFs: {len(chunks)}")
    print(f"Chunks in collection:  {collection.count()}")
    for paper_id, empty in empty_pages.items():
        if empty:
            print(f"Warning: {paper_id} has pages with no text: {empty}")


if __name__ == "__main__":
    main()