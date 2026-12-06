import chromadb
import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings

from rag.ingest import COLLECTION_NAME, SETTINGS, index_chunks, open_collection


class FakeEmbedding(EmbeddingFunction):
    """Tiny stand-in so tests do not download the real embedding model."""

    def __init__(self):
        pass

    def __call__(self, input: Documents) -> Embeddings:
        return [[float(len(text)), float(len(text.split())), 1.0] for text in input]

    @staticmethod
    def name():
        return "fake-embedding"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return FakeEmbedding()


def make_chunk(paper_id, page, index, text):
    return {
        "chunk_id": f"{paper_id}-p{page:03d}-c{index:02d}",
        "paper_id": paper_id,
        "title": "Test",
        "page": page,
        "chunk_index": index,
        "text": text,
    }


CHUNKS = [make_chunk("ragas", 1, 0, "first chunk"), make_chunk("ragas", 1, 1, "second chunk"),
          make_chunk("ares", 2, 0, "third chunk")]


@pytest.fixture
def client(tmp_path):
    return chromadb.PersistentClient(path=str(tmp_path / "db"))


def test_running_twice_gives_same_size(client):
    index_chunks(client, FakeEmbedding(), CHUNKS)
    second = index_chunks(client, FakeEmbedding(), CHUNKS)
    assert second.count() == 3


def test_metadata_is_stored(client):
    collection = index_chunks(client, FakeEmbedding(), CHUNKS)
    item = collection.get(ids=["ares-p002-c00"])
    assert item["metadatas"][0]["paper_id"] == "ares"
    assert item["metadatas"][0]["page"] == 2
    assert item["documents"][0] == "third chunk"


def test_removed_chunks_are_deleted(client):
    index_chunks(client, FakeEmbedding(), CHUNKS)
    collection = index_chunks(client, FakeEmbedding(), CHUNKS[:2])
    assert collection.count() == 2


def test_changed_settings_wipe_and_rebuild(client):
    index_chunks(client, FakeEmbedding(), CHUNKS)
    changed = dict(SETTINGS, chunk_size=500)
    collection = open_collection(client, FakeEmbedding(), changed)
    assert collection.count() == 0
    assert collection.metadata["chunk_size"] == 500


def test_same_settings_keep_data(client):
    index_chunks(client, FakeEmbedding(), CHUNKS)
    collection = open_collection(client, FakeEmbedding(), SETTINGS)
    assert collection.count() == 3