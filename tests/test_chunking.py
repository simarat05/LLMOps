import pytest
from pypdf import PdfWriter

from rag.chunking import chunk_paper, make_chunks, split_text

TEXT = " ".join(f"word{i}" for i in range(500))


def test_chunks_respect_size_and_keep_whole_words():
    words = set(TEXT.split())
    for piece in split_text(TEXT, size=100, overlap=20):
        assert len(piece) <= 100
        assert set(piece.split()) <= words


def test_no_word_is_lost():
    seen = set()
    for piece in split_text(TEXT, size=100, overlap=20):
        seen.update(piece.split())
    assert seen == set(TEXT.split())


def test_neighbouring_chunks_overlap():
    first, second = split_text(TEXT, size=100, overlap=20)[:2]
    assert second.split()[0] in first.split()


def test_bad_overlap_is_rejected():
    with pytest.raises(ValueError):
        split_text(TEXT, size=100, overlap=100)


def test_chunk_ids_are_stable_and_unique():
    first = make_chunks("ragas", 3, TEXT)
    second = make_chunks("ragas", 3, TEXT)
    assert first == second
    ids = [chunk["chunk_id"] for chunk in first]
    assert len(ids) == len(set(ids))
    assert ids[0] == "ragas-p003-c00"


def test_unknown_paper_is_rejected():
    with pytest.raises(ValueError):
        make_chunks("made_up_paper", 1, TEXT)


def test_page_without_text_is_reported(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    path = tmp_path / "ares.pdf"
    writer.write(path)
    assert chunk_paper(path) == ([], [1])