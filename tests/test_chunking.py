import pytest
from rag.chunking import TextChunker
from rag.utils import Document


def test_basic_chunking():
    chunker = TextChunker(max_chars=100, overlap=20)
    text = "A" * 50 + "\n\n" + "B" * 50 + "\n\n" + "C" * 50
    doc = Document(doc_id="test.txt", text=text, metadata={})

    chunks = chunker.chunk_document(doc)

    assert len(chunks) > 0
    for chunk in chunks:
        assert len(chunk.text) <= 100
        assert chunk.doc_id == "test.txt"
        assert chunk.chunk_id.startswith("chunk_")


def test_overlap_correctness():
    chunker = TextChunker(max_chars=100, overlap=20)
    text = "A" * 200

    doc = Document(doc_id="test.txt", text=text, metadata={})
    chunks = chunker.chunk_document(doc)

    assert len(chunks) >= 2

    for i in range(len(chunks) - 1):
        current_chunk = chunks[i]
        next_chunk = chunks[i + 1]

        overlap_text = current_chunk.text[-20:]
        next_start = next_chunk.text[:20]

        assert overlap_text == next_start or len(next_chunk.text) < 20


def test_small_text():
    chunker = TextChunker(max_chars=1000, overlap=100)
    text = "Short text"
    doc = Document(doc_id="test.txt", text=text, metadata={})

    chunks = chunker.chunk_document(doc)

    assert len(chunks) == 1
    assert chunks[0].text == text


def test_empty_text():
    chunker = TextChunker(max_chars=1000, overlap=100)
    doc = Document(doc_id="test.txt", text="", metadata={})

    chunks = chunker.chunk_document(doc)

    assert len(chunks) == 0


def test_chunk_positions():
    chunker = TextChunker(max_chars=50, overlap=10)
    text = "A" * 100
    doc = Document(doc_id="test.txt", text=text, metadata={})

    chunks = chunker.chunk_document(doc)

    for i, chunk in enumerate(chunks):
        assert chunk.end_char > chunk.start_char
        assert chunk.end_char - chunk.start_char == len(chunk.text)


def test_paragraph_boundaries():
    chunker = TextChunker(max_chars=100, overlap=20)
    text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
    doc = Document(doc_id="test.txt", text=text, metadata={})

    chunks = chunker.chunk_document(doc)

    assert len(chunks) >= 1
    for chunk in chunks:
        assert len(chunk.text) <= 100
