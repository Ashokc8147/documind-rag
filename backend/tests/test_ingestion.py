from io import BytesIO

import pytest
from docx import Document as WordDocument

import app.ingestion as ingestion
from app.ingestion import (
    ExtractedPage,
    chunk_pages,
    content_digest,
    extract_pages,
)


def make_docx(paragraphs: list[str]) -> bytes:
    document = WordDocument()
    for text in paragraphs:
        document.add_paragraph(text)
    output = BytesIO()
    document.save(output)
    return output.getvalue()


def test_markdown_extraction_uses_logical_pages_and_stable_digest() -> None:
    content = b"# Notes\nReadable content."

    pages = extract_pages("notes.md", content)

    assert pages == [ExtractedPage(1, "logical", "# Notes Readable content.")]
    assert content_digest(content) == content_digest(content)


def test_docx_uses_logical_page_when_format_has_no_physical_pagination() -> None:
    pages = extract_pages("notes.docx", make_docx(["First paragraph.", "Second paragraph."]))

    assert pages == [ExtractedPage(1, "logical", "First paragraph. Second paragraph.")]


def test_pdf_page_numbers_are_physical_and_chunks_do_not_cross_pages() -> None:
    pages = [
        ExtractedPage(1, "physical", "one two three four"),
        ExtractedPage(2, "physical", "five six seven"),
    ]

    chunks = chunk_pages(pages, chunk_words=3, overlap_words=1)

    assert [(chunk.page_number, chunk.page_type) for chunk in chunks] == [
        (1, "physical"),
        (1, "physical"),
        (2, "physical"),
    ]
    assert chunks[0].text == "one two three"
    assert chunks[1].text == "three four"


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("report.txt", b"not supported", "Unsupported file type"),
        ("empty.md", b"", "uploaded file is empty"),
        ("binary.md", b"\xff", "UTF-8"),
    ],
)
def test_invalid_documents_are_rejected(filename: str, content: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        extract_pages(filename, content)


def test_chunk_parameters_are_validated() -> None:
    with pytest.raises(ValueError, match="chunk_words"):
        chunk_pages([ExtractedPage(1, "logical", "some words")], chunk_words=3, overlap_words=3)


def test_docx_expansion_limit_is_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ingestion, "MAX_DOCX_UNCOMPRESSED_BYTES", 10)

    with pytest.raises(ValueError, match="expands beyond"):
        extract_pages("notes.docx", make_docx(["A regular paragraph."]))
