"""Document extraction and page-aware chunking."""

from __future__ import annotations

import hashlib
import re
import zipfile
from dataclasses import dataclass
from io import BytesIO

from docx import Document as WordDocument
from fastapi import HTTPException, UploadFile
from pypdf import PdfReader

SUPPORTED_TYPES = {".pdf", ".docx", ".md", ".markdown"}
WORD_LIMIT_PER_LOGICAL_PAGE = 600
DEFAULT_CHUNK_WORDS = 220
DEFAULT_OVERLAP_WORDS = 40
MAX_DOCX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
MAX_DOCX_PARTS = 2000
MAX_PDF_PAGES = 1000


@dataclass(frozen=True)
class ExtractedPage:
    number: int
    page_type: str
    text: str


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    page_number: int
    page_type: str
    chunk_index: int
    content_hash: str


def content_digest(content: bytes) -> str:
    """Return a stable SHA-256 identity for uploaded bytes."""
    return hashlib.sha256(content).hexdigest()


def _logical_pages(
    text: str, *, word_limit: int = WORD_LIMIT_PER_LOGICAL_PAGE
) -> list[ExtractedPage]:
    words = text.split()
    if not words:
        return []
    return [
        ExtractedPage(
            number=page_number,
            page_type="logical",
            text=" ".join(words[start : start + word_limit]),
        )
        for page_number, start in enumerate(range(0, len(words), word_limit), start=1)
    ]


def extract_pages(filename: str, content: bytes) -> list[ExtractedPage]:
    """Extract physical PDF pages or explicitly logical pages from reflowable formats."""
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix not in SUPPORTED_TYPES:
        raise ValueError("Unsupported file type. Upload PDF, DOCX, or Markdown.")
    if not content:
        raise ValueError("The uploaded file is empty.")

    if suffix == ".pdf":
        try:
            reader = PdfReader(BytesIO(content), strict=True)
        except Exception as exc:
            raise ValueError("The PDF could not be read.") from exc
        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError(f"PDF exceeds the {MAX_PDF_PAGES}-page limit.")
        pages = [
            ExtractedPage(number=index, page_type="physical", text=page.extract_text() or "")
            for index, page in enumerate(reader.pages, start=1)
        ]
    elif suffix == ".docx":
        try:
            with zipfile.ZipFile(BytesIO(content)) as archive:
                entries = archive.infolist()
                if len(entries) > MAX_DOCX_PARTS:
                    raise ValueError("DOCX contains too many internal parts.")
                if sum(entry.file_size for entry in entries) > MAX_DOCX_UNCOMPRESSED_BYTES:
                    raise ValueError("DOCX expands beyond the 50 MB processing limit.")
                if "word/document.xml" not in archive.namelist():
                    raise ValueError("The uploaded DOCX is missing its document body.")
            document = WordDocument(BytesIO(content))
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("The DOCX file could not be read.") from exc
        text = "\n".join(paragraph.text for paragraph in document.paragraphs)
        pages = _logical_pages(text)
    else:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Markdown must be UTF-8 encoded.") from exc
        pages = _logical_pages(text)

    pages = [page for page in pages if page.text.strip()]
    if not pages:
        raise ValueError("No readable text was found in the document.")
    return pages


def chunk_pages(
    pages: list[ExtractedPage],
    *,
    chunk_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[DocumentChunk]:
    """Split pages into overlapping chunks without crossing page boundaries."""
    if chunk_words < 1 or overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("Require chunk_words > overlap_words >= 0.")

    chunks: list[DocumentChunk] = []
    global_index = 0
    step = chunk_words - overlap_words
    for page in pages:
        words = re.findall(r"\S+", page.text)
        for start in range(0, len(words), step):
            part = words[start : start + chunk_words]
            if not part:
                continue
            text = " ".join(part)
            chunks.append(
                DocumentChunk(
                    text=text,
                    page_number=page.number,
                    page_type=page.page_type,
                    chunk_index=global_index,
                    content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                )
            )
            global_index += 1
            if start + chunk_words >= len(words):
                break
    return chunks


async def read_upload(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload with a hard cap, rejecting oversized bodies before processing."""
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive.")
    content = await upload.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail="File exceeds the upload size limit.")
    return content
