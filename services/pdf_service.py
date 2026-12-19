from __future__ import annotations

import io
import re
import uuid
from typing import Any

from pypdf import PdfReader

from services.session_store import DocumentRecord

try:
    import fitz  # PyMuPDF (optional)
except ImportError:  # pragma: no cover - optional dependency
    fitz = None

try:
    import pytesseract  # optional OCR
    from PIL import Image
except ImportError:  # pragma: no cover - optional dependency
    pytesseract = None
    Image = None


def get_ocr_capabilities(tesseract_cmd: str = "") -> dict[str, Any]:
    """Report available PDF and OCR capabilities in the current environment."""
    if pytesseract and tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    tesseract_available = False
    if pytesseract is not None:
        try:
            pytesseract.get_tesseract_version()
            tesseract_available = True
        except Exception:
            tesseract_available = False

    return {
        "pypdf": True,
        "pymupdf": fitz is not None,
        "pillow": Image is not None,
        "tesseract_ocr": tesseract_available,
    }


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_pages(
    doc_id: str,
    filename: str,
    pages: list[dict[str, Any]],
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[dict[str, Any]]:
    """Split extracted PDF pages into overlapping chunks while preserving page references."""
    chunks: list[dict[str, Any]] = []
    step = max(chunk_size - chunk_overlap, 100)

    for page in pages:
        text = page.get("text", "").strip()
        page_num = page.get("page_num", 1)
        if not text:
            continue

        start = 0
        chunk_idx = 0
        while start < len(text):
            end = start + chunk_size
            if end < len(text):
                # Prefer breaking near sentence or whitespace boundary
                boundary = max(
                    text.rfind(". ", start + int(chunk_size * 0.6), end),
                    text.rfind("\n", start + int(chunk_size * 0.6), end),
                    text.rfind(" ", start + int(chunk_size * 0.6), end),
                )
                if boundary > start:
                    end = boundary + 1

            piece = text[start:end].strip()
            if piece:
                chunks.append(
                    {
                        "chunk_id": f"{doc_id}_p{page_num}_{chunk_idx}",
                        "doc_id": doc_id,
                        "filename": filename,
                        "page_num": page_num,
                        "text": piece,
                        "embedding": None,
                    }
                )
                chunk_idx += 1

            if end >= len(text):
                break
            start = max(end - chunk_overlap, start + step)

    return chunks


def extract_pdf_document(
    file_bytes: bytes,
    filename: str,
    use_ocr: bool = False,
    tesseract_cmd: str = "",
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> DocumentRecord:
    """
    Extract text page-by-page from a PDF using pypdf (or PyMuPDF if available),
    with optional OCR fallback for scanned pages when Tesseract is available.
    """
    doc_id = uuid.uuid4().hex[:12]
    pages: list[dict[str, Any]] = []
    extraction_method = "pypdf"

    if fitz is not None:
        extraction_method = "pymupdf"
        pdf_doc = fitz.open(stream=file_bytes, filetype="pdf")
        try:
            for idx, page in enumerate(pdf_doc, start=1):
                txt = _clean_text(page.get_text("text") or "")
                if not txt and use_ocr:
                    txt = _ocr_pymupdf_page(page, tesseract_cmd)
                    if txt:
                        extraction_method = "pymupdf+ocr"
                pages.append({"page_num": idx, "text": txt})
        finally:
            pdf_doc.close()
    else:
        reader = PdfReader(io.BytesIO(file_bytes))
        for idx, page in enumerate(reader.pages, start=1):
            txt = _clean_text(page.extract_text() or "")
            if not txt and use_ocr:
                txt = _ocr_pypdf_page(page, tesseract_cmd)
                if txt:
                    extraction_method = "pypdf+ocr"
            pages.append({"page_num": idx, "text": txt})

    chunks = chunk_pages(
        doc_id=doc_id,
        filename=filename,
        pages=pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    return DocumentRecord(
        doc_id=doc_id,
        filename=filename,
        page_count=len(pages),
        extraction_method=extraction_method,
        pages=pages,
        chunks=chunks,
    )


def extract_text_from_image_bytes(
    image_bytes: bytes, tesseract_cmd: str = ""
) -> tuple[str, str]:
    """
    Extract text from an uploaded image (e.g., handwritten notes or scanned page)
    using Tesseract OCR when installed.
    Returns (extracted_text, engine_status).
    """
    caps = get_ocr_capabilities(tesseract_cmd)
    if not caps["pillow"] or not caps["tesseract_ocr"]:
        return "", "tesseract_unavailable"

    img = Image.open(io.BytesIO(image_bytes))
    text = pytesseract.image_to_string(img)
    return _clean_text(text), "tesseract"


def _ocr_pymupdf_page(page: Any, tesseract_cmd: str = "") -> str:
    caps = get_ocr_capabilities(tesseract_cmd)
    if not (caps["pillow"] and caps["tesseract_ocr"]):
        return ""
    pix = page.get_pixmap(dpi=200)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return _clean_text(pytesseract.image_to_string(img))


def _ocr_pypdf_page(page: Any, tesseract_cmd: str = "") -> str:
    caps = get_ocr_capabilities(tesseract_cmd)
    if not (caps["pillow"] and caps["tesseract_ocr"]):
        return ""
    texts: list[str] = []
    for image_file in getattr(page, "images", []):
        try:
            img = Image.open(io.BytesIO(image_file.data))
            extracted = _clean_text(pytesseract.image_to_string(img))
            if extracted:
                texts.append(extracted)
        except Exception:
            continue
    return "\n".join(texts)
