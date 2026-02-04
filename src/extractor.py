"""Text extraction from downloaded PDFs.

Strategy (peek-then-process):
  1. Try PyMuPDF (fitz) first — fast, handles most searchable PDFs.
  2. If average chars/page < 100, fall back to Tesseract OCR.
  3. Classify document type via simple heuristics on the first 500 chars.
  4. Count redaction markers and write redaction_stats.
  5. Persist extracted text in document_texts, update documents row.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from src.config import settings
from src import db

logger = logging.getLogger(__name__)

# ── Text extraction backends ──────────────────────────────────────────


def _extract_with_pymupdf(pdf_path: Path) -> tuple[str, int]:
    """Extract text using PyMuPDF.  Returns (full_text, page_count)."""
    import fitz  # PyMuPDF

    pages: list[str] = []
    doc = fitz.open(pdf_path)
    try:
        page_count = len(doc)
        for page in doc:
            pages.append(page.get_text())
    finally:
        doc.close()
    return "\n\n".join(pages), page_count


def _extract_with_ocr(pdf_path: Path) -> tuple[str, int]:
    """Extract text via Tesseract OCR.  Returns (full_text, page_count).

    Requires pytesseract + pdf2image (and poppler on the system PATH).
    """
    import pytesseract
    from pdf2image import convert_from_path

    images = convert_from_path(pdf_path, dpi=300)
    page_count = len(images)
    pages: list[str] = []
    for img in images:
        text = pytesseract.image_to_string(img)
        pages.append(text)
    return "\n\n".join(pages), page_count


# ── Document-type classification ──────────────────────────────────────

_DOC_TYPE_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("email",        re.compile(r"(?i)\bFROM\s*:.*\bTO\s*:.*\bSUBJECT\s*:", re.DOTALL)),
    ("court_filing", re.compile(r"(?i)UNITED\s+STATES\s+DISTRICT\s+COURT|Case\s+No\.")),
    ("fbi_memo",     re.compile(r"(?i)FEDERAL\s+BUREAU\s+OF\s+INVESTIGATION|^\s*FBI\b", re.MULTILINE)),
    ("foia_response", re.compile(r"(?i)Freedom\s+of\s+Information|FOIA")),
    ("grand_jury",   re.compile(r"(?i)GRAND\s+JURY")),
    ("deposition",   re.compile(r"(?i)\bDEPOSITION\b|(?:^|\n)\s*Q\s*[:.].*(?:^|\n)\s*A\s*[:.]", re.DOTALL)),
]


def classify_doc_type(text: str) -> str:
    """Peek at the first 500 characters and return a document type label."""
    peek = text[:500]
    for label, pattern in _DOC_TYPE_RULES:
        if pattern.search(peek):
            return label
    return "other"


# ── Redaction counting ────────────────────────────────────────────────

_REDACTION_PATTERN = re.compile(
    r"(?i)"
    r"DOJ\s+Redaction"
    r"|Redacted"
    r"|\[REDACTED\]"
    r"|\[SEALED\]"
    r"|b\(?[567]\)?(?:\s+redaction)?"   # FOIA exemption codes b5, b6, b7
)


def count_redactions(text: str) -> int:
    """Count redaction markers in the full text."""
    return len(_REDACTION_PATTERN.findall(text))


# ── Single-file extraction ────────────────────────────────────────────


def extract_text_from_file(pdf_path: Path) -> dict:
    """Extract text from one PDF using the peek-then-process pattern.

    Returns a dict with keys:
        text, page_count, is_ocr, method, doc_type,
        redaction_count, redaction_density
    """
    # Step 1: Try PyMuPDF
    text, page_count = _extract_with_pymupdf(pdf_path)
    method = "pymupdf"
    is_ocr = False

    # Step 2: If too little text, try OCR
    avg_chars = len(text.strip()) / max(page_count, 1)
    if avg_chars < 100:
        logger.info(
            "  PyMuPDF returned %.0f avg chars/page for %s — trying OCR",
            avg_chars, pdf_path.name,
        )
        try:
            ocr_text, ocr_pages = _extract_with_ocr(pdf_path)
            # Use OCR result only if it extracted meaningfully more text
            if len(ocr_text.strip()) > len(text.strip()):
                text = ocr_text
                page_count = ocr_pages
                method = "tesseract_ocr"
                is_ocr = True
                logger.info(
                    "  OCR produced %d chars for %s",
                    len(ocr_text), pdf_path.name,
                )
            else:
                logger.info("  OCR did not improve extraction for %s", pdf_path.name)
        except Exception as exc:
            logger.warning("  OCR failed for %s: %s", pdf_path.name, exc)

    # Step 3: Classify
    doc_type = classify_doc_type(text)

    # Step 4: Redactions
    redaction_count = count_redactions(text)
    redaction_density = redaction_count / max(page_count, 1)

    return {
        "text": text,
        "page_count": page_count,
        "is_ocr": is_ocr,
        "method": method,
        "doc_type": doc_type,
        "redaction_count": redaction_count,
        "redaction_density": round(redaction_density, 4),
    }


# ── Batch extraction ─────────────────────────────────────────────────


def extract_all(limit: int = 5000) -> int:
    """Extract text from all downloaded PDFs.

    Queries for status='downloaded', processes each file, writes results
    to document_texts and redaction_stats, and flips status to 'extracted'.

    Returns the number of successfully extracted documents.
    """
    download_dir = Path(settings.download_dir).resolve()
    docs = db.get_documents_by_status("downloaded", limit=limit)
    total = len(docs)
    logger.info("Found %d documents to extract", total)
    if total == 0:
        return 0

    succeeded = 0
    failed = 0

    for idx, doc in enumerate(docs, 1):
        doc_id = doc["id"]
        filename = doc["filename"]
        section = doc.get("section", "other")
        pdf_path = download_dir / section / filename

        logger.info(
            "Extracting %d/%d  (ok %d, fail %d)  |  %s",
            idx, total, succeeded, failed, filename,
        )

        # ── file exists? ──────────────────────────────────────────
        if not pdf_path.exists():
            msg = f"file not found: {pdf_path}"
            logger.warning("  %s", msg)
            db.update_document(doc_id, {
                "status": "failed",
                "error_message": msg,
            })
            failed += 1
            continue

        # ── extract ───────────────────────────────────────────────
        try:
            result = extract_text_from_file(pdf_path)
        except Exception as exc:
            msg = f"extraction error: {exc}"
            logger.error("  %s  (%s)", msg, filename)
            db.update_document(doc_id, {
                "status": "failed",
                "error_message": msg[:500],
            })
            failed += 1
            continue

        # ── persist text ──────────────────────────────────────────
        try:
            db.insert_document_text(
                document_id=doc_id,
                full_text=result["text"],
                extraction_method=result["method"],
            )
        except Exception as exc:
            msg = f"failed to insert text: {exc}"
            logger.error("  %s  (%s)", msg, filename)
            db.update_document(doc_id, {
                "status": "failed",
                "error_message": msg[:500],
            })
            failed += 1
            continue

        # ── persist redaction stats ───────────────────────────────
        if result["redaction_count"] > 0:
            try:
                db.insert_redaction_stats(
                    document_id=doc_id,
                    count=result["redaction_count"],
                    density=result["redaction_density"],
                )
            except Exception as exc:
                # Non-fatal — log but don't fail the document
                logger.warning(
                    "  Could not write redaction stats for %s: %s",
                    filename, exc,
                )

        # ── update document row ───────────────────────────────────
        now = datetime.now(timezone.utc).isoformat()
        db.update_document(doc_id, {
            "status": "extracted",
            "page_count": result["page_count"],
            "text_length": len(result["text"]),
            "doc_type": result["doc_type"],
            "is_ocr": result["is_ocr"],
            "extracted_at": now,
        })

        logger.info(
            "  OK: %d chars, %d pages, type=%s, ocr=%s, redactions=%d",
            len(result["text"]),
            result["page_count"],
            result["doc_type"],
            result["is_ocr"],
            result["redaction_count"],
        )
        succeeded += 1

    logger.info(
        "Extraction complete -- %d/%d succeeded, %d failed",
        succeeded, total, failed,
    )
    return succeeded
