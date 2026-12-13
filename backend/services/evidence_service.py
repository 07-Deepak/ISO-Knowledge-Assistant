"""Upload extraction and clause-evidence comparison helpers."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re

import pymupdf
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException


MAX_EVIDENCE_CHARACTERS = 50000


def find_target_clause(text: str) -> str:
    """Extract a standard clause or Annex A control reference from chat text."""
    clause_match = re.search(
        r"(?:clause\s*([0-9]+(?:\.[0-9]+)*)"
        r"|annex\s*a\.?\s*([0-9]+(?:\.[0-9]+)*))",
        text,
        flags=re.IGNORECASE,
    )
    if not clause_match:
        return ""
    if clause_match.group(1):
        return f"Clause {clause_match.group(1)}"
    return f"Annex A.{clause_match.group(2)}"


class EvidenceExtractionError(RuntimeError):
    """Raised when an uploaded evidence file cannot be extracted."""


@dataclass(frozen=True, slots=True)
class ExtractedEvidence:
    filename: str
    text: str


def extract_evidence(filename: str, file_bytes: bytes) -> ExtractedEvidence:
    """Extract evidence text from a supported uploaded file."""
    suffix = Path(filename).suffix.lower()
    if not file_bytes:
        raise EvidenceExtractionError("The uploaded evidence file is empty.")

    try:
        if suffix == ".pdf":
            text = _extract_pdf(file_bytes)
        elif suffix == ".xlsx":
            text = _extract_workbook(file_bytes)
        elif suffix in {".txt", ".md", ".csv"}:
            text = file_bytes.decode("utf-8-sig", errors="replace")
        elif suffix == ".docx":
            text = _extract_docx(file_bytes)
        else:
            raise EvidenceExtractionError(
                "Unsupported evidence format. Upload PDF, DOCX, XLSX, TXT, MD, or CSV."
            )
    except EvidenceExtractionError:
        raise
    except (InvalidFileException, OSError, RuntimeError) as exc:
        raise EvidenceExtractionError(
            f"Could not read the uploaded evidence file '{filename}'."
        ) from exc

    text = " ".join(text.replace("\r", "\n").split())
    if not text:
        raise EvidenceExtractionError(
            "No readable text was found in the uploaded evidence."
        )
    if len(text) > MAX_EVIDENCE_CHARACTERS:
        text = text[:MAX_EVIDENCE_CHARACTERS] + "\n[Text truncated]"
    return ExtractedEvidence(filename=filename, text=text)


def _extract_pdf(file_bytes: bytes) -> str:
    document = pymupdf.open(stream=file_bytes, filetype="pdf")
    chunks: list[str] = []
    with document:
        for page_number, page in enumerate(document, start=1):
            page_text = page.get_text("text").strip()
            if page_text:
                chunks.append(f"[Evidence PDF page {page_number}]\n{page_text}")
    return "\n\n".join(chunks)


def _extract_workbook(file_bytes: bytes) -> str:
    workbook = load_workbook(BytesIO(file_bytes), read_only=True, data_only=True)
    chunks: list[str] = []
    try:
        for sheet in workbook.worksheets:
            sheet_chunks: list[str] = []
            for row_number, row in enumerate(
                sheet.iter_rows(values_only=True),
                start=1,
            ):
                values = [str(value).strip() for value in row if value is not None]
                if values:
                    sheet_chunks.append(f"Row {row_number}: {' | '.join(values)}")
            if sheet_chunks:
                chunks.append(
                    f"[Evidence sheet: {sheet.title}]\n" + "\n".join(sheet_chunks)
                )
    finally:
        workbook.close()
    return "\n\n".join(chunks)


def _extract_docx(file_bytes: bytes) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise EvidenceExtractionError(
            "DOCX support is not available. Upload PDF, TXT, MD, CSV, or XLSX."
        ) from exc

    document = Document(BytesIO(file_bytes))
    paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            paragraphs.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(text for text in paragraphs if text)
