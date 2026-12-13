"""Extract cited text chunks from the supplied PDF and Excel sources."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import TypeAlias
from zipfile import BadZipFile

import pymupdf
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

MetadataValue: TypeAlias = str | int | float | bool

MAX_CHUNK_CHARACTERS = 1400
CHUNK_OVERLAP_CHARACTERS = 200


class DocumentLoadError(RuntimeError):
    """Raised when supplied documents cannot be extracted safely."""


@dataclass(frozen=True, slots=True)
class SourceChunk:
    text: str
    metadata: dict[str, MetadataValue]


@dataclass(frozen=True, slots=True)
class LoadedSources:
    chunks: list[SourceChunk]
    fingerprint: str
    source_names: tuple[str, ...]


def load_source_chunks(source_directory: Path) -> LoadedSources:
    """Load PDFs and the evidence column of Excel workbooks in a directory."""
    if not source_directory.is_dir():
        raise DocumentLoadError(
            f"Source document directory does not exist: {source_directory}."
        )

    paths = sorted(
        path
        for path in source_directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".pdf", ".xlsx"}
    )
    if not paths:
        raise DocumentLoadError(
            f"No PDF or XLSX source documents found in {source_directory}."
        )

    digest = sha256()
    chunks: list[SourceChunk] = []
    for path in paths:
        try:
            file_bytes = path.read_bytes()
        except OSError as exc:
            raise DocumentLoadError(f"Could not read source file '{path.name}'.") from exc

        digest.update(path.name.encode("utf-8"))
        digest.update(file_bytes)
        if path.suffix.lower() == ".pdf":
            chunks.extend(_load_pdf(path.name, file_bytes))
        else:
            chunks.extend(_load_workbook(path.name, file_bytes))

    if not chunks:
        raise DocumentLoadError(
            "The supplied PDFs and workbook contain no extractable source text."
        )

    return LoadedSources(
        chunks=chunks,
        fingerprint=digest.hexdigest(),
        source_names=tuple(sorted({str(chunk.metadata["source"]) for chunk in chunks})),
    )


def _load_pdf(filename: str, file_bytes: bytes) -> list[SourceChunk]:
    try:
        document = pymupdf.open(stream=file_bytes, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise DocumentLoadError(f"Could not extract PDF '{filename}'.") from exc

    standard = _standard_name(filename)
    chunks: list[SourceChunk] = []
    with document:
        for page_number, page in enumerate(document, start=1):
            page_text = page.get_text("text").strip()
            for text in _split_text(page_text):
                chunks.append(
                    SourceChunk(
                        text=text,
                        metadata={
                            "source": filename,
                            "source_type": "standard_pdf",
                            "standard": standard,
                            "page": page_number,
                        },
                    )
                )
    return chunks


def _load_workbook(filename: str, file_bytes: bytes) -> list[SourceChunk]:
    try:
        workbook = load_workbook(
            BytesIO(file_bytes),
            read_only=True,
            data_only=True,
        )
    except (BadZipFile, InvalidFileException, OSError) as exc:
        raise DocumentLoadError(f"Could not extract workbook '{filename}'.") from exc

    chunks: list[SourceChunk] = []
    try:
        for sheet in workbook.worksheets:
            rows = sheet.iter_rows(values_only=True)
            header_row_number: int | None = None
            column_indexes: dict[str, int] = {}

            for row_number, row in enumerate(rows, start=1):
                normalized = [_normalize_header(value) for value in row]
                if "clause / control" in normalized and "required evidences" in normalized:
                    header_row_number = row_number
                    column_indexes = {
                        "objective": _first_index(normalized, "objective"),
                        "clause": _first_index(normalized, "clause / control"),
                        "evidence": _first_index(normalized, "required evidences"),
                    }
                    break

            if header_row_number is None:
                continue

            for row_number, row in enumerate(rows, start=header_row_number + 1):
                objective = _cell_text(row, column_indexes["objective"])
                clause = _cell_text(row, column_indexes["clause"])
                evidence = _cell_text(row, column_indexes["evidence"])
                if not any((objective, clause, evidence)):
                    continue
                if not evidence:
                    continue

                text = (
                    "Audit evidence suggestions from the supplied worksheet "
                    "(not mandatory ISO requirements).\n"
                    f"Objective: {objective or 'Not specified'}\n"
                    f"Clause/control: {clause or 'Not specified'}\n"
                    f"Suggested audit evidence: {evidence}"
                )
                for chunk_text in _split_text(text):
                    chunks.append(
                        SourceChunk(
                            text=chunk_text,
                            metadata={
                                "source": filename,
                                "source_type": "suggested_audit_evidence",
                                "standard": "ISO/IEC 27001:2022",
                                "sheet": sheet.title,
                                "row": row_number,
                            },
                        )
                    )
    finally:
        workbook.close()
    return chunks


def _normalize_header(value: object) -> str:
    return " ".join(str(value or "").strip().lower().split())


def _first_index(values: list[str], target: str) -> int:
    return values.index(target)


def _cell_text(row: tuple[object, ...], index: int) -> str:
    if index >= len(row) or row[index] is None:
        return ""
    return str(row[index]).strip()


def _standard_name(filename: str) -> str:
    normalized = filename.lower().replace(" ", "")
    for standard in ("27001", "27002", "42001"):
        if standard in normalized:
            return f"ISO/IEC {standard}:2022"
    return filename


def _split_text(text: str) -> list[str]:
    normalized = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + MAX_CHUNK_CHARACTERS, len(normalized))
        if end < len(normalized):
            boundary_start = start + int(MAX_CHUNK_CHARACTERS * 0.6)
            boundary = max(
                normalized.rfind("\n", boundary_start, end),
                normalized.rfind(" ", boundary_start, end),
            )
            if boundary > start:
                end = boundary

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(start + 1, end - CHUNK_OVERLAP_CHARACTERS)
    return chunks
