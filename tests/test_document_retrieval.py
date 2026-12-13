"""Tests for source extraction and Chroma retrieval."""

import tempfile
import unittest
from pathlib import Path
from typing import Protocol

import numpy as np
import pymupdf
import chromadb
from openpyxl import Workbook

from backend.rag.document_loader import load_source_chunks
from backend.rag.retriever import create_source_retriever


class EmbeddingResult(Protocol):
    def tolist(self) -> list[list[float]]: ...


class FakeEncoder:
    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> EmbeddingResult:
        vectors = []
        for sentence in sentences:
            lowered = sentence.lower()
            vectors.append(
                [
                    float("access" in lowered),
                    float("risk" in lowered),
                    1.0,
                ]
            )
        return np.asarray(vectors, dtype=np.float32)


def create_pdf(path: Path, text: str) -> None:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    document.save(path)
    document.close()


def create_evidence_workbook(path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Evidence"
    sheet.append(["ISO 27001 Stage 1", "Audit finding sheet"])
    sheet.append(
        [
            "Objective",
            "Clause / Control",
            "Control/Clause Requirement",
            "Required evidences",
            "Finding#",
            "Clause / Control",
            "Control/Clause Requirement",
            "Details of Non-Conformities",
            "Observation Category",
        ]
    )
    sheet.append(
        [
            "Access control",
            "ISO 27001:2022 Clause 5.15",
            "Requirement copied into spreadsheet",
            "Review access control records",
            "Sample finding",
            "Clause 5.15",
            "Do not index this requirement column",
            "SAMPLE_FINDING_MUST_NOT_BE_INDEXED",
            "Major Non-Conformity",
        ]
    )
    workbook.save(path)


class SourceLoaderTests(unittest.TestCase):
    def test_extracts_pdf_pages_and_only_spreadsheet_evidence_column(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            source_directory = Path(temporary_directory)
            create_pdf(source_directory / "ISO IEC 27001-2022.pdf", "Clause 4.1 content")
            create_evidence_workbook(source_directory / "Evidence.xlsx")

            loaded = load_source_chunks(source_directory)

        pdf_chunk = next(
            chunk for chunk in loaded.chunks if chunk.metadata["source_type"] == "standard_pdf"
        )
        evidence_chunk = next(
            chunk
            for chunk in loaded.chunks
            if chunk.metadata["source_type"] == "suggested_audit_evidence"
        )
        self.assertEqual(pdf_chunk.metadata["page"], 1)
        self.assertEqual(pdf_chunk.metadata["standard"], "ISO/IEC 27001:2022")
        self.assertEqual(evidence_chunk.metadata["sheet"], "Evidence")
        self.assertEqual(evidence_chunk.metadata["row"], 3)
        self.assertIn("Review access control records", evidence_chunk.text)
        self.assertNotIn("Requirement copied into spreadsheet", evidence_chunk.text)
        self.assertNotIn("SAMPLE_FINDING_MUST_NOT_BE_INDEXED", evidence_chunk.text)

    def test_chroma_returns_citations_for_retrieved_passages(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_directory = root / "sources"
            vector_directory = root / "vectors"
            source_directory.mkdir()
            create_pdf(source_directory / "ISO IEC 27001.pdf", "Access control review")

            client = chromadb.EphemeralClient()
            try:
                retriever = create_source_retriever(
                    source_directory,
                    vector_directory,
                    encoder=FakeEncoder(),
                    model_name="test-embedding-model",
                    client=client,
                )
                results = retriever.search("access control")
            finally:
                client.close()

        self.assertEqual(len(retriever.source_names), 1)
        self.assertTrue(results)
        self.assertEqual(results[0].page, 1)
        self.assertEqual(results[0].standard, "ISO/IEC 27001:2022")
        self.assertIn("PDF page 1", results[0].citation)


if __name__ == "__main__":
    unittest.main()
