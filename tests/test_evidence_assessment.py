"""Tests for uploaded evidence extraction and Gemini assessment prompts."""

import unittest
from unittest.mock import MagicMock, patch

from openpyxl import Workbook
from docx import Document

from backend.config import Settings
from backend.rag.retriever import RetrievedSource
from backend.services.evidence_service import (
    EvidenceExtractionError,
    extract_evidence,
    find_target_clause,
)
from backend.services.gemini_service import (
    generate_evidence_assessment,
    generate_document_answer,
)


SOURCE = RetrievedSource(
    text="Top management shall demonstrate leadership and commitment.",
    source="ISO IEC 27001-2022 1.pdf",
    source_type="standard_pdf",
    standard="ISO/IEC 27001:2022",
    page=13,
)


class EvidenceExtractionTests(unittest.TestCase):
    def test_find_target_clause_and_annex_control(self) -> None:
        self.assertEqual(find_target_clause("Does this meet Clause 5.1?"), "Clause 5.1")
        self.assertEqual(
            find_target_clause("Check Annex A.5.15 against this evidence"),
            "Annex A.5.15",
        )
        self.assertEqual(find_target_clause("Assess this evidence"), "")

    def test_extract_text_evidence(self) -> None:
        extracted = extract_evidence(
            "policy.txt",
            b"Policy approved by top management.",
        )
        self.assertEqual(extracted.filename, "policy.txt")
        self.assertIn("top management", extracted.text)

    def test_extract_docx_evidence(self) -> None:
        document = Document()
        document.add_paragraph("The leadership review is documented.")
        from io import BytesIO

        buffer = BytesIO()
        document.save(buffer)

        extracted = extract_evidence("leadership.docx", buffer.getvalue())

        self.assertIn("leadership review", extracted.text)

    def test_extract_xlsx_evidence_includes_sheet_names(self) -> None:
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Management Review"
        sheet.append(["Evidence", "Minutes of management review"])
        from io import BytesIO

        buffer = BytesIO()
        workbook.save(buffer)

        extracted = extract_evidence("review.xlsx", buffer.getvalue())

        self.assertIn("Management Review", extracted.text)
        self.assertIn("Minutes of management review", extracted.text)

    def test_reject_empty_evidence(self) -> None:
        with self.assertRaises(EvidenceExtractionError):
            extract_evidence("empty.txt", b"")


class EvidenceAssessmentTests(unittest.TestCase):
    @patch("backend.services.gemini_service.get_settings")
    @patch("backend.services.gemini_service.genai.Client")
    def test_generic_document_answer_uses_upload_without_clause(
        self,
        client_factory: MagicMock,
        get_settings: MagicMock,
    ) -> None:
        get_settings.return_value = Settings(
            app_name="test",
            app_env="test",
            log_level="INFO",
            gemini_api_key="test-key",
            gemini_model="gemini-test",
        )
        client = client_factory.return_value
        client.models.generate_content.return_value.text = (
            "The document indicates a risk assessment process."
        )

        answer = generate_document_answer(
            question="Bahi ye document kya indicate karta hai?",
            evidence="[Demo.pdf] [Evidence PDF page 1] A risk assessment is performed.",
            evidence_filename="Demo.pdf",
        )

        self.assertIn("risk assessment", answer)
        prompt = client.models.generate_content.call_args.kwargs["contents"][0]
        self.assertIn("Bahi ye document", prompt)
        self.assertIn("Demo.pdf", prompt)
        self.assertIn("Evidence PDF page 1", prompt)

    @patch("backend.services.gemini_service.get_settings")
    @patch("backend.services.gemini_service.genai.Client")
    def test_assessment_prompt_contains_clause_evidence_and_sources(
        self,
        client_factory: MagicMock,
        get_settings: MagicMock,
    ) -> None:
        get_settings.return_value = Settings(
            app_name="test",
            app_env="test",
            log_level="INFO",
            gemini_api_key="test-key",
            gemini_model="gemini-test",
        )
        client = client_factory.return_value
        client.models.generate_content.return_value.text = (
            "Status: PARTIALLY MET\nThis is a preliminary AI assessment."
        )

        answer = generate_evidence_assessment(
            clause="Clause 5.1",
            evidence="Minutes show management attended the review.",
            evidence_filename="minutes.pdf",
            sources=[SOURCE],
        )

        self.assertIn("PARTIALLY MET", answer)
        prompt = client.models.generate_content.call_args.kwargs["contents"][0]
        self.assertIn("Clause 5.1", prompt)
        self.assertIn("minutes.pdf", prompt)
        self.assertIn(SOURCE.citation, prompt)
        self.assertIn("not certification", prompt)


if __name__ == "__main__":
    unittest.main()
