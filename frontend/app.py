"""Streamlit application entry point."""

import os
import sys
from pathlib import Path

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from backend.config import get_settings
from backend.rag.document_loader import DocumentLoadError
from backend.rag.retriever import (
    DocumentIndexError,
    SourceRetriever,
    create_source_retriever,
)
from backend.services.gemini_service import (
    ChatMessage,
    GeminiServiceError,
    generate_response,
    generate_evidence_assessment,
    generate_document_answer,
)
from backend.services.evidence_service import (
    EvidenceExtractionError,
    extract_evidence,
    find_target_clause,
)

st.set_page_config(page_title="ISO Knowledge Assistant")


def load_hosted_secrets() -> None:
    """Expose Streamlit Cloud secrets through the existing env configuration."""
    try:
        secrets = st.secrets
        for name in ("GEMINI_API_KEY", "GEMINI_MODEL", "APP_ENV", "LOG_LEVEL"):
            if name in secrets and name not in os.environ:
                os.environ[name] = str(secrets[name])
    except StreamlitSecretNotFoundError:
        return


load_hosted_secrets()
settings = get_settings()
if not settings.gemini_api_key:
    st.error(
        "Gemini API key is missing. Add GEMINI_API_KEY to your local .env file "
        "or to the app's Streamlit Cloud Secrets."
    )
    st.stop()


@st.cache_resource
def get_source_retriever() -> SourceRetriever:
    return create_source_retriever()


try:
    with st.spinner("Preparing the local source index..."):
        retriever = get_source_retriever()
except (DocumentIndexError, DocumentLoadError, OSError) as exc:
    st.error(f"Could not prepare the source index: {exc}")
    st.stop()

st.caption(f"Indexed {len(retriever.source_names)} supplied source documents.")

with st.sidebar:
    st.markdown("## ISO Knowledge")
    st.caption("Cybersecurity investigation assistant")

    def clear_conversation() -> None:
        st.session_state.chat_history = []

    st.button(
        "New conversation",
        icon=":material/add:",
        type="primary",
        width="stretch",
        on_click=clear_conversation,
    )

    st.divider()
    st.markdown("**Local sources**")
    for source_name in retriever.source_names:
        st.caption(source_name)

    st.divider()
    st.caption("ISO evidence is source-grounded.")
    st.caption("Suggested audit evidence is not mandatory ISO text.")

chat_tab, evidence_tab = st.tabs(["ISO question", "Evidence assessment"])

with chat_tab:
    history: list[ChatMessage] = st.session_state.setdefault("chat_history", [])
    header = st.container(
        horizontal=True,
        wrap=True,
        vertical_alignment="center",
    )
    with header:
        st.markdown("### ISO Knowledge Assistant")
        st.badge("Grounded chat", icon=":material/verified:")

    chat_container = st.container(
        height="stretch",
        border=True,
        autoscroll=True,
    )

    with st.bottom:
        submitted_prompt = st.chat_input(
            "Ask a question or attach evidence",
            key="iso_chat_input",
            submit_mode="disable",
            accept_file="multiple",
            file_type=["pdf", "docx", "xlsx", "txt", "md", "csv"],
            max_upload_size=20,
        )
    prompt = submitted_prompt
    pending_prompt = st.session_state.pop("pending_chat_prompt", None)
    if pending_prompt:
        prompt = pending_prompt

    with chat_container:
        if not history:
            st.markdown("#### How can I help you investigate?")
            st.caption("Ask about ISO requirements or attach evidence.")
            suggestions = st.pills(
                "Suggested questions",
                [
                    "What does Clause 5.1 require?",
                    "Show suggested evidence for Clause 4.1",
                    "What is indicated by my attached document?",
                ],
                selection_mode="single",
                key="chat_suggestions",
                label_visibility="collapsed",
            )
            if suggestions:
                st.session_state.pending_chat_prompt = suggestions
                st.rerun()
        else:
            for message in history:
                display_role = "assistant" if message["role"] == "model" else "user"
                with st.chat_message(display_role):
                    st.markdown(message["text"])
                    if display_role == "assistant" and message.get("citations"):
                        with st.expander("Sources"):
                            for citation in message["citations"]:
                                st.markdown(f"- {citation}")

    if prompt:
        prompt_text = prompt if isinstance(prompt, str) else prompt.text
        attached_files = [] if isinstance(prompt, str) else list(prompt.files)
        display_text = prompt_text or "Please assess the attached evidence."

        history.append({"role": "user", "text": display_text})
        with st.spinner("Gemini is thinking..."):
            try:
                if attached_files:
                    clause = find_target_clause(prompt_text)
                    evidence_parts: list[str] = []
                    evidence_names: list[str] = []
                    for attached_file in attached_files:
                        evidence = extract_evidence(
                            attached_file.name,
                            attached_file.getvalue(),
                        )
                        evidence_names.append(evidence.filename)
                        evidence_parts.append(
                            f"[{evidence.filename}]\n{evidence.text}"
                        )
                    combined_evidence = "\n\n".join(evidence_parts)
                    evidence_filename = ", ".join(evidence_names)
                    uploaded_citations = [
                        f"{filename} (uploaded document)"
                        for filename in evidence_names
                    ]

                    if clause:
                        sources = retriever.search(
                            f"ISO 27001 {clause} requirement",
                            limit=8,
                        )
                        answer = generate_evidence_assessment(
                            clause=clause,
                            evidence=combined_evidence,
                            evidence_filename=evidence_filename,
                            sources=sources,
                        )
                    else:
                        sources = []
                        answer = generate_document_answer(
                            question=prompt_text,
                            evidence=combined_evidence,
                            evidence_filename=evidence_filename,
                        )
                    chat_citations = [
                        *[source.citation for source in sources],
                        *uploaded_citations,
                    ]
                else:
                    sources = retriever.search(prompt_text)
                    answer = generate_response(history, sources)
                    chat_citations = [source.citation for source in sources]
            except GeminiServiceError as exc:
                answer = str(exc)
                chat_citations = []
            except EvidenceExtractionError as exc:
                answer = str(exc)
                chat_citations = []

        history.append(
            {
                "role": "model",
                "text": answer,
                "citations": chat_citations,
            }
        )
        st.rerun()

with evidence_tab:
    st.subheader("Compare evidence with a clause or control")
    clause = st.text_input(
        "Clause or control",
        placeholder="Example: Clause 5.1 or Annex A.5.15",
        key="evidence_clause",
    )
    uploaded_evidence = st.file_uploader(
        "Upload evidence",
        type=["pdf", "docx", "xlsx", "txt", "md", "csv"],
        help="The file is used once for this assessment and is not added to the ISO source index.",
        key="uploaded_evidence",
    )

    assess = st.button(
        "Assess evidence",
        icon=":material/compare_arrows:",
        type="primary",
        key="assess_evidence",
    )
    if assess:
        if not clause.strip():
            st.warning("Enter the ISO clause or control to assess.")
        elif uploaded_evidence is None:
            st.warning("Upload an evidence file first.")
        else:
            try:
                evidence = extract_evidence(
                    uploaded_evidence.name,
                    uploaded_evidence.getvalue(),
                )
            except EvidenceExtractionError as exc:
                st.error(str(exc))
            else:
                sources = retriever.search(
                    f"ISO 27001 {clause.strip()} requirement",
                    limit=8,
                )
                if not sources:
                    st.error(
                        "No indexed requirement sources were found for this clause."
                    )
                else:
                    with st.spinner("Comparing evidence with indexed requirements..."):
                        try:
                            assessment = generate_evidence_assessment(
                                clause=clause.strip(),
                                evidence=evidence.text,
                                evidence_filename=evidence.filename,
                                sources=sources,
                            )
                        except GeminiServiceError as exc:
                            st.error(str(exc))
                        else:
                            st.markdown(assessment)
                            with st.expander("Requirement sources used"):
                                for source in sources:
                                    st.markdown(f"- {source.citation}")
