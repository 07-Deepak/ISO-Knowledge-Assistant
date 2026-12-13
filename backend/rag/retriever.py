"""Persistent ChromaDB indexing and Sentence Transformers retrieval."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import chromadb
from chromadb.api import ClientAPI
import re

from backend.rag.document_loader import LoadedSources, SourceChunk, load_source_chunks

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIRECTORY = PROJECT_ROOT / "iso_documents"
VECTOR_DIRECTORY = PROJECT_ROOT / "vector_store"
COLLECTION_NAME = "iso_source_documents"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 64


class DocumentIndexError(RuntimeError):
    """Raised when the source documents cannot be indexed or searched."""


class TextEncoder(Protocol):
    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> "EncodedVectors": ...


class EncodedVectors(Protocol):
    def tolist(self) -> list[list[float]]: ...


@dataclass(frozen=True, slots=True)
class RetrievedSource:
    text: str
    source: str
    source_type: str
    standard: str
    page: int | None = None
    sheet: str | None = None
    row: int | None = None

    @property
    def citation(self) -> str:
        if self.source_type == "suggested_audit_evidence":
            return (
                f"{self.source}, sheet '{self.sheet}', row {self.row} "
                "(suggested audit evidence)"
            )
        return f"{self.source} ({self.standard}), PDF page {self.page}"


class SourceRetriever:
    def __init__(
        self,
        collection: chromadb.Collection,
        encoder: TextEncoder,
        source_names: tuple[str, ...],
    ) -> None:
        self._collection = collection
        self._encoder = encoder
        self.source_names = source_names

    def search(self, query: str, limit: int = 6) -> list[RetrievedSource]:
        """Return the closest cited source passages for a user question."""
        query = query.strip()
        if not query:
            return []

        result_count = min(max(limit * 5, 20), self._collection.count())
        if result_count == 0:
            return []

        query_embedding = self._encode([query])[0]
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=result_count,
            include=["documents", "metadatas", "distances"],
        )
        documents = result["documents"]
        metadatas = result["metadatas"]
        if not documents or not documents[0] or not metadatas or not metadatas[0]:
            return []

        retrieved: list[RetrievedSource] = []
        seen: dict[str, int] = {}
        for text, metadata in zip(documents[0], metadatas[0]):
            if not text or not metadata:
                continue
            source = _retrieved_source(text, metadata)
            existing_index = seen.get(source.citation)
            if existing_index is None:
                seen[source.citation] = len(retrieved)
                retrieved.append(source)
            else:
                prior = retrieved[existing_index]
                retrieved[existing_index] = RetrievedSource(
                    text=f"{prior.text}\n{source.text}",
                    source=prior.source,
                    source_type=prior.source_type,
                    standard=prior.standard,
                    page=prior.page,
                    sheet=prior.sheet,
                    row=prior.row,
                )
        clause_match = re.search(
            r"\b(?:clause|control)\s*(\d+(?:\.\d+)*)",
            query,
            flags=re.IGNORECASE,
        )
        if clause_match:
            exact_clause = clause_match.group(1)
            exact_numbered = re.search(r"\b(\d+\.\d+(?:\.\d+)*)\b", query)
            numbered_clause = exact_numbered.group(1) if exact_numbered else exact_clause
            retrieved.sort(
                key=lambda source: (
                    numbered_clause not in source.text
                    and not re.search(
                        rf"\b{re.escape(numbered_clause)}\b",
                        source.text,
                    ),
                )
            )
        return retrieved[:limit]

    def _encode(self, sentences: list[str]) -> list[list[float]]:
        vectors = self._encoder.encode(
            sentences,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vectors.tolist()


def create_source_retriever(
    source_directory: Path = SOURCE_DIRECTORY,
    vector_directory: Path = VECTOR_DIRECTORY,
    *,
    encoder: TextEncoder | None = None,
    model_name: str = EMBEDDING_MODEL_NAME,
    client: ClientAPI | None = None,
) -> SourceRetriever:
    """Load supplied documents, rebuild stale indexes, and return a retriever."""
    loaded = load_source_chunks(source_directory)
    active_encoder = encoder or _load_encoder(model_name)

    vector_directory.mkdir(parents=True, exist_ok=True)
    active_client = (
        client
        if client is not None
        else chromadb.PersistentClient(path=str(vector_directory))
    )
    collection = active_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    current_metadata = collection.metadata or {}
    if (
        current_metadata.get("source_fingerprint") != loaded.fingerprint
        or current_metadata.get("embedding_model") != model_name
        or collection.count() != len(loaded.chunks)
    ):
        active_client.delete_collection(name=COLLECTION_NAME)
        collection = active_client.create_collection(
            name=COLLECTION_NAME,
            metadata={
                "hnsw:space": "cosine",
                "source_fingerprint": loaded.fingerprint,
                "embedding_model": model_name,
            },
        )
        _add_chunks(collection, loaded.chunks, loaded.fingerprint, active_encoder)

    return SourceRetriever(collection, active_encoder, loaded.source_names)


def _load_encoder(model_name: str) -> TextEncoder:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def _add_chunks(
    collection: chromadb.Collection,
    chunks: list[SourceChunk],
    fingerprint: str,
    encoder: TextEncoder,
) -> None:
    for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[start : start + EMBEDDING_BATCH_SIZE]
        texts = [chunk.text for chunk in batch]
        embeddings = encoder.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).tolist()
        ids = [
            f"{fingerprint[:16]}-{index}"
            for index in range(start, start + len(batch))
        ]
        collection.add(
            ids=ids,
            documents=texts,
            metadatas=[chunk.metadata for chunk in batch],
            embeddings=embeddings,
        )


def _retrieved_source(
    text: str,
    metadata: dict[str, str | int | float | bool],
) -> RetrievedSource:
    source = str(metadata.get("source", "Unknown source"))
    source_type = str(metadata.get("source_type", "standard_pdf"))
    standard = str(metadata.get("standard", source))
    if source_type == "suggested_audit_evidence":
        return RetrievedSource(
            text=text,
            source=source,
            source_type=source_type,
            standard=standard,
            sheet=str(metadata.get("sheet", "Unknown sheet")),
            row=int(metadata.get("row", 0)),
        )
    return RetrievedSource(
        text=text,
        source=source,
        source_type=source_type,
        standard=standard,
        page=int(metadata.get("page", 0)),
    )
