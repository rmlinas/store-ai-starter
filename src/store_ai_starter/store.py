"""In-memory vector store with atomic writes and deterministic search.

Thread-safety model: a provider embedding is computed outside the lock and
validated before a single locked commit of the complete document/vector pair.
Failed providers therefore never leave partial state, and concurrent searches
work on a consistent locked snapshot.
"""

from __future__ import annotations

import math
import threading

from .embeddings import EmbeddingError, EmbeddingProvider, validate_vector
from .models import Document, QueryResult


class InMemoryVectorStore:
    def __init__(self, provider: EmbeddingProvider) -> None:
        self._provider = provider
        self._vectors: dict[str, list[float]] = {}
        self._documents: dict[str, Document] = {}
        self._lock = threading.RLock()

    def add(self, document: Document) -> None:
        with self._lock:
            if document.id in self._documents:
                raise ValueError(f"document id already exists: {document.id}")
        try:
            raw = self._provider.embed(document.text)
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"embedding provider failed: {exc}") from exc
        vector = validate_vector(raw, self._provider.dimensions)
        with self._lock:
            if document.id in self._documents:
                raise ValueError(f"document id already exists: {document.id}")
            self._documents[document.id] = document
            self._vectors[document.id] = vector

    def get(self, document_id: str) -> Document | None:
        with self._lock:
            return self._documents.get(document_id)

    def list(self) -> list[Document]:
        with self._lock:
            return [self._documents[key] for key in sorted(self._documents)]

    def search(self, query: str, limit: int = 5) -> list[QueryResult]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        try:
            raw_query = self._provider.embed(query)
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"embedding provider failed: {exc}") from exc
        query_vector = validate_vector(raw_query, self._provider.dimensions)
        with self._lock:
            snapshot = [
                (self._documents[key], self._vectors[key]) for key in sorted(self._documents)
            ]
        if not any(query_vector):
            return []
        scored: list[QueryResult] = []
        for document, vector in snapshot:
            score = _cosine(query_vector, vector)
            scored.append(QueryResult(document=document, score=score))
        scored.sort(key=lambda result: (-result.score, result.document.id))
        return scored[:limit]


def _cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise EmbeddingError("embedding dimension mismatch")
    # Scale by the largest magnitude first so finite but huge vectors cannot
    # overflow intermediate squares/dot products into inf/NaN.
    left_scale = max((abs(value) for value in left), default=0.0)
    right_scale = max((abs(value) for value in right), default=0.0)
    if left_scale == 0.0 or right_scale == 0.0:
        return 0.0
    dot = 0.0
    left_norm_sq = 0.0
    right_norm_sq = 0.0
    for a, b in zip(left, right):
        scaled_a = a / left_scale
        scaled_b = b / right_scale
        dot += scaled_a * scaled_b
        left_norm_sq += scaled_a * scaled_a
        right_norm_sq += scaled_b * scaled_b
    if left_norm_sq == 0.0 or right_norm_sq == 0.0:
        return 0.0
    score = dot / math.sqrt(left_norm_sq * right_norm_sq)
    if not math.isfinite(score):
        raise EmbeddingError("similarity score is not finite")
    return max(-1.0, min(1.0, score))
