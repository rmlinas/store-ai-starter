"""Deterministic local embeddings. No model download, no network, no randomness.

HashingEmbeddingProvider uses signed feature hashing over SHA-256 token hashes,
so vectors are reproducible across processes and machines (unlike Python's
salted ``hash()``). Replace or implement ``EmbeddingProvider`` to plug in a real
model later; the store and API depend only on the interface.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


class EmbeddingError(RuntimeError):
    """Typed failure for provider errors or invalid embedding output."""


def validate_vector(vector: object, dimensions: int) -> list[float]:
    """Validate provider output before it can enter the store."""
    if not isinstance(vector, list) or len(vector) != dimensions:
        raise EmbeddingError(f"embedding must be a list of exactly {dimensions} numbers")
    result: list[float] = []
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise EmbeddingError("embedding values must be finite numbers")
        result.append(float(value))
    return result


class EmbeddingProvider(Protocol):
    dimensions: int

    def embed(self, text: str) -> list[float]:
        """Return a fixed-dimension embedding vector for ``text``."""
        ...


class HashingEmbeddingProvider:
    """Signed hashing vectorizer with L2 normalization (deterministic)."""

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in _TOKEN_RE.findall(text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]
