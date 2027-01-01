"""Abstract document model. Synthetic data only; no external schema required."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    """A minimal abstract document: stable id plus free-text content."""

    id: str
    title: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class QueryResult:
    document: Document
    score: float
