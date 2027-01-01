"""Synthetic store AI starter. All demo data is invented."""

from .agent import AgentError, AgentService, AuditEntry, validate_plan
from .approval import (
    ActionStatus,
    ApprovalError,
    ApprovalGateway,
    ExecutionTicket,
    freeze_payload,
)
from .catalog import CatalogItem, CatalogStore
from .embeddings import EmbeddingError, EmbeddingProvider, HashingEmbeddingProvider, validate_vector
from .llm import DummyLlmProvider, LlmError, LlmProvider
from .models import Document, QueryResult
from .providers import OpenAICompatibleLlmProvider, SentenceTransformerEmbeddingProvider
from .store import InMemoryVectorStore

__all__ = [
    "ActionStatus",
    "AgentError",
    "AgentService",
    "ApprovalError",
    "ApprovalGateway",
    "AuditEntry",
    "CatalogItem",
    "CatalogStore",
    "DummyLlmProvider",
    "Document",
    "EmbeddingError",
    "EmbeddingProvider",
    "ExecutionTicket",
    "HashingEmbeddingProvider",
    "InMemoryVectorStore",
    "LlmError",
    "LlmProvider",
    "OpenAICompatibleLlmProvider",
    "QueryResult",
    "SentenceTransformerEmbeddingProvider",
    "freeze_payload",
    "validate_plan",
    "validate_vector",
]
