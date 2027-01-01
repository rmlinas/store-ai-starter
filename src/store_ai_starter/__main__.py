"""Run the API server on loopback.

SEMANTIC_SEARCH_API_KEY (proposer) is required. SEMANTIC_SEARCH_REVIEWER_API_KEY
(reviewer) enables approval endpoints; without it they return 503 so
self-approval is impossible. There is no default secret and no .env is read.

Optional genuine backends (offline dummy providers remain the defaults):
- SEMANTIC_SEARCH_EMBEDDINGS=sentence-transformers with optional
  SEMANTIC_SEARCH_EMBEDDING_MODEL selects real semantic embeddings.
- SEMANTIC_SEARCH_LLM_BASE_URL enables a real OpenAI-compatible LLM;
  SEMANTIC_SEARCH_LLM_MODEL / SEMANTIC_SEARCH_LLM_API_KEY /
  SEMANTIC_SEARCH_LLM_TIMEOUT / SEMANTIC_SEARCH_LLM_JSON_MODE /
  SEMANTIC_SEARCH_LLM_TRUST_ENV configure it (set SEMANTIC_SEARCH_LLM_JSON_MODE=false
  for servers without JSON mode). Remote endpoints require HTTPS; HTTP is
  allowed only for loopback hosts. Environment proxies are not inherited
  unless SEMANTIC_SEARCH_LLM_TRUST_ENV=true is set explicitly.
- SEMANTIC_SEARCH_EMBEDDING_REVISION optionally pins the model revision.
"""

import os

import uvicorn

from .app import create_app
from .embeddings import EmbeddingError, HashingEmbeddingProvider
from .llm import DummyLlmProvider
from .providers import (
    DEFAULT_EMBEDDING_MODEL,
    OpenAICompatibleLlmProvider,
    SentenceTransformerEmbeddingProvider,
)


def main() -> None:
    api_key = os.environ.get("SEMANTIC_SEARCH_API_KEY", "")
    if not api_key:
        raise SystemExit("SEMANTIC_SEARCH_API_KEY environment variable is required")
    reviewer_api_key = os.environ.get("SEMANTIC_SEARCH_REVIEWER_API_KEY", "") or None
    if reviewer_api_key is None:
        print("WARNING: SEMANTIC_SEARCH_REVIEWER_API_KEY not set; approval endpoints are disabled (503).")
    elif reviewer_api_key == api_key:
        raise SystemExit("Proposer and reviewer API keys must be distinct.")

    provider = HashingEmbeddingProvider()
    embedding_backend = os.environ.get("SEMANTIC_SEARCH_EMBEDDINGS", "").strip().lower()
    if embedding_backend:
        if embedding_backend != "sentence-transformers":
            raise SystemExit(f"Unknown SEMANTIC_SEARCH_EMBEDDINGS backend: {embedding_backend!r}")
        model_name = os.environ.get("SEMANTIC_SEARCH_EMBEDDING_MODEL", "") or DEFAULT_EMBEDDING_MODEL
        revision = os.environ.get("SEMANTIC_SEARCH_EMBEDDING_REVISION", "") or None
        try:
            provider = SentenceTransformerEmbeddingProvider(model_name, revision=revision)
        except EmbeddingError as exc:
            raise SystemExit(str(exc)) from exc
        print(f"Using semantic embeddings from {model_name}.")
    else:
        print("WARNING: SEMANTIC_SEARCH_EMBEDDINGS not set; using lexical hashing embeddings.")

    llm = DummyLlmProvider()
    if os.environ.get("SEMANTIC_SEARCH_LLM_BASE_URL", "").strip():
        try:
            llm = OpenAICompatibleLlmProvider.from_env()
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(f"Using OpenAI-compatible LLM (model {llm.model}).")
    else:
        print("WARNING: SEMANTIC_SEARCH_LLM_BASE_URL not set; using deterministic dummy LLM plans.")

    uvicorn.run(
        create_app(api_key, reviewer_api_key=reviewer_api_key, provider=provider, llm=llm),
        host="127.0.0.1",
        port=8000,
    )


if __name__ == "__main__":
    main()
