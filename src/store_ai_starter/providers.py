"""Genuine provider integrations behind the existing interfaces.

- ``SentenceTransformerEmbeddingProvider`` produces real semantic embeddings
  with a local sentence-transformers model (optional ``models`` extra).
- ``OpenAICompatibleLlmProvider`` calls any OpenAI-compatible chat-completions
  API (OpenAI, Ollama, vLLM, LOCAL LLM servers, ...).

Secrets come from constructor arguments or environment variables only. The
default providers remain the offline ``HashingEmbeddingProvider`` and
``DummyLlmProvider``; nothing here is used unless explicitly configured.
"""

from __future__ import annotations

import ipaddress
import json
import math
import os
from typing import Any
from urllib.parse import urlsplit

import httpx

from .embeddings import EmbeddingError
from .llm import LlmError

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_LLM_TIMEOUT = 60.0
MAX_RESPONSE_CHARS = 1_000_000


def _validate_base_url(base_url: str) -> str:
    """Require HTTPS for remote endpoints; HTTP only for explicit loopback.

    Userinfo, query and fragment components are rejected so credentials or
    sensitive data can never leak through the URL itself.
    """
    if not base_url.strip():
        raise ValueError("base_url must be a non-blank string")
    parsed = urlsplit(base_url.strip())
    if parsed.scheme not in {"https", "http"}:
        raise ValueError("base_url scheme must be https (remote) or http (loopback only)")
    if not parsed.hostname:
        raise ValueError("base_url must include a host")
    if parsed.username or parsed.password:
        raise ValueError("base_url must not include userinfo credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("base_url must not include a query or fragment")
    if parsed.scheme == "http":
        host = parsed.hostname
        is_loopback = host == "localhost"
        try:
            is_loopback = is_loopback or ipaddress.ip_address(host).is_loopback
        except ValueError:
            pass
        if not is_loopback:
            raise ValueError("http base_url is only allowed for loopback hosts")
    return base_url.strip().rstrip("/")


class SentenceTransformerEmbeddingProvider:
    """Semantic embeddings from a local sentence-transformers model.

    The model is downloaded on first use and cached by the library. Requires
    the optional dependency: ``pip install 'store-ai-starter[models]'``.
    """

    def __init__(
        self, model_name: str = DEFAULT_EMBEDDING_MODEL, revision: str | None = None
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name must be a non-blank string")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is not installed; "
                "install the optional 'models' extra to use semantic embeddings"
            ) from exc
        try:
            if revision:
                self._model = SentenceTransformer(model_name, revision=revision)
            else:
                self._model = SentenceTransformer(model_name)
        except Exception as exc:
            raise EmbeddingError(f"failed to load embedding model {model_name!r}: {exc}") from exc
        dimensions = self._model.get_sentence_embedding_dimension()
        if not isinstance(dimensions, int) or dimensions <= 0:
            raise EmbeddingError(f"model {model_name!r} reported invalid dimensions: {dimensions!r}")
        self.dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        try:
            vector = self._model.encode(text, normalize_embeddings=True)
            return [float(value) for value in vector.tolist()]
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"embedding model failed: {exc}") from exc


class OpenAICompatibleLlmProvider:
    """Structured-JSON plans from an OpenAI-compatible chat-completions API.

    Works with hosted APIs and local servers (Ollama, vLLM, ...). The API key
    is optional for local servers that do not require authentication.
    """

    def __init__(
        self,
        base_url: str,
        model: str = DEFAULT_LLM_MODEL,
        api_key: str | None = None,
        timeout: float = DEFAULT_LLM_TIMEOUT,
        json_mode: bool = True,
        trust_env: bool = False,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("model must be a non-blank string")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number")
        self.base_url = _validate_base_url(base_url)
        self.model = model
        self.timeout = float(timeout)
        self.json_mode = json_mode
        # Environment proxies are never inherited implicitly: pass trust_env=True
        # deliberately to opt in. The owned client is closed via app lifespan.
        self._api_key = api_key
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=self.timeout, trust_env=trust_env)

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "OpenAICompatibleLlmProvider":
        """Build from SEMANTIC_SEARCH_LLM_* environment variables."""
        source = os.environ if env is None else env
        base_url = source.get("SEMANTIC_SEARCH_LLM_BASE_URL", "")
        if not base_url.strip():
            raise ValueError("SEMANTIC_SEARCH_LLM_BASE_URL environment variable is required")
        json_mode = source.get("SEMANTIC_SEARCH_LLM_JSON_MODE", "").strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        trust_env = source.get("SEMANTIC_SEARCH_LLM_TRUST_ENV", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        return cls(
            base_url=base_url,
            model=source.get("SEMANTIC_SEARCH_LLM_MODEL", "") or DEFAULT_LLM_MODEL,
            api_key=source.get("SEMANTIC_SEARCH_LLM_API_KEY") or None,
            timeout=float(source.get("SEMANTIC_SEARCH_LLM_TIMEOUT", str(DEFAULT_LLM_TIMEOUT))),
            json_mode=json_mode,
            trust_env=trust_env,
        )

    async def generate_structured_json(
        self, system_prompt: str, user_prompt: str, schema: dict[str, Any]
    ) -> str:
        headers = {"Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        if schema:
            system_prompt = (
                f"{system_prompt}\nRespond with JSON matching this schema: "
                f"{json.dumps(schema)}"
            )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            response = await self._client.post(
                f"{self.base_url}/chat/completions", json=payload, headers=headers
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            # Deliberately no URL/credentials in errors or API responses.
            raise LlmError(f"LLM request failed with HTTP status {exc.response.status_code}") from exc
        except httpx.HTTPError as exc:
            raise LlmError(f"LLM request failed ({type(exc).__name__})") from exc
        try:
            body = response.json()
            content = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LlmError("malformed chat-completions response") from exc
        if not isinstance(content, str) or not content.strip():
            raise LlmError("LLM response content must be a non-blank string")
        if len(content) > MAX_RESPONSE_CHARS:
            raise LlmError("LLM response exceeds the size limit")
        return content

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
