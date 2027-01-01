import asyncio
import hashlib
import json
import math
import sys
import types

import httpx
import pytest
from fastapi.testclient import TestClient

from store_ai_starter.agent import AgentService
from store_ai_starter.app import create_app
from store_ai_starter.approval import ActionStatus, ApprovalError, ApprovalGateway, ExecutionTicket
from store_ai_starter.catalog import CatalogStore
from store_ai_starter.embeddings import EmbeddingError
from store_ai_starter.llm import DummyLlmProvider, LlmError
from store_ai_starter.models import Document
from store_ai_starter.providers import (
    MAX_RESPONSE_CHARS,
    OpenAICompatibleLlmProvider,
    SentenceTransformerEmbeddingProvider,
)
from store_ai_starter.store import InMemoryVectorStore, _cosine


# --- Criterion 1: approval immutability at the library boundary ---


def test_get_snapshot_mutation_cannot_alter_approved_content():
    gateway = ApprovalGateway()
    original = {"id": "doc-1", "nested": {"values": [1, 2]}}
    preview = gateway.request("create_document", original)
    ticket = gateway.approve(preview["id"], reviewer="reviewer")

    snapshot = gateway.get(preview["id"])
    snapshot.payload["id"] = "evil"
    snapshot.payload["nested"]["values"].append(99)
    snapshot.status = ActionStatus.REJECTED
    snapshot.digest = "bogus"

    assert gateway.preview(preview["id"])["payload"] == original
    assert gateway.preview(preview["id"])["status"] == "approved"
    assert gateway.consume(ticket) == original


def test_preview_mutation_cannot_alter_consumed_content():
    gateway = ApprovalGateway()
    original = {"batch_id": "batch-1", "operations": [{"op": "create"}]}
    preview = gateway.request("agent_execute", original)
    ticket = gateway.approve(preview["id"], reviewer="reviewer")

    view = gateway.preview(preview["id"])
    view["payload"]["operations"][0]["op"] = "delete"
    view["digest"] = "bogus"

    assert gateway.consume(ticket) == original


def test_consumption_verifies_canonical_payload_digest():
    gateway = ApprovalGateway()
    original = {"id": "doc-1"}
    preview = gateway.request("create_document", original)
    ticket = gateway.approve(preview["id"], reviewer="reviewer")

    # White-box tampering with the internal mutable payload must not change
    # what consumption returns: content comes from the canonical payload and
    # its digest is re-verified against the approved digest.
    gateway._actions[preview["id"]].payload["id"] = "evil"
    consumed = gateway.consume(ticket)
    assert consumed == original
    canonical = json.dumps(original, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(canonical.encode("utf-8")).hexdigest() == ticket.digest


def test_forged_ticket_digest_rejected_after_approval():
    gateway = ApprovalGateway()
    preview = gateway.request("create_document", {"id": "doc-1"})
    gateway.approve(preview["id"], reviewer="reviewer")
    forged = ExecutionTicket(action_id=preview["id"], kind="create_document", digest="0" * 64)
    with pytest.raises(ApprovalError):
        gateway.consume(forged)


# --- Criterion 2: provider transport and configuration ---


def test_remote_http_url_rejected():
    with pytest.raises(ValueError):
        OpenAICompatibleLlmProvider(base_url="http://api.example.com/v1")


def test_https_remote_and_loopback_http_allowed():
    provider = OpenAICompatibleLlmProvider(base_url="https://api.example.com/v1")
    asyncio.run(provider.aclose())
    for url in ("http://127.0.0.1:11434/v1", "http://localhost:11434/v1", "http://[::1]:11434/v1"):
        provider = OpenAICompatibleLlmProvider(base_url=url)
        asyncio.run(provider.aclose())


def test_userinfo_query_fragment_and_scheme_rejected():
    for url in (
        "https://user:pass@api.example.com/v1",
        "https://api.example.com/v1?key=secret",
        "https://api.example.com/v1#fragment",
        "ftp://api.example.com/v1",
    ):
        with pytest.raises(ValueError):
            OpenAICompatibleLlmProvider(base_url=url)


def test_timeout_must_be_finite_positive_number():
    for bad in (0, -1, float("nan"), float("inf"), True, "60"):
        with pytest.raises(ValueError):
            OpenAICompatibleLlmProvider(base_url="https://api.example.com", timeout=bad)
    provider = OpenAICompatibleLlmProvider(base_url="https://api.example.com", timeout=30)
    asyncio.run(provider.aclose())


def test_errors_do_not_disclose_url_or_credentials():
    def failing_handler(request):
        raise httpx.ConnectError("connection failed", request=request)

    provider = OpenAICompatibleLlmProvider(
        base_url="https://api.example.com/v1",
        api_key="super-secret-key",
        client=httpx.AsyncClient(transport=httpx.MockTransport(failing_handler)),
    )
    with pytest.raises(LlmError) as exc_info:
        asyncio.run(provider.generate_structured_json("s", "u", {}))
    message = str(exc_info.value)
    assert "api.example.com" not in message
    assert "super-secret-key" not in message
    assert "https://" not in message

    provider = OpenAICompatibleLlmProvider(
        base_url="https://api.example.com/v1",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(500, text="boom"))
        ),
    )
    with pytest.raises(LlmError) as exc_info:
        asyncio.run(provider.generate_structured_json("s", "u", {}))
    assert "500" in str(exc_info.value)
    assert "api.example.com" not in str(exc_info.value)


def test_owned_client_does_not_inherit_proxy_env_by_default():
    provider = OpenAICompatibleLlmProvider(base_url="https://api.example.com")
    assert provider._client.trust_env is False
    asyncio.run(provider.aclose())
    provider = OpenAICompatibleLlmProvider(base_url="https://api.example.com", trust_env=True)
    assert provider._client.trust_env is True
    asyncio.run(provider.aclose())


def test_from_env_trust_env_flag():
    provider = OpenAICompatibleLlmProvider.from_env(
        {
            "SEMANTIC_SEARCH_LLM_BASE_URL": "https://api.example.com/v1",
            "SEMANTIC_SEARCH_LLM_TRUST_ENV": "true",
        }
    )
    assert provider._client.trust_env is True
    asyncio.run(provider.aclose())


def test_app_lifespan_closes_only_owned_clients():
    owned = OpenAICompatibleLlmProvider(base_url="https://api.example.com/v1")
    app = create_app(api_key="proposer-key", reviewer_api_key="reviewer-key", llm=owned)
    with TestClient(app):
        pass
    assert owned._client.is_closed

    injected = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200)))
    provider = OpenAICompatibleLlmProvider(base_url="https://api.example.com/v1", client=injected)
    app = create_app(api_key="proposer-key", reviewer_api_key="reviewer-key", llm=provider)
    with TestClient(app):
        pass
    assert not injected.is_closed
    asyncio.run(injected.aclose())


def test_sentence_transformers_revision_passthrough(monkeypatch):
    captured = {}
    module = types.ModuleType("sentence_transformers")

    class FakeSentenceTransformer:
        def __init__(self, model_name, revision=None):
            captured["model_name"] = model_name
            captured["revision"] = revision

        def get_sentence_embedding_dimension(self):
            return 2

    module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    SentenceTransformerEmbeddingProvider("fake-model", revision="abc123")
    assert captured == {"model_name": "fake-model", "revision": "abc123"}


# --- Criterion 3: finite bounded search output ---


def test_cosine_huge_finite_vectors_stay_bounded():
    assert _cosine([1e308, 1e308], [1e308, 1e308]) == pytest.approx(1.0)
    assert _cosine([1e308, 1e308], [-1e308, -1e308]) == pytest.approx(-1.0)
    score = _cosine([1e308, 1e-308], [1e-308, 1e308])
    assert math.isfinite(score)
    assert -1.0 <= score <= 1.0


class HugeProvider:
    dimensions = 2

    def embed(self, text):
        return [1e308, 1e308]


def test_store_search_with_huge_vectors_returns_finite_scores():
    store = InMemoryVectorStore(HugeProvider())
    store.add(Document(id="a", title="A", text="text"))
    results = store.search("query")
    assert results
    for result in results:
        assert math.isfinite(result.score)
        assert -1.0 <= result.score <= 1.0
    assert results[0].score == pytest.approx(1.0)


def test_api_search_never_serializes_null_score():
    app = create_app(api_key="proposer-key", reviewer_api_key="reviewer-key", provider=HugeProvider())
    client = TestClient(app)
    proposer = {"X-API-Key": "proposer-key"}
    reviewer = {"X-API-Key": "reviewer-key"}
    response = client.post(
        "/documents", headers=proposer, json={"id": "doc-1", "title": "T", "text": "text"}
    )
    client.post(f"/actions/{response.json()['action_id']}/approve", headers=reviewer)
    response = client.get("/search", headers=proposer, params={"q": "query"})
    assert response.status_code == 200
    score = response.json()[0]["score"]
    assert isinstance(score, float)
    assert math.isfinite(score)
    assert -1.0 <= score <= 1.0


def test_non_finite_vector_rejected_before_store():
    class InfProvider:
        dimensions = 2

        def embed(self, text):
            return [float("inf"), 1.0]

    store = InMemoryVectorStore(InfProvider())
    with pytest.raises(EmbeddingError):
        store.add(Document(id="a", title="A", text="text"))


# --- Criterion 4: bounded inputs/outputs and external data scope ---


def test_agent_command_and_document_text_are_bounded():
    app = create_app(api_key="proposer-key", reviewer_api_key="reviewer-key")
    client = TestClient(app)
    proposer = {"X-API-Key": "proposer-key"}
    assert (
        client.post("/agent/plan", headers=proposer, json={"command": "x" * 4001}).status_code
        == 422
    )
    assert (
        client.post(
            "/documents",
            headers=proposer,
            json={"id": "doc-1", "title": "T", "text": "x" * 100_001},
        ).status_code
        == 422
    )


def test_llm_response_size_limit_enforced():
    huge = "x" * (MAX_RESPONSE_CHARS + 1)
    content = json.dumps({"choices": [{"message": {"content": huge}}]})
    provider = OpenAICompatibleLlmProvider(
        base_url="https://api.example.com/v1",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, content=content, headers={"Content-Type": "application/json"})
            )
        ),
    )
    with pytest.raises(LlmError, match="size limit"):
        asyncio.run(provider.generate_structured_json("s", "u", {}))


def test_catalog_context_sent_to_llm_is_capped():
    from store_ai_starter.agent import MAX_CONTEXT_ITEMS

    catalog = CatalogStore()
    for index in range(MAX_CONTEXT_ITEMS + 10):
        catalog.add(name=f"item-{index}", slug=f"item-{index}")
    llm = DummyLlmProvider()
    service = AgentService(llm, catalog, ApprovalGateway())
    asyncio.run(service.plan("create a new item"))
    user_prompt = llm.calls[0]["user_prompt"]
    context = user_prompt[len("Catalog: ") : user_prompt.index("\nCommand:")]
    assert len(json.loads(context)) == MAX_CONTEXT_ITEMS
