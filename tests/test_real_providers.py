import asyncio
import json
import sys
import types

import httpx
import pytest

from store_ai_starter.agent import AgentError, AgentService
from store_ai_starter.approval import ApprovalGateway
from store_ai_starter.catalog import CatalogStore
from store_ai_starter.embeddings import EmbeddingError, HashingEmbeddingProvider
from store_ai_starter.llm import LlmError
from store_ai_starter.providers import OpenAICompatibleLlmProvider, SentenceTransformerEmbeddingProvider

VALID_PLAN = {
    "plan_summary": "Realistic plan from a real provider.",
    "create_items": [
        {
            "name": "Solar Panel",
            "slug": "solar-panel",
            "description": "Roof solar panel",
            "meta_title": None,
            "meta_description": None,
        }
    ],
    "update_items": [],
    "delete_items": [],
}


def make_llm_client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def completion(content):
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def test_llm_provider_returns_model_content():
    captured = {}

    def handler(request):
        captured["url"] = str(request.url)
        captured["headers"] = request.headers
        captured["json"] = json.loads(request.content)
        return httpx.Response(200, json=completion(json.dumps(VALID_PLAN)))

    provider = OpenAICompatibleLlmProvider(
        base_url="https://llm.test/v1/",
        model="test-model",
        api_key="secret-key",
        client=make_llm_client(handler),
    )
    result = asyncio.run(
        provider.generate_structured_json("system rules", "user command", {"type": "object"})
    )
    assert json.loads(result) == VALID_PLAN
    assert captured["url"] == "https://llm.test/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer secret-key"
    payload = captured["json"]
    assert payload["model"] == "test-model"
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["messages"][0]["role"] == "system"
    assert "system rules" in payload["messages"][0]["content"]
    assert '"type": "object"' in payload["messages"][0]["content"]
    assert payload["messages"][1] == {"role": "user", "content": "user command"}


def test_llm_provider_without_api_key_sends_no_authorization():
    captured = {}

    def handler(request):
        captured["headers"] = request.headers
        return httpx.Response(200, json=completion("{}"))

    provider = OpenAICompatibleLlmProvider(
        base_url="https://llm.test", client=make_llm_client(handler)
    )
    asyncio.run(provider.generate_structured_json("s", "u", {}))
    assert "Authorization" not in captured["headers"]


def test_llm_provider_http_error_is_typed():
    provider = OpenAICompatibleLlmProvider(
        base_url="https://llm.test",
        client=make_llm_client(lambda request: httpx.Response(500, text="boom")),
    )
    with pytest.raises(LlmError):
        asyncio.run(provider.generate_structured_json("s", "u", {}))


def test_llm_provider_malformed_response_is_typed():
    provider = OpenAICompatibleLlmProvider(
        base_url="https://llm.test",
        client=make_llm_client(lambda request: httpx.Response(200, json={"unexpected": True})),
    )
    with pytest.raises(LlmError):
        asyncio.run(provider.generate_structured_json("s", "u", {}))


def test_llm_provider_non_string_content_is_typed():
    provider = OpenAICompatibleLlmProvider(
        base_url="https://llm.test",
        client=make_llm_client(
            lambda request: httpx.Response(200, json=completion(["not", "a", "string"]))
        ),
    )
    with pytest.raises(LlmError):
        asyncio.run(provider.generate_structured_json("s", "u", {}))


def test_llm_provider_blank_content_is_typed():
    provider = OpenAICompatibleLlmProvider(
        base_url="https://llm.test",
        client=make_llm_client(lambda request: httpx.Response(200, json=completion("   "))),
    )
    with pytest.raises(LlmError):
        asyncio.run(provider.generate_structured_json("s", "u", {}))


def test_llm_provider_from_env_requires_base_url():
    with pytest.raises(ValueError):
        OpenAICompatibleLlmProvider.from_env({})
    with pytest.raises(ValueError):
        OpenAICompatibleLlmProvider.from_env({"SEMANTIC_SEARCH_LLM_BASE_URL": "  "})


def test_llm_provider_from_env_defaults_and_overrides():
    provider = OpenAICompatibleLlmProvider.from_env(
        {"SEMANTIC_SEARCH_LLM_BASE_URL": "http://localhost:11434/v1"}
    )
    assert provider.base_url == "http://localhost:11434/v1"
    assert provider.model == "gpt-4o-mini"
    provider = OpenAICompatibleLlmProvider.from_env(
        {
            "SEMANTIC_SEARCH_LLM_BASE_URL": "http://localhost:8000/v1",
            "SEMANTIC_SEARCH_LLM_MODEL": "local-model",
            "SEMANTIC_SEARCH_LLM_API_KEY": "local-key",
            "SEMANTIC_SEARCH_LLM_TIMEOUT": "12.5",
        }
    )
    assert provider.model == "local-model"
    assert provider.timeout == 12.5


def test_llm_provider_json_mode_disabled_omits_response_format():
    captured = {}

    def handler(request):
        captured["json"] = json.loads(request.content)
        return httpx.Response(200, json=completion("{}"))

    provider = OpenAICompatibleLlmProvider(
        base_url="https://llm.test", json_mode=False, client=make_llm_client(handler)
    )
    asyncio.run(provider.generate_structured_json("s", "u", {}))
    assert "response_format" not in captured["json"]


def test_llm_provider_from_env_json_mode_flag():
    provider = OpenAICompatibleLlmProvider.from_env(
        {
            "SEMANTIC_SEARCH_LLM_BASE_URL": "http://localhost:11434/v1",
            "SEMANTIC_SEARCH_LLM_JSON_MODE": "false",
        }
    )
    assert provider.json_mode is False
    provider = OpenAICompatibleLlmProvider.from_env(
        {"SEMANTIC_SEARCH_LLM_BASE_URL": "http://localhost:11434/v1"}
    )
    assert provider.json_mode is True


def test_llm_provider_constructor_validation():
    with pytest.raises(ValueError):
        OpenAICompatibleLlmProvider(base_url=" ")
    with pytest.raises(ValueError):
        OpenAICompatibleLlmProvider(base_url="http://x", model=" ")
    with pytest.raises(ValueError):
        OpenAICompatibleLlmProvider(base_url="http://x", timeout=0)


def install_fake_sentence_transformers(monkeypatch, dimension=3, encode=None, init=None):
    module = types.ModuleType("sentence_transformers")

    class FakeSentenceTransformer:
        def __init__(self, model_name):
            if init is not None:
                init(model_name)
            self.model_name = model_name

        def get_sentence_embedding_dimension(self):
            return dimension

        def encode(self, text, normalize_embeddings=False):
            assert normalize_embeddings is True
            if encode is not None:
                return encode(text)
            return FakeVector([float(len(text)), 1.0, 0.0][:dimension])

    module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return module


class FakeVector:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


def test_sentence_transformers_provider_embeds_with_real_interface(monkeypatch):
    install_fake_sentence_transformers(monkeypatch)
    provider = SentenceTransformerEmbeddingProvider("fake-model")
    assert provider.dimensions == 3
    vector = provider.embed("hello")
    assert vector == [5.0, 1.0, 0.0]
    assert all(isinstance(value, float) for value in vector)


def test_sentence_transformers_provider_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(EmbeddingError, match="models"):
        SentenceTransformerEmbeddingProvider()


def test_sentence_transformers_provider_model_load_failure(monkeypatch):
    def failing_init(model_name):
        raise RuntimeError("download failed")

    install_fake_sentence_transformers(monkeypatch, init=failing_init)
    with pytest.raises(EmbeddingError, match="failed to load"):
        SentenceTransformerEmbeddingProvider("fake-model")


def test_sentence_transformers_provider_invalid_dimensions(monkeypatch):
    install_fake_sentence_transformers(monkeypatch, dimension=0)
    with pytest.raises(EmbeddingError, match="dimensions"):
        SentenceTransformerEmbeddingProvider()


def test_sentence_transformers_provider_encode_failure_is_typed(monkeypatch):
    def failing_encode(text):
        raise RuntimeError("encode failed")

    install_fake_sentence_transformers(monkeypatch, encode=failing_encode)
    provider = SentenceTransformerEmbeddingProvider()
    with pytest.raises(EmbeddingError, match="encode failed"):
        provider.embed("text")


def test_sentence_transformers_provider_blank_model_name():
    with pytest.raises(ValueError):
        SentenceTransformerEmbeddingProvider("  ")


def test_agent_plan_with_openai_compatible_provider():
    def handler(request):
        return httpx.Response(200, json=completion(json.dumps(VALID_PLAN)))

    llm = OpenAICompatibleLlmProvider(
        base_url="https://llm.test", client=make_llm_client(handler)
    )
    service = AgentService(llm, CatalogStore(), ApprovalGateway())
    plan = asyncio.run(service.plan("create a solar panel"))
    assert plan["create_items"][0]["slug"] == "solar-panel"
    assert plan["batch_id"] == "batch-1"


def test_agent_plan_rejects_invalid_plan_from_real_provider():
    invalid = dict(VALID_PLAN, unexpected_field=True)

    def handler(request):
        return httpx.Response(200, json=completion(json.dumps(invalid)))

    llm = OpenAICompatibleLlmProvider(
        base_url="https://llm.test", client=make_llm_client(handler)
    )
    service = AgentService(llm, CatalogStore(), ApprovalGateway())
    with pytest.raises(AgentError):
        asyncio.run(service.plan("create a solar panel"))


def test_hashing_provider_still_default_compatible():
    provider = HashingEmbeddingProvider()
    assert len(provider.embed("text")) == provider.dimensions


def test_app_flow_with_openai_compatible_llm_provider():
    from fastapi.testclient import TestClient

    from store_ai_starter.app import create_app

    def handler(request):
        return httpx.Response(200, json=completion(json.dumps(VALID_PLAN)))

    llm = OpenAICompatibleLlmProvider(
        base_url="https://llm.test", client=make_llm_client(handler)
    )
    app = create_app(api_key="proposer-key", reviewer_api_key="reviewer-key", llm=llm)
    client = TestClient(app)
    proposer = {"X-API-Key": "proposer-key"}
    reviewer = {"X-API-Key": "reviewer-key"}

    response = client.post("/agent/plan", headers=proposer, json={"command": "create a solar panel"})
    assert response.status_code == 200
    assert response.json()["status"] == "pending"
    action_id = response.json()["action_id"]
    assert client.post(f"/actions/{action_id}/approve", headers=proposer).status_code == 403
    approved = client.post(f"/actions/{action_id}/approve", headers=reviewer)
    assert approved.status_code == 200
    changes = approved.json()["changes"]
    assert changes[0]["action"] == "create"
    assert changes[0]["name"] == "Solar Panel"
