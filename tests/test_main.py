import sys
import types

import pytest

import store_ai_starter.__main__ as main_module
from store_ai_starter.embeddings import HashingEmbeddingProvider
from store_ai_starter.llm import DummyLlmProvider
from store_ai_starter.providers import OpenAICompatibleLlmProvider, SentenceTransformerEmbeddingProvider

LLM_VARS = (
    "SEMANTIC_SEARCH_LLM_BASE_URL",
    "SEMANTIC_SEARCH_LLM_MODEL",
    "SEMANTIC_SEARCH_LLM_API_KEY",
    "SEMANTIC_SEARCH_LLM_TIMEOUT",
    "SEMANTIC_SEARCH_LLM_JSON_MODE",
    "SEMANTIC_SEARCH_LLM_TRUST_ENV",
    "SEMANTIC_SEARCH_EMBEDDING_REVISION",
)


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.setenv("SEMANTIC_SEARCH_API_KEY", "proposer-key")
    monkeypatch.setenv("SEMANTIC_SEARCH_REVIEWER_API_KEY", "reviewer-key")
    monkeypatch.delenv("SEMANTIC_SEARCH_EMBEDDINGS", raising=False)
    monkeypatch.delenv("SEMANTIC_SEARCH_EMBEDDING_MODEL", raising=False)
    for name in LLM_VARS:
        monkeypatch.delenv(name, raising=False)
    captured = {}
    real_create_app = main_module.create_app

    def capturing_create_app(*args, **kwargs):
        captured["create_app_kwargs"] = kwargs
        return real_create_app(*args, **kwargs)

    def fake_run(app, host, port):
        captured["app"] = app
        captured["host"] = host
        captured["port"] = port

    monkeypatch.setattr(main_module, "create_app", capturing_create_app)
    monkeypatch.setattr(main_module.uvicorn, "run", fake_run)
    return captured


def test_main_requires_proposer_key(monkeypatch):
    monkeypatch.delenv("SEMANTIC_SEARCH_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        main_module.main()


def test_main_rejects_identical_capabilities(monkeypatch, clean_env):
    monkeypatch.setenv("SEMANTIC_SEARCH_REVIEWER_API_KEY", "proposer-key")
    with pytest.raises(SystemExit):
        main_module.main()


def test_main_defaults_to_offline_dummy_providers(monkeypatch, clean_env):
    main_module.main()
    kwargs = clean_env["create_app_kwargs"]
    assert isinstance(kwargs["provider"], HashingEmbeddingProvider)
    assert isinstance(kwargs["llm"], DummyLlmProvider)
    assert clean_env["host"] == "127.0.0.1"


def test_main_enables_real_llm_from_env(monkeypatch, clean_env, capsys):
    monkeypatch.setenv("SEMANTIC_SEARCH_LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("SEMANTIC_SEARCH_LLM_MODEL", "local-model")
    main_module.main()
    llm = clean_env["create_app_kwargs"]["llm"]
    assert isinstance(llm, OpenAICompatibleLlmProvider)
    assert llm.base_url == "http://localhost:11434/v1"
    assert llm.model == "local-model"
    assert "localhost:11434" not in capsys.readouterr().out


def test_main_rejects_unknown_embedding_backend(monkeypatch, clean_env):
    monkeypatch.setenv("SEMANTIC_SEARCH_EMBEDDINGS", "unknown-backend")
    with pytest.raises(SystemExit):
        main_module.main()


def test_main_sentence_transformers_missing_dependency(monkeypatch, clean_env):
    monkeypatch.setenv("SEMANTIC_SEARCH_EMBEDDINGS", "sentence-transformers")
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(SystemExit):
        main_module.main()


def test_main_enables_sentence_transformers(monkeypatch, clean_env):
    module = types.ModuleType("sentence_transformers")

    class FakeSentenceTransformer:
        def __init__(self, model_name):
            self.model_name = model_name

        def get_sentence_embedding_dimension(self):
            return 4

    module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    monkeypatch.setenv("SEMANTIC_SEARCH_EMBEDDINGS", "sentence-transformers")
    monkeypatch.setenv("SEMANTIC_SEARCH_EMBEDDING_MODEL", "fake-model")
    main_module.main()
    provider = clean_env["create_app_kwargs"]["provider"]
    assert isinstance(provider, SentenceTransformerEmbeddingProvider)
    assert provider.dimensions == 4
