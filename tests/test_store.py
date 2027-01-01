import threading

import pytest

from store_ai_starter.embeddings import EmbeddingError, HashingEmbeddingProvider, validate_vector
from store_ai_starter.models import Document
from store_ai_starter.store import InMemoryVectorStore, _cosine


@pytest.fixture
def store():
    return InMemoryVectorStore(HashingEmbeddingProvider())


def _doc(doc_id, text):
    return Document(id=doc_id, title=f"Title {doc_id}", text=text)


def test_add_get_and_sorted_list(store):
    store.add(_doc("b", "battery bank storage"))
    store.add(_doc("a", "solar panel installation"))
    assert store.get("a").title == "Title a"
    assert store.get("missing") is None
    assert [doc.id for doc in store.list()] == ["a", "b"]


def test_duplicate_id_rejected(store):
    store.add(_doc("a", "first"))
    with pytest.raises(ValueError):
        store.add(_doc("a", "second"))


def test_search_ranks_relevant_document_first(store):
    store.add(_doc("solar", "solar panel installation and mounting guide"))
    store.add(_doc("battery", "battery storage bank capacity"))
    results = store.search("solar panels")
    assert results[0].document.id == "solar"
    assert results[0].score > results[1].score


def test_search_limit_and_deterministic_order(store):
    for index in range(5):
        store.add(_doc(f"doc-{index}", f"common topic number {index}"))
    first = store.search("common topic", limit=2)
    second = store.search("common topic", limit=2)
    assert len(first) == 2
    assert [result.document.id for result in first] == [result.document.id for result in second]


def test_zero_vector_query_returns_empty(store):
    store.add(_doc("a", "some text"))
    assert store.search("") == []


def test_invalid_limit_rejected(store):
    with pytest.raises(ValueError):
        store.search("query", limit=0)


class FailingProvider:
    dimensions = 8

    def embed(self, text):
        raise RuntimeError("provider exploded")


class WrongDimensionsProvider:
    dimensions = 8

    def embed(self, text):
        return [0.1] * 4


class NonFiniteProvider:
    dimensions = 8

    def embed(self, text):
        return [float("nan")] * 8


@pytest.mark.parametrize("provider", [FailingProvider(), WrongDimensionsProvider(), NonFiniteProvider()])
def test_failed_provider_never_leaves_partial_state(provider):
    store = InMemoryVectorStore(provider)
    with pytest.raises(EmbeddingError):
        store.add(_doc("doc-1", "some text"))
    assert store.get("doc-1") is None
    assert store.list() == []
    # the broken provider fails in a typed way, never with partial state
    with pytest.raises(EmbeddingError):
        store.search("anything")


class SelectiveFailProvider(HashingEmbeddingProvider):
    def embed(self, text):
        if text == "bad document":
            raise RuntimeError("provider exploded")
        return super().embed(text)


def test_selective_provider_failure_keeps_search_coherent():
    store = InMemoryVectorStore(SelectiveFailProvider())
    store.add(_doc("existing", "existing document about batteries"))
    with pytest.raises(EmbeddingError):
        store.add(_doc("bad", "bad document"))
    assert store.get("bad") is None
    assert [doc.id for doc in store.list()] == ["existing"]
    # search still works coherently on the untouched store
    assert [result.document.id for result in store.search("batteries")] == ["existing"]


def test_validate_vector_rejects_bad_output():
    with pytest.raises(EmbeddingError):
        validate_vector([0.1] * 4, 8)
    with pytest.raises(EmbeddingError):
        validate_vector([float("inf")] * 8, 8)
    with pytest.raises(EmbeddingError):
        validate_vector([True] * 8, 8)
    with pytest.raises(EmbeddingError):
        validate_vector("not-a-list", 8)
    assert validate_vector([1, 2], 2) == [1.0, 2.0]


def test_cosine_dimension_mismatch_raises():
    with pytest.raises(EmbeddingError):
        _cosine([0.1, 0.2], [0.1])


def test_concurrent_search_during_blocking_embedding():
    entered = threading.Event()
    release = threading.Event()

    class BlockingProvider(HashingEmbeddingProvider):
        def embed(self, text):
            if text == "blocked document":
                entered.set()
                assert release.wait(timeout=5)
            return super().embed(text)

    store = InMemoryVectorStore(BlockingProvider())
    store.add(_doc("existing", "existing document about batteries"))
    errors = []

    def add_document():
        try:
            store.add(_doc("blocked", "blocked document"))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    thread = threading.Thread(target=add_document)
    thread.start()
    assert entered.wait(timeout=5)
    # concurrent search sees a consistent snapshot, never a partial state
    results = store.search("batteries")
    assert [result.document.id for result in results] == ["existing"]
    release.set()
    thread.join(timeout=5)
    assert errors == []
    assert store.get("blocked") is not None
    results = store.search("blocked")
    assert results[0].document.id == "blocked"
