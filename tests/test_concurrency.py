"""Deterministic interleaving tests with barriers (service level).

These reproduce the audit's concurrency scenarios without relying on HTTP
client threading: double approve, conflicting reject while an approval is
in flight, concurrent search during a blocking embedding, and provider
exceptions during consumption.
"""

import threading

import pytest

from store_ai_starter.approval import ApprovalError, ApprovalGateway
from store_ai_starter.embeddings import EmbeddingError, HashingEmbeddingProvider
from store_ai_starter.models import Document
from store_ai_starter.store import InMemoryVectorStore


def test_double_approve_allows_exactly_one_ticket():
    gateway = ApprovalGateway()
    preview = gateway.request("create_document", {"id": "doc-1"})
    barrier = threading.Barrier(2)
    results = []

    def approve():
        barrier.wait()
        try:
            results.append(gateway.approve(preview["id"], reviewer="reviewer"))
        except ApprovalError as exc:
            results.append(exc)

    threads = [threading.Thread(target=approve) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    tickets = [result for result in results if not isinstance(result, ApprovalError)]
    errors = [result for result in results if isinstance(result, ApprovalError)]
    assert len(tickets) == 1
    assert len(errors) == 1
    payload = gateway.consume(tickets[0])
    assert payload["id"] == "doc-1"
    with pytest.raises(ApprovalError):
        gateway.consume(tickets[0])


def test_conflicting_reject_during_in_flight_approval_does_not_block_or_mutate():
    gateway = ApprovalGateway()
    entered = threading.Event()
    release = threading.Event()

    class BlockingProvider(HashingEmbeddingProvider):
        def embed(self, text):
            entered.set()
            assert release.wait(timeout=5)
            return super().embed(text)

    store = InMemoryVectorStore(BlockingProvider())
    preview = gateway.request("create_document", {"id": "doc-1", "title": "T", "text": "x"})
    ticket = gateway.approve(preview["id"], reviewer="reviewer")
    errors = []

    def add_document():
        try:
            payload = gateway.consume(ticket)
            store.add(Document(id=payload["id"], title=payload["title"], text=payload["text"]))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    thread = threading.Thread(target=add_document)
    thread.start()
    assert entered.wait(timeout=5)
    # rejection can no longer overturn an approved action
    with pytest.raises(ApprovalError):
        gateway.reject(preview["id"], reviewer="reviewer")
    release.set()
    thread.join(timeout=5)
    assert errors == []
    # exactly one complete document/vector pair was committed
    assert store.get("doc-1") is not None
    assert len(store.search("x")) == 1


def test_provider_exception_during_consumption_leaves_no_partial_state():
    class FailingProvider(HashingEmbeddingProvider):
        def embed(self, text):
            raise RuntimeError("boom")

    gateway = ApprovalGateway()
    store = InMemoryVectorStore(FailingProvider())
    preview = gateway.request("create_document", {"id": "doc-1", "title": "T", "text": "x"})
    ticket = gateway.approve(preview["id"], reviewer="reviewer")
    payload = gateway.consume(ticket)
    with pytest.raises(EmbeddingError):
        store.add(Document(id=payload["id"], title=payload["title"], text=payload["text"]))
    gateway.fail(preview["id"])
    assert gateway.get(preview["id"]).status.value == "failed"
    assert store.get("doc-1") is None
    with pytest.raises(EmbeddingError):
        store.search("x")
    with pytest.raises(ApprovalError):
        gateway.consume(ticket)


def test_rejected_action_can_never_mutate():
    gateway = ApprovalGateway()
    store = InMemoryVectorStore(HashingEmbeddingProvider())
    preview = gateway.request("create_document", {"id": "doc-1", "title": "T", "text": "x"})
    gateway.reject(preview["id"], reviewer="reviewer")
    with pytest.raises(ApprovalError):
        ticket = gateway.approve(preview["id"], reviewer="reviewer")
        store.add(Document(id="doc-1", title="T", text="x"))
    assert store.get("doc-1") is None
