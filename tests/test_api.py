import pytest
from fastapi.testclient import TestClient

from store_ai_starter.app import create_app
from store_ai_starter.embeddings import HashingEmbeddingProvider

PROPOSER_KEY = "proposer-key"
REVIEWER_KEY = "reviewer-key"
PROPOSER_AUTH = {"X-API-Key": PROPOSER_KEY}
REVIEWER_AUTH = {"X-API-Key": REVIEWER_KEY}


class FailingProvider(HashingEmbeddingProvider):
    def embed(self, text):
        raise RuntimeError("provider exploded")


class SelectiveFailProvider(HashingEmbeddingProvider):
    """Fails only for the document being approved; queries still work."""

    def embed(self, text):
        if text == "solar panel installation guide":
            raise RuntimeError("provider exploded")
        return super().embed(text)


@pytest.fixture
def client():
    return TestClient(create_app(api_key=PROPOSER_KEY, reviewer_api_key=REVIEWER_KEY))


@pytest.fixture
def no_reviewer_client():
    return TestClient(create_app(api_key=PROPOSER_KEY))


def _create_document(client, doc_id="doc-1", text="solar panel installation guide", auth=PROPOSER_AUTH):
    response = client.post(
        "/documents",
        headers=auth,
        json={"id": doc_id, "title": f"Title {doc_id}", "text": text},
    )
    assert response.status_code == 202
    return response.json()["action_id"]


def test_health_is_public_and_docs_disabled(client):
    assert client.get("/health").status_code == 200
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def test_auth_required(client):
    assert client.get("/documents").status_code == 401
    assert client.get("/documents", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/search", params={"q": "solar"}).status_code == 401
    assert client.post("/documents", json={}).status_code == 401


def test_reviewer_cannot_propose(client):
    response = client.post(
        "/documents", headers=REVIEWER_AUTH, json={"id": "doc-1", "title": "T", "text": "x"}
    )
    assert response.status_code == 403


def test_requester_cannot_approve_reject_or_rollback(client):
    action_id = _create_document(client)
    assert client.post(f"/actions/{action_id}/approve", headers=PROPOSER_AUTH).status_code == 403
    assert client.post(f"/actions/{action_id}/reject", headers=PROPOSER_AUTH).status_code == 403
    assert client.post("/agent/rollback/batch-1", headers=PROPOSER_AUTH).status_code == 403
    # nothing mutated without a reviewer decision
    assert client.get("/documents", headers=PROPOSER_AUTH).json() == []


def test_approval_endpoints_disabled_without_reviewer(no_reviewer_client):
    action_id = _create_document(no_reviewer_client)
    assert no_reviewer_client.post(f"/actions/{action_id}/approve", headers=PROPOSER_AUTH).status_code == 503
    assert no_reviewer_client.post(f"/actions/{action_id}/reject", headers=PROPOSER_AUTH).status_code == 503
    assert no_reviewer_client.post("/agent/rollback/batch-1", headers=PROPOSER_AUTH).status_code == 503


def test_missing_approval_means_no_mutation(client):
    _create_document(client)
    assert client.get("/documents", headers=PROPOSER_AUTH).json() == []


def test_rejected_document_is_never_stored(client):
    action_id = _create_document(client)
    response = client.post(f"/actions/{action_id}/reject", headers=REVIEWER_AUTH)
    assert response.status_code == 200
    assert response.json()["status"] == "rejected"
    assert client.get("/documents", headers=PROPOSER_AUTH).json() == []
    assert client.post(f"/actions/{action_id}/approve", headers=REVIEWER_AUTH).status_code == 409


def test_reviewer_can_approve_and_double_approve_conflicts(client):
    action_id = _create_document(client)
    response = client.post(f"/actions/{action_id}/approve", headers=REVIEWER_AUTH)
    assert response.status_code == 200
    documents = client.get("/documents", headers=PROPOSER_AUTH).json()
    assert [doc["id"] for doc in documents] == ["doc-1"]
    assert client.post(f"/actions/{action_id}/approve", headers=REVIEWER_AUTH).status_code == 409


def test_reviewer_can_retrieve_exact_pending_preview(client):
    action_id = _create_document(client)
    preview = client.get(f"/actions/{action_id}", headers=REVIEWER_AUTH)
    assert preview.status_code == 200
    body = preview.json()
    assert body["payload"]["id"] == "doc-1"
    assert len(body["digest"]) == 64
    assert client.get("/actions/action-99", headers=REVIEWER_AUTH).status_code == 404


def test_provider_failure_is_typed_and_atomic():
    client = TestClient(
        create_app(api_key=PROPOSER_KEY, reviewer_api_key=REVIEWER_KEY, provider=SelectiveFailProvider())
    )
    action_id = _create_document(client)
    response = client.post(f"/actions/{action_id}/approve", headers=REVIEWER_AUTH)
    assert response.status_code == 502
    # no partial state, coherent failure status, coherent retry behavior
    assert client.get("/documents", headers=PROPOSER_AUTH).json() == []
    search = client.get("/search", headers=PROPOSER_AUTH, params={"q": "solar"})
    assert search.status_code == 200
    assert search.json() == []
    preview = client.get(f"/actions/{action_id}", headers=REVIEWER_AUTH).json()
    assert preview["status"] == "failed"
    assert client.post(f"/actions/{action_id}/approve", headers=REVIEWER_AUTH).status_code == 409


def test_always_failing_provider_returns_typed_search_error():
    client = TestClient(
        create_app(api_key=PROPOSER_KEY, reviewer_api_key=REVIEWER_KEY, provider=FailingProvider())
    )
    response = client.get("/search", headers=PROPOSER_AUTH, params={"q": "solar"})
    assert response.status_code == 502


def test_duplicate_document_id_conflicts_on_approval(client):
    first = _create_document(client, doc_id="doc-1")
    client.post(f"/actions/{first}/approve", headers=REVIEWER_AUTH)
    second = _create_document(client, doc_id="doc-1", text="different text")
    assert client.post(f"/actions/{second}/approve", headers=REVIEWER_AUTH).status_code == 409


def test_search_finds_approved_documents(client):
    solar = _create_document(client, doc_id="solar", text="solar panel installation and mounting")
    client.post(f"/actions/{solar}/approve", headers=REVIEWER_AUTH)
    battery = _create_document(client, doc_id="battery", text="battery storage bank capacity")
    client.post(f"/actions/{battery}/approve", headers=REVIEWER_AUTH)
    response = client.get("/search", headers=PROPOSER_AUTH, params={"q": "solar panels"})
    assert response.status_code == 200
    results = response.json()
    assert results[0]["id"] == "solar"
    assert results[0]["score"] > results[1]["score"]


def test_search_validates_query_and_limit(client):
    assert client.get("/search", headers=PROPOSER_AUTH, params={"q": "  "}).status_code == 422
    assert client.get("/search", headers=PROPOSER_AUTH, params={"q": "solar", "limit": 0}).status_code == 422
    assert client.get("/search", headers=PROPOSER_AUTH, params={"q": "solar", "limit": 51}).status_code == 422


def test_invalid_document_payload_is_422(client):
    response = client.post("/documents", headers=PROPOSER_AUTH, json={"id": "doc-1"})
    assert response.status_code == 422


def test_actions_list_shows_statuses(client):
    action_id = _create_document(client)
    client.post(f"/actions/{action_id}/approve", headers=REVIEWER_AUTH)
    actions = client.get("/actions", headers=PROPOSER_AUTH).json()
    assert actions == [{"id": action_id, "kind": "create_document", "status": "approved"}]


def test_app_requires_distinct_nonempty_capabilities():
    with pytest.raises(ValueError):
        create_app(api_key="")
    with pytest.raises(ValueError):
        create_app(api_key=PROPOSER_KEY, reviewer_api_key=PROPOSER_KEY)
    with pytest.raises(ValueError):
        create_app(api_key=PROPOSER_KEY, reviewer_api_key="")
