import json

import pytest
from fastapi.testclient import TestClient

from store_ai_starter.app import create_app
from store_ai_starter.catalog import CatalogStore
from store_ai_starter.llm import DummyLlmProvider

PROPOSER_KEY = "proposer-key"
REVIEWER_KEY = "reviewer-key"
PROPOSER_AUTH = {"X-API-Key": PROPOSER_KEY}
REVIEWER_AUTH = {"X-API-Key": REVIEWER_KEY}


@pytest.fixture
def catalog():
    return CatalogStore()


@pytest.fixture
def client(catalog):
    return TestClient(create_app(api_key=PROPOSER_KEY, reviewer_api_key=REVIEWER_KEY, catalog=catalog))


def _plan(client, command):
    response = client.post("/agent/plan", headers=PROPOSER_AUTH, json={"command": command})
    assert response.status_code == 200
    return response.json()


def _delete_plan(target):
    return json.dumps(
        {
            "plan_summary": "delete",
            "create_items": [],
            "update_items": [],
            "delete_items": [{"slug_or_name_lookup": target}],
        }
    )


def test_plan_is_dry_run_with_frozen_preview(client, catalog):
    body = _plan(client, "create a demo item")
    assert body["status"] == "pending"
    assert body["plan"]["operations"][0]["op"] == "create"
    assert len(body["digest"]) == 64
    assert catalog.list() == []


def test_requester_cannot_approve_agent_plan(client, catalog):
    body = _plan(client, "create a demo item")
    assert client.post(f"/actions/{body['action_id']}/approve", headers=PROPOSER_AUTH).status_code == 403
    assert catalog.list() == []
    approved = client.post(f"/actions/{body['action_id']}/approve", headers=REVIEWER_AUTH)
    assert approved.status_code == 200
    created = catalog.lookup("demo-item")
    assert created is not None and created.ai_generated is True
    audit = client.get("/agent/audit", headers=PROPOSER_AUTH).json()
    assert [entry["action"] for entry in audit] == ["agent:plan", "agent:execute"]


def test_rejected_plan_applies_nothing(client, catalog):
    body = _plan(client, "create a demo item")
    rejected = client.post(f"/actions/{body['action_id']}/reject", headers=REVIEWER_AUTH)
    assert rejected.json()["status"] == "rejected"
    assert catalog.list() == []


def test_double_approval_conflicts(client):
    body = _plan(client, "create a demo item")
    assert client.post(f"/actions/{body['action_id']}/approve", headers=REVIEWER_AUTH).status_code == 200
    assert client.post(f"/actions/{body['action_id']}/approve", headers=REVIEWER_AUTH).status_code == 409


def test_delete_only_removes_ai_generated(client, catalog):
    ai_item = catalog.add(name="Old Item", slug="old-item", ai_generated=True)
    manual = catalog.add(name="Manual", slug="manual")
    body = _plan(client, "delete old-item")
    client.post(f"/actions/{body['action_id']}/approve", headers=REVIEWER_AUTH)
    assert catalog.get(ai_item.id) is None
    assert catalog.get(manual.id) is not None


def test_manual_item_delete_is_blocked(client, catalog):
    manual = catalog.add(name="Old Item", slug="old-item", ai_generated=False)
    response = client.post("/agent/plan", headers=PROPOSER_AUTH, json={"command": "delete old-item"})
    assert response.status_code == 502
    assert catalog.get(manual.id) is not None


def test_manual_item_keeps_protection_after_ai_update(catalog):
    manual = catalog.add(name="Existing", slug="existing", description="old")
    llm = DummyLlmProvider(responses={"delete": _delete_plan("existing")})
    client = TestClient(create_app(api_key=PROPOSER_KEY, reviewer_api_key=REVIEWER_KEY, catalog=catalog, llm=llm))
    body = _plan(client, "update existing")
    client.post(f"/actions/{body['action_id']}/approve", headers=REVIEWER_AUTH)
    assert catalog.get(manual.id).description == "Updated description"
    assert catalog.get(manual.id).ai_generated is False
    response = client.post("/agent/plan", headers=PROPOSER_AUTH, json={"command": "delete existing"})
    assert response.status_code == 502
    assert catalog.get(manual.id) is not None


def test_retargeting_is_rejected(client, catalog):
    llm = DummyLlmProvider(responses={"delete": _delete_plan("victim")})
    client = TestClient(create_app(api_key=PROPOSER_KEY, reviewer_api_key=REVIEWER_KEY, catalog=catalog, llm=llm))
    victim = catalog.add(name="Victim", slug="victim", ai_generated=True)
    body = _plan(client, "delete victim")
    catalog.delete(victim.id)
    replacement = catalog.add(name="Victim", slug="victim", ai_generated=True)
    response = client.post(f"/actions/{body['action_id']}/approve", headers=REVIEWER_AUTH)
    assert response.status_code == 409
    assert catalog.get(replacement.id) is not None


def test_conflicting_plan_is_rejected_before_mutation(catalog):
    conflicting = json.dumps(
        {
            "plan_summary": "conflict",
            "create_items": [],
            "update_items": [{"slug_or_name_lookup": "existing", "new_description": "x"}],
            "delete_items": [{"slug_or_name_lookup": "existing"}],
        }
    )
    llm = DummyLlmProvider(responses={"update": conflicting})
    catalog.add(name="Existing", slug="existing")
    client = TestClient(create_app(api_key=PROPOSER_KEY, reviewer_api_key=REVIEWER_KEY, catalog=catalog, llm=llm))
    response = client.post("/agent/plan", headers=PROPOSER_AUTH, json={"command": "update existing"})
    assert response.status_code == 502
    assert len(catalog.list()) == 1


def test_rollback_requires_reviewer(client, catalog):
    body = _plan(client, "create a demo item")
    client.post(f"/actions/{body['action_id']}/approve", headers=REVIEWER_AUTH)
    batch_id = body["plan"]["batch_id"]
    assert client.post(f"/agent/rollback/{batch_id}", headers=PROPOSER_AUTH).status_code == 403
    response = client.post(f"/agent/rollback/{batch_id}", headers=REVIEWER_AUTH)
    assert response.status_code == 200
    assert response.json()["rolled_back_count"] == 1
    assert catalog.lookup("demo-item") is None
    assert client.post("/agent/rollback/batch-99", headers=REVIEWER_AUTH).status_code == 404


def test_agent_plan_validates_command(client):
    assert client.post("/agent/plan", headers=PROPOSER_AUTH, json={"command": ""}).status_code == 422
