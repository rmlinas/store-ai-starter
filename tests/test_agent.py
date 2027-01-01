import asyncio

import pytest

from store_ai_starter.agent import AgentError, AgentService, validate_plan
from store_ai_starter.approval import ApprovalGateway
from store_ai_starter.catalog import CatalogStore
from store_ai_starter.llm import DummyLlmProvider


@pytest.fixture
def catalog():
    return CatalogStore()


@pytest.fixture
def service(catalog):
    return AgentService(DummyLlmProvider(), catalog, ApprovalGateway())


def make_plan(service, command="create a demo item"):
    return asyncio.run(service.plan(command))


def approve(service, preview):
    return service.approvals.approve(preview["id"], reviewer="reviewer")


def execute_approved(service, plan):
    preview = service.request_execution(plan)
    return service.execute(approve(service, preview))


def rollback_ticket(service, batch_id):
    preview = service.approvals.request("agent_rollback", {"batch_id": batch_id}, proposer="reviewer")
    return service.approvals.approve(preview["id"], reviewer="reviewer")


def test_plan_is_dry_run(service, catalog):
    plan = make_plan(service)
    assert plan["create_items"][0]["slug"] == "demo-item"
    assert plan["batch_id"] == "batch-1"
    assert catalog.list() == []
    assert [entry.action for entry in service.audit] == ["agent:plan"]
    assert service.audit[0].success is True


def test_plan_llm_error_is_logged(catalog):
    service = AgentService(DummyLlmProvider(responses={"create": "{not json"}), catalog, ApprovalGateway())
    with pytest.raises(AgentError):
        make_plan(service)
    assert service.audit[0].success is False


@pytest.mark.parametrize(
    "payload",
    [
        '{"create_items": "not-a-list", "update_items": [], "delete_items": []}',
        '{"create_items": ["not-an-object"], "update_items": [], "delete_items": []}',
        '{"create_items": [{"name": "X"}], "update_items": [], "delete_items": []}',
        '{"create_items": [], "update_items": [{"new_description": "x"}], "delete_items": []}',
        '{"create_items": [], "update_items": [], "delete_items": [{"slug_or_name_lookup": 5}]}',
        "[1, 2, 3]",
        '{"plan_summary": {"nested": "object"}, "create_items": [], "update_items": [], "delete_items": []}',
        '{"create_items": [{"name": "X", "slug": "x", "description": {"dict": true}}], "update_items": [], "delete_items": []}',
        '{"create_items": [], "update_items": [], "delete_items": [], "unknown_key": 1}',
        '{"create_items": [{"name": "X", "slug": "x", "unexpected": 1}], "update_items": [], "delete_items": []}',
        '{"create_items": [{"name": "  ", "slug": "x"}], "update_items": [], "delete_items": []}',
        '{"create_items": [{"name": "X", "slug": "not a slug!"}], "update_items": [], "delete_items": []}',
        '{"create_items": [{"name": "' + "A" * 201 + '", "slug": "x"}], "update_items": [], "delete_items": []}',
        '{"create_items": [], "update_items": [{"slug_or_name_lookup": "x"}], "delete_items": []}',
        '{"create_items": [], "update_items": [{"slug_or_name_lookup": "x", "new_description": null}], "delete_items": []}',
    ],
)
def test_plan_malformed_structures_rejected(catalog, payload):
    service = AgentService(DummyLlmProvider(responses={"create": payload}), catalog, ApprovalGateway())
    with pytest.raises(AgentError):
        make_plan(service)
    assert service.audit[0].success is False
    assert catalog.list() == []


def test_plan_explicit_null_optional_fields_are_valid():
    plan = {
        "plan_summary": "ok",
        "create_items": [{"name": "X", "slug": "x", "description": None, "meta_title": None}],
        "update_items": [],
        "delete_items": [],
    }
    assert validate_plan(plan) is plan


def test_plan_too_many_items_rejected():
    items = [{"name": f"Item {i}", "slug": f"item-{i}"} for i in range(101)]
    with pytest.raises(AgentError):
        validate_plan({"create_items": items, "update_items": [], "delete_items": []})


def test_request_execution_freezes_resolved_payload(service, catalog):
    ai_item = catalog.add(name="AI Item", slug="old-item", ai_generated=True)
    plan = make_plan(service, "delete old-item")
    preview = service.request_execution(plan)
    operations = preview["payload"]["operations"]
    assert operations[0]["item_id"] == ai_item.id
    assert operations[0]["expected_slug"] == "old-item"
    # mutating the caller's plan must not mutate the pending payload
    plan["delete_items"][0]["slug_or_name_lookup"] = "something-else"
    plan["batch_id"] = "changed"
    assert service.approvals.preview(preview["id"])["payload"]["batch_id"] == "batch-1"


def test_execute_raw_plan_is_rejected(service, catalog):
    plan = make_plan(service)
    with pytest.raises(AgentError):
        service.execute(plan)
    assert catalog.list() == []


def test_consume_once_ticket(service, catalog):
    plan = make_plan(service)
    preview = service.request_execution(plan)
    ticket = approve(service, preview)
    service.execute(ticket)
    assert catalog.lookup("demo-item") is not None
    with pytest.raises(AgentError):
        service.execute(ticket)


def test_retargeting_to_replacement_item_is_rejected(service, catalog):
    victim = catalog.add(name="Victim", slug="victim", ai_generated=True)
    plan = make_plan(service, "delete victim")
    plan["delete_items"] = [{"slug_or_name_lookup": "victim"}]
    preview = service.request_execution(plan)
    ticket = approve(service, preview)
    # replace the target with a new item carrying the same slug
    catalog.delete(victim.id)
    replacement = catalog.add(name="Victim", slug="victim", ai_generated=True)
    with pytest.raises(AgentError):
        service.execute(ticket)
    assert catalog.get(replacement.id) is not None


def test_stale_version_is_rejected(service, catalog):
    item = catalog.add(name="Existing", slug="existing", description="old")
    plan = make_plan(service, "update existing")
    preview = service.request_execution(plan)
    ticket = approve(service, preview)
    catalog.update_fields(item.id, {"description": "external edit"})
    with pytest.raises(AgentError):
        service.execute(ticket)
    assert catalog.get(item.id).description == "external edit"


def test_ambiguous_and_missing_targets_rejected(service, catalog):
    catalog.add(name="Same Name", slug="first")
    catalog.add(name="Same Name", slug="second")
    plan = make_plan(service, "update existing")
    with pytest.raises(AgentError):
        service.request_execution({**plan, "update_items": [{"slug_or_name_lookup": "Same Name", "new_description": "x"}]})
    with pytest.raises(AgentError):
        service.request_execution({**plan, "update_items": [{"slug_or_name_lookup": "missing", "new_description": "x"}]})


def test_conflicting_operations_rejected(service, catalog):
    catalog.add(name="Existing", slug="existing")
    plan = make_plan(service, "update existing")
    with pytest.raises(AgentError):
        validate_plan(
            {
                "create_items": [],
                "update_items": [{"slug_or_name_lookup": "existing", "new_description": "x"}],
                "delete_items": [{"slug_or_name_lookup": "existing"}],
            }
        )
    # two different lookups resolving to the same item
    with pytest.raises(AgentError):
        service.request_execution(
            {
                **plan,
                "update_items": [{"slug_or_name_lookup": "Existing", "new_description": "x"}],
                "delete_items": [{"slug_or_name_lookup": "existing"}],
            }
        )


def test_manual_item_keeps_delete_protection_after_ai_update(service, catalog):
    manual = catalog.add(name="Existing", slug="existing", description="old")
    execute_approved(service, make_plan(service, "update existing"))
    assert catalog.get(manual.id).description == "Updated description"
    assert catalog.get(manual.id).ai_generated is False
    protected = make_plan(service, "delete existing")
    protected["delete_items"] = [{"slug_or_name_lookup": "existing"}]
    with pytest.raises(AgentError):
        service.request_execution(protected)
    assert catalog.get(manual.id) is not None


def test_mixed_plan_preserves_manual_protection(service, catalog):
    manual = catalog.add(name="Existing", slug="existing", description="old")
    ai_item = catalog.add(name="AI Item", slug="old-item", ai_generated=True)
    plan = make_plan(service, "update existing")
    plan["delete_items"] = [{"slug_or_name_lookup": "old-item"}]
    execute_approved(service, plan)
    assert catalog.get(ai_item.id) is None
    assert catalog.get(manual.id).ai_generated is False
    with pytest.raises(AgentError):
        service.request_execution(
            {**plan, "delete_items": [{"slug_or_name_lookup": "existing"}]}
        )


def test_rollback_requires_ticket_and_reverts_creates_only(service, catalog):
    manual = catalog.add(name="Existing", slug="existing", description="old")
    plan = make_plan(service, "update existing")
    plan["create_items"] = [{"name": "New Item", "slug": "new-item"}]
    execute_approved(service, plan)
    with pytest.raises(AgentError):
        service.rollback({"batch_id": plan["batch_id"]})
    deleted = service.rollback(rollback_ticket(service, plan["batch_id"]))
    assert deleted == 1
    assert catalog.lookup("new-item") is None
    assert catalog.get(manual.id).description == "Updated description"
    with pytest.raises(AgentError):
        service.rollback(rollback_ticket(service, "batch-99"))


def test_dummy_provider_is_deterministic():
    provider = DummyLlmProvider()
    first = asyncio.run(provider.generate_structured_json("sys", "create item", {}))
    second = asyncio.run(provider.generate_structured_json("sys", "create item", {}))
    assert first == second
    assert len(provider.calls) == 2
