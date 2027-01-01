import copy

import pytest

from store_ai_starter.approval import (
    ActionStatus,
    ApprovalError,
    ApprovalGateway,
    ExecutionTicket,
    freeze_payload,
)


def test_request_freezes_payload_and_digest():
    gateway = ApprovalGateway()
    payload = {"create_items": [{"name": "A", "slug": "a"}]}
    preview = gateway.request("agent_execute", payload)
    payload["create_items"][0]["slug"] = "mutated"
    payload["extra"] = True
    stored = gateway.preview(preview["id"])
    assert stored["payload"]["create_items"][0]["slug"] == "a"
    assert "extra" not in stored["payload"]
    expected_frozen, expected_digest = freeze_payload(stored["payload"])
    assert stored["digest"] == expected_digest
    assert expected_frozen == stored["payload"]


def test_preview_returns_independent_copy():
    gateway = ApprovalGateway()
    preview = gateway.request("create_document", {"id": "doc-1"})
    preview["payload"]["id"] = "changed"
    assert gateway.preview(preview["id"])["payload"]["id"] == "doc-1"


def test_approve_issues_consume_once_ticket():
    gateway = ApprovalGateway()
    preview = gateway.request("agent_execute", {"batch_id": "batch-1"})
    ticket = gateway.approve(preview["id"], reviewer="reviewer")
    assert isinstance(ticket, ExecutionTicket)
    payload = gateway.consume(ticket)
    assert payload == {"batch_id": "batch-1"}
    with pytest.raises(ApprovalError):
        gateway.consume(ticket)


def test_raw_plan_cannot_be_consumed():
    gateway = ApprovalGateway()
    with pytest.raises(ApprovalError):
        gateway.consume({"batch_id": "batch-1"})
    with pytest.raises(ApprovalError):
        gateway.consume(ExecutionTicket(action_id="action-1", kind="agent_execute", digest="wrong"))


def test_double_approve_and_reject_after_approve_conflict():
    gateway = ApprovalGateway()
    preview = gateway.request("create_document", {"id": "doc-1"})
    gateway.approve(preview["id"], reviewer="reviewer")
    with pytest.raises(ApprovalError):
        gateway.approve(preview["id"], reviewer="reviewer")
    with pytest.raises(ApprovalError):
        gateway.reject(preview["id"], reviewer="reviewer")


def test_rejected_action_cannot_be_approved_or_consumed():
    gateway = ApprovalGateway()
    preview = gateway.request("create_document", {"id": "doc-1"})
    gateway.reject(preview["id"], reviewer="reviewer")
    with pytest.raises(ApprovalError):
        gateway.approve(preview["id"], reviewer="reviewer")
    action = gateway.get(preview["id"])
    assert action.status is ActionStatus.REJECTED


def test_unknown_action():
    gateway = ApprovalGateway()
    with pytest.raises(ApprovalError):
        gateway.approve("action-99", reviewer="reviewer")
    with pytest.raises(ApprovalError):
        gateway.preview("action-99")


def test_expiry():
    now = [1000.0]
    gateway = ApprovalGateway(ttl_seconds=10, clock=lambda: now[0])
    preview = gateway.request("create_document", {"id": "doc-1"})
    now[0] += 11
    assert gateway.get(preview["id"]).status is ActionStatus.EXPIRED
    with pytest.raises(ApprovalError):
        gateway.approve(preview["id"], reviewer="reviewer")
    with pytest.raises(ApprovalError):
        gateway.reject(preview["id"], reviewer="reviewer")


def test_fail_marks_approved_action_failed():
    gateway = ApprovalGateway()
    preview = gateway.request("create_document", {"id": "doc-1"})
    ticket = gateway.approve(preview["id"], reviewer="reviewer")
    gateway.fail(preview["id"])
    assert gateway.get(preview["id"]).status is ActionStatus.FAILED
    with pytest.raises(ApprovalError):
        gateway.consume(ticket)


def test_freeze_payload_is_deep_and_deterministic():
    payload = {"a": {"b": [1, 2]}}
    frozen, digest = freeze_payload(payload)
    payload["a"]["b"].append(3)
    assert frozen == {"a": {"b": [1, 2]}}
    assert freeze_payload(copy.deepcopy(frozen))[1] == digest
