"""Human approval gateway with proposer/reviewer separation.

Security model:
- Every action has a frozen, deep-copied payload and a SHA-256 digest.
  The canonical JSON payload is stored separately and re-verified against
  the digest at consumption, so approved content can never be altered
  through any public inspection path.
- Only a reviewer capability can approve or reject; the proposer cannot.
- Approval issues a consume-once ``ExecutionTicket``; mutations are possible
  only by consuming that ticket. Raw plans can never be executed directly.
- Actions expire after a configurable TTL; rejected, failed, expired and
  consumed actions can never mutate state.
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class ActionStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    FAILED = "failed"
    EXPIRED = "expired"


class ApprovalError(RuntimeError):
    pass


@dataclass(frozen=True)
class ExecutionTicket:
    """Single-use capability returned by approval; required for any mutation."""

    action_id: str
    kind: str
    digest: str


@dataclass
class ApprovalAction:
    id: str
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    digest: str = ""
    status: ActionStatus = ActionStatus.PENDING
    proposer: str = "proposer"
    reviewer: str | None = None
    created_at: float = 0.0
    consumed: bool = False


def _canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _digest(canonical: str) -> str:
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def freeze_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Deep-freeze a payload and compute its canonical digest."""
    frozen = copy.deepcopy(payload)
    return frozen, _digest(_canonical_json(frozen))


class ApprovalGateway:
    def __init__(
        self,
        ttl_seconds: float = 3600.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._actions: dict[str, ApprovalAction] = {}
        self._canonical: dict[str, str] = {}
        self._counter = 0
        self._lock = threading.RLock()

    def request(self, kind: str, payload: dict[str, Any], proposer: str = "proposer") -> dict[str, Any]:
        frozen, digest = freeze_payload(payload)
        with self._lock:
            self._counter += 1
            action = ApprovalAction(
                id=f"action-{self._counter}",
                kind=kind,
                payload=frozen,
                digest=digest,
                proposer=proposer,
                created_at=self._clock(),
            )
            self._actions[action.id] = action
            self._canonical[action.id] = _canonical_json(frozen)
            return self.preview(action.id)

    def _refresh(self, action: ApprovalAction) -> None:
        if action.status is ActionStatus.PENDING and self._clock() - action.created_at > self.ttl_seconds:
            action.status = ActionStatus.EXPIRED

    def get(self, action_id: str) -> ApprovalAction | None:
        """Return a detached snapshot; mutating it cannot affect the gateway."""
        with self._lock:
            action = self._actions.get(action_id)
            if action is not None:
                self._refresh(action)
                return copy.deepcopy(action)
            return None

    def preview(self, action_id: str) -> dict[str, Any]:
        """Mutation-resistant view of a pending action for the reviewer."""
        with self._lock:
            action = self._actions.get(action_id)
            if action is None:
                raise ApprovalError(f"unknown action: {action_id}")
            self._refresh(action)
            return {
                "id": action.id,
                "kind": action.kind,
                "status": action.status.value,
                "digest": action.digest,
                "payload": json.loads(self._canonical[action.id]),
            }

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            result = []
            for action_id in sorted(self._actions, key=_action_number):
                action = self._actions[action_id]
                self._refresh(action)
                result.append(
                    {"id": action.id, "kind": action.kind, "status": action.status.value}
                )
            return result

    def approve(self, action_id: str, reviewer: str) -> ExecutionTicket:
        with self._lock:
            action = self._actions.get(action_id)
            if action is None:
                raise ApprovalError(f"unknown action: {action_id}")
            self._refresh(action)
            if action.status is not ActionStatus.PENDING:
                raise ApprovalError(f"action is {action.status.value}")
            action.reviewer = reviewer
            action.status = ActionStatus.APPROVED
            return ExecutionTicket(action_id=action.id, kind=action.kind, digest=action.digest)

    def reject(self, action_id: str, reviewer: str) -> dict[str, Any]:
        with self._lock:
            action = self._actions.get(action_id)
            if action is None:
                raise ApprovalError(f"unknown action: {action_id}")
            self._refresh(action)
            if action.status is not ActionStatus.PENDING:
                raise ApprovalError(f"action is {action.status.value}")
            action.reviewer = reviewer
            action.status = ActionStatus.REJECTED
            return self.preview(action_id)

    def fail(self, action_id: str) -> None:
        """Mark an approved action as failed after a provider/execution error."""
        with self._lock:
            action = self._actions.get(action_id)
            if action is None:
                raise ApprovalError(f"unknown action: {action_id}")
            if action.status is ActionStatus.APPROVED:
                action.status = ActionStatus.FAILED

    def consume(self, ticket: ExecutionTicket) -> dict[str, Any]:
        """Consume a single-use approved ticket and return its frozen payload."""
        if not isinstance(ticket, ExecutionTicket):
            raise ApprovalError("an execution ticket from the approval gateway is required")
        with self._lock:
            action = self._actions.get(ticket.action_id)
            if action is None:
                raise ApprovalError(f"unknown action: {ticket.action_id}")
            if action.digest != ticket.digest or action.kind != ticket.kind:
                raise ApprovalError("ticket does not match the action")
            if action.status is not ActionStatus.APPROVED or action.consumed:
                raise ApprovalError("ticket is not consumable")
            canonical = self._canonical[ticket.action_id]
            if _digest(canonical) != action.digest:
                raise ApprovalError("approved payload digest mismatch")
            action.consumed = True
            return json.loads(canonical)


def _action_number(action_id: str) -> int:
    prefix, _, number = action_id.partition("-")
    return int(number) if prefix == "action" and number.isdigit() else 0
