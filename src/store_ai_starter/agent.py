"""Store admin agent: dry-run planning and approval-gated execution.

Security model:
- Planning never mutates state; it only writes an audit draft.
- ``request_execution`` validates the plan, resolves every target to a stable
  item ID with expected slug/version/provenance, detects conflicting
  operations and freezes the canonical payload with a digest.
- ``execute``/``rollback`` accept only a consume-once ``ExecutionTicket`` from
  the approval gateway — raw plans can never be executed directly.
- Before any mutation, every target is revalidated (stable ID, slug, version,
  provenance); stale, ambiguous or conflicting operations abort the whole
  execution without changes.
- ``ai_generated`` is immutable creation provenance: AI updates never change
  it, so originally manual items keep their deletion protection forever.
- Rollback reverts create actions only — updates are not reverted.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from .approval import ApprovalError, ApprovalGateway, ExecutionTicket
from .catalog import CatalogStore
from .llm import LlmProvider

logger = logging.getLogger(__name__)

MAX_ID_LENGTH = 200
MAX_TEXT_LENGTH = 2000
MAX_ITEMS = 100
MAX_CONTEXT_ITEMS = 200
SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

PLAN_KEYS = {"plan_summary", "create_items", "update_items", "delete_items", "batch_id"}
CREATE_KEYS = {"name", "slug", "description", "meta_title", "meta_description"}
UPDATE_KEYS = {"slug_or_name_lookup", "new_description", "new_meta_title", "new_meta_description"}
DELETE_KEYS = {"slug_or_name_lookup"}
TEXT_FIELDS = ("description", "meta_title", "meta_description")

PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "plan_summary": {"type": "string"},
        "create_items": {"type": "array"},
        "update_items": {"type": "array"},
        "delete_items": {"type": "array"},
    },
}


@dataclass
class AuditEntry:
    action: str
    batch_id: str
    detail: dict[str, Any]
    success: bool


class AgentError(RuntimeError):
    pass


def _check_text(value: Any, field: str, *, required: bool) -> str | None:
    if value is None:
        if required:
            raise AgentError(f"{field} is required and must be a non-blank string")
        return None
    if not isinstance(value, str):
        raise AgentError(f"{field} must be a string or null")
    if required and not value.strip():
        raise AgentError(f"{field} must not be blank")
    if len(value) > MAX_TEXT_LENGTH:
        raise AgentError(f"{field} exceeds {MAX_TEXT_LENGTH} characters")
    return value


def _check_identifier(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AgentError(f"{field} must be a non-blank string")
    if len(value) > MAX_ID_LENGTH:
        raise AgentError(f"{field} exceeds {MAX_ID_LENGTH} characters")
    return value


def _check_keys(item: dict[str, Any], allowed: set[str], kind: str) -> None:
    unknown = set(item) - allowed
    if unknown:
        raise AgentError(f"unknown fields in {kind} item: {sorted(unknown)}")


def validate_plan(plan: Any) -> dict[str, Any]:
    """Strict typed validation of the complete plan before any mutation."""
    if not isinstance(plan, dict):
        raise AgentError("plan must be a JSON object")
    unknown = set(plan) - PLAN_KEYS
    if unknown:
        raise AgentError(f"unknown plan fields: {sorted(unknown)}")
    if "plan_summary" in plan:
        _check_text(plan["plan_summary"], "plan_summary", required=False)
    if "batch_id" in plan:
        _check_identifier(plan["batch_id"], "batch_id")
    for key in ("create_items", "update_items", "delete_items"):
        items = plan.get(key)
        if not isinstance(items, list):
            raise AgentError(f"plan field {key} is required and must be a list")
        if len(items) > MAX_ITEMS:
            raise AgentError(f"plan field {key} exceeds {MAX_ITEMS} items")
        for item in items:
            if not isinstance(item, dict):
                raise AgentError(f"{key} entries must be objects")

    seen_targets: set[str] = set()
    for item in plan["create_items"]:
        _check_keys(item, CREATE_KEYS, "create")
        name = _check_identifier(item.get("name"), "create.name")
        slug = _check_identifier(item.get("slug"), "create.slug")
        if not SLUG_RE.match(slug):
            raise AgentError(f"create.slug must be a safe identifier: {slug!r}")
        for field in TEXT_FIELDS:
            _check_text(item.get(field), f"create.{field}", required=False)
        if slug.lower() in seen_targets or name.lower() in seen_targets:
            raise AgentError(f"conflicting create operations for {slug!r}")
        seen_targets.add(slug.lower())
        seen_targets.add(name.lower())

    for key in ("update_items", "delete_items"):
        allowed = UPDATE_KEYS if key == "update_items" else DELETE_KEYS
        for item in plan[key]:
            _check_keys(item, allowed, key)
            lookup = _check_identifier(item.get("slug_or_name_lookup"), f"{key}.slug_or_name_lookup")
            marker = lookup.lower()
            if marker in seen_targets:
                raise AgentError(f"conflicting or duplicate operations for {lookup!r}")
            seen_targets.add(marker)
            if key == "update_items":
                changes = {
                    field: item.get(f"new_{field}")
                    for field in TEXT_FIELDS
                    if item.get(f"new_{field}") is not None
                }
                for field in TEXT_FIELDS:
                    _check_text(item.get(f"new_{field}"), f"update.new_{field}", required=False)
                if not changes:
                    raise AgentError("update item must change at least one field (null means unchanged)")
    return plan


@dataclass
class AuditEntry:
    action: str
    batch_id: str
    detail: dict[str, Any]
    success: bool


class AgentService:
    def __init__(
        self, llm: LlmProvider, catalog: CatalogStore, approvals: ApprovalGateway
    ) -> None:
        self.llm = llm
        self.catalog = catalog
        self.approvals = approvals
        self.audit: list[AuditEntry] = []
        self._batch_counter = 0

    def _next_batch(self) -> str:
        self._batch_counter += 1
        return f"batch-{self._batch_counter}"

    def _log(
        self, action: str, batch_id: str, detail: dict[str, Any], success: bool = True
    ) -> None:
        self.audit.append(
            AuditEntry(action=action, batch_id=batch_id, detail=detail, success=success)
        )

    async def plan(self, command: str) -> dict[str, Any]:
        """Dry-run: produce, strictly validate and audit a JSON execution plan."""
        batch_id = self._next_batch()
        # Bound the catalog context sent to the LLM (names/slugs/provenance).
        items = self.catalog.list()
        if len(items) > MAX_CONTEXT_ITEMS:
            items = items[:MAX_CONTEXT_ITEMS]
        context = json.dumps(
            [
                {"name": item.name, "slug": item.slug, "ai_generated": item.ai_generated}
                for item in items
            ]
        )
        try:
            response = await self.llm.generate_structured_json(
                system_prompt=(
                    "You are a store administration agent. Output only JSON matching "
                    "the provided plan schema. Never invent fields outside the schema."
                ),
                user_prompt=f"Catalog: {context}\nCommand: {command}",
                schema=PLAN_SCHEMA,
            )
            plan = json.loads(response)
            validate_plan(plan)
        except AgentError:
            self._log("agent:plan", batch_id, {"command": command, "error": "invalid plan"}, success=False)
            raise
        except Exception as exc:
            self._log("agent:plan", batch_id, {"command": command, "error": str(exc)}, success=False)
            raise AgentError(f"LLM failed to produce a plan: {exc}") from exc
        plan["batch_id"] = batch_id
        self._log("agent:plan", batch_id, {"command": command, "plan": plan})
        return plan

    def request_execution(self, plan: dict[str, Any]) -> dict[str, Any]:
        """Resolve targets to stable IDs and freeze the canonical pending payload."""
        validate_plan(plan)
        operations: list[dict[str, Any]] = []
        targeted: set[int] = set()

        for item in plan["create_items"]:
            operations.append(
                {
                    "op": "create",
                    "name": item["name"],
                    "slug": item["slug"],
                    "description": item.get("description"),
                    "meta_title": item.get("meta_title"),
                    "meta_description": item.get("meta_description"),
                }
            )

        for key, op_name in (("update_items", "update"), ("delete_items", "delete")):
            for item in plan[key]:
                matches = self.catalog.lookup_all(item["slug_or_name_lookup"])
                if not matches:
                    raise AgentError(f"target not found: {item['slug_or_name_lookup']!r}")
                if len(matches) > 1:
                    raise AgentError(f"ambiguous target: {item['slug_or_name_lookup']!r}")
                target = matches[0]
                if target.id in targeted:
                    raise AgentError(f"conflicting operations on item {target.id}")
                targeted.add(target.id)
                if op_name == "delete" and not target.ai_generated:
                    raise AgentError(f"manual item cannot be deleted: {target.id}")
                operation: dict[str, Any] = {
                    "op": op_name,
                    "item_id": target.id,
                    "expected_slug": target.slug,
                    "expected_version": target.version,
                }
                if op_name == "update":
                    operation["changes"] = {
                        field: item[f"new_{field}"]
                        for field in TEXT_FIELDS
                        if item.get(f"new_{field}") is not None
                    }
                else:
                    operation["expected_ai_generated"] = target.ai_generated
                operations.append(operation)

        frozen = {
            "batch_id": plan["batch_id"],
            "plan_summary": plan.get("plan_summary"),
            "operations": operations,
        }
        return self.approvals.request("agent_execute", frozen)

    def execute(self, ticket: ExecutionTicket) -> dict[str, Any]:
        """Consume an approved ticket and apply its frozen plan with stale checks."""
        try:
            payload = self.approvals.consume(ticket)
        except ApprovalError as exc:
            raise AgentError(str(exc)) from exc
        if ticket.kind != "agent_execute":
            raise AgentError(f"unexpected ticket kind: {ticket.kind}")
        batch_id = str(payload["batch_id"])
        operations = payload["operations"]

        # Phase 1: validate every target before any mutation.
        targeted: set[int] = set()
        for operation in operations:
            if operation["op"] == "create":
                continue
            item = self.catalog.get(operation["item_id"])
            if item is None:
                raise AgentError(f"stale target: item {operation['item_id']} no longer exists")
            if item.slug != operation["expected_slug"] or item.version != operation["expected_version"]:
                raise AgentError(f"stale target: item {item.id} changed since approval")
            if operation["op"] == "delete" and (
                not item.ai_generated or item.ai_generated != operation["expected_ai_generated"]
            ):
                raise AgentError(f"provenance mismatch on item {item.id}")
            if item.id in targeted:
                raise AgentError(f"conflicting operations on item {item.id}")
            targeted.add(item.id)

        # Phase 2: apply.
        changes: list[dict[str, Any]] = []
        for operation in operations:
            if operation["op"] == "create":
                if self.catalog.lookup(operation["slug"]) or self.catalog.lookup(operation["name"]):
                    logger.warning("agent: create skipped, slug/name already exists: %s", operation["slug"])
                    continue
                created = self.catalog.add(
                    name=operation["name"],
                    slug=operation["slug"],
                    description=operation.get("description"),
                    meta_title=operation.get("meta_title"),
                    meta_description=operation.get("meta_description"),
                    ai_generated=True,
                )
                changes.append({"action": "create", "item_id": created.id, "name": created.name})
            elif operation["op"] == "update":
                self.catalog.update_fields(operation["item_id"], operation["changes"])
                changes.append(
                    {"action": "update", "item_id": operation["item_id"], "name": operation["expected_slug"]}
                )
            else:
                self.catalog.delete(operation["item_id"])
                changes.append(
                    {"action": "delete", "item_id": operation["item_id"], "name": operation["expected_slug"]}
                )

        self._log("agent:execute", batch_id, {"plan": payload, "changes": changes})
        return {"batch_id": batch_id, "changes": changes}

    def rollback(self, ticket: ExecutionTicket) -> int:
        """Consume an approved rollback ticket; revert create actions only."""
        try:
            payload = self.approvals.consume(ticket)
        except ApprovalError as exc:
            raise AgentError(str(exc)) from exc
        if ticket.kind != "agent_rollback":
            raise AgentError(f"unexpected ticket kind: {ticket.kind}")
        batch_id = str(payload["batch_id"])
        entry = next(
            (
                entry
                for entry in reversed(self.audit)
                if entry.action == "agent:execute"
                and entry.batch_id == batch_id
                and entry.success
            ),
            None,
        )
        if entry is None:
            raise AgentError(f"execution record not found: {batch_id}")
        deleted = 0
        for change in entry.detail.get("changes", []):
            if change.get("action") != "create":
                continue
            item = self.catalog.get(change["item_id"])
            if item is not None and item.ai_generated:
                self.catalog.delete(item.id)
                deleted += 1
        self._log("agent:rollback", batch_id, {"rolled_back_count": deleted})
        return deleted
