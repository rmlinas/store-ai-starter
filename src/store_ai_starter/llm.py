"""LLM provider interface with a deterministic dummy implementation.

No network calls, no API keys, no model downloads. Real providers implement
``LlmProvider`` and receive secrets from the environment only — never from
code or committed files.
"""

from __future__ import annotations

import json
from typing import Any, Protocol


class LlmError(RuntimeError):
    pass


class LlmProvider(Protocol):
    async def generate_structured_json(
        self, system_prompt: str, user_prompt: str, schema: dict[str, Any]
    ) -> str:
        ...


DEFAULT_CREATE_PLAN = {
    "plan_summary": "Dummy plan: create one item.",
    "create_items": [
        {
            "name": "Demo Item",
            "slug": "demo-item",
            "description": None,
            "meta_title": None,
            "meta_description": None,
        }
    ],
    "update_items": [],
    "delete_items": [],
}
DEFAULT_UPDATE_PLAN = {
    "plan_summary": "Dummy plan: update one item.",
    "create_items": [],
    "update_items": [
        {"slug_or_name_lookup": "existing", "new_description": "Updated description"}
    ],
    "delete_items": [],
}
DEFAULT_DELETE_PLAN = {
    "plan_summary": "Dummy plan: delete one item.",
    "create_items": [],
    "update_items": [],
    "delete_items": [{"slug_or_name_lookup": "old-item"}],
}


class DummyLlmProvider:
    """Deterministic canned plans for tests and offline demos.

    ``responses`` optionally maps a keyword to a raw response string, which
    allows exercising error paths (e.g. invalid JSON).
    """

    def __init__(self, responses: dict[str, str] | None = None) -> None:
        self.responses = responses or {}
        self.calls: list[dict[str, Any]] = []

    async def generate_structured_json(
        self, system_prompt: str, user_prompt: str, schema: dict[str, Any]
    ) -> str:
        self.calls.append(
            {"system_prompt": system_prompt, "user_prompt": user_prompt, "schema": schema}
        )
        for keyword, response in self.responses.items():
            if keyword.lower() in user_prompt.lower():
                return response
        lowered = user_prompt.lower()
        if "delete" in lowered:
            plan = DEFAULT_DELETE_PLAN
        elif "update" in lowered:
            plan = DEFAULT_UPDATE_PLAN
        else:
            plan = DEFAULT_CREATE_PLAN
        return json.dumps(plan)
