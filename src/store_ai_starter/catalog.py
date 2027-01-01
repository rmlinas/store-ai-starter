"""Abstract catalog model for the admin agent. Synthetic data only.

``ai_generated`` is immutable creation provenance: AI updates never change it,
so originally manual items keep their deletion protection forever. ``version``
increments on every update and lets approvals detect stale targets.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CatalogItem:
    id: int
    name: str
    slug: str
    description: str | None = None
    meta_title: str | None = None
    meta_description: str | None = None
    ai_generated: bool = False
    version: int = 1


class CatalogStore:
    """In-memory catalog. Safety rules live in the agent, not here."""

    def __init__(self) -> None:
        self._items: dict[int, CatalogItem] = {}
        self._next_id = 1

    def list(self) -> list[CatalogItem]:
        return [self._items[key] for key in sorted(self._items)]

    def get(self, item_id: int) -> CatalogItem | None:
        return self._items.get(item_id)

    def lookup_all(self, slug_or_name: str) -> list[CatalogItem]:
        lowered = slug_or_name.lower()
        return [
            item
            for item in self._items.values()
            if item.name.lower() == lowered or item.slug.lower() == lowered
        ]

    def lookup(self, slug_or_name: str) -> CatalogItem | None:
        matches = self.lookup_all(slug_or_name)
        return matches[0] if matches else None

    def add(
        self,
        name: str,
        slug: str,
        description: str | None = None,
        meta_title: str | None = None,
        meta_description: str | None = None,
        ai_generated: bool = False,
    ) -> CatalogItem:
        item = CatalogItem(
            id=self._next_id,
            name=name,
            slug=slug,
            description=description,
            meta_title=meta_title,
            meta_description=meta_description,
            ai_generated=ai_generated,
        )
        self._next_id += 1
        self._items[item.id] = item
        return item

    def update_fields(self, item_id: int, changes: dict[str, str]) -> CatalogItem:
        item = self._items[item_id]
        for field, value in changes.items():
            setattr(item, field, value)
        item.version += 1
        return item

    def delete(self, item_id: int) -> None:
        self._items.pop(item_id, None)
