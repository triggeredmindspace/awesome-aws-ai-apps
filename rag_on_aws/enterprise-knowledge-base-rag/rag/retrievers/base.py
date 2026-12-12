from __future__ import annotations

from typing import Protocol

from ..models import Passage, Principal


class Retriever(Protocol):
    """A source of evidence. Every call is made on behalf of ``principal``."""

    name: str
    label: str
    description: str
    weight: float
    timeout_seconds: float | None

    def entitled(self, principal: Principal) -> bool:
        """Whether this caller may query the source at all (coarse, per-source access)."""
        ...

    async def retrieve(
        self, query: str, principal: Principal, *, category: str | None = None, limit: int | None = None
    ) -> list[Passage]: ...
