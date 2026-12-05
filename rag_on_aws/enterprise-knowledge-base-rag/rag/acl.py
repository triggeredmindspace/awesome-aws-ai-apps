"""Document-level access control.

Two complementary mechanisms, selected with ``ACL_MODE``:

* ``metadata_filter`` - every document carries ``allowed_groups`` / ``allowed_users``
  metadata (STRING_LIST); retrieval adds a pre-filter so the vector store never returns a
  chunk the caller may not see. Works with any Bedrock knowledge base.
* ``native`` - Managed Knowledge Base enforces the ACLs its connectors ingested from
  SharePoint, Confluence, Google Drive or OneDrive, given ``userContext.userId``.
* ``both`` - apply both (defense in depth on Managed Knowledge Base).

Federated MCP sources are protected differently: they are queried with the *user's*
delegated identity so the SaaS tool enforces its own permissions, or - for sources that
use a shared service credential - gated by ``allowed_groups`` on the source definition.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .config import Settings
from .models import Passage, Principal


def acl_values(principal: Principal, settings: Settings) -> list[str]:
    return sorted({settings.public_group, *principal.groups})


def build_kb_filter(principal: Principal, settings: Settings, category: str | None = None) -> dict[str, Any] | None:
    """Bedrock knowledge base ``RetrievalFilter`` for this caller (``None`` = no filter)."""
    clauses: list[dict[str, Any]] = []
    if settings.acl_mode in {"metadata_filter", "both"}:
        acl = [{"listContains": {"key": settings.acl_groups_attribute, "value": g}} for g in acl_values(principal, settings)]
        if settings.acl_users_attribute:
            acl.append({"listContains": {"key": settings.acl_users_attribute, "value": principal.user_id}})
        clauses.append(_combine("orAll", acl))
    if category:
        clauses.append({"equals": {"key": "category", "value": category}})
    return _combine("andAll", clauses) if clauses else None


def _combine(operator: str, filters: list[dict[str, Any]]) -> dict[str, Any]:
    # Bedrock requires at least two members in andAll / orAll.
    return filters[0] if len(filters) == 1 else {operator: filters}


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Iterable):
        return [str(v) for v in value]
    return [str(value)]


def passage_visible(passage: Passage, principal: Principal, settings: Settings) -> bool:
    """Second, in-process check on knowledge base results (defense in depth).

    Fails closed: with metadata ACLs enabled, a chunk with no ACL metadata is not shown.
    """
    if settings.acl_mode not in {"metadata_filter", "both"}:
        return True
    groups = _as_list(passage.metadata.get(settings.acl_groups_attribute))
    users = _as_list(passage.metadata.get(settings.acl_users_attribute)) if settings.acl_users_attribute else []
    if not groups and not users:
        return False
    return bool(set(groups) & set(acl_values(principal, settings))) or principal.user_id in users


def can_ingest(principal: Principal, settings: Settings) -> bool:
    return principal.in_any_group(settings.ingest_groups)
