"""Federated, query-time retrieval from SaaS tools over MCP.

Each configured source maps one *search tool* on an MCP server (a vendor's remote MCP
server, or an AgentCore Gateway target) to a retriever. At query time the tool is called
with the user's delegated credentials, and its result - structured content, JSON text,
plain text, resource links or embedded resources - is normalized into ``Passage`` objects
so it can be fused, reranked and cited exactly like knowledge base chunks.

Nothing is copied into an index: answers reflect the SaaS system *now*, and the SaaS
system's own permission model decides what the user can see.

Protocol: the MCP Python SDK 2.x negotiates per server - the stateless 2026-07-28
revision (no initialize handshake, header-based routing) where the server supports it,
and the 2025-era handshake otherwise. The negotiated mode is remembered per source so
later requests skip the discovery probe.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp_types import Implementation
from mcp_types.version import MODERN_PROTOCOL_VERSIONS

from .. import __version__
from ..config import Settings
from ..mcp_sources import MCPAuthProvider, MCPSourceConfig
from ..models import Passage, Principal

logger = logging.getLogger(__name__)

CLIENT_INFO = Implementation(name="enterprise-knowledge-rag", version=__version__)

_LIST_KEYS = ("results", "items", "documents", "issues", "records", "hits", "data", "values", "pages", "messages", "matches", "entries")

TransportFactory = Callable[[MCPSourceConfig, httpx2.AsyncClient], Any]


class MCPToolError(Exception):
    """The MCP server ran the tool but reported an error."""


def _default_transport(source: MCPSourceConfig, http: httpx2.AsyncClient) -> Any:
    return streamable_http_client(source.url, http_client=http)


class MCPSearchRetriever:
    def __init__(
        self,
        source: MCPSourceConfig,
        auth: MCPAuthProvider,
        settings: Settings,
        transport_factory: TransportFactory | None = None,
    ) -> None:
        self.source = source
        self.auth = auth
        self.settings = settings
        self.name = source.name
        self.label = source.label
        self.description = source.description
        self.weight = source.weight
        self.timeout_seconds = source.timeout_seconds
        self._transport_factory = transport_factory or _default_transport
        self._mode = "auto"

    def entitled(self, principal: Principal) -> bool:
        return self.source.entitled(principal)

    def _remember_mode(self, protocol_version: str) -> None:
        self._mode = protocol_version if protocol_version in MODERN_PROTOCOL_VERSIONS else "legacy"

    async def retrieve(
        self, query: str, principal: Principal, *, category: str | None = None, limit: int | None = None
    ) -> list[Passage]:
        search = self.source.search
        limit = max(1, limit or search.max_results)
        arguments = dict(search.arguments)
        arguments[search.query_argument] = query
        if search.max_results_argument:
            arguments[search.max_results_argument] = limit

        http = await self.auth.http_client(self.source, principal)
        try:
            async with http:
                transport = self._transport_factory(self.source, http)
                async with Client(transport, mode=self._mode, client_info=CLIENT_INFO, cache=None) as client:
                    result = await client.call_tool(search.tool, arguments)
                    self._remember_mode(client.protocol_version)
        except Exception:
            self._mode = "auto"  # re-probe next time, in case the server changed protocol revision
            raise

        if result.is_error:
            raise MCPToolError(_content_text(result)[:500] or "tool returned an error")
        return normalize_tool_result(result, self.source, limit, self.settings.max_passage_chars)


# ── Normalization ─────────────────────────────────────────────────────────────
def _dig(data: Any, dotted: str) -> Any:
    node = data
    for part in dotted.split("."):
        if isinstance(node, dict):
            node = node.get(part)
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return None
    return node


def _records_from(data: Any, results_path: str | None) -> list[Any]:
    if results_path:
        data = _dig(data, results_path)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if not results_path:
            for key in _LIST_KEYS:
                value = data.get(key)
                if isinstance(value, list):
                    return value
                if isinstance(value, dict) and isinstance(value.get(key), list):  # e.g. {"hits": {"hits": [...]}}
                    return value[key]
        return [data]
    return []


def _maybe_json(text: str) -> Any:
    stripped = text.strip()
    if not stripped or stripped[0] not in "[{":
        return None
    try:
        return json.loads(stripped)
    except ValueError:
        return None


def _text_leaves(value: Any) -> list[str]:
    """Extract readable text from nested values, e.g. Atlassian Document Format bodies."""
    if isinstance(value, str):
        return [value]
    found: list[str] = []
    if isinstance(value, dict):
        if isinstance(value.get("text"), str):
            found.append(value["text"])
        for key, child in value.items():
            if key != "text" and isinstance(child, (dict, list)):
                found.extend(_text_leaves(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(_text_leaves(child))
    return found


def _first(record: dict[str, Any], candidates: tuple[str, ...]) -> Any:
    for name in candidates:
        value = _dig(record, name)
        if value not in (None, "", [], {}):
            return value
    return None


def _record_to_passage(record: Any, source: MCPSourceConfig, rank: int, max_chars: int) -> Passage | None:
    fields = source.search.fields
    if not isinstance(record, dict):
        text = str(record).strip()
        if not text:
            return None
        record = {"text": text}

    record_id = _first(record, fields.id)
    title_value = _first(record, fields.title)
    title = " ".join(_text_leaves(title_value)) if title_value is not None else ""
    url_value = _first(record, fields.url)
    url = url_value if isinstance(url_value, str) and url_value.startswith(("https://", "http://")) else None

    parts: list[str] = []
    for name in fields.text:
        value = _dig(record, name)
        if value in (None, "", [], {}):
            continue
        piece = " ".join(_text_leaves(value)).strip() or json.dumps(value, ensure_ascii=False, default=str)
        if piece and piece not in parts and piece != title:
            parts.append(piece)
    text = "\n\n".join(parts)
    if not text:
        text = json.dumps(record, ensure_ascii=False, default=str, sort_keys=True)

    if not title:
        title = f"{record_id}" if record_id is not None else f"{source.label} result {rank}"
    metadata: dict[str, Any] = {"tool": source.search.tool}
    if record_id is not None:
        metadata["id"] = str(record_id)
    updated = _first(record, fields.updated_at)
    if updated is not None:
        metadata["updated_at"] = str(updated)

    return Passage(
        source=source.name,
        source_label=source.label,
        title=title[:300],
        text=text[:max_chars],
        uri=url or f"mcp://{source.name}/{record_id if record_id is not None else rank}",
        score=None,
        rank=rank,
        metadata=metadata,
    )


def _content_text(result: Any) -> str:
    return "\n".join(getattr(b, "text", "") for b in (result.content or []) if getattr(b, "type", None) == "text")


def normalize_tool_result(result: Any, source: MCPSourceConfig, limit: int, max_chars: int = 6000) -> list[Passage]:
    records: list[Any] = []
    if result.structured_content is not None:
        records = _records_from(result.structured_content, source.search.results_path)

    if not records:
        for block in result.content or []:
            kind = getattr(block, "type", None)
            if kind == "text":
                parsed = _maybe_json(block.text)
                if isinstance(parsed, (dict, list)):
                    records.extend(_records_from(parsed, source.search.results_path))
                elif block.text.strip():
                    records.append({"text": block.text})
            elif kind == "resource_link":
                records.append({"title": block.title or block.name, "url": str(block.uri), "text": block.description or ""})
            elif kind == "resource":
                resource = block.resource
                text = getattr(resource, "text", None)
                if text:
                    records.append({"title": str(resource.uri).rsplit("/", 1)[-1], "url": str(resource.uri), "text": text})

    passages: list[Passage] = []
    for record in records:
        if len(passages) >= limit:
            break
        passage = _record_to_passage(record, source, len(passages) + 1, max_chars)
        if passage is not None:
            passages.append(passage)
    return passages
