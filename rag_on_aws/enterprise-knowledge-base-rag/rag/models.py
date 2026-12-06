"""Core domain types shared across the retrieval, generation and API layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

KNOWLEDGE_BASE_SOURCE = "knowledge_base"

SourceStatusValue = Literal["ok", "empty", "error", "timeout", "consent_required", "skipped"]


@dataclass(frozen=True)
class Principal:
    """The authenticated caller. Every retrieval and tool call is made on their behalf."""

    user_id: str
    username: str
    groups: tuple[str, ...] = ()
    email: str | None = None
    token: str | None = field(default=None, repr=False)  # raw bearer token, for on-behalf-of calls
    claims: dict[str, Any] = field(default_factory=dict, repr=False, compare=False, hash=False)

    def in_any_group(self, groups: tuple[str, ...] | list[str] | set[str]) -> bool:
        return bool(set(self.groups) & set(groups))


@dataclass
class Passage:
    """One retrieved unit of evidence, regardless of where it came from."""

    source: str  # "knowledge_base" or the MCP source name
    source_label: str  # human-readable source name, e.g. "Knowledge base", "Jira"
    title: str
    text: str
    uri: str  # stable identifier used as the citation source (URL, s3://, mcp://...)
    score: float | None = None
    rank: int = 0  # 1-based rank within its own source
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def url(self) -> str | None:
        return self.uri if self.uri.startswith(("https://", "http://")) else None

    def dedupe_key(self) -> str:
        return self.uri or f"{self.source}:{hash(self.text)}"


@dataclass
class SourceResult:
    """Outcome of querying one source for one request."""

    source: str
    label: str
    status: SourceStatusValue
    passages: list[Passage] = field(default_factory=list)
    latency_ms: int = 0
    error: str | None = None
    authorization_url: str | None = None  # set when the user must grant consent to the SaaS tool


@dataclass
class Citation:
    number: int
    title: str
    source: str
    source_label: str
    uri: str
    url: str | None
    quotes: list[str] = field(default_factory=list)


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_input_tokens += other.cache_read_input_tokens
        self.cache_creation_input_tokens += other.cache_creation_input_tokens


@dataclass
class GeneratedAnswer:
    text: str
    citations: list[Citation]
    model: str
    stop_reason: str | None
    usage: Usage = field(default_factory=Usage)


@dataclass
class HistoryTurn:
    question: str
    answer: str
