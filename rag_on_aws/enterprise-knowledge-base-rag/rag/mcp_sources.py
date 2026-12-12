"""MCP source definitions (``mcp_sources.yaml``) and how each one is authenticated.

An *MCP source* is a SaaS system the organization already uses (Jira, Confluence,
ServiceNow, Salesforce, Slack, GitHub, Google Drive, Notion ...) reached through an MCP
server: either the vendor's own remote MCP server, or a target behind an Amazon Bedrock
AgentCore Gateway that fronts many systems as one governed MCP endpoint.

Authentication strategies (``auth.type``):

``user_jwt``            Send the caller's own OIDC access token. Only for an MCP endpoint
                        whose authorizer is configured for *this* IdP and audience - in
                        practice an AgentCore Gateway with a CUSTOM_JWT authorizer, which
                        then exchanges it for per-user SaaS credentials. Never point this
                        at a third-party MCP server: forwarding a token to a server it was
                        not issued for is the "token passthrough" anti-pattern the MCP
                        security guidance forbids.
``agentcore_identity``  Exchange the caller's token for a SaaS access token held in the
                        AgentCore Identity token vault (on-behalf-of token exchange or
                        3-legged OAuth consent). The SaaS tool enforces its own ACLs.
``sigv4``               Sign with this service's AWS credentials (Gateway with AWS_IAM auth).
``bearer_env``          A shared service token read from an environment variable (inject it
                        from Secrets Manager). The SaaS tool cannot tell users apart, so the
                        source must declare ``allowed_groups`` (or ``public: true``).
``none``                No authentication (internal or public read-only servers).
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import threading
import time
from collections.abc import Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx2
import yaml

from .config import ConfigError, Settings
from .models import Principal

logger = logging.getLogger(__name__)

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
AUTH_TYPES = {"none", "bearer_env", "user_jwt", "agentcore_identity", "sigv4"}
OAUTH2_FLOWS = {"ON_BEHALF_OF_TOKEN_EXCHANGE", "USER_FEDERATION", "M2M"}

DEFAULT_TITLE_FIELDS = ("title", "name", "summary", "subject", "key", "number")
DEFAULT_URL_FIELDS = ("url", "web_url", "webUrl", "html_url", "link", "href", "permalink", "uri", "self")
DEFAULT_TEXT_FIELDS = ("text", "content", "snippet", "excerpt", "body", "description", "summary", "short_description")
DEFAULT_ID_FIELDS = ("id", "key", "number", "sys_id", "uuid")
DEFAULT_UPDATED_FIELDS = ("updated_at", "updated", "updatedAt", "last_modified", "lastModified", "sys_updated_on", "modified")


class ConsentRequired(Exception):
    """The user has to authorize this application in the SaaS tool before it can be searched."""

    def __init__(self, source: str, authorization_url: str) -> None:
        super().__init__(f"user consent required for {source}")
        self.source = source
        self.authorization_url = authorization_url


class SourceAuthUnavailable(Exception):
    """The credentials this source needs are not available for this request."""


@dataclass(frozen=True)
class FieldMapping:
    title: tuple[str, ...] = DEFAULT_TITLE_FIELDS
    url: tuple[str, ...] = DEFAULT_URL_FIELDS
    text: tuple[str, ...] = DEFAULT_TEXT_FIELDS
    id: tuple[str, ...] = DEFAULT_ID_FIELDS
    updated_at: tuple[str, ...] = DEFAULT_UPDATED_FIELDS


@dataclass(frozen=True)
class SearchToolConfig:
    tool: str
    query_argument: str = "query"
    arguments: dict[str, Any] = field(default_factory=dict)
    max_results_argument: str | None = None
    max_results: int = 5
    results_path: str | None = None  # dotted path to the result list inside structuredContent
    fields: FieldMapping = field(default_factory=FieldMapping)


@dataclass(frozen=True)
class AuthConfig:
    type: str = "none"
    token_env: str | None = None
    header: str = "Authorization"
    scheme: str = "Bearer"
    credential_provider: str | None = None
    scopes: tuple[str, ...] = ()
    oauth2_flow: str = "ON_BEHALF_OF_TOKEN_EXCHANGE"
    audiences: tuple[str, ...] = ()
    sigv4_service: str = "bedrock-agentcore"
    sigv4_region: str | None = None


@dataclass(frozen=True)
class MCPSourceConfig:
    name: str
    label: str
    description: str
    url: str
    search: SearchToolConfig
    auth: AuthConfig = field(default_factory=AuthConfig)
    allowed_groups: tuple[str, ...] = ()
    public: bool = False
    enabled: bool = True
    weight: float = 1.0
    timeout_seconds: float | None = None

    @property
    def delegated_identity(self) -> bool:
        """True when the SaaS tool sees the end user's identity and enforces its own ACLs."""
        return self.auth.type in {"user_jwt", "agentcore_identity"}

    def entitled(self, principal: Principal) -> bool:
        if not self.enabled:
            return False
        if self.allowed_groups:
            return principal.in_any_group(self.allowed_groups)
        return True


# ── Loading & validation ──────────────────────────────────────────────────────
def _tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(str(v) for v in value)


def _fields(raw: dict[str, Any] | None) -> FieldMapping:
    raw = raw or {}
    defaults = FieldMapping()
    return FieldMapping(**{k: _tuple(raw[k]) if k in raw else getattr(defaults, k) for k in defaults.__dataclass_fields__})


def _parse_source(raw: dict[str, Any]) -> MCPSourceConfig:
    name = str(raw.get("name", ""))
    if not _NAME_RE.match(name):
        raise ConfigError(f"MCP source name {name!r} must match {_NAME_RE.pattern} (it becomes a tool name)")
    url = str(raw.get("url", ""))
    parsed = urlparse(url)
    local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if parsed.scheme != "https" and not (parsed.scheme == "http" and local):
        raise ConfigError(f"MCP source {name!r}: url must be https:// (http:// is allowed only for localhost)")

    search_raw = raw.get("search") or {}
    if not search_raw.get("tool"):
        raise ConfigError(f"MCP source {name!r}: search.tool is required")
    search = SearchToolConfig(
        tool=str(search_raw["tool"]),
        query_argument=str(search_raw.get("query_argument", "query")),
        arguments=dict(search_raw.get("arguments") or {}),
        max_results_argument=search_raw.get("max_results_argument"),
        max_results=int(search_raw.get("max_results", 5)),
        results_path=search_raw.get("results_path"),
        fields=_fields(search_raw.get("fields")),
    )

    auth_raw = raw.get("auth") or {}
    auth = AuthConfig(
        type=str(auth_raw.get("type", "none")),
        token_env=auth_raw.get("token_env"),
        header=str(auth_raw.get("header", "Authorization")),
        scheme=str(auth_raw.get("scheme", "Bearer")),
        credential_provider=auth_raw.get("credential_provider"),
        scopes=_tuple(auth_raw.get("scopes")),
        oauth2_flow=str(auth_raw.get("oauth2_flow", "ON_BEHALF_OF_TOKEN_EXCHANGE")),
        audiences=_tuple(auth_raw.get("audiences")),
        sigv4_service=str(auth_raw.get("sigv4_service", "bedrock-agentcore")),
        sigv4_region=auth_raw.get("sigv4_region"),
    )
    if auth.type not in AUTH_TYPES:
        raise ConfigError(f"MCP source {name!r}: auth.type must be one of {sorted(AUTH_TYPES)}")
    if auth.type == "bearer_env" and not auth.token_env:
        raise ConfigError(f"MCP source {name!r}: auth.token_env is required for bearer_env")
    if auth.type == "agentcore_identity":
        if not auth.credential_provider:
            raise ConfigError(f"MCP source {name!r}: auth.credential_provider is required for agentcore_identity")
        if auth.oauth2_flow not in OAUTH2_FLOWS:
            raise ConfigError(f"MCP source {name!r}: auth.oauth2_flow must be one of {sorted(OAUTH2_FLOWS)}")

    allowed_groups = _tuple(raw.get("allowed_groups"))
    public = bool(raw.get("public", False))
    if auth.type in {"bearer_env", "sigv4", "none"} and not (allowed_groups or public):
        raise ConfigError(
            f"MCP source {name!r} uses a shared identity ({auth.type}), so the SaaS tool cannot enforce "
            "per-user permissions: declare allowed_groups, or public: true if every employee may see it"
        )

    return MCPSourceConfig(
        name=name,
        label=str(raw.get("label") or name.replace("_", " ").title()),
        description=str(raw.get("description") or f"Search {name}"),
        url=url,
        search=search,
        auth=auth,
        allowed_groups=allowed_groups,
        public=public,
        enabled=bool(raw.get("enabled", True)),
        weight=float(raw.get("weight", 1.0)),
        timeout_seconds=float(raw["timeout_seconds"]) if raw.get("timeout_seconds") else None,
    )


def load_mcp_sources(path: Path) -> list[MCPSourceConfig]:
    if not path.exists():
        logger.info("No MCP sources file at %s; federated retrieval is disabled", path)
        return []
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    sources = [_parse_source(raw) for raw in data.get("sources") or []]
    names = [s.name for s in sources]
    if "knowledge_base" in names or len(names) != len(set(names)):
        raise ConfigError("MCP source names must be unique and must not be 'knowledge_base'")
    return sources


# ── Credentials per request ────────────────────────────────────────────────────
def create_mcp_http_client(headers: dict[str, str] | None = None, auth: httpx2.Auth | None = None) -> httpx2.AsyncClient:
    """HTTP client with the MCP transports' recommended timeouts (long read for SSE responses)."""
    return httpx2.AsyncClient(headers=headers, auth=auth, timeout=httpx2.Timeout(30.0, read=300.0))


class SigV4Auth(httpx2.Auth):
    """Signs each MCP HTTP request with AWS SigV4 (for an AgentCore Gateway using AWS_IAM auth)."""

    requires_request_body = True

    def __init__(self, service: str, region: str) -> None:
        import boto3

        self.service, self.region = service, region
        self._session = boto3.Session()

    def auth_flow(self, request: httpx2.Request) -> Generator[httpx2.Request, httpx2.Response, None]:
        from botocore.auth import SigV4Auth as BotoSigV4
        from botocore.awsrequest import AWSRequest

        credentials = self._session.get_credentials()
        if credentials is None:
            raise SourceAuthUnavailable("no AWS credentials available for SigV4 signing")
        headers = {k: v for k, v in request.headers.items() if k.lower() not in {"connection", "user-agent"}}
        aws_request = AWSRequest(method=request.method, url=str(request.url), data=request.content, headers=headers)
        BotoSigV4(credentials.get_frozen_credentials(), self.service, self.region).add_auth(aws_request)
        for key, value in aws_request.headers.items():
            request.headers[key] = value
        yield request


class _TTLCache:
    def __init__(self, ttl_seconds: float, max_entries: int = 10_000) -> None:
        self.ttl, self.max_entries = ttl_seconds, max_entries
        self._data: dict[tuple[str, ...], tuple[float, str]] = {}
        self._lock = threading.Lock()

    def get(self, key: tuple[str, ...]) -> str | None:
        with self._lock:
            hit = self._data.get(key)
            if hit and hit[0] > time.monotonic():
                return hit[1]
            self._data.pop(key, None)
            return None

    def put(self, key: tuple[str, ...], value: str) -> None:
        with self._lock:
            if len(self._data) >= self.max_entries:
                self._data.clear()
            self._data[key] = (time.monotonic() + self.ttl, value)


class MCPAuthProvider:
    """Builds an authenticated HTTP client for one MCP source and one caller."""

    TOKEN_CACHE_SECONDS = 240

    def __init__(self, settings: Settings, agentcore_client: Any | None = None) -> None:
        self.settings = settings
        self._agentcore = agentcore_client
        self._token_cache = _TTLCache(self.TOKEN_CACHE_SECONDS)

    def _agentcore_client(self) -> Any:
        if self._agentcore is None:
            import boto3

            self._agentcore = boto3.client("bedrock-agentcore", region_name=self.settings.aws_region)
        return self._agentcore

    async def http_client(self, source: MCPSourceConfig, principal: Principal) -> httpx2.AsyncClient:
        auth = source.auth
        headers: dict[str, str] = {}
        if auth.type == "none":
            return create_mcp_http_client()
        if auth.type == "sigv4":
            return create_mcp_http_client(auth=SigV4Auth(auth.sigv4_service, auth.sigv4_region or self.settings.aws_region))
        if auth.type == "bearer_env":
            token = os.environ.get(auth.token_env or "")
            if not token:
                raise SourceAuthUnavailable(f"environment variable {auth.token_env} is not set")
        elif auth.type == "user_jwt":
            if not principal.token:
                raise SourceAuthUnavailable("no user token on this request")
            token = principal.token
        else:  # agentcore_identity
            token = await self._agentcore_token(source, principal)
        headers[auth.header] = f"{auth.scheme} {token}".strip() if auth.scheme else token
        return create_mcp_http_client(headers=headers)

    async def _agentcore_token(self, source: MCPSourceConfig, principal: Principal) -> str:
        if not principal.token:
            raise SourceAuthUnavailable("no user token to exchange")
        if not self.settings.agentcore_workload_name:
            raise SourceAuthUnavailable("AGENTCORE_WORKLOAD_NAME is not configured")
        cache_key = (principal.user_id, source.name)
        cached = self._token_cache.get(cache_key)
        if cached:
            return cached

        client = self._agentcore_client()
        workload = await asyncio.to_thread(
            client.get_workload_access_token_for_jwt,
            workloadName=self.settings.agentcore_workload_name,
            userToken=principal.token,
        )
        request: dict[str, Any] = {
            "workloadIdentityToken": workload["workloadAccessToken"],
            "resourceCredentialProviderName": source.auth.credential_provider,
            "scopes": list(source.auth.scopes),
            "oauth2Flow": source.auth.oauth2_flow,
        }
        if source.auth.audiences:
            request["audiences"] = list(source.auth.audiences)
        if source.auth.oauth2_flow == "USER_FEDERATION" and self.settings.oauth_return_url:
            request["resourceOauth2ReturnUrl"] = self.settings.oauth_return_url
        result = await asyncio.to_thread(client.get_resource_oauth2_token, **request)
        if result.get("accessToken"):
            self._token_cache.put(cache_key, result["accessToken"])
            return result["accessToken"]
        if result.get("authorizationUrl"):
            raise ConsentRequired(source.name, result["authorizationUrl"])
        raise SourceAuthUnavailable("AgentCore Identity returned neither a token nor an authorization URL")
