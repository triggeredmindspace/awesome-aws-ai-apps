"""Application settings.

Every setting has an environment variable of the same (upper-case) name. Values are
resolved in this order: environment variable -> ``config.yaml`` -> the default below.
``config.yaml`` may group keys under sections for readability; sections are ignored when
looking a key up, so ``knowledge_base: {kb_id: ...}`` and a top-level ``kb_id`` are equivalent.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, get_type_hints

import yaml

APP_DIR = Path(__file__).resolve().parent.parent

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off", ""}


class ConfigError(ValueError):
    """Raised when the configuration is invalid or unsafe."""


@dataclass(frozen=True)
class Settings:
    # ── Runtime ────────────────────────────────────────────────────────────────
    environment: str = "dev"  # "dev" or "production"
    aws_region: str = "us-east-1"
    log_level: str = "INFO"
    cors_allow_origins: tuple[str, ...] = ()

    # ── Identity (inbound) ─────────────────────────────────────────────────────
    auth_mode: str = "oidc"  # "oidc" or "disabled" (local development only)
    oidc_issuer: str = ""
    oidc_audience: str = ""  # verify the `aud` claim (Entra ID, Okta, Auth0 ...)
    oidc_client_id: str = ""  # or verify `client_id` (Cognito access tokens have no `aud`)
    oidc_jwks_url: str = ""  # optional; discovered from the issuer when empty
    oidc_groups_claim: str = "cognito:groups"
    dev_user_id: str = "dev-user"
    dev_groups: tuple[str, ...] = ("kb-admins",)

    # ── Knowledge base (indexed retrieval) ─────────────────────────────────────
    kb_id: str = ""
    kb_type: str = "vector"  # "vector" (customer-managed store) or "managed" (Managed Knowledge Base)
    kb_data_source_id: str = ""  # needed for document upload/delete through this API
    documents_bucket: str = ""
    documents_prefix: str = "documents/"
    kb_search_type: str = "HYBRID"  # vector KBs only: HYBRID | SEMANTIC | "" (store default)
    kb_number_of_results: int = 20
    rerank_model_arn: str = ""  # e.g. arn:aws:bedrock:us-east-1::foundation-model/amazon.rerank-v1:0

    # ── Access control ─────────────────────────────────────────────────────────
    acl_mode: str = "metadata_filter"  # metadata_filter | native | both | none
    acl_groups_attribute: str = "allowed_groups"
    acl_users_attribute: str = "allowed_users"
    public_group: str = "everyone"
    ingest_groups: tuple[str, ...] = ("kb-admins",)

    # ── Claude on Amazon Bedrock ───────────────────────────────────────────────
    claude_model_id: str = "anthropic.claude-opus-5-5"
    claude_fallback_model_id: str = "anthropic.claude-opus-4-8"  # client-side refusal fallback; "" disables
    claude_effort: str = "medium"  # low | medium | high | xhigh | max
    agentic_effort: str = "high"
    claude_max_tokens: int = 16000
    query_rewrite: bool = True
    query_rewrite_model_id: str = ""  # defaults to claude_model_id

    # ── Retrieval orchestration ────────────────────────────────────────────────
    max_context_passages: int = 8
    max_passage_chars: int = 6000
    rrf_k: int = 60
    source_timeout_seconds: float = 8.0
    agentic_max_steps: int = 4

    # ── Guardrails ─────────────────────────────────────────────────────────────
    guardrail_id: str = ""
    guardrail_version: str = "1"
    guardrail_grounding: bool = True

    # ── Conversations ──────────────────────────────────────────────────────────
    conversation_store: str = "dynamodb"  # dynamodb | memory
    conversation_table: str = ""
    conversation_ttl_days: int = 30
    history_turns: int = 6

    # ── Federated retrieval over MCP ───────────────────────────────────────────
    mcp_sources_file: str = "mcp_sources.yaml"
    agentcore_workload_name: str = ""  # AgentCore Identity workload for per-user SaaS tokens
    oauth_return_url: str = ""  # where users land after granting consent to a SaaS tool

    # ── RAG exposed as an MCP server ───────────────────────────────────────────
    mcp_server_host: str = "127.0.0.1"
    mcp_server_port: int = 8001
    mcp_server_resource_url: str = ""  # public URL of the MCP server (OAuth protected resource)

    # ------------------------------------------------------------------------
    @classmethod
    def load(cls, env: Mapping[str, str] | None = None, config_path: Path | str | None = None) -> Settings:
        env = os.environ if env is None else env
        path = Path(config_path or env.get("CONFIG_FILE") or APP_DIR / "config.yaml")
        file_values = _flatten(_read_yaml(path))
        hints = get_type_hints(cls)
        values: dict[str, Any] = {}
        for f in fields(cls):
            raw = env.get(f.name.upper())
            if raw is None:
                raw = file_values.get(f.name)
            if raw is None:
                continue
            values[f.name] = _coerce(raw, hints[f.name], f.name)
        settings = cls(**values)
        settings.validate()
        return settings

    def replace(self, **changes: Any) -> Settings:
        return dataclasses.replace(self, **changes)

    def validate(self) -> None:
        def one_of(name: str, allowed: set[str]) -> None:
            if getattr(self, name) not in allowed:
                raise ConfigError(f"{name.upper()} must be one of {sorted(allowed)}, got {getattr(self, name)!r}")

        one_of("environment", {"dev", "production"})
        one_of("auth_mode", {"oidc", "disabled"})
        one_of("kb_type", {"vector", "managed"})
        one_of("acl_mode", {"metadata_filter", "native", "both", "none"})
        one_of("conversation_store", {"dynamodb", "memory"})
        effort_levels = {"low", "medium", "high", "xhigh", "max"}
        one_of("claude_effort", effort_levels)
        one_of("agentic_effort", effort_levels)
        if self.kb_search_type not in {"HYBRID", "SEMANTIC", ""}:
            raise ConfigError("KB_SEARCH_TYPE must be HYBRID, SEMANTIC or empty")

        if self.auth_mode == "disabled" and self.environment == "production":
            raise ConfigError("AUTH_MODE=disabled is not allowed when ENVIRONMENT=production")
        if self.auth_mode == "oidc" and not self.oidc_issuer:
            raise ConfigError("AUTH_MODE=oidc requires OIDC_ISSUER")
        if self.acl_mode in {"native", "both"} and self.kb_type != "managed":
            raise ConfigError(
                "ACL_MODE=native/both relies on the Managed Knowledge Base user-context ACL check; "
                "use ACL_MODE=metadata_filter with KB_TYPE=vector"
            )
        if self.acl_mode == "none" and self.environment == "production":
            raise ConfigError("ACL_MODE=none is not allowed when ENVIRONMENT=production")
        if self.conversation_store == "dynamodb" and not self.conversation_table and self.environment == "production":
            raise ConfigError("CONVERSATION_STORE=dynamodb requires CONVERSATION_TABLE")
        if self.max_context_passages < 1 or self.kb_number_of_results < 1:
            raise ConfigError("MAX_CONTEXT_PASSAGES and KB_NUMBER_OF_RESULTS must be >= 1")
        if not 1 <= self.agentic_max_steps <= 10:
            raise ConfigError("AGENTIC_MAX_STEPS must be between 1 and 10")

    @property
    def mcp_sources_path(self) -> Path:
        p = Path(self.mcp_sources_file)
        return p if p.is_absolute() else APP_DIR / p


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping")
    return data


def _flatten(data: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, Mapping):
            out.update(_flatten(value))
        else:
            out[str(key)] = value
    return out


def _coerce(raw: Any, typ: Any, name: str) -> Any:
    try:
        if typ is bool:
            if isinstance(raw, bool):
                return raw
            text = str(raw).strip().lower()
            if text in _TRUE:
                return True
            if text in _FALSE:
                return False
            raise ValueError(raw)
        if typ is int:
            return int(raw)
        if typ is float:
            return float(raw)
        if typ == tuple[str, ...]:
            if isinstance(raw, (list, tuple)):
                return tuple(str(v).strip() for v in raw if str(v).strip())
            return tuple(v.strip() for v in str(raw).split(",") if v.strip())
        return "" if raw is None else str(raw)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid value for {name.upper()}: {raw!r}") from exc
