"""Inbound authentication: validate the caller's OIDC access token and build a Principal.

Works with any OIDC provider that publishes a JWKS: Amazon Cognito, Microsoft Entra ID,
Okta, Auth0, Ping. The Principal's groups drive document-level access control, and the
raw token is kept so downstream calls can be made *on behalf of* the user (AgentCore
Identity token exchange, or an AgentCore Gateway configured to trust the same issuer).
"""

from __future__ import annotations

import json
import logging
import threading
import urllib.request
from typing import Any, Protocol

import jwt

from .config import Settings
from .models import Principal

logger = logging.getLogger(__name__)

_ALLOWED_ALGORITHMS = ["RS256", "RS384", "RS512", "PS256", "ES256", "ES384"]


class AuthError(Exception):
    """The request is not authenticated (maps to HTTP 401)."""


class Authenticator(Protocol):
    def authenticate(self, bearer_token: str | None) -> Principal: ...


def principal_from_claims(claims: dict[str, Any], token: str | None, groups_claim: str) -> Principal:
    raw_groups = claims.get(groups_claim) or []
    if isinstance(raw_groups, str):
        raw_groups = [g for g in raw_groups.replace(",", " ").split() if g]
    groups = tuple(sorted({str(g) for g in raw_groups}))
    sub = str(claims["sub"])
    username = str(
        claims.get("username")
        or claims.get("cognito:username")
        or claims.get("preferred_username")
        or claims.get("email")
        or sub
    )
    return Principal(user_id=sub, username=username, groups=groups, email=claims.get("email"), token=token, claims=claims)


class OIDCAuthenticator:
    def __init__(self, settings: Settings) -> None:
        self.issuer = settings.oidc_issuer.rstrip("/")
        self.audience = settings.oidc_audience or None
        self.client_id = settings.oidc_client_id or None
        self.groups_claim = settings.oidc_groups_claim
        self._jwks_url = settings.oidc_jwks_url or None
        self._jwks_client: jwt.PyJWKClient | None = None
        self._lock = threading.Lock()

    def _client(self) -> jwt.PyJWKClient:
        with self._lock:
            if self._jwks_client is None:
                url = self._jwks_url or self._discover_jwks_url()
                self._jwks_client = jwt.PyJWKClient(url, cache_keys=True, lifespan=3600)
            return self._jwks_client

    def _discover_jwks_url(self) -> str:
        discovery = f"{self.issuer}/.well-known/openid-configuration"
        with urllib.request.urlopen(discovery, timeout=5) as resp:  # noqa: S310 - issuer URL is operator config
            return json.load(resp)["jwks_uri"]

    def verify(self, token: str) -> dict[str, Any]:
        try:
            signing_key = self._client().get_signing_key_from_jwt(token)
            options: dict[str, Any] = {"require": ["exp", "iat", "iss", "sub"]}
            if self.audience is None:
                options["verify_aud"] = False
            claims = jwt.decode(
                token,
                signing_key.key,
                algorithms=_ALLOWED_ALGORITHMS,
                issuer=self.issuer,
                audience=self.audience,
                options=options,
                leeway=30,
            )
        except jwt.PyJWTError as exc:
            raise AuthError(f"invalid token: {exc}") from exc
        if self.audience is None and self.client_id is not None:
            # Cognito access tokens carry `client_id`; other IdPs use `azp`.
            if claims.get("client_id", claims.get("azp")) != self.client_id:
                raise AuthError("token was not issued to this application")
        if claims.get("token_use") == "id":
            # Cognito ID tokens are for the client, not for APIs.
            raise AuthError("an access token is required, not an ID token")
        return claims

    def authenticate(self, bearer_token: str | None) -> Principal:
        if not bearer_token:
            raise AuthError("missing bearer token")
        claims = self.verify(bearer_token)
        return principal_from_claims(claims, bearer_token, self.groups_claim)


class DevAuthenticator:
    """Fixed identity for local development. Refused at startup when ENVIRONMENT=production."""

    def __init__(self, settings: Settings) -> None:
        self.principal = Principal(user_id=settings.dev_user_id, username=settings.dev_user_id, groups=settings.dev_groups)
        logger.warning(
            "AUTH_MODE=disabled: every request runs as %r with groups %s. Never use this outside local development.",
            settings.dev_user_id,
            list(settings.dev_groups),
        )

    def authenticate(self, bearer_token: str | None) -> Principal:
        return self.principal


def build_authenticator(settings: Settings) -> Authenticator:
    return DevAuthenticator(settings) if settings.auth_mode == "disabled" else OIDCAuthenticator(settings)


def bearer_from_header(header_value: str | None) -> str | None:
    if not header_value:
        return None
    scheme, _, token = header_value.partition(" ")
    return token.strip() if scheme.lower() == "bearer" and token.strip() else None
