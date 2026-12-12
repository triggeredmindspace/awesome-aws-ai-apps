"""Document ingestion into the knowledge base, with access-control metadata.

Each upload is written to S3 together with a ``.metadata.json`` sidecar (so a full data
source sync keeps the ACL), then indexed immediately with the knowledge base *direct
ingestion* API (``IngestKnowledgeBaseDocuments``) - no full sync job, no waiting for a
schedule. The same ACL attributes are passed inline, and for a Managed Knowledge Base the
allowed users are also sent as the document's native access control list.

Only members of ``INGEST_GROUPS`` can upload, list or delete documents.
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from .config import Settings

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_LIST_VALUES = 10  # a STRING_LIST metadata value holds at most 10 entries
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".md", ".html", ".htm", ".csv", ".xlsx", ".xls", ".pptx"}
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_SAFE_VALUE = re.compile(r"^[A-Za-z0-9._@:+-]{1,128}$")


class IngestionError(ValueError):
    pass


class DocumentNotFound(Exception):
    pass


@dataclass
class DocumentRequest:
    filename: str
    content: bytes
    content_type: str = "application/octet-stream"
    allowed_groups: list[str] = field(default_factory=list)
    allowed_users: list[str] = field(default_factory=list)
    category: str | None = None
    title: str | None = None


def safe_filename(name: str) -> str:
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = _SAFE_NAME.sub("_", base).strip("._") or "document"
    return cleaned[:200]


def _extension(name: str) -> str:
    return ("." + name.rsplit(".", 1)[-1].lower()) if "." in name else ""


def _clean_values(values: list[str], label: str) -> list[str]:
    out = sorted({v.strip() for v in values if v and v.strip()})
    for v in out:
        if not _SAFE_VALUE.match(v):
            raise IngestionError(f"invalid {label} value: {v!r}")
    if len(out) > MAX_LIST_VALUES:
        raise IngestionError(f"at most {MAX_LIST_VALUES} {label} per document")
    return out


class DocumentIngestor:
    def __init__(self, settings: Settings, s3: Any | None = None, agent: Any | None = None) -> None:
        if s3 is None or agent is None:
            import boto3

            s3 = s3 or boto3.client("s3", region_name=settings.aws_region)
            agent = agent or boto3.client("bedrock-agent", region_name=settings.aws_region)
        self.settings = settings
        self.s3 = s3
        self.agent = agent

    @property
    def configured(self) -> bool:
        s = self.settings
        return bool(s.kb_id and s.kb_data_source_id and s.documents_bucket)

    def _require_configured(self) -> None:
        if not self.configured:
            raise IngestionError("document ingestion needs KB_ID, KB_DATA_SOURCE_ID and DOCUMENTS_BUCKET")

    def _key(self, document_id: str, filename: str) -> str:
        return f"{self.settings.documents_prefix}{document_id}/{filename}"

    def _uri(self, key: str) -> str:
        return f"s3://{self.settings.documents_bucket}/{key}"

    def _attributes(self, req: DocumentRequest, groups: list[str], users: list[str], document_id: str) -> dict[str, Any]:
        s = self.settings
        attrs: dict[str, Any] = {"document_id": document_id, "title": (req.title or req.filename)[:500]}
        if groups:
            attrs[s.acl_groups_attribute] = groups
        if users and s.acl_users_attribute:
            attrs[s.acl_users_attribute] = users
        if req.category:
            attrs["category"] = req.category
        return attrs

    async def upload(self, req: DocumentRequest) -> dict[str, Any]:
        self._require_configured()
        s = self.settings
        if not req.content:
            raise IngestionError("the file is empty")
        if len(req.content) > MAX_UPLOAD_BYTES:
            raise IngestionError(f"files are limited to {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
        filename = safe_filename(req.filename)
        if _extension(filename) not in ALLOWED_EXTENSIONS:
            raise IngestionError(f"unsupported file type; allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}")
        if req.category is not None and not _SAFE_VALUE.match(req.category):
            raise IngestionError("invalid category")
        groups = _clean_values(req.allowed_groups, "allowed_groups")
        users = _clean_values(req.allowed_users, "allowed_users")
        if s.acl_mode != "none" and not groups and not users:
            raise IngestionError(f"set allowed_groups (use {s.public_group!r} for everyone) or allowed_users")

        document_id = uuid.uuid4().hex
        key = self._key(document_id, filename)
        attrs = self._attributes(req, groups, users, document_id)

        sidecar = {
            "metadataAttributes": {
                name: (
                    {"value": {"type": "STRING_LIST", "stringListValue": value}, "includeForEmbedding": False}
                    if isinstance(value, list)
                    else value
                )
                for name, value in attrs.items()
            }
        }
        await asyncio.to_thread(
            self.s3.put_object, Bucket=s.documents_bucket, Key=key, Body=req.content, ContentType=req.content_type
        )
        await asyncio.to_thread(
            self.s3.put_object,
            Bucket=s.documents_bucket,
            Key=f"{key}.metadata.json",
            Body=json.dumps(sidecar).encode(),
            ContentType="application/json",
        )

        inline: list[dict[str, Any]] = []
        for name, value in attrs.items():
            if isinstance(value, list):
                inline.append({"key": name, "value": {"type": "STRING_LIST", "stringListValue": value}})
            else:
                inline.append({"key": name, "value": {"type": "STRING", "stringValue": str(value)[:2048]}})
        metadata: dict[str, Any] = {"type": "IN_LINE_ATTRIBUTE", "inlineAttributes": inline}
        if s.kb_type == "managed" and s.acl_mode in {"native", "both"} and users:
            metadata["accessControlList"] = [{"name": u, "type": "USER", "access": "ALLOW"} for u in users]

        response = await asyncio.to_thread(
            self.agent.ingest_knowledge_base_documents,
            knowledgeBaseId=s.kb_id,
            dataSourceId=s.kb_data_source_id,
            clientToken=uuid.uuid4().hex + uuid.uuid4().hex[:8],
            documents=[
                {
                    "content": {"dataSourceType": "S3", "s3": {"s3Location": {"uri": self._uri(key)}}},
                    "metadata": metadata,
                }
            ],
        )
        detail = (response.get("documentDetails") or [{}])[0]
        return {
            "document_id": document_id,
            "filename": filename,
            "uri": self._uri(key),
            "status": detail.get("status", "STARTING"),
            "allowed_groups": groups,
            "allowed_users": users,
            "category": req.category,
        }

    async def _find_key(self, document_id: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{32}", document_id):
            raise DocumentNotFound(document_id)
        listing = await asyncio.to_thread(
            self.s3.list_objects_v2, Bucket=self.settings.documents_bucket, Prefix=self._key(document_id, ""), MaxKeys=10
        )
        keys = [o["Key"] for o in listing.get("Contents", []) if not o["Key"].endswith(".metadata.json")]
        if not keys:
            raise DocumentNotFound(document_id)
        return keys[0]

    async def status(self, document_id: str) -> dict[str, Any]:
        self._require_configured()
        key = await self._find_key(document_id)
        response = await asyncio.to_thread(
            self.agent.get_knowledge_base_documents,
            knowledgeBaseId=self.settings.kb_id,
            dataSourceId=self.settings.kb_data_source_id,
            documentIdentifiers=[{"dataSourceType": "S3", "s3": {"uri": self._uri(key)}}],
        )
        detail = (response.get("documentDetails") or [{}])[0]
        updated = detail.get("updatedAt")
        return {
            "document_id": document_id,
            "uri": self._uri(key),
            "status": detail.get("status", "NOT_FOUND"),
            "status_reason": detail.get("statusReason"),
            "updated_at": updated.isoformat() if hasattr(updated, "isoformat") else updated,
        }

    async def list(self, max_results: int = 100, next_token: str | None = None) -> dict[str, Any]:
        self._require_configured()
        request: dict[str, Any] = {
            "knowledgeBaseId": self.settings.kb_id,
            "dataSourceId": self.settings.kb_data_source_id,
            "maxResults": max(1, min(max_results, 1000)),
        }
        if next_token:
            request["nextToken"] = next_token
        response = await asyncio.to_thread(self.agent.list_knowledge_base_documents, **request)
        documents = []
        for d in response.get("documentDetails", []):
            uri = (d.get("identifier") or {}).get("s3", {}).get("uri", "")
            updated = d.get("updatedAt")
            documents.append(
                {
                    "document_id": _document_id_from_uri(uri, self.settings.documents_prefix),
                    "uri": uri,
                    "status": d.get("status"),
                    "updated_at": updated.isoformat() if hasattr(updated, "isoformat") else updated,
                }
            )
        return {"documents": documents, "next_token": response.get("nextToken")}

    async def delete(self, document_id: str) -> dict[str, Any]:
        self._require_configured()
        key = await self._find_key(document_id)
        await asyncio.to_thread(
            self.agent.delete_knowledge_base_documents,
            knowledgeBaseId=self.settings.kb_id,
            dataSourceId=self.settings.kb_data_source_id,
            clientToken=uuid.uuid4().hex + uuid.uuid4().hex[:8],
            documentIdentifiers=[{"dataSourceType": "S3", "s3": {"uri": self._uri(key)}}],
        )
        await asyncio.to_thread(
            self.s3.delete_objects,
            Bucket=self.settings.documents_bucket,
            Delete={"Objects": [{"Key": key}, {"Key": f"{key}.metadata.json"}], "Quiet": True},
        )
        return {"document_id": document_id, "status": "DELETING"}


def _document_id_from_uri(uri: str, prefix: str) -> str | None:
    marker = f"/{prefix}"
    if marker not in uri:
        return None
    rest = uri.split(marker, 1)[1]
    candidate = rest.split("/", 1)[0]
    return candidate if re.fullmatch(r"[0-9a-f]{32}", candidate) else None
