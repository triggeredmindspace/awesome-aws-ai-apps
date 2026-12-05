"""Indexed retrieval from an Amazon Bedrock knowledge base.

Supports both knowledge base types:

* ``managed`` - Amazon Bedrock Managed Knowledge Base: AWS-managed vector storage and
  connectors (S3, SharePoint, Confluence, Google Drive, OneDrive, web), connector ACLs
  enforced per user through ``userContext``.
* ``vector``  - a customer-managed vector store (S3 Vectors, OpenSearch Serverless,
  Aurora, ...) with hybrid search and an optional reranker.
"""

from __future__ import annotations

import asyncio
from pathlib import PurePosixPath
from typing import Any

from ..acl import build_kb_filter
from ..config import Settings
from ..models import KNOWLEDGE_BASE_SOURCE, Passage, Principal

_LOCATION_KEYS = {
    "S3": ("s3Location", "uri"),
    "WEB": ("webLocation", "url"),
    "CONFLUENCE": ("confluenceLocation", "url"),
    "SALESFORCE": ("salesforceLocation", "url"),
    "SHAREPOINT": ("sharePointLocation", "url"),
    "ONEDRIVE": ("oneDriveLocation", "url"),
    "GOOGLEDRIVE": ("googleDriveLocation", "url"),
    "KENDRA": ("kendraDocumentLocation", "uri"),
    "CUSTOM": ("customDocumentLocation", "id"),
}


def _location_uri(location: dict[str, Any]) -> str:
    key = _LOCATION_KEYS.get(location.get("type", ""))
    if key:
        value = (location.get(key[0]) or {}).get(key[1])
        if value:
            return str(value) if location.get("type") != "CUSTOM" else f"kb://custom/{value}"
    return ""


class BedrockKnowledgeBaseRetriever:
    name = KNOWLEDGE_BASE_SOURCE
    label = "Knowledge base"
    weight = 1.0
    timeout_seconds: float | None = None

    def __init__(self, settings: Settings, client: Any | None = None, description: str | None = None) -> None:
        if client is None:
            import boto3

            client = boto3.client("bedrock-agent-runtime", region_name=settings.aws_region)
        self.settings = settings
        self.client = client
        self.description = description or (
            "Company knowledge base: policies, handbooks, runbooks, product documentation and other curated documents."
        )

    def entitled(self, principal: Principal) -> bool:
        return True  # document-level ACLs are applied inside retrieve()

    def retrieval_configuration(self, principal: Principal, category: str | None, limit: int) -> dict[str, Any]:
        s = self.settings
        flt = build_kb_filter(principal, s, category)
        if s.kb_type == "managed":
            managed: dict[str, Any] = {"numberOfResults": limit}
            if flt:
                managed["filter"] = flt
            if s.rerank_model_arn:
                managed["rerankingModelType"] = "CUSTOM"
                managed["rerankingConfiguration"] = self._rerank_config(limit)
            else:
                managed["rerankingModelType"] = "MANAGED"
            return {"managedSearchConfiguration": managed}

        vector: dict[str, Any] = {"numberOfResults": limit}
        if s.kb_search_type:
            vector["overrideSearchType"] = s.kb_search_type
        if flt:
            vector["filter"] = flt
        if s.rerank_model_arn:
            vector["rerankingConfiguration"] = self._rerank_config(limit)
        return {"vectorSearchConfiguration": vector}

    def _rerank_config(self, limit: int) -> dict[str, Any]:
        return {
            "type": "BEDROCK_RERANKING_MODEL",
            "bedrockRerankingConfiguration": {
                "modelConfiguration": {"modelArn": self.settings.rerank_model_arn},
                "numberOfRerankedResults": limit,
            },
        }

    async def retrieve(
        self, query: str, principal: Principal, *, category: str | None = None, limit: int | None = None
    ) -> list[Passage]:
        limit = max(1, min(limit or self.settings.kb_number_of_results, 100))
        request: dict[str, Any] = {
            "knowledgeBaseId": self.settings.kb_id,
            "retrievalQuery": {"text": query[:20000]},
            "retrievalConfiguration": self.retrieval_configuration(principal, category, limit),
        }
        if self.settings.acl_mode in {"native", "both"}:
            request["userContext"] = {"userId": principal.user_id}
        response = await asyncio.to_thread(self.client.retrieve, **request)
        return self.to_passages(response.get("retrievalResults", []))

    def to_passages(self, results: list[dict[str, Any]]) -> list[Passage]:
        passages: list[Passage] = []
        for result in results:
            text = (result.get("content") or {}).get("text")
            if not text:
                continue  # image/audio/video/row results are not used for text answers
            metadata = dict(result.get("metadata") or {})
            uri = _location_uri(result.get("location") or {}) or str(metadata.get("x-amz-bedrock-kb-source-uri", ""))
            if not uri:
                uri = f"kb://{self.settings.kb_id}/{result.get('documentId') or metadata.get('x-amz-bedrock-kb-chunk-id', len(passages))}"
            title = str(metadata.get("title") or PurePosixPath(uri.split("?")[0]).name or "Document")
            passages.append(
                Passage(
                    source=self.name,
                    source_label=self.label,
                    title=title,
                    text=text[: self.settings.max_passage_chars],
                    uri=uri,
                    score=result.get("score"),
                    rank=len(passages) + 1,
                    metadata=metadata,
                )
            )
        return passages
