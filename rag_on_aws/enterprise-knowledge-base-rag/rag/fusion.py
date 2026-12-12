"""Merge ranked results from heterogeneous sources into one context window.

Scores from a vector store, a reranker and a SaaS search API are not comparable, so
results are merged with weighted Reciprocal Rank Fusion, which uses only each item's rank
within its own source. A diversity pass then guarantees that every source that returned
something gets at least one slot, so a busy knowledge base cannot crowd out the one Jira
ticket that answers the question. An optional cross-source rerank (Amazon Bedrock Rerank
API) can reorder the fused list by semantic relevance to the query.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections.abc import Mapping
from typing import Any

from .models import Passage

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    results: Mapping[str, list[Passage]],
    *,
    limit: int,
    k: int = 60,
    weights: Mapping[str, float] | None = None,
    min_per_source: int = 1,
) -> list[Passage]:
    weights = weights or {}
    fused: dict[str, Passage] = {}
    scores: dict[str, float] = {}
    best_source: dict[str, str] = {}

    for source, passages in results.items():
        weight = weights.get(source, 1.0)
        for position, passage in enumerate(passages, start=1):
            key = passage.dedupe_key()
            contribution = weight / (k + position)
            if key not in fused:
                fused[key] = passage
                best_source[key] = source
            scores[key] = scores.get(key, 0.0) + contribution

    ranked = sorted(fused, key=lambda key: scores[key], reverse=True)

    selected: list[str] = []
    if min_per_source > 0:
        per_source: dict[str, int] = {}
        for key in ranked:
            src = best_source[key]
            if per_source.get(src, 0) < min_per_source and len(selected) < limit:
                selected.append(key)
                per_source[src] = per_source.get(src, 0) + 1
    for key in ranked:
        if len(selected) >= limit:
            break
        if key not in selected:
            selected.append(key)

    selected.sort(key=lambda key: scores[key], reverse=True)
    return [
        dataclasses.replace(fused[key], metadata={**fused[key].metadata, "fused_score": round(scores[key], 6)})
        for key in selected
    ]


class BedrockReranker:
    """Cross-source rerank with the Amazon Bedrock Rerank API (Amazon Rerank, Cohere Rerank)."""

    MAX_DOCUMENT_CHARS = 32000

    def __init__(self, model_arn: str, region: str, client: Any | None = None) -> None:
        if client is None:
            import boto3

            client = boto3.client("bedrock-agent-runtime", region_name=region)
        self.model_arn = model_arn
        self.client = client

    async def rerank(self, query: str, passages: list[Passage], top_n: int) -> list[Passage]:
        if len(passages) <= 1:
            return passages
        response = await asyncio.to_thread(
            self.client.rerank,
            queries=[{"type": "TEXT", "textQuery": {"text": query[:32000]}}],
            sources=[
                {
                    "type": "INLINE",
                    "inlineDocumentSource": {
                        "type": "TEXT",
                        "textDocument": {"text": f"{p.title}\n\n{p.text}"[: self.MAX_DOCUMENT_CHARS]},
                    },
                }
                for p in passages
            ],
            rerankingConfiguration={
                "type": "BEDROCK_RERANKING_MODEL",
                "bedrockRerankingConfiguration": {
                    "modelConfiguration": {"modelArn": self.model_arn},
                    "numberOfResults": min(top_n, len(passages)),
                },
            },
        )
        reranked: list[Passage] = []
        for item in response.get("results", []):
            idx = item.get("index")
            if isinstance(idx, int) and 0 <= idx < len(passages):
                p = passages[idx]
                reranked.append(dataclasses.replace(p, metadata={**p.metadata, "rerank_score": item.get("relevanceScore")}))
        return reranked or passages[:top_n]
