"""Builds the service graph from settings. Tests and alternative entrypoints can inject fakes."""

from __future__ import annotations

import logging

from .config import Settings
from .conversations import build_conversation_store
from .fusion import BedrockReranker
from .generation import AnswerGenerator
from .guardrails import Guardrail
from .mcp_sources import MCPAuthProvider, load_mcp_sources
from .pipeline import RAGService
from .retrievers import BedrockKnowledgeBaseRetriever, MCPSearchRetriever, Retriever

logger = logging.getLogger(__name__)


def build_retrievers(settings: Settings) -> list[Retriever]:
    retrievers: list[Retriever] = []
    if settings.kb_id:
        retrievers.append(BedrockKnowledgeBaseRetriever(settings))
    sources = load_mcp_sources(settings.mcp_sources_path)
    if sources:
        auth = MCPAuthProvider(settings)
        for source in sources:
            if source.enabled:
                retrievers.append(MCPSearchRetriever(source, auth, settings))
    if not retrievers:
        logger.warning("no sources configured: set KB_ID and/or add sources to %s", settings.mcp_sources_path)
    logger.info("sources: %s", ", ".join(r.name for r in retrievers) or "none")
    return retrievers


def build_service(settings: Settings) -> RAGService:
    reranker = None
    if settings.rerank_model_arn:
        # Cross-source rerank of the fused list. The knowledge base also reranks its own results.
        reranker = BedrockReranker(settings.rerank_model_arn, settings.aws_region)
    return RAGService(
        settings=settings,
        retrievers=build_retrievers(settings),
        generator=AnswerGenerator(settings),
        store=build_conversation_store(settings),
        guardrail=Guardrail(settings) if settings.guardrail_id else None,
        reranker=reranker,
    )
