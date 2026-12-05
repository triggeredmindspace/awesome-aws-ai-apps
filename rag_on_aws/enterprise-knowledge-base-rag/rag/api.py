"""HTTP API (FastAPI).

    POST   /query             ask a question (JSON response)
    POST   /query/stream      ask a question (Server-Sent Events: progress, text, final result)
    GET    /sources           the sources this caller can search, and their kind
    POST   /feedback          thumbs up/down on an answer
    POST   /documents         upload a document with access-control metadata   (ingest groups)
    GET    /documents         list knowledge base documents                    (ingest groups)
    GET    /documents/{id}    indexing status of one document                  (ingest groups)
    DELETE /documents/{id}    remove a document from S3 and the index          (ingest groups)
    GET    /health            liveness
    GET    /ready             readiness (configuration summary, no secrets)

Every route except /health and /ready requires an OIDC bearer token.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .acl import can_ingest
from .auth import AuthError, Authenticator, bearer_from_header, build_authenticator
from .config import Settings
from .conversations import ConversationNotFound
from .ingestion import MAX_UPLOAD_BYTES, DocumentIngestor, DocumentNotFound, DocumentRequest, IngestionError
from .models import KNOWLEDGE_BASE_SOURCE, Principal
from .observability import configure_logging
from .pipeline import QueryOptions, QueryResult, RAGService, UnknownSource, source_summary

logger = logging.getLogger(__name__)

ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
VALUE_PATTERN = r"^[A-Za-z0-9._@:+-]{1,128}$"


# ── Request / response models ─────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = Field(default=None, pattern=ID_PATTERN)
    sources: list[Annotated[str, Field(pattern=ID_PATTERN)]] | None = Field(default=None, max_length=20)
    category: str | None = Field(default=None, pattern=VALUE_PATTERN)
    mode: Literal["standard", "agentic"] = "standard"


class FeedbackRequest(BaseModel):
    conversation_id: str = Field(pattern=ID_PATTERN)
    turn_id: int = Field(ge=0)
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=2000)


def serialize_result(result: QueryResult) -> dict[str, Any]:
    body: dict[str, Any] = {
        "conversation_id": result.conversation_id,
        "turn_id": result.turn_id,
        "answer": result.answer,
        "citations": [dataclasses.asdict(c) for c in result.citations],
        "sources": [source_summary(s) for s in result.sources],
        "mode": result.mode,
        "model": result.model,
        "stop_reason": result.stop_reason,
        "usage": dataclasses.asdict(result.usage),
        "timings_ms": result.timings_ms,
    }
    if result.search_query:
        body["search_query"] = result.search_query
    if result.guardrail:
        body["guardrail"] = result.guardrail
    if result.searches:
        body["searches"] = result.searches
    return body


def _sse(event: str, data: Any) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n".encode()


# ── App factory ───────────────────────────────────────────────────────────────
def create_app(
    settings: Settings | None = None,
    service: RAGService | None = None,
    authenticator: Authenticator | None = None,
    ingestor: DocumentIngestor | None = None,
) -> FastAPI:
    settings = settings or Settings.load()
    configure_logging(settings.log_level)
    if service is None:
        from .wiring import build_service

        service = build_service(settings)
    authenticator = authenticator or build_authenticator(settings)
    if ingestor is None and settings.kb_id and settings.kb_data_source_id and settings.documents_bucket:
        ingestor = DocumentIngestor(settings)

    production = settings.environment == "production"
    app = FastAPI(
        title="Enterprise Knowledge RAG",
        version=__version__,
        docs_url=None if production else "/docs",
        redoc_url=None,
        openapi_url=None if production else "/openapi.json",
    )
    if settings.cors_allow_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_allow_origins),
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Authorization", "Content-Type"],
            allow_credentials=False,
        )

    def principal(request: Request) -> Principal:
        # Sync dependency: FastAPI runs it in a worker thread (JWKS fetches block).
        try:
            return authenticator.authenticate(bearer_from_header(request.headers.get("authorization")))
        except AuthError as exc:
            logger.info("authentication failed: %s", exc)
            raise HTTPException(401, "invalid or missing bearer token", headers={"WWW-Authenticate": "Bearer"}) from exc

    def admin(user: Annotated[Principal, Depends(principal)]) -> Principal:
        if not can_ingest(user, settings):
            raise HTTPException(403, "document management requires an ingest group")
        return user

    def require_ingestor() -> DocumentIngestor:
        if ingestor is None:
            raise HTTPException(501, "document ingestion is not configured (KB_ID, KB_DATA_SOURCE_ID, DOCUMENTS_BUCKET)")
        return ingestor

    @app.exception_handler(UnknownSource)
    async def _unknown_source(_: Request, exc: UnknownSource) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(ConversationNotFound)
    async def _conversation_not_found(_: Request, exc: ConversationNotFound) -> JSONResponse:
        return JSONResponse({"detail": "conversation not found"}, status_code=404)

    @app.exception_handler(IngestionError)
    async def _ingestion_error(_: Request, exc: IngestionError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(DocumentNotFound)
    async def _document_not_found(_: Request, exc: DocumentNotFound) -> JSONResponse:
        return JSONResponse({"detail": "document not found"}, status_code=404)

    # ── Routes ────────────────────────────────────────────────────────────────
    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/ready")
    async def ready() -> JSONResponse:
        sources = list(service.retrievers)
        body = {
            "status": "ready" if sources else "no_sources",
            "sources": sources,
            "knowledge_base": settings.kb_type if settings.kb_id else None,
            "guardrail": bool(settings.guardrail_id),
            "auth_mode": settings.auth_mode,
            "acl_mode": settings.acl_mode,
        }
        return JSONResponse(body, status_code=200 if sources else 503)

    @app.get("/sources")
    async def sources(user: Annotated[Principal, Depends(principal)]) -> dict[str, Any]:
        out = []
        for r in service.available_sources(user):
            source_cfg = getattr(r, "source", None)
            out.append(
                {
                    "name": r.name,
                    "label": r.label,
                    "description": r.description,
                    "kind": "indexed" if r.name == KNOWLEDGE_BASE_SOURCE else "federated",
                    "acl": "document_metadata"
                    if r.name == KNOWLEDGE_BASE_SOURCE
                    else ("source_system" if source_cfg is not None and source_cfg.delegated_identity else "group_entitlement"),
                }
            )
        return {"sources": out}

    @app.post("/query")
    async def query(req: QueryRequest, user: Annotated[Principal, Depends(principal)]) -> dict[str, Any]:
        options = QueryOptions(conversation_id=req.conversation_id, sources=req.sources, category=req.category, mode=req.mode)
        result = await service.ask(user, req.question, options)
        return serialize_result(result)

    @app.post("/query/stream")
    async def query_stream(req: QueryRequest, user: Annotated[Principal, Depends(principal)]) -> StreamingResponse:
        options = QueryOptions(conversation_id=req.conversation_id, sources=req.sources, category=req.category, mode=req.mode)
        events = service.ask_events(user, req.question, options, stream_text=True)
        first = await events.__anext__()  # validation errors (unknown source, foreign conversation) surface as HTTP errors

        async def body() -> AsyncIterator[bytes]:
            try:
                yield _sse(first["type"], {k: v for k, v in first.items() if k != "type"})
                async for event in events:
                    kind = event.pop("type")
                    if kind == "done":
                        yield _sse("done", serialize_result(event["result"]))
                    else:
                        yield _sse(kind, event)
            except Exception:
                logger.exception("streaming query failed")
                yield _sse("error", {"detail": "the request failed; please try again"})

        return StreamingResponse(
            body(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    @app.post("/feedback")
    async def feedback(req: FeedbackRequest, user: Annotated[Principal, Depends(principal)]) -> dict[str, str]:
        await service.store.set_feedback(req.conversation_id, req.turn_id, user.user_id, req.rating, req.comment)
        return {"status": "recorded"}

    @app.post("/documents", status_code=202)
    async def upload_document(
        user: Annotated[Principal, Depends(admin)],
        docs: Annotated[DocumentIngestor, Depends(require_ingestor)],
        file: Annotated[UploadFile, File()],
        allowed_groups: Annotated[str, Form(description="Comma-separated groups; use the public group for everyone")] = "",
        allowed_users: Annotated[str, Form(description="Comma-separated user IDs (OIDC `sub`)")] = "",
        category: Annotated[str | None, Form()] = None,
        title: Annotated[str | None, Form(max_length=500)] = None,
    ) -> dict[str, Any]:
        if file.size is not None and file.size > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"files are limited to {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
        content = await file.read()
        result = await docs.upload(
            DocumentRequest(
                filename=file.filename or "document",
                content=content,
                content_type=file.content_type or "application/octet-stream",
                allowed_groups=[g for g in allowed_groups.split(",") if g.strip()],
                allowed_users=[u for u in allowed_users.split(",") if u.strip()],
                category=category or None,
                title=title,
            )
        )
        logger.info("document uploaded", extra={"document_id": result["document_id"], "by": user.user_id})
        return result

    @app.get("/documents")
    async def list_documents(
        user: Annotated[Principal, Depends(admin)],
        docs: Annotated[DocumentIngestor, Depends(require_ingestor)],
        max_results: Annotated[int, Query(ge=1, le=1000)] = 100,
        next_token: Annotated[str | None, Query(max_length=2048)] = None,
    ) -> dict[str, Any]:
        return await docs.list(max_results, next_token)

    @app.get("/documents/{document_id}")
    async def document_status(
        document_id: str, user: Annotated[Principal, Depends(admin)], docs: Annotated[DocumentIngestor, Depends(require_ingestor)]
    ) -> dict[str, Any]:
        return await docs.status(document_id)

    @app.delete("/documents/{document_id}")
    async def delete_document(
        document_id: str, user: Annotated[Principal, Depends(admin)], docs: Annotated[DocumentIngestor, Depends(require_ingestor)]
    ) -> dict[str, Any]:
        result = await docs.delete(document_id)
        logger.info("document deleted", extra={"document_id": document_id, "by": user.user_id})
        return result

    app.state.service = service
    app.state.settings = settings
    return app
