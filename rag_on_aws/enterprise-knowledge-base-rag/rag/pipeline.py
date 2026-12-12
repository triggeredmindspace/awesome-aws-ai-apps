"""The request pipeline: one place that turns a question into a grounded, cited answer.

Standard mode (one retrieval round, lowest latency)::

    input guardrail -> history (owner-checked) -> standalone query -> parallel fan-out to
    every entitled source (knowledge base + MCP SaaS sources, per-source timeouts) ->
    ACL post-filter -> reciprocal rank fusion -> optional rerank -> Claude with search_result
    blocks -> output guardrail (incl. contextual grounding) -> persist + audit

Agentic mode replaces the fan-out/fusion/generation steps with a bounded tool-use loop in
which Claude chooses sources and queries (see ``agentic.py``).

A source that fails, times out or needs the user's consent never fails the request: it is
reported in ``sources`` with its status, and the answer is built from the others.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from .acl import passage_visible
from .agentic import AgenticAnswerer, AgenticOutcome
from .config import Settings
from .conversations import ConversationStore, Turn, new_conversation_id, now_ms
from .fusion import BedrockReranker, reciprocal_rank_fusion
from .generation import AnswerGenerator
from .guardrails import Guardrail, GuardrailVerdict
from .mcp_sources import ConsentRequired, SourceAuthUnavailable
from .models import KNOWLEDGE_BASE_SOURCE, Citation, GeneratedAnswer, HistoryTurn, Passage, Principal, SourceResult, Usage
from .observability import Timer, audit, pseudonymize
from .retrievers.base import Retriever

logger = logging.getLogger(__name__)

MODES = ("standard", "agentic")


class UnknownSource(ValueError):
    """A requested source doesn't exist or the caller isn't entitled to it (indistinguishable on purpose)."""


@dataclass
class QueryOptions:
    conversation_id: str | None = None
    sources: list[str] | None = None  # None = every source the caller is entitled to
    category: str | None = None
    mode: str = "standard"


@dataclass
class QueryResult:
    conversation_id: str
    turn_id: int
    answer: str
    citations: list[Citation]
    sources: list[SourceResult]
    mode: str
    model: str
    search_query: str
    stop_reason: str | None = None
    usage: Usage = field(default_factory=Usage)
    timings_ms: dict[str, int] = field(default_factory=dict)
    guardrail: dict[str, Any] | None = None
    searches: list[dict[str, Any]] = field(default_factory=list)


class RAGService:
    def __init__(
        self,
        settings: Settings,
        retrievers: list[Retriever],
        generator: AnswerGenerator,
        store: ConversationStore,
        guardrail: Guardrail | None = None,
        reranker: BedrockReranker | None = None,
    ) -> None:
        self.settings = settings
        self.retrievers = {r.name: r for r in retrievers}
        self.generator = generator
        self.store = store
        self.guardrail = guardrail
        self.reranker = reranker
        self.agentic = AgenticAnswerer(settings, generator)

    # ── Sources ────────────────────────────────────────────────────────────────
    def available_sources(self, principal: Principal) -> list[Retriever]:
        return [r for r in self.retrievers.values() if r.entitled(principal)]

    def select_sources(self, principal: Principal, requested: list[str] | None) -> list[Retriever]:
        available = {r.name: r for r in self.available_sources(principal)}
        if not requested:
            return list(available.values())
        unknown = [name for name in requested if name not in available]
        if unknown:
            raise UnknownSource(f"unknown source(s): {', '.join(sorted(unknown))}")
        return [available[name] for name in dict.fromkeys(requested)]

    async def query_source(
        self, retriever: Retriever, query: str, principal: Principal, category: str | None = None, limit: int | None = None
    ) -> SourceResult:
        timeout = retriever.timeout_seconds or self.settings.source_timeout_seconds
        started = time.perf_counter()

        def result(status: str, passages: list[Passage] | None = None, **extra: Any) -> SourceResult:
            return SourceResult(
                source=retriever.name,
                label=retriever.label,
                status=status,  # type: ignore[arg-type]
                passages=passages or [],
                latency_ms=int((time.perf_counter() - started) * 1000),
                **extra,
            )

        try:
            passages = await asyncio.wait_for(
                retriever.retrieve(query, principal, category=category, limit=limit), timeout=timeout
            )
        except ConsentRequired as exc:
            return result("consent_required", authorization_url=exc.authorization_url)
        except TimeoutError:
            logger.warning("source timed out", extra={"source": retriever.name, "timeout_s": timeout})
            return result("timeout", error=f"no response within {timeout:g}s")
        except SourceAuthUnavailable as exc:
            logger.warning("source credentials unavailable", extra={"source": retriever.name, "reason": str(exc)})
            return result("error", error="credentials for this source are not available")
        except Exception:
            logger.exception("source failed", extra={"source": retriever.name})
            return result("error", error="the source could not be searched")

        if retriever.name == KNOWLEDGE_BASE_SOURCE:
            before = len(passages)
            passages = [p for p in passages if passage_visible(p, principal, self.settings)]
            if len(passages) < before:
                logger.info("acl post-filter removed passages", extra={"removed": before - len(passages)})
        return result("ok" if passages else "empty", passages)

    async def retrieve(
        self, query: str, principal: Principal, retrievers: list[Retriever], category: str | None = None, limit: int | None = None
    ) -> tuple[list[Passage], list[SourceResult]]:
        limit = limit or self.settings.max_context_passages
        results = await asyncio.gather(*(self.query_source(r, query, principal, category) for r in retrievers))
        ranked = {r.source: r.passages for r in results if r.passages}
        weights = {r.name: r.weight for r in retrievers}
        candidates = limit * 2 if self.reranker else limit
        fused = reciprocal_rank_fusion(ranked, limit=candidates, k=self.settings.rrf_k, weights=weights)
        if self.reranker and len(fused) > 1:
            try:
                fused = await self.reranker.rerank(query, fused, top_n=limit)
            except Exception:
                logger.warning("rerank failed; using fused order", exc_info=True)
        return fused[:limit], list(results)

    async def search(
        self, principal: Principal, query: str, sources: list[str] | None = None, limit: int | None = None
    ) -> tuple[list[Passage], list[SourceResult]]:
        """Retrieval only (no generation): used by the MCP server's search tool."""
        retrievers = self.select_sources(principal, sources)
        passages, results = await self.retrieve(query, principal, retrievers, limit=limit)
        audit(
            "rag.search",
            user=pseudonymize(principal.user_id),
            sources={r.source: r.status for r in results},
            results=len(passages),
            question=query,
        )
        return passages, results

    # ── Question answering ─────────────────────────────────────────────────────
    async def ask(self, principal: Principal, question: str, options: QueryOptions | None = None) -> QueryResult:
        final: QueryResult | None = None
        async for event in self.ask_events(principal, question, options, stream_text=False):
            if event["type"] == "done":
                final = event["result"]
        assert final is not None
        return final

    async def ask_events(
        self, principal: Principal, question: str, options: QueryOptions | None = None, *, stream_text: bool = True
    ) -> AsyncIterator[dict[str, Any]]:
        """Run the pipeline, yielding progress events; the last event is ``{"type": "done", "result": QueryResult}``.

        Raises ``UnknownSource``/``ConversationNotFound``/``ValueError`` before the first event.
        """
        options = options or QueryOptions()
        if options.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        retrievers = self.select_sources(principal, options.sources)
        timer = Timer()
        conversation_id = options.conversation_id or new_conversation_id()
        history: list[HistoryTurn] = []
        if options.conversation_id:
            with timer.stage("history"):
                history = await self.store.history(conversation_id, principal.user_id, self.settings.history_turns)

        yield {"type": "conversation", "conversation_id": conversation_id}

        if self.guardrail:
            with timer.stage("guardrail_input"):
                verdict = await self.guardrail.check_input(question)
            if verdict.intervened:
                blocked = GeneratedAnswer(text=verdict.text, citations=[], model="", stop_reason="guardrail_intervened")
                result = self._result(conversation_id, options, blocked, [], question, timer, verdict, "input")
                await self._finish(principal, question, result)
                yield {"type": "done", "result": result}
                return

        search_query = question
        if options.mode == "standard" and history and self.settings.query_rewrite:
            with timer.stage("rewrite"):
                search_query = await self.generator.condense_query(question, history)
            if search_query != question:
                yield {"type": "search_query", "search_query": search_query}

        buffer_text = self.guardrail is not None  # don't show text the output guardrail may still block
        searches: list[dict[str, Any]] = []
        if options.mode == "agentic":
            queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

            async def search_fn(retriever: Retriever, query: str) -> SourceResult:
                return await self.query_source(
                    retriever, query, principal, options.category, limit=self.settings.max_context_passages
                )

            async def on_event(event: dict[str, Any]) -> None:
                await queue.put(event)

            with timer.stage("agentic"):
                task = asyncio.create_task(self.agentic.run(question, history, retrievers, search_fn, on_event))
                while not task.done() or not queue.empty():
                    getter = asyncio.ensure_future(queue.get())
                    done, _ = await asyncio.wait({task, getter}, return_when=asyncio.FIRST_COMPLETED)
                    if getter in done:
                        yield getter.result()
                    else:
                        getter.cancel()
                outcome: AgenticOutcome = task.result()
            answer, passages, source_results, searches = (
                outcome.answer,
                outcome.passages,
                _merge_results(outcome.source_results, retrievers),
                outcome.searches,
            )
            yield {"type": "sources", "sources": [source_summary(r) for r in source_results]}
        else:
            with timer.stage("retrieve"):
                passages, source_results = await self.retrieve(search_query, principal, retrievers, options.category)
            yield {"type": "sources", "sources": [source_summary(r) for r in source_results]}
            with timer.stage("generate"):
                answer = None
                async for item in self.generator.stream_answer(question, passages, history):
                    if isinstance(item, str):
                        if stream_text and not buffer_text:
                            yield {"type": "delta", "text": item}
                    else:
                        answer = item
            assert answer is not None

        verdict = None
        if self.guardrail and answer.text:
            with timer.stage("guardrail_output"):
                verdict = await self.guardrail.check_output(answer.text, question, passages)
            if verdict.intervened:
                answer = _apply_verdict(answer, verdict)
        if stream_text and (buffer_text or options.mode == "agentic"):
            yield {"type": "delta", "text": answer.text}

        result = self._result(conversation_id, options, answer, source_results, search_query, timer, verdict, "output")
        result.searches = searches
        await self._finish(principal, question, result)
        yield {"type": "done", "result": result}

    # ── Helpers ────────────────────────────────────────────────────────────────
    def _result(
        self,
        conversation_id: str,
        options: QueryOptions,
        answer: GeneratedAnswer,
        sources: list[SourceResult],
        search_query: str,
        timer: Timer,
        verdict: GuardrailVerdict | None,
        stage: str,
    ) -> QueryResult:
        guardrail = None
        if verdict is not None:
            guardrail = {
                "stage": stage,
                "intervened": verdict.intervened,
                "grounding_score": verdict.grounding_score,
                "relevance_score": verdict.relevance_score,
            }
        return QueryResult(
            conversation_id=conversation_id,
            turn_id=now_ms(),
            answer=answer.text,
            citations=answer.citations,
            sources=sources,
            mode=options.mode,
            model=answer.model,
            search_query=search_query,
            stop_reason=answer.stop_reason,
            usage=answer.usage,
            timings_ms={**timer.stages, "total": timer.total_ms},
            guardrail=guardrail,
        )

    async def _finish(self, principal: Principal, question: str, result: QueryResult) -> None:
        try:
            await self.store.save_turn(
                Turn(
                    conversation_id=result.conversation_id,
                    turn=result.turn_id,
                    owner_id=principal.user_id,
                    question=question,
                    answer=result.answer,
                    citations=[dataclasses.asdict(c) for c in result.citations],
                    sources=[source_summary(s) for s in result.sources],
                    model=result.model,
                    created_at=result.turn_id,
                )
            )
        except Exception:
            logger.exception("failed to persist the conversation turn")
        audit(
            "rag.query",
            user=pseudonymize(principal.user_id),
            conversation_id=result.conversation_id,
            turn_id=result.turn_id,
            mode=result.mode,
            model=result.model,
            stop_reason=result.stop_reason,
            sources={s.source: s.status for s in result.sources},
            citations=len(result.citations),
            guardrail=result.guardrail,
            usage=dataclasses.asdict(result.usage),
            timings_ms=result.timings_ms,
            question=question,
            answer=result.answer,
        )


def _apply_verdict(answer: GeneratedAnswer, verdict: GuardrailVerdict) -> GeneratedAnswer:
    """Use the guardrail's text; keep only the citations whose markers survived (e.g. PII masking)."""
    kept = [c for c in answer.citations if f"[{c.number}]" in verdict.text]
    return dataclasses.replace(answer, text=verdict.text, citations=kept, stop_reason="guardrail_intervened")


def _merge_results(results: list[SourceResult], retrievers: list[Retriever]) -> list[SourceResult]:
    """Collapse the agentic loop's per-search results into one status per source."""
    rank = {"ok": 0, "empty": 1, "consent_required": 2, "timeout": 3, "error": 4}
    merged: dict[str, SourceResult] = {}
    for r in results:
        current = merged.get(r.source)
        if current is None:
            merged[r.source] = dataclasses.replace(r, passages=list(r.passages))
            continue
        current.passages.extend(r.passages)
        current.latency_ms += r.latency_ms
        if rank.get(r.status, 9) < rank.get(current.status, 9):
            current.status, current.error, current.authorization_url = r.status, r.error, r.authorization_url
        elif r.status == "consent_required":
            current.authorization_url = current.authorization_url or r.authorization_url
    for retriever in retrievers:
        merged.setdefault(retriever.name, SourceResult(source=retriever.name, label=retriever.label, status="skipped"))
    return list(merged.values())


def source_summary(r: SourceResult) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "source": r.source,
        "label": r.label,
        "status": r.status,
        "results": len(r.passages),
        "latency_ms": r.latency_ms,
    }
    if r.error:
        summary["error"] = r.error
    if r.authorization_url:
        summary["authorization_url"] = r.authorization_url
    return summary
