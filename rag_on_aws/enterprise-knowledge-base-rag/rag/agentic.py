"""Agentic retrieval: Claude decides which sources to search, with which queries, and when it
has enough to answer.

Every source the caller is entitled to becomes one ``search_<source>`` tool. Claude never
sees or calls the raw MCP tools of the SaaS servers - only these normalized, read-only
search tools - so the tool surface stays small, auditable and safe to expose to retrieved
(untrusted) content. Tool results are returned as ``search_result`` blocks, so the final
answer carries the same native citations as the single-shot pipeline.

The loop is bounded: after ``AGENTIC_MAX_STEPS - 1`` rounds of searching, the last call is
made with ``tool_choice: none`` so Claude must answer with what it has.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from .config import Settings
from .generation import (
    AGENTIC_GUIDANCE,
    SYSTEM_PROMPT,
    AnswerGenerator,
    assemble_answer,
    history_messages,
    search_result_block,
    usage_of,
)
from .models import GeneratedAnswer, HistoryTurn, Passage, SourceResult, Usage
from .retrievers.base import Retriever

logger = logging.getLogger(__name__)

SearchFn = Callable[[Retriever, str], Awaitable[SourceResult]]
EventFn = Callable[[dict[str, Any]], Awaitable[None]]

TOOL_PREFIX = "search_"


def tool_name(source: str) -> str:
    return f"{TOOL_PREFIX}{source}"


def build_tools(retrievers: list[Retriever]) -> list[dict[str, Any]]:
    return [
        {
            "name": tool_name(r.name),
            "description": (
                f"Search {r.label}. {r.description} Returns the most relevant results, each with a title, "
                "a link when available, and the matching text."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to search for: keywords, names, IDs or a short natural-language question.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            "strict": True,
        }
        for r in retrievers
    ]


@dataclass
class AgenticOutcome:
    answer: GeneratedAnswer
    passages: list[Passage]  # every passage shown to Claude, in request order
    source_results: list[SourceResult]
    searches: list[dict[str, Any]] = field(default_factory=list)


def _status_text(result: SourceResult) -> str:
    if result.status == "consent_required":
        return (
            f"{result.label} is not connected for this user yet. They need to authorize access to "
            f"{result.label} before it can be searched; tell them so."
        )
    if result.status == "timeout":
        return f"{result.label} did not respond in time. Try another source or a narrower query."
    if result.status == "error":
        return f"{result.label} could not be searched right now."
    return f"No results in {result.label} for this query."


class AgenticAnswerer:
    def __init__(self, settings: Settings, generator: AnswerGenerator) -> None:
        self.settings = settings
        self.generator = generator

    async def run(
        self,
        question: str,
        history: list[HistoryTurn],
        retrievers: list[Retriever],
        search: SearchFn,
        on_event: EventFn | None = None,
    ) -> AgenticOutcome:
        by_tool = {tool_name(r.name): r for r in retrievers}
        tools = build_tools(retrievers)
        messages: list[dict[str, Any]] = [*history_messages(history), {"role": "user", "content": question}]
        shown: list[Passage] = []
        seen: set[str] = set()
        results: list[SourceResult] = []
        searches: list[dict[str, Any]] = []
        usage = Usage()
        max_steps = self.settings.agentic_max_steps

        for step in range(max_steps):
            final_step = step == max_steps - 1
            params = self.generator.request_params(self.settings.agentic_effort)
            async with self.generator.client.beta.messages.stream(
                **params,
                system=SYSTEM_PROMPT + AGENTIC_GUIDANCE,
                messages=messages,
                tools=tools,
                tool_choice={"type": "none"} if final_step else {"type": "auto"},
            ) as stream:
                message = await stream.get_final_message()
            usage.add(usage_of(message))

            tool_uses = [b for b in message.content if getattr(b, "type", None) == "tool_use"]
            if message.stop_reason != "tool_use" or not tool_uses:
                answer = assemble_answer(message, shown)
                answer.usage = usage
                return AgenticOutcome(answer, shown, results, searches)

            messages.append({"role": "assistant", "content": message.content})

            async def run_one(block: Any) -> tuple[Any, SourceResult | None, str]:
                retriever = by_tool.get(block.name)
                query = str((block.input or {}).get("query", "")).strip()
                if retriever is None or not query:
                    return block, None, query
                if on_event:
                    await on_event({"type": "search", "source": retriever.name, "label": retriever.label, "query": query})
                return block, await search(retriever, query), query

            outcomes = await asyncio.gather(*(run_one(b) for b in tool_uses))

            content: list[dict[str, Any]] = []
            for block, result, query in outcomes:
                if result is None:
                    content.append(
                        {"type": "tool_result", "tool_use_id": block.id, "is_error": True, "content": "Unknown tool or empty query."}
                    )
                    continue
                results.append(result)
                searches.append({"source": result.source, "query": query, "status": result.status, "results": len(result.passages)})
                blocks: list[dict[str, Any]] = []
                repeated: list[str] = []
                for p in result.passages:
                    key = p.dedupe_key()
                    if key in seen:
                        repeated.append(p.title)
                        continue
                    seen.add(key)
                    shown.append(p)  # same order as the search_result blocks in the request
                    blocks.append(search_result_block(p))
                if repeated:
                    blocks.append({"type": "text", "text": "Also matched results already shown above: " + "; ".join(repeated)})
                if not blocks:
                    blocks.append({"type": "text", "text": _status_text(result)})
                content.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": blocks,
                        "is_error": result.status in {"error", "timeout", "consent_required"},
                    }
                )
            messages.append({"role": "user", "content": content})

        raise RuntimeError("agentic loop ended without an answer")  # unreachable: the last step disallows tools
