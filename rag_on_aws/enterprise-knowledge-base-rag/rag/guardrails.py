"""Amazon Bedrock Guardrails, applied with the standalone ApplyGuardrail API.

Using ApplyGuardrail (instead of attaching the guardrail to the model call) checks the
user's question *before* any retrieval or SaaS call is made, and checks the final answer
- including the contextual grounding check against the passages that were actually used -
independently of which model wrote it.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import Any

from .config import Settings
from .models import Passage

logger = logging.getLogger(__name__)

BLOCKED_INPUT_MESSAGE = "Sorry, I can't help with that request."
BLOCKED_OUTPUT_MESSAGE = "Sorry, I can't share that answer."

# Stay within the contextual grounding check's input size limits.
MAX_GROUNDING_SOURCE_CHARS = 100_000
MAX_QUERY_CHARS = 1_000
MAX_GUARD_CONTENT_CHARS = 5_000

_MARKERS = re.compile(r"\[\d+\]")


@dataclass
class GuardrailVerdict:
    intervened: bool
    text: str  # the text to show: the original, a masked version, or the blocked message
    reason: str | None = None
    grounding_score: float | None = None
    relevance_score: float | None = None


class Guardrail:
    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        if client is None:
            import boto3

            client = boto3.client("bedrock-runtime", region_name=settings.aws_region)
        self.settings = settings
        self.client = client

    async def _apply(self, source: str, content: list[dict[str, Any]]) -> dict[str, Any]:
        return await asyncio.to_thread(
            self.client.apply_guardrail,
            guardrailIdentifier=self.settings.guardrail_id,
            guardrailVersion=self.settings.guardrail_version,
            source=source,
            content=content,
        )

    async def check_input(self, question: str) -> GuardrailVerdict:
        response = await self._apply("INPUT", [{"text": {"text": question}}])
        if response.get("action") != "GUARDRAIL_INTERVENED":
            return GuardrailVerdict(False, question)
        return GuardrailVerdict(True, _output_text(response) or BLOCKED_INPUT_MESSAGE, response.get("actionReason"))

    async def check_output(self, answer: str, question: str, passages: list[Passage]) -> GuardrailVerdict:
        plain = _MARKERS.sub("", answer).strip()
        content: list[dict[str, Any]] = []
        if self.settings.guardrail_grounding and passages:
            content.append({"text": {"text": _grounding_source(passages), "qualifiers": ["grounding_source"]}})
            content.append({"text": {"text": question[:MAX_QUERY_CHARS], "qualifiers": ["query"]}})
            content.append({"text": {"text": plain[:MAX_GUARD_CONTENT_CHARS], "qualifiers": ["guard_content"]}})
        else:
            content.append({"text": {"text": plain}})

        response = await self._apply("OUTPUT", content)
        grounding, relevance = _grounding_scores(response)
        if response.get("action") != "GUARDRAIL_INTERVENED":
            return GuardrailVerdict(False, answer, grounding_score=grounding, relevance_score=relevance)
        text = _output_text(response) or BLOCKED_OUTPUT_MESSAGE
        return GuardrailVerdict(True, text, response.get("actionReason"), grounding, relevance)


def _grounding_source(passages: list[Passage]) -> str:
    out: list[str] = []
    size = 0
    for p in passages:
        piece = f"{p.title}\n{p.text}"
        if size + len(piece) > MAX_GROUNDING_SOURCE_CHARS:
            piece = piece[: MAX_GROUNDING_SOURCE_CHARS - size]
        out.append(piece)
        size += len(piece) + 2
        if size >= MAX_GROUNDING_SOURCE_CHARS:
            break
    return "\n\n".join(out)


def _output_text(response: dict[str, Any]) -> str:
    return "\n".join(o.get("text", "") for o in response.get("outputs") or [] if o.get("text")).strip()


def _grounding_scores(response: dict[str, Any]) -> tuple[float | None, float | None]:
    grounding = relevance = None
    for assessment in response.get("assessments") or []:
        for f in (assessment.get("contextualGroundingPolicy") or {}).get("filters") or []:
            if f.get("type") == "GROUNDING":
                grounding = f.get("score")
            elif f.get("type") == "RELEVANCE":
                relevance = f.get("score")
    return grounding, relevance
