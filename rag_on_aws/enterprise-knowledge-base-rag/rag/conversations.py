"""Conversation history, owned by the user who started it.

DynamoDB layout (one item per turn)::

    conversation_id (S, partition key) | turn (N, sort key: epoch milliseconds)
    owner_id, question, answer, citations (JSON), sources (JSON), model, created_at,
    expires_at (TTL), feedback_rating, feedback_comment

Every read and write checks ``owner_id``; a conversation that belongs to someone else is
reported as not found, so its existence is not disclosed.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import Settings
from .models import HistoryTurn


class ConversationNotFound(Exception):
    pass


@dataclass
class Turn:
    conversation_id: str
    turn: int
    owner_id: str
    question: str
    answer: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    model: str = ""
    created_at: int = 0
    feedback_rating: str | None = None
    feedback_comment: str | None = None


class ConversationStore(Protocol):
    async def history(self, conversation_id: str, owner_id: str, limit: int) -> list[HistoryTurn]: ...

    async def save_turn(self, turn: Turn) -> None: ...

    async def set_feedback(self, conversation_id: str, turn: int, owner_id: str, rating: str, comment: str | None) -> None: ...


def new_conversation_id() -> str:
    return uuid.uuid4().hex


def now_ms() -> int:
    return int(time.time() * 1000)


class InMemoryConversationStore:
    """For local development and tests. Not shared between processes."""

    def __init__(self) -> None:
        self._turns: dict[str, list[Turn]] = defaultdict(list)
        self._lock = asyncio.Lock()

    def _owned(self, conversation_id: str, owner_id: str) -> list[Turn]:
        turns = self._turns.get(conversation_id, [])
        if any(t.owner_id != owner_id for t in turns):
            raise ConversationNotFound(conversation_id)
        return turns

    async def history(self, conversation_id: str, owner_id: str, limit: int) -> list[HistoryTurn]:
        turns = self._owned(conversation_id, owner_id)
        if limit <= 0:
            return []
        return [HistoryTurn(t.question, t.answer) for t in turns[-limit:]]

    async def save_turn(self, turn: Turn) -> None:
        async with self._lock:
            self._owned(turn.conversation_id, turn.owner_id)
            self._turns[turn.conversation_id].append(turn)

    async def set_feedback(self, conversation_id: str, turn: int, owner_id: str, rating: str, comment: str | None) -> None:
        for t in self._owned(conversation_id, owner_id):
            if t.turn == turn:
                t.feedback_rating, t.feedback_comment = rating, comment
                return
        raise ConversationNotFound(conversation_id)


class DynamoDBConversationStore:
    def __init__(self, settings: Settings, table: Any | None = None) -> None:
        if table is None:
            import boto3

            table = boto3.resource("dynamodb", region_name=settings.aws_region).Table(settings.conversation_table)
        self.table = table
        self.ttl_seconds = settings.conversation_ttl_days * 86400

    async def history(self, conversation_id: str, owner_id: str, limit: int) -> list[HistoryTurn]:
        if limit <= 0:
            return []
        response = await asyncio.to_thread(
            self.table.query,
            KeyConditionExpression="#c = :c",
            ExpressionAttributeNames={"#c": "conversation_id"},
            ExpressionAttributeValues={":c": conversation_id},
            ScanIndexForward=False,
            Limit=limit,
        )
        items = response.get("Items", [])
        if any(item.get("owner_id") != owner_id for item in items):
            raise ConversationNotFound(conversation_id)
        return [HistoryTurn(str(i.get("question", "")), str(i.get("answer", ""))) for i in reversed(items)]

    async def save_turn(self, turn: Turn) -> None:
        item = {
            "conversation_id": turn.conversation_id,
            "turn": turn.turn,
            "owner_id": turn.owner_id,
            "question": turn.question,
            "answer": turn.answer,
            "citations": json.dumps(turn.citations, ensure_ascii=False),
            "sources": json.dumps(turn.sources, ensure_ascii=False),
            "model": turn.model,
            "created_at": turn.created_at,
        }
        if self.ttl_seconds > 0:
            item["expires_at"] = turn.created_at // 1000 + self.ttl_seconds
        # A new turn may only be added to a conversation the caller owns (or a new one).
        existing = await asyncio.to_thread(
            self.table.query,
            KeyConditionExpression="#c = :c",
            ExpressionAttributeNames={"#c": "conversation_id", "#o": "owner_id"},
            ExpressionAttributeValues={":c": turn.conversation_id},
            ProjectionExpression="#o",
            Limit=1,
        )
        if any(i.get("owner_id") != turn.owner_id for i in existing.get("Items", [])):
            raise ConversationNotFound(turn.conversation_id)
        await asyncio.to_thread(
            self.table.put_item,
            Item=item,
            ConditionExpression="attribute_not_exists(#c)",
            ExpressionAttributeNames={"#c": "conversation_id"},
        )

    async def set_feedback(self, conversation_id: str, turn: int, owner_id: str, rating: str, comment: str | None) -> None:
        from botocore.exceptions import ClientError

        names = {"#o": "owner_id", "#r": "feedback_rating", "#m": "feedback_comment", "#t": "feedback_at"}
        values: dict[str, Any] = {":o": owner_id, ":r": rating, ":m": comment or "", ":t": now_ms()}
        try:
            await asyncio.to_thread(
                self.table.update_item,
                Key={"conversation_id": conversation_id, "turn": turn},
                UpdateExpression="SET #r = :r, #m = :m, #t = :t",
                ConditionExpression="#o = :o",
                ExpressionAttributeNames=names,
                ExpressionAttributeValues=values,
            )
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
                raise ConversationNotFound(conversation_id) from exc
            raise


def build_conversation_store(settings: Settings) -> ConversationStore:
    if settings.conversation_store == "dynamodb" and settings.conversation_table:
        return DynamoDBConversationStore(settings)
    return InMemoryConversationStore()
