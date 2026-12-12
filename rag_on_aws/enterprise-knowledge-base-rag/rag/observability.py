"""Structured JSON logging and an audit trail for every question answered.

Audit events are single-line JSON so CloudWatch Logs Insights (or any log pipeline) can
query them: who asked, which sources were consulted, what was cited, how long each stage
took, and how many tokens were used. Question and answer text are *not* logged by default,
since they can contain personal or confidential data; set ``AUDIT_LOG_CONTENT=true`` to
include them where your data-handling policy allows it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from typing import Any

_RESERVED = set(vars(logging.makeLogRecord({})))


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in vars(record).items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    # botocore and httpx are chatty at INFO.
    for noisy in ("botocore", "urllib3", "httpx", "httpx2", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


_audit_logger = logging.getLogger("rag.audit")


def pseudonymize(value: str) -> str:
    """Stable, non-reversible identifier for correlating a user's events without logging the raw ID."""
    salt = os.environ.get("AUDIT_SALT", "")
    return hashlib.sha256(f"{salt}:{value}".encode()).hexdigest()[:16]


def audit(event: str, **fields: Any) -> None:
    if os.environ.get("AUDIT_LOG_CONTENT", "").lower() not in {"1", "true", "yes"}:
        fields.pop("question", None)
        fields.pop("answer", None)
    _audit_logger.info(event, extra={"audit_event": event, **fields})


class Timer:
    """Collects per-stage latencies: ``with timer.stage("retrieve"): ...``."""

    def __init__(self) -> None:
        self.stages: dict[str, int] = {}
        self._start = time.perf_counter()

    def stage(self, name: str) -> _Stage:
        return _Stage(self, name)

    @property
    def total_ms(self) -> int:
        return int((time.perf_counter() - self._start) * 1000)


class _Stage:
    def __init__(self, timer: Timer, name: str) -> None:
        self.timer, self.name = timer, name

    def __enter__(self) -> None:
        self._t0 = time.perf_counter()

    def __exit__(self, *exc: object) -> None:
        self.timer.stages[self.name] = int((time.perf_counter() - self._t0) * 1000)
