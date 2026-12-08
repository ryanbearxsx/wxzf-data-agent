"""Pydantic v2 contracts for FastAPI Server-Sent Events (SSE)."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SseEventType(str, Enum):
    ROUTING = "routing"
    TOOL_CALL = "tool_call"
    GUARD_DECISION = "guard_decision"
    APPROVAL_REQUIRED = "approval_required"
    SUBAGENT_PROGRESS = "subagent_progress"
    SELF_CORRECT = "self_correct"
    FINAL_ANSWER = "final_answer"
    ERROR = "error"


class SseEvent(BaseModel):
    event: SseEventType
    run_id: str
    step_index: int = 0
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def to_sse_wire(self) -> str:
        """Serialize into standard SSE wire format."""
        return f"event: {self.event.value}\ndata: {self.model_dump_json()}\n\n"
