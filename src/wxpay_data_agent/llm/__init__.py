"""OpenAI-compatible Dual-Model LLM Gateway & Zero-Token Record/Replay Layer."""

from __future__ import annotations

from typing import Any

__all__ = [
    "LLMGateway",
    "LLMResponse",
    "ReplayMissError",
    "ReplayRecorder",
    "ToolCallRequest",
]


def __getattr__(name: str) -> Any:
    if name in ("ReplayMissError", "ReplayRecorder"):
        from wxpay_data_agent.llm.recorder import ReplayMissError, ReplayRecorder

        return {
            "ReplayMissError": ReplayMissError,
            "ReplayRecorder": ReplayRecorder,
        }[name]
    if name in ("LLMGateway", "LLMResponse", "ToolCallRequest"):
        from wxpay_data_agent.llm.client import (
            LLMGateway,
            LLMResponse,
            ToolCallRequest,
        )

        return {
            "LLMGateway": LLMGateway,
            "LLMResponse": LLMResponse,
            "ToolCallRequest": ToolCallRequest,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
