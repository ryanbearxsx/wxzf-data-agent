"""7 Controlled Atomic Tools Funnel shared by Self-Built Runtime & MCP Server."""

from __future__ import annotations

from typing import Any

__all__ = [
    "ToolExecutionContext",
    "ToolExecutor",
    "get_openai_tool_schemas",
]


def __getattr__(name: str) -> Any:
    if name in ("ToolExecutionContext", "ToolExecutor", "get_openai_tool_schemas"):
        from wxpay_data_agent.tools.registry import (
            ToolExecutionContext,
            ToolExecutor,
            get_openai_tool_schemas,
        )

        return {
            "ToolExecutionContext": ToolExecutionContext,
            "ToolExecutor": ToolExecutor,
            "get_openai_tool_schemas": get_openai_tool_schemas,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
