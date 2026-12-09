"""Self-built 3-Tier Memory, Two-Stage Compaction, and Progressive-Disclosure Skill Loader."""

from __future__ import annotations

from typing import Any

__all__ = [
    "CompactionResult",
    "MemoryManager",
    "SkillLoader",
    "estimate_messages_tokens",
    "estimate_tokens",
]


def __getattr__(name: str) -> Any:
    if name == "SkillLoader":
        from wxpay_data_agent.memory.skill_loader import SkillLoader

        return SkillLoader
    if name in (
        "CompactionResult",
        "MemoryManager",
        "estimate_messages_tokens",
        "estimate_tokens",
    ):
        from wxpay_data_agent.memory.memory_manager import (
            CompactionResult,
            MemoryManager,
            estimate_messages_tokens,
            estimate_tokens,
        )

        return {
            "CompactionResult": CompactionResult,
            "MemoryManager": MemoryManager,
            "estimate_messages_tokens": estimate_messages_tokens,
            "estimate_tokens": estimate_tokens,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
