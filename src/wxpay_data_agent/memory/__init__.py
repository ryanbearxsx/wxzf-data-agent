"""Self-built 3-Tier Memory, Two-Stage Compaction, and Progressive-Disclosure Skill Loader."""

from __future__ import annotations

from typing import Any

__all__ = [
    "ALLOWED_USER_PREFERENCE_KEYS",
    "CompactionResult",
    "MemoryManager",
    "PreferencePolicyError",
    "SkillLoader",
    "estimate_messages_tokens",
    "estimate_tokens",
]


def __getattr__(name: str) -> Any:
    if name == "SkillLoader":
        from wxpay_data_agent.memory.skill_loader import SkillLoader

        return SkillLoader
    if name in (
        "ALLOWED_USER_PREFERENCE_KEYS",
        "CompactionResult",
        "MemoryManager",
        "PreferencePolicyError",
        "estimate_messages_tokens",
        "estimate_tokens",
    ):
        from wxpay_data_agent.memory.memory_manager import (
            ALLOWED_USER_PREFERENCE_KEYS,
            CompactionResult,
            MemoryManager,
            PreferencePolicyError,
            estimate_messages_tokens,
            estimate_tokens,
        )

        return {
            "ALLOWED_USER_PREFERENCE_KEYS": ALLOWED_USER_PREFERENCE_KEYS,
            "CompactionResult": CompactionResult,
            "MemoryManager": MemoryManager,
            "PreferencePolicyError": PreferencePolicyError,
            "estimate_messages_tokens": estimate_messages_tokens,
            "estimate_tokens": estimate_tokens,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
