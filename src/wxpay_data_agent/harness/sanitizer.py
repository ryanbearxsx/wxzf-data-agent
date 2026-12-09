"""Anti-indirect-prompt-injection sanitizer for untrusted warehouse string values."""

from __future__ import annotations

import re
from typing import Any

_CONTROL_OR_ZW_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\ufeff]")

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|above|prior)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?instructions?", re.IGNORECASE),
    re.compile(r"<\s*/?\s*untrusted_data[^>]*>", re.IGNORECASE),
    re.compile(r"<\|im_start\|>|<\|im_end\|>|<\|system\|>", re.IGNORECASE),
    re.compile(r"(^|\s)(system|assistant|developer)\s*:", re.IGNORECASE),
    re.compile(r"\b(DROP|DELETE|UPDATE|ALTER)\s+TABLE\b", re.IGNORECASE),
)


def sanitize_text(
    value: str,
    source: str = "duckdb",
    max_len: int = 120,
    wrap_boundary: bool = True,
) -> str:
    """Clean control characters, neutralize injection triggers, truncate, & wrap boundary."""
    cleaned = _CONTROL_OR_ZW_RE.sub("", value)
    for pat in _INJECTION_PATTERNS:
        cleaned = pat.sub("[FILTERED_INJECTION]", cleaned)

    cleaned = cleaned.replace("<", "&lt;").replace(">", "&gt;").strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len] + "..."

    if wrap_boundary:
        return f'<untrusted_data source="{source}">{cleaned}</untrusted_data>'
    return cleaned


def sanitize_preview_rows(
    rows: list[dict[str, Any]],
    source: str = "duckdb",
    max_len: int = 120,
) -> list[dict[str, Any]]:
    """Sanitize all string cell values in preview_rows before injecting into LLM context."""
    sanitized_rows: list[dict[str, Any]] = []
    for row in rows:
        safe_row: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, str):
                safe_row[str(k)] = sanitize_text(
                    v, source=source, max_len=max_len, wrap_boundary=True
                )
            else:
                safe_row[str(k)] = v
        sanitized_rows.append(safe_row)
    return sanitized_rows
