"""Deterministic JSON Fixture Recorder & Replayer for Zero-Token CI Tests."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from wxpay_data_agent.config import get_settings

_VOLATILE_ID_RE = re.compile(r"\b(run|cp|tkt|res|sp)_[a-f0-9]{6,16}\b")


class ReplayMissError(KeyError):
    """Raised in LLM_MODE=replay when no recorded fixture matches the canonical request hash."""


def _normalize_text(text: str) -> str:
    # Strip volatile run/checkpoint/ticket IDs so cross-run replay remains deterministic
    return _VOLATILE_ID_RE.sub("<ID>", text).strip()


def _normalize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return _normalize_text(obj)
    if isinstance(obj, list):
        return [_normalize_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {
            str(k): _normalize_obj(v)
            for k, v in sorted(obj.items())
            if k not in ("timestamp", "run_id", "latency_ms")
        }
    return obj


class ReplayRecorder:
    """Persists and serves deterministic LLM response fixtures keyed by canonical SHA-256."""

    def __init__(self, replay_dir: Path | str | None = None) -> None:
        self.replay_dir = (
            Path(replay_dir) if replay_dir else get_settings().resolved_replay_dir
        )

    @staticmethod
    def compute_request_hash(
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        canonical_payload = {
            "model": model,
            "messages": _normalize_obj(messages),
            "tools": _normalize_obj(tools) if tools else None,
            "temperature": temperature,
            "response_format": response_format,
        }
        serialized = json.dumps(canonical_payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:24]

    def fixture_path(self, req_hash: str) -> Path:
        return self.replay_dir / f"{req_hash}.json"

    def save_fixture(
        self, req_hash: str, request_preview: dict[str, Any], response_data: dict[str, Any]
    ) -> Path:
        self.replay_dir.mkdir(parents=True, exist_ok=True)
        path = self.fixture_path(req_hash)
        envelope = {
            "request_hash": req_hash,
            "request_preview": _normalize_obj(request_preview),
            "response": response_data,
        }
        path.write_text(
            json.dumps(envelope, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return path

    def load_fixture(self, req_hash: str) -> dict[str, Any]:
        path = self.fixture_path(req_hash)
        if not path.exists():
            raise ReplayMissError(
                f"Replay fixture not found for hash '{req_hash}' at {path}. "
                f"Record it first with LLM_MODE=record."
            )
        envelope = json.loads(path.read_text(encoding="utf-8"))
        return envelope["response"]
