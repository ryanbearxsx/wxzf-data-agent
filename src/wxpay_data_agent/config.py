"""Centralized runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field


def _env_str(key: str, default: str) -> str:
    return os.getenv(key, default)


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    return int(raw) if raw is not None else default


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    return float(raw) if raw is not None else default


class Settings(BaseModel):
    """Typed application settings shared across Runtime, Sandbox, API, and MCP."""

    project_root: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2]
    )

    # LLM Gateway
    openai_base_url: str = Field(
        default_factory=lambda: _env_str(
            "OPENAI_BASE_URL", "https://api.deepseek.com/v1"
        )
    )
    openai_api_key: str = Field(
        default_factory=lambda: _env_str("OPENAI_API_KEY", "")
    )
    fast_model: str = Field(
        default_factory=lambda: _env_str("FAST_MODEL", "deepseek-chat")
    )
    strong_model: str = Field(
        default_factory=lambda: _env_str("STRONG_MODEL", "deepseek-chat")
    )
    llm_mode: str = Field(default_factory=lambda: _env_str("LLM_MODE", "live"))

    # Storage paths (relative to project_root unless absolute)
    warehouse_db_path: Path = Field(
        default_factory=lambda: Path(
            _env_str("WAREHOUSE_DB_PATH", "data/wxpay_warehouse.duckdb")
        )
    )
    state_db_path: Path = Field(
        default_factory=lambda: Path(
            _env_str("STATE_DB_PATH", "data/agent_state.sqlite")
        )
    )
    result_handle_dir: Path = Field(
        default_factory=lambda: Path(_env_str("RESULT_HANDLE_DIR", "data/handles"))
    )
    trace_log_dir: Path = Field(
        default_factory=lambda: Path(_env_str("TRACE_LOG_DIR", "data/traces"))
    )

    # Sandbox & guardrails
    sandbox_mode: str = Field(
        default_factory=lambda: _env_str("SANDBOX_MODE", "docker")
    )
    docker_sandbox_image: str = Field(
        default_factory=lambda: _env_str(
            "DOCKER_SANDBOX_IMAGE", "wxpay-attribution-sandbox:latest"
        )
    )
    sql_default_limit: int = Field(
        default_factory=lambda: _env_int("SQL_DEFAULT_LIMIT", 1000)
    )
    explain_approval_row_threshold: int = Field(
        default_factory=lambda: _env_int("EXPLAIN_APPROVAL_ROW_THRESHOLD", 50000)
    )
    approval_ttl_seconds: int = Field(
        default_factory=lambda: _env_int("APPROVAL_TTL_SECONDS", 600)
    )

    # Runtime budgets & watchdogs
    max_steps_fast: int = Field(
        default_factory=lambda: _env_int("MAX_STEPS_FAST", 4)
    )
    max_steps_rca: int = Field(default_factory=lambda: _env_int("MAX_STEPS_RCA", 8))
    max_steps_subagent: int = Field(
        default_factory=lambda: _env_int("MAX_STEPS_SUBAGENT", 3)
    )
    max_retries_per_step: int = Field(
        default_factory=lambda: _env_int("MAX_RETRIES_PER_STEP", 2)
    )
    max_context_tokens: int = Field(
        default_factory=lambda: _env_int("MAX_CONTEXT_TOKENS", 6000)
    )
    timeout_fast_seconds: float = Field(
        default_factory=lambda: _env_float("TIMEOUT_FAST_SECONDS", 8.0)
    )
    timeout_rca_seconds: float = Field(
        default_factory=lambda: _env_float("TIMEOUT_RCA_SECONDS", 25.0)
    )
    timeout_subagent_seconds: float = Field(
        default_factory=lambda: _env_float("TIMEOUT_SUBAGENT_SECONDS", 8.0)
    )

    def resolve_path(self, path: Path) -> Path:
        if path.is_absolute():
            return path
        return self.project_root / path

    @property
    def resolved_warehouse_path(self) -> Path:
        return self.resolve_path(self.warehouse_db_path)

    @property
    def resolved_state_db_path(self) -> Path:
        return self.resolve_path(self.state_db_path)

    @property
    def resolved_handle_dir(self) -> Path:
        return self.resolve_path(self.result_handle_dir)

    @property
    def resolved_trace_dir(self) -> Path:
        return self.resolve_path(self.trace_log_dir)


def get_settings() -> Settings:
    """Create a Settings snapshot from current environment variables."""
    return Settings()
