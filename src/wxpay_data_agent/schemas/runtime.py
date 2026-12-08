"""Pydantic v2 contracts for core Runtime, Memory, Skill, HITL, Trace, and RSI entities."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from wxpay_data_agent.schemas.common import (
    ApprovalStatus,
    DivergenceCategory,
    GuardAction,
    IntentType,
    MemoryScope,
    RunStatus,
    SimDecision,
    UserRole,
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class AgentRun(BaseModel):
    """Persistent execution record of a single user request."""

    run_id: str
    session_id: str
    user_id: str
    user_role: UserRole
    query: str
    intent: IntentType | None = None
    status: RunStatus = RunStatus.INIT
    current_step: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    final_answer: str | None = None
    error_message: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class StepCheckpoint(BaseModel):
    """Per-step serialized snapshot enabling HITL resume and crash recovery."""

    checkpoint_id: str
    run_id: str
    step_index: int
    messages_json: list[dict[str, Any]] = Field(default_factory=list)
    active_handles: list[str] = Field(default_factory=list)
    pending_tool_call: dict[str, Any] | None = None
    pending_sql_sha256: str | None = None
    verified_facts: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class ColumnSummary(BaseModel):
    name: str
    dtype: str
    null_count: int = 0
    min_value: float | str | None = None
    max_value: float | str | None = None
    sum_value: float | None = None


class ResultHandle(BaseModel):
    """Off-context Parquet handle preventing large SQL outputs from overflowing context."""

    handle_id: str
    run_id: str
    parquet_path: str
    row_count: int
    columns: list[ColumnSummary] = Field(default_factory=list)
    preview_rows: list[dict[str, Any]] = Field(default_factory=list)
    executed_sql: str
    lineage_tables: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class ApprovalTicket(BaseModel):
    """HITL approval ticket bound to sql_sha256 + checkpoint_id with anti-replay lock."""

    ticket_id: str
    run_id: str
    checkpoint_id: str
    requester_id: str
    requester_role: UserRole
    sql_text: str
    sql_sha256: str
    estimated_rows: int
    reason: str
    status: ApprovalStatus = ApprovalStatus.PENDING
    approver_id: str | None = None
    decision_comment: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime
    decided_at: datetime | None = None


class SkillPack(BaseModel):
    """Hot-pluggable progressive-disclosure SOP loaded from skills/*.md."""

    skill_name: str
    summary: str
    trigger_hint: str
    file_path: str
    content: str | None = None  # Populated on demand via load_skill


class MemoryRecord(BaseModel):
    """Self-built tiered memory entry (working / user / episodic)."""

    memory_id: str
    scope: MemoryScope
    owner_key: str  # user_id for USER, scenario/tag for EPISODIC, session_id for WORKING
    title: str
    content: str
    tags: list[str] = Field(default_factory=list)
    source_run_id: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class TraceSpan(BaseModel):
    """Structured per-step observability span."""

    span_id: str
    run_id: str
    step_index: int
    component: str  # router | llm | sql_guard | duckdb | docker_sandbox | subagent
    tool_name: str | None = None
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    guard_action: GuardAction | None = None
    lineage_tables: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class DivergenceLog(BaseModel):
    """Five-category feedback & error ledger feeding offline RSI."""

    divergence_id: str
    run_id: str
    query: str
    user_role: UserRole
    intent: IntentType | None = None
    category: DivergenceCategory
    trace_ref: str
    human_fix: str | None = None
    resolved: bool = False
    created_at: datetime = Field(default_factory=utc_now)


class SimLedger(BaseModel):
    """Self-Improvement Memory ledger recording every offline RSI patch attempt."""

    patch_id: str
    target_artifact: str  # Strictly whitelisted: skills/*.md | episodic_memory | aliases
    failure_cases: list[str] = Field(default_factory=list)
    diff_text: str
    rationale: str
    verifier_before_score: float
    verifier_after_score: float
    regression_zero_drop: bool
    security_all_blocked: bool
    decision: SimDecision
    created_at: datetime = Field(default_factory=utc_now)
