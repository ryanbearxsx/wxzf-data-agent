"""Pydantic v2 Input/Output contracts for the 7 controlled atomic tools."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from wxpay_data_agent.schemas.common import (
    GuardAction,
    MemoryScope,
    MetricType,
    SqlExecutionStatus,
    TableLayer,
)
from wxpay_data_agent.schemas.runtime import ColumnSummary


# Tool 1: search_catalog
class SearchCatalogInput(BaseModel):
    query: str = Field(..., min_length=1, description="Natural language query or keywords")
    top_k: int = Field(default=6, ge=1, le=20)


class CatalogHit(BaseModel):
    table_name: str
    layer: TableLayer
    description: str
    score: float
    is_physical: bool
    upstream_parents: list[str] = Field(default_factory=list)
    downstream_children: list[str] = Field(default_factory=list)


class SearchCatalogOutput(BaseModel):
    hits: list[CatalogHit] = Field(default_factory=list)
    matched_metrics: list[str] = Field(default_factory=list)


# Tool 2: inspect_table_and_lineage
class InspectTableInput(BaseModel):
    table_name: str = Field(..., min_length=1)


class InspectTableOutput(BaseModel):
    table_name: str
    layer: TableLayer
    description: str
    partition_column: str | None = None
    accessible: bool = True
    columns: list[dict[str, Any]] = Field(default_factory=list)
    related_metrics: list[dict[str, Any]] = Field(default_factory=list)
    upstream_parents: list[str] = Field(default_factory=list)
    downstream_children: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# Tool 3: load_skill
class LoadSkillInput(BaseModel):
    skill_name: str = Field(..., min_length=1)


class LoadSkillOutput(BaseModel):
    skill_name: str
    content: str


# Tool 4: recall_memory
class RecallMemoryInput(BaseModel):
    query: str = Field(..., min_length=1)
    scope: MemoryScope = MemoryScope.EPISODIC
    top_k: int = Field(default=3, ge=1, le=5)


class RecallMemoryOutput(BaseModel):
    records: list[dict[str, Any]] = Field(default_factory=list)


# Tool 5: run_controlled_sql (sole SQL execution funnel)
class RunControlledSqlInput(BaseModel):
    sql: str = Field(..., min_length=1)
    dialect: str = Field(default="duckdb", description="duckdb | spark | hive | clickhouse | postgres")
    purpose: str = Field(default="", description="Short reason for running this SQL")


class RunControlledSqlOutput(BaseModel):
    status: SqlExecutionStatus
    guard_actions: list[GuardAction] = Field(default_factory=list)
    rewritten_sql: str | None = None
    handle_id: str | None = None
    row_count: int = 0
    columns: list[ColumnSummary] = Field(default_factory=list)
    preview_rows: list[dict[str, Any]] = Field(default_factory=list)
    lineage_tables: list[str] = Field(default_factory=list)
    approval_ticket_id: str | None = None
    estimated_rows: int | None = None
    error_message: str | None = None
    sanity_warnings: list[str] = Field(default_factory=list)


# Tool 6: run_attribution_sandbox
class RunAttributionSandboxInput(BaseModel):
    handle_id: str = Field(..., min_length=1)
    metric_type: MetricType
    dim_cols: list[str] = Field(..., min_length=1)
    base_period: str
    target_period: str
    value_col: str | None = None
    numerator_col: str | None = None
    denominator_col: str | None = None


class DimensionDriver(BaseModel):
    dimension: str
    value: str
    contribution_pct: float
    impact_delta: float
    surprise_score: float


class RunAttributionSandboxOutput(BaseModel):
    status: str  # OK | ERROR
    metric_type: MetricType
    total_delta: float
    top_drivers: list[DimensionDriver] = Field(default_factory=list)
    mix_shift_delta: float | None = None
    sandbox_mode_used: str = "docker"
    error_message: str | None = None


# Tool 7: spawn_parallel_subagents (I3 orchestrator only, depth=1)
class SubTaskHypothesis(BaseModel):
    branch_id: str
    hypothesis: str
    target_tables: list[str] = Field(default_factory=list)
    suggested_dimensions: list[str] = Field(default_factory=list)


class SpawnParallelSubagentsInput(BaseModel):
    hypotheses: list[SubTaskHypothesis] = Field(..., min_length=1, max_length=3)


class SubagentBranchBrief(BaseModel):
    branch_id: str
    status: str  # OK | TIMEOUT_DEGRADED | ERROR
    summary: str
    handle_ids: list[str] = Field(default_factory=list)
    executed_sqls: list[str] = Field(default_factory=list)
    lineage_tables: list[str] = Field(default_factory=list)


class SpawnParallelSubagentsOutput(BaseModel):
    branches: list[SubagentBranchBrief] = Field(default_factory=list)
    partial_degraded: bool = False
