"""Unified 7-Tool Controlled Executor Funnel shared by Agent Runtime & MCP Server."""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from wxpay_data_agent.config import Settings, get_settings
from wxpay_data_agent.harness.approval import ApprovalManager, compute_sql_sha256
from wxpay_data_agent.harness.cost_gate import CostGate
from wxpay_data_agent.harness.sanity_checker import check_result_sanity
from wxpay_data_agent.harness.sanitizer import sanitize_preview_rows
from wxpay_data_agent.harness.sql_guard import SqlGuard
from wxpay_data_agent.memory.memory_manager import MemoryManager
from wxpay_data_agent.memory.skill_loader import SkillLoader
from wxpay_data_agent.sandbox.python_runner import (
    SandboxUnavailableError,
    get_sandbox_runner,
)
from wxpay_data_agent.sandbox.warehouse import DuckDBWarehouseExecutor
from wxpay_data_agent.schemas.common import (
    GuardAction,
    IntentType,
    SqlExecutionStatus,
    UserRole,
)
from wxpay_data_agent.schemas.runtime import (
    AgentRun,
    StepCheckpoint,
    TraceSpan,
)
from wxpay_data_agent.schemas.tools import (
    InspectTableInput,
    InspectTableOutput,
    LoadSkillInput,
    LoadSkillOutput,
    QuerySemanticMetricInput,
    RecallMemoryInput,
    RecallMemoryOutput,
    RunAttributionSandboxInput,
    RunAttributionSandboxOutput,
    RunControlledSqlInput,
    RunControlledSqlOutput,
    SearchCatalogInput,
    SearchCatalogOutput,
    SpawnParallelSubagentsInput,
    SpawnParallelSubagentsOutput,
)
from wxpay_data_agent.semantic.compiler import SemanticCompiler
from wxpay_data_agent.semantic.loader import SemanticManager
from wxpay_data_agent.semantic.retriever import CatalogRetriever
from wxpay_data_agent.storage.sqlite_store import SqliteStateStore

_HANDLE_ID_RE = re.compile(r"^res_[a-f0-9]{12}$")

_TOOL_SPECS: list[tuple[str, str, type]] = [
    (
        "search_catalog",
        "轻量检索支付数仓表目录（50+ 表漏斗粗排，优先命中汇总宽表，返简介与血缘标签，不返全量字段）。",
        SearchCatalogInput,
    ),
    (
        "inspect_table_and_lineage",
        "渐进式按需查看单张表的字段定义、允许枚举白名单、官方指标公式、关联避坑与字段级血缘。",
        InspectTableInput,
    ),
    (
        "load_skill",
        "按需热加载排障 SOP 手册（例如 rca_success_rate / rca_refund_spike / metric_audit / merchant_isv_analysis）。",
        LoadSkillInput,
    ),
    (
        "recall_memory",
        "检索用户偏好记忆或历史成功排障经验记忆（EPISODIC / USER）。",
        RecallMemoryInput,
    ),
    (
        "query_semantic_metric",
        "优先用于 I1/I2 官方指标查询：经 Headless BI SemanticCompiler 确定性编译（自动选宽表、自动套官方公式防 USER_CANCELLED/1:N 坑点），并强制经 8 道 AST 护栏、RLS 与 DuckDB 沙箱执行。",
        QuerySemanticMetricInput,
    ),
    (
        "run_controlled_sql",
        "全系统唯一受控查数入口：强制经过 8 道 AST 硬护栏、RLS 注入、PII 自动脱敏、EXPLAIN 成本门禁、只读沙箱与业务常识校验。",
        RunControlledSqlInput,
    ),
    (
        "run_attribution_sandbox",
        "将 SQL 产出的 ResultHandle 只读挂载进隔离 Python 沙箱，运行确定性 Adtributor 或比率指标留一法拆解。",
        RunAttributionSandboxInput,
    ),
    (
        "spawn_parallel_subagents",
        "仅限 I3 多步归因主控调用：派生最多 3 条深度=1 的并行只读 Sub-Agent 沿血缘穿透下钻。",
        SpawnParallelSubagentsInput,
    ),
]


def get_openai_tool_schemas(
    intent: IntentType | None = None,
    is_subagent: bool = False,
) -> list[dict[str, Any]]:
    """Generate OpenAI function-calling schemas directly from Pydantic tool contracts."""
    schemas: list[dict[str, Any]] = []
    for name, desc, model_cls in _TOOL_SPECS:
        if name == "spawn_parallel_subagents":
            if is_subagent or (
                intent is not None and intent != IntentType.I3_ROOT_CAUSE_ANALYSIS
            ):
                continue
        if name == "run_attribution_sandbox" and is_subagent:
            # Subagents collect factual SQL slices and return handles to orchestrator
            continue
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": model_cls.model_json_schema(),
                },
            }
        )
    return schemas


@dataclass
class ToolExecutionContext:
    run_id: str
    session_id: str
    user_id: str
    user_role: UserRole
    intent: IntentType | None = None
    step_index: int = 0
    is_subagent: bool = False
    checkpoint_id: str | None = None
    approved_ticket_id: str | None = None
    messages_snapshot: list[dict[str, Any]] = field(default_factory=list)
    active_handles: list[str] = field(default_factory=list)
    verified_facts: list[str] = field(default_factory=list)
    subagent_handler: (
        Callable[
            [SpawnParallelSubagentsInput, "ToolExecutionContext"],
            Awaitable[SpawnParallelSubagentsOutput],
        ]
        | None
    ) = None


class ToolExecutor:
    """Single controlled entry point enforcing all guardrails across Runtime and MCP."""

    def __init__(
        self,
        settings: Settings | None = None,
        store: SqliteStateStore | None = None,
        semantic_manager: SemanticManager | None = None,
        warehouse: DuckDBWarehouseExecutor | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store or SqliteStateStore(self.settings.resolved_state_db_path)
        self.semantic_manager = semantic_manager or SemanticManager(
            self.settings.resolved_semantic_dir
        )
        self.semantic_compiler = SemanticCompiler(self.semantic_manager)
        self.retriever = CatalogRetriever(self.semantic_manager, settings=self.settings)
        self.skill_loader = SkillLoader(self.settings.resolved_skills_dir)
        self.memory_manager = MemoryManager(
            self.store, max_context_tokens=self.settings.max_context_tokens
        )
        self.sql_guard = SqlGuard(
            self.semantic_manager, default_limit=self.settings.sql_default_limit
        )
        self.warehouse = warehouse or DuckDBWarehouseExecutor(
            db_path=self.settings.resolved_warehouse_path,
            handle_dir=self.settings.resolved_handle_dir,
        )
        self.cost_gate = CostGate(
            self.warehouse,
            self.semantic_manager,
            default_threshold=self.settings.explain_approval_row_threshold,
        )
        self.approval_manager = ApprovalManager(
            self.store, ttl_seconds=self.settings.approval_ttl_seconds
        )

    def _record_span(
        self,
        ctx: ToolExecutionContext,
        component: str,
        tool_name: str,
        latency_ms: float,
        guard_action: GuardAction | None = None,
        lineage_tables: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.store.append_trace(
            TraceSpan(
                span_id=f"sp_{uuid.uuid4().hex[:12]}",
                run_id=ctx.run_id,
                step_index=ctx.step_index,
                component=component,
                tool_name=tool_name,
                latency_ms=round(latency_ms, 2),
                guard_action=guard_action,
                lineage_tables=lineage_tables or [],
                metadata=metadata or {},
            )
        )

    def _ensure_run_exists(self, ctx: ToolExecutionContext, query_hint: str = "") -> None:
        if self.store.get_run(ctx.run_id) is None:
            self.store.upsert_run(
                AgentRun(
                    run_id=ctx.run_id,
                    session_id=ctx.session_id,
                    user_id=ctx.user_id,
                    user_role=ctx.user_role,
                    query=query_hint or "tool_invocation",
                    intent=ctx.intent,
                )
            )

    # ---- Tool 1: search_catalog ----
    def search_catalog(
        self, inp: SearchCatalogInput, ctx: ToolExecutionContext
    ) -> SearchCatalogOutput:
        t0 = time.perf_counter()
        out = self.retriever.search_catalog(inp.query, top_k=inp.top_k)
        self._record_span(
            ctx,
            component="semantic_catalog",
            tool_name="search_catalog",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            metadata={
                "hits": [h.table_name for h in out.hits],
                "retrieval_mode": out.retrieval_mode,
                "rewritten_query": out.rewritten_query,
            },
        )
        return out

    # ---- Tool 2: inspect_table_and_lineage ----
    def inspect_table_and_lineage(
        self, inp: InspectTableInput, ctx: ToolExecutionContext
    ) -> InspectTableOutput:
        t0 = time.perf_counter()
        out = self.retriever.inspect_table(inp.table_name, ctx.user_role)
        # Attach column-level lineage hints when accessible
        if out.accessible:
            col_edges = [
                f"{e.target_table}.{e.target_column} <- {e.source_table}.{e.source_column}"
                for col in out.columns
                for e in self.semantic_manager.trace_column_lineage(
                    out.table_name, col["name"]
                )
            ]
            if col_edges:
                dedup_edges = list(dict.fromkeys(col_edges))[:8]
                out.warnings.append(
                    f"字段级血缘溯源: {'; '.join(dedup_edges)}"
                )
        self._record_span(
            ctx,
            component="semantic_catalog",
            tool_name="inspect_table_and_lineage",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            lineage_tables=[out.table_name, *out.upstream_parents],
            metadata={"accessible": out.accessible},
        )
        return out

    # ---- Tool 3: load_skill ----
    def load_skill(
        self, inp: LoadSkillInput, ctx: ToolExecutionContext
    ) -> LoadSkillOutput:
        t0 = time.perf_counter()
        out = self.skill_loader.load_skill(inp.skill_name, role=ctx.user_role)
        self._record_span(
            ctx,
            component="skill_loader",
            tool_name="load_skill",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            metadata={"skill_name": out.skill_name},
        )
        return out

    # ---- Tool 4: recall_memory ----
    def recall_memory(
        self, inp: RecallMemoryInput, ctx: ToolExecutionContext
    ) -> RecallMemoryOutput:
        t0 = time.perf_counter()
        owner_key = ctx.user_id if inp.scope.value == "user" else None
        out = self.memory_manager.recall(
            inp.query, scope=inp.scope, owner_key=owner_key, top_k=inp.top_k
        )
        self._record_span(
            ctx,
            component="memory",
            tool_name="recall_memory",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            metadata={"scope": inp.scope.value, "count": len(out.records)},
        )
        return out

    # ---- Tool 5B: query_semantic_metric (Headless BI -> run_controlled_sql) ----
    def query_semantic_metric(
        self, inp: QuerySemanticMetricInput, ctx: ToolExecutionContext
    ) -> RunControlledSqlOutput:
        t0 = time.perf_counter()
        try:
            compiled = self.semantic_compiler.compile_query(
                metrics=inp.metrics,
                dimensions=inp.dimensions,
                where_clauses=inp.where_clauses,
                role=ctx.user_role,
                order_by_metric=inp.order_by_metric,
                limit=inp.limit,
            )
        except (KeyError, ValueError) as exc:
            self._record_span(
                ctx,
                component="semantic_compiler",
                tool_name="query_semantic_metric",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                guard_action=GuardAction.BLOCKED_RBAC,
                metadata={"error": str(exc), "metrics": inp.metrics},
            )
            return RunControlledSqlOutput(
                status=SqlExecutionStatus.BLOCKED,
                guard_actions=[GuardAction.BLOCKED_RBAC],
                error_message=str(exc),
            )

        out = self.run_controlled_sql(
            RunControlledSqlInput(
                sql=compiled.sql,
                dialect="duckdb",
                purpose=inp.purpose or f"MQL:{','.join(compiled.metrics_used)}",
            ),
            ctx,
        )
        if compiled.warnings:
            out.sanity_warnings = list(dict.fromkeys([*compiled.warnings, *out.sanity_warnings]))
        return out

    # ---- Tool 5: run_controlled_sql (sole SQL funnel) ----
    def run_controlled_sql(
        self, inp: RunControlledSqlInput, ctx: ToolExecutionContext
    ) -> RunControlledSqlOutput:
        t0 = time.perf_counter()

        # Step 1: 8-rule deterministic AST Guardrail
        guard_res = self.sql_guard.validate_and_rewrite(
            inp.sql, ctx.user_role, dialect=inp.dialect
        )
        if not guard_res.allowed or not guard_res.rewritten_sql:
            first_action = (
                guard_res.actions[0]
                if guard_res.actions
                else GuardAction.BLOCKED_WRITE
            )
            self._record_span(
                ctx,
                component="sql_guard",
                tool_name="run_controlled_sql",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                guard_action=first_action,
                lineage_tables=guard_res.lineage_tables,
                metadata={"error": guard_res.error_message},
            )
            return RunControlledSqlOutput(
                status=SqlExecutionStatus.BLOCKED,
                guard_actions=guard_res.actions,
                lineage_tables=guard_res.lineage_tables,
                error_message=guard_res.error_message,
            )

        rewritten_sql = guard_res.rewritten_sql

        # Step 2: HITL Approval Verification or EXPLAIN+Span Cost Gate
        if ctx.approved_ticket_id:
            if not ctx.checkpoint_id:
                return RunControlledSqlOutput(
                    status=SqlExecutionStatus.BLOCKED,
                    guard_actions=[GuardAction.BLOCKED_RBAC],
                    rewritten_sql=rewritten_sql,
                    lineage_tables=guard_res.lineage_tables,
                    error_message="HITL resume requires matching checkpoint_id.",
                )
            verified = self.approval_manager.verify_and_consume_for_resume(
                ticket_id=ctx.approved_ticket_id,
                checkpoint_id=ctx.checkpoint_id,
                sql_text=rewritten_sql,
            )
            if not verified:
                return RunControlledSqlOutput(
                    status=SqlExecutionStatus.BLOCKED,
                    guard_actions=[GuardAction.BLOCKED_RBAC],
                    rewritten_sql=rewritten_sql,
                    lineage_tables=guard_res.lineage_tables,
                    error_message=(
                        f"HITL resume verification failed for ticket '{ctx.approved_ticket_id}': "
                        "ticket not approved, expired, already consumed, or SQL hash tampered."
                    ),
                )
            # Clear single-use ticket from context so subsequent queries still go through CostGate
            ctx.approved_ticket_id = None
        else:
            cost_res = self.cost_gate.evaluate(rewritten_sql, ctx.user_role)
            if cost_res.requires_approval:
                policy = self.semantic_manager.get_policy(ctx.user_role)
                if not policy.allow_hitl_approval:
                    self._record_span(
                        ctx,
                        component="cost_gate",
                        tool_name="run_controlled_sql",
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        guard_action=GuardAction.BLOCKED_RBAC,
                        lineage_tables=guard_res.lineage_tables,
                        metadata={"estimated_rows": cost_res.estimated_rows},
                    )
                    return RunControlledSqlOutput(
                        status=SqlExecutionStatus.BLOCKED,
                        guard_actions=[*guard_res.actions, GuardAction.BLOCKED_RBAC],
                        rewritten_sql=rewritten_sql,
                        lineage_tables=guard_res.lineage_tables,
                        estimated_rows=cost_res.estimated_rows,
                        error_message=f"High-cost query blocked for role '{ctx.user_role.value}': {cost_res.reason}",
                    )

                self._ensure_run_exists(ctx, query_hint=inp.purpose)
                cp_id = f"cp_{uuid.uuid4().hex[:12]}"
                sql_sha = compute_sql_sha256(rewritten_sql)
                self.store.save_checkpoint(
                    StepCheckpoint(
                        checkpoint_id=cp_id,
                        run_id=ctx.run_id,
                        step_index=ctx.step_index,
                        messages_json=ctx.messages_snapshot,
                        active_handles=list(ctx.active_handles),
                        pending_tool_call={
                            "name": "run_controlled_sql",
                            "arguments": {
                                "sql": rewritten_sql,
                                "dialect": "duckdb",
                                "purpose": inp.purpose,
                            },
                        },
                        pending_sql_sha256=sql_sha,
                        verified_facts=list(ctx.verified_facts),
                    )
                )
                ticket = self.approval_manager.request_approval(
                    run_id=ctx.run_id,
                    checkpoint_id=cp_id,
                    requester_id=ctx.user_id,
                    requester_role=ctx.user_role,
                    sql_text=rewritten_sql,
                    estimated_rows=cost_res.estimated_rows,
                    reason=cost_res.reason or "EXPLAIN scan threshold exceeded",
                )
                self._record_span(
                    ctx,
                    component="cost_gate",
                    tool_name="run_controlled_sql",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    guard_action=GuardAction.NEED_APPROVAL,
                    lineage_tables=guard_res.lineage_tables,
                    metadata={
                        "ticket_id": ticket.ticket_id,
                        "checkpoint_id": cp_id,
                        "estimated_rows": cost_res.estimated_rows,
                    },
                )
                return RunControlledSqlOutput(
                    status=SqlExecutionStatus.NEED_APPROVAL,
                    guard_actions=[*guard_res.actions, GuardAction.NEED_APPROVAL],
                    rewritten_sql=rewritten_sql,
                    lineage_tables=guard_res.lineage_tables,
                    approval_ticket_id=ticket.ticket_id,
                    estimated_rows=cost_res.estimated_rows,
                    error_message=cost_res.reason,
                )

        # Step 3: Read-only DuckDB sandbox execution -> ResultHandle
        try:
            handle = self.warehouse.execute_to_handle(
                sql=rewritten_sql,
                run_id=ctx.run_id,
                lineage_tables=guard_res.lineage_tables,
            )
        except Exception as exc:
            self._record_span(
                ctx,
                component="duckdb",
                tool_name="run_controlled_sql",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                guard_action=guard_res.actions[0] if guard_res.actions else None,
                lineage_tables=guard_res.lineage_tables,
                metadata={"execution_error": str(exc)},
            )
            return RunControlledSqlOutput(
                status=SqlExecutionStatus.ERROR,
                guard_actions=guard_res.actions,
                rewritten_sql=rewritten_sql,
                lineage_tables=guard_res.lineage_tables,
                error_message=f"DuckDB execution error: {exc}",
            )

        # Step 4: Business sanity check + indirect prompt-injection sanitization
        if handle.handle_id not in ctx.active_handles:
            ctx.active_handles.append(handle.handle_id)

        sanity_warnings = check_result_sanity(handle)
        safe_preview = sanitize_preview_rows(handle.preview_rows, source="duckdb")

        self._record_span(
            ctx,
            component="duckdb",
            tool_name="run_controlled_sql",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            guard_action=guard_res.actions[0] if guard_res.actions else GuardAction.ALLOW,
            lineage_tables=guard_res.lineage_tables,
            metadata={
                "handle_id": handle.handle_id,
                "row_count": handle.row_count,
                "sanity_warnings": sanity_warnings,
            },
        )
        return RunControlledSqlOutput(
            status=SqlExecutionStatus.OK,
            guard_actions=guard_res.actions,
            rewritten_sql=rewritten_sql,
            handle_id=handle.handle_id,
            row_count=handle.row_count,
            columns=handle.columns,
            preview_rows=safe_preview,
            lineage_tables=guard_res.lineage_tables,
            sanity_warnings=sanity_warnings,
        )

    # ---- Tool 6: run_attribution_sandbox ----
    def run_attribution_sandbox(
        self, inp: RunAttributionSandboxInput, ctx: ToolExecutionContext
    ) -> RunAttributionSandboxOutput:
        t0 = time.perf_counter()
        if not _HANDLE_ID_RE.match(inp.handle_id):
            return RunAttributionSandboxOutput(
                status="ERROR",
                metric_type=inp.metric_type,
                total_delta=0.0,
                sandbox_mode_used=self.settings.sandbox_mode,
                error_message=f"Invalid handle_id format '{inp.handle_id}'",
            )

        parquet_path = (
            self.warehouse.handle_dir / f"{inp.handle_id}.parquet"
        ).resolve()
        if not parquet_path.exists():
            return RunAttributionSandboxOutput(
                status="ERROR",
                metric_type=inp.metric_type,
                total_delta=0.0,
                sandbox_mode_used=self.settings.sandbox_mode,
                error_message=f"ResultHandle '{inp.handle_id}' parquet not found or expired.",
            )

        runner = get_sandbox_runner(self.settings.sandbox_mode)
        try:
            out = runner.run(inp, parquet_path=parquet_path)
        except SandboxUnavailableError:
            raise
        except Exception as exc:
            out = RunAttributionSandboxOutput(
                status="ERROR",
                metric_type=inp.metric_type,
                total_delta=0.0,
                sandbox_mode_used=self.settings.sandbox_mode,
                error_message=str(exc),
            )

        self._record_span(
            ctx,
            component="attribution_sandbox",
            tool_name="run_attribution_sandbox",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            metadata={
                "handle_id": inp.handle_id,
                "metric_type": inp.metric_type.value,
                "status": out.status,
                "sandbox_mode": out.sandbox_mode_used,
            },
        )
        return out

    # ---- Tool 7: spawn_parallel_subagents (I3 orchestrator only, depth=1) ----
    async def spawn_parallel_subagents(
        self, inp: SpawnParallelSubagentsInput, ctx: ToolExecutionContext
    ) -> SpawnParallelSubagentsOutput:
        if ctx.is_subagent:
            raise PermissionError(
                "Depth limit = 1 violated: Sub-Agent cannot spawn nested subagents."
            )
        if ctx.intent is not None and ctx.intent != IntentType.I3_ROOT_CAUSE_ANALYSIS:
            raise PermissionError(
                f"spawn_parallel_subagents is restricted to I3 RCA flow, got intent={ctx.intent.value}"
            )
        if ctx.subagent_handler is None:
            raise RuntimeError(
                "subagent_handler is not wired on ToolExecutionContext (wired by Phase 5 Runtime)."
            )
        t0 = time.perf_counter()
        out = await ctx.subagent_handler(inp, ctx)
        self._record_span(
            ctx,
            component="subagent",
            tool_name="spawn_parallel_subagents",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            metadata={
                "branch_count": len(out.branches),
                "partial_degraded": out.partial_degraded,
            },
        )
        return out

    # ---- Unified Dispatcher ----
    async def dispatch(
        self, tool_name: str, arguments: dict[str, Any], ctx: ToolExecutionContext
    ) -> dict[str, Any]:
        if tool_name == "search_catalog":
            out = await asyncio.to_thread(
                self.search_catalog, SearchCatalogInput(**arguments), ctx
            )
            return out.model_dump(mode="json")
        if tool_name == "inspect_table_and_lineage":
            out = await asyncio.to_thread(
                self.inspect_table_and_lineage, InspectTableInput(**arguments), ctx
            )
            return out.model_dump(mode="json")
        if tool_name == "load_skill":
            out = await asyncio.to_thread(
                self.load_skill, LoadSkillInput(**arguments), ctx
            )
            return out.model_dump(mode="json")
        if tool_name == "recall_memory":
            out = await asyncio.to_thread(
                self.recall_memory, RecallMemoryInput(**arguments), ctx
            )
            return out.model_dump(mode="json")
        if tool_name == "query_semantic_metric":
            out = await asyncio.to_thread(
                self.query_semantic_metric, QuerySemanticMetricInput(**arguments), ctx
            )
            return out.model_dump(mode="json")
        if tool_name == "run_controlled_sql":
            out = await asyncio.to_thread(
                self.run_controlled_sql, RunControlledSqlInput(**arguments), ctx
            )
            return out.model_dump(mode="json")
        if tool_name == "run_attribution_sandbox":
            out = await asyncio.to_thread(
                self.run_attribution_sandbox,
                RunAttributionSandboxInput(**arguments),
                ctx,
            )
            return out.model_dump(mode="json")
        if tool_name == "spawn_parallel_subagents":
            out = await self.spawn_parallel_subagents(
                SpawnParallelSubagentsInput(**arguments), ctx
            )
            return out.model_dump(mode="json")
        raise ValueError(f"Unknown controlled tool: '{tool_name}'")
