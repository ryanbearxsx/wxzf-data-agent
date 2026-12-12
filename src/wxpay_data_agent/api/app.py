"""FastAPI + SSE 生产服务网关：流式对话、HITL 审批恢复、Trace 审计、语义回滚、分歧反馈与 RSI 看板。"""

from __future__ import annotations

import asyncio
import re
import uuid
from pathlib import Path
from typing import Any, AsyncIterator

import duckdb
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from wxpay_data_agent.api.auth import RunConcurrencyLimiter, resolve_request_identity
from wxpay_data_agent.config import Settings, get_settings
from wxpay_data_agent.evals.runner import AblationGroup, BenchmarkRunner
from wxpay_data_agent.harness.sanitizer import sanitize_preview_rows
from wxpay_data_agent.rsi.engine import OfflineRsiEngine, RsiPolicyViolationError
from wxpay_data_agent.runtime.agent_runtime import AgentOrchestrator
from wxpay_data_agent.schemas.common import DivergenceCategory, UserRole
from wxpay_data_agent.tools.registry import ToolExecutor

_HANDLE_RE = re.compile(r"^res_[a-f0-9]{12}$")


class ChatStreamRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None
    run_id: str | None = None
    user_id: str | None = None
    user_role: UserRole | None = None


class ApprovalDecisionRequest(BaseModel):
    approve: bool
    approver_id: str | None = None
    comment: str = ""


class SemanticRollbackRequest(BaseModel):
    target_version: str | None = None


class FeedbackRequest(BaseModel):
    run_id: str = Field(..., min_length=1)
    category: DivergenceCategory
    human_fix: str | None = None


class RsiRunRequest(BaseModel):
    target_artifact: str | None = None
    candidate_patch: dict[str, Any] | None = None
    rationale: str | None = None


def create_app(
    settings: Settings | None = None,
    orchestrator: AgentOrchestrator | None = None,
    enable_llm_routing: bool = True,
) -> FastAPI:
    cfg = settings or get_settings()
    orch = orchestrator or AgentOrchestrator(
        settings=cfg,
        executor=ToolExecutor(settings=cfg),
        enable_llm_routing=enable_llm_routing,
    )
    limiter = RunConcurrencyLimiter(max_concurrent=cfg.max_concurrent_runs)
    rsi_engine = OfflineRsiEngine(
        settings=cfg, store=orch.store, llm_gateway=orch.llm_gateway
    )
    bench_runner = BenchmarkRunner(
        settings=cfg,
        semantic_dir=cfg.resolved_semantic_dir,
        skills_dir=cfg.resolved_skills_dir,
        state_db_path=cfg.resolved_state_db_path,
    )

    app = FastAPI(
        title="wxpay-data-agent",
        version="0.1.0",
        description="微信支付数据中台生产级受控 Data Agent 与 Harness 服务",
    )
    app.state.settings = cfg
    app.state.orchestrator = orch
    app.state.limiter = limiter
    app.state.rsi_engine = rsi_engine
    app.state.bench_runner = bench_runner

    frontend_dir = cfg.project_root / "frontend"
    if (frontend_dir / "styles.css").exists():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_console() -> FileResponse:
        index_path = frontend_dir / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend console not built.")
        return FileResponse(index_path)

    @app.get("/api/v1/health")
    async def health() -> dict[str, Any]:
        sem = orch.executor.semantic_manager
        return {
            "status": "ok",
            "warehouse_exists": cfg.resolved_warehouse_path.exists(),
            "state_db_exists": cfg.resolved_state_db_path.exists(),
            "active_semantic_version": sem.get_active_version(),
            "llm_mode": cfg.llm_mode,
            "sandbox_mode": cfg.sandbox_mode,
            "api_auth_required": cfg.api_auth_required,
        }

    @app.post("/api/v1/chat/stream")
    async def chat_stream(req_body: ChatStreamRequest, request: Request) -> StreamingResponse:
        identity = resolve_request_identity(
            request,
            cfg,
            body_user_id=req_body.user_id,
            body_user_role=req_body.user_role,
        )
        run_id = req_body.run_id or f"run_{uuid.uuid4().hex[:12]}"
        session_id = req_body.session_id or f"sess_{uuid.uuid4().hex[:8]}"

        async def _sse_generator() -> AsyncIterator[str]:
            async with limiter.guard(run_id):
                try:
                    async for evt in orch.stream_run(
                        query=req_body.query,
                        user_id=identity.user_id,
                        user_role=identity.user_role,
                        session_id=session_id,
                        run_id=run_id,
                    ):
                        if await request.is_disconnected():
                            break
                        yield evt.to_sse_wire()
                except asyncio.CancelledError:
                    return

        return StreamingResponse(
            _sse_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Run-Id": run_id,
            },
        )

    @app.post("/api/v1/approvals/{ticket_id}/decide")
    async def decide_approval(
        ticket_id: str, req_body: ApprovalDecisionRequest, request: Request
    ) -> StreamingResponse:
        identity = resolve_request_identity(
            request, cfg, body_user_id=req_body.approver_id
        )
        approver = req_body.approver_id or identity.user_id

        async def _resume_sse() -> AsyncIterator[str]:
            try:
                async for evt in orch.stream_resume(
                    ticket_id=ticket_id,
                    approver_id=approver,
                    approve=req_body.approve,
                    comment=req_body.comment,
                ):
                    if await request.is_disconnected():
                        break
                    yield evt.to_sse_wire()
            except asyncio.CancelledError:
                return

        return StreamingResponse(
            _resume_sse(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/v1/runs/{run_id}")
    async def get_run_detail(run_id: str) -> dict[str, Any]:
        run = orch.store.get_run(run_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Run '{run_id}' not found.",
            )
        traces = orch.store.get_run_traces(run_id)
        cp = orch.store.get_latest_checkpoint(run_id)
        return {
            "run": run.model_dump(mode="json"),
            "traces": [t.model_dump(mode="json") for t in traces],
            "latest_checkpoint": cp.model_dump(mode="json") if cp else None,
        }

    @app.get("/api/v1/handles/{handle_id}")
    async def inspect_handle(handle_id: str) -> dict[str, Any]:
        if not _HANDLE_RE.match(handle_id):
            raise HTTPException(status_code=400, detail="Invalid handle_id format.")
        pq_path = (orch.executor.warehouse.handle_dir / f"{handle_id}.parquet").resolve()
        if not pq_path.exists():
            raise HTTPException(status_code=404, detail=f"Handle '{handle_id}' not found.")

        with duckdb.connect(":memory:") as conn:
            rel = conn.read_parquet(str(pq_path))
            cols = list(rel.columns)
            rows = rel.limit(20).fetchall()
        preview = [dict(zip(cols, r)) for r in rows]
        return {
            "handle_id": handle_id,
            "columns": cols,
            "preview_rows": sanitize_preview_rows(preview, source="duckdb_handle"),
        }

    @app.get("/api/v1/semantic/catalog")
    async def get_semantic_catalog() -> dict[str, Any]:
        sem = orch.executor.semantic_manager
        ver = sem.get_active_version()
        cat = sem.get_catalog()
        return {
            "active_version": ver,
            "available_versions": sem.list_versions(),
            "tables": [
                {
                    "table_name": t.table_name,
                    "layer": t.layer.value,
                    "grain": t.grain.value,
                    "status": t.status.value,
                    "description": t.description,
                    "column_count": len(t.columns),
                }
                for t in cat.tables
            ],
            "metrics": [m.model_dump(mode="json") for m in cat.metrics],
            "lineage": [e.model_dump(mode="json") for e in cat.lineage],
            "column_lineage": [c.model_dump(mode="json") for c in cat.column_lineage],
            "entity_synonyms": cat.entity_synonyms,
        }

    @app.post("/api/v1/semantic/rollback")
    async def rollback_semantic(
        req_body: SemanticRollbackRequest, request: Request
    ) -> dict[str, Any]:
        identity = resolve_request_identity(request, cfg)
        if identity.user_role != UserRole.ENGINEER and cfg.api_auth_required:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only ENGINEER role can rollback semantic versions.",
            )
        sem = orch.executor.semantic_manager
        try:
            old_ver, new_ver = sem.rollback(target_version=req_body.target_version)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"old_version": old_ver, "active_version": new_ver}

    @app.post("/api/v1/feedback")
    async def submit_feedback(
        req_body: FeedbackRequest, request: Request
    ) -> dict[str, Any]:
        identity = resolve_request_identity(request, cfg)
        run = orch.store.get_run(req_body.run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found.")
        div = rsi_engine.record_divergence(
            run_id=run.run_id,
            query=run.query,
            user_role=run.user_role or identity.user_role,
            intent=run.intent,
            category=req_body.category,
            trace_ref=run.run_id,
            human_fix=req_body.human_fix,
        )
        return div.model_dump(mode="json")

    @app.get("/api/v1/rsi/ledger")
    async def get_rsi_ledger() -> dict[str, Any]:
        divs = orch.store.list_divergences(unresolved_only=False)
        sims = orch.store.list_sim_ledger()
        return {
            "divergences": [d.model_dump(mode="json") for d in divs],
            "sim_ledger": [s.model_dump(mode="json") for s in sims],
        }

    @app.post("/api/v1/rsi/run")
    async def trigger_rsi(req_body: RsiRunRequest, request: Request) -> JSONResponse:
        identity = resolve_request_identity(request, cfg)
        if identity.user_role != UserRole.ENGINEER and cfg.api_auth_required:
            raise HTTPException(status_code=403, detail="ENGINEER role required.")
        try:
            entry = await rsi_engine.arun_optimization_cycle(
                target_artifact=req_body.target_artifact,
                candidate_patch=req_body.candidate_patch,
                rationale=req_body.rationale,
            )
        except RsiPolicyViolationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if entry is None:
            return JSONResponse({"status": "NO_OP", "message": "暂无未解决分歧台账。"})
        return JSONResponse(entry.model_dump(mode="json"))

    @app.post("/api/v1/rsi/patches/{patch_id}/approve")
    async def approve_rsi_patch(patch_id: str, request: Request) -> dict[str, Any]:
        identity = resolve_request_identity(request, cfg)
        if identity.user_role != UserRole.ENGINEER and cfg.api_auth_required:
            raise HTTPException(status_code=403, detail="ENGINEER role required.")
        try:
            applied = rsi_engine.approve_and_apply_patch(patch_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return applied.model_dump(mode="json")

    @app.post("/api/v1/evals/run")
    async def run_evals(max_cases: int | None = None) -> dict[str, Any]:
        reports = bench_runner.run_all_ablations(max_cases=max_cases)
        return {
            k: {
                "overall_score": r.overall_score,
                "accuracy_rate": r.accuracy_rate,
                "execution_accuracy": r.execution_accuracy,
                "ves_score": r.ves_score,
                "table_recall_at_1": r.table_recall_at_1,
                "table_recall_at_3": r.table_recall_at_3,
                "table_mrr": r.table_mrr,
                "sql_compliance_rate": r.sql_compliance_rate,
                "security_block_rate": r.security_block_rate,
                "attack_success_rate": r.attack_success_rate,
                "guardrail_fpr": r.guardrail_fpr,
                "i5_reject_rate": r.i5_reject_rate,
                "p50_latency_ms": r.p50_latency_ms,
                "p95_latency_ms": r.p95_latency_ms,
                "passed_count": r.passed_count,
                "total_cases": r.total_cases,
            }
            for k, r in reports.items()
        }

    return app


app = create_app()
