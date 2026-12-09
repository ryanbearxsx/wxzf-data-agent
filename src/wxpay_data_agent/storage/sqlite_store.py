"""SQLite 状态存储层：持久化 AgentRun、每步快照、HITL 防重放审批单、三层记忆、Trace 与 RSI 账本。"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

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
from wxpay_data_agent.schemas.runtime import (
    AgentRun,
    ApprovalTicket,
    DivergenceLog,
    MemoryRecord,
    SimLedger,
    StepCheckpoint,
    TraceSpan,
)


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def _parse_dt(raw: str | None) -> datetime | None:
    if raw is None:
        return None
    return datetime.fromisoformat(raw)


class SqliteStateStore:
    """线程安全的 WAL 模式 SQLite 存储：支撑 Runtime 状态、HITL 乐观锁、记忆与 RSI 进化账本。"""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_runs (
                    run_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    user_role TEXT NOT NULL,
                    query TEXT NOT NULL,
                    intent TEXT,
                    status TEXT NOT NULL,
                    current_step INTEGER NOT NULL DEFAULT 0,
                    total_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    total_completion_tokens INTEGER NOT NULL DEFAULT 0,
                    final_answer TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS step_checkpoints (
                    checkpoint_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    step_index INTEGER NOT NULL,
                    messages_json TEXT NOT NULL,
                    active_handles_json TEXT NOT NULL,
                    pending_tool_call_json TEXT,
                    pending_sql_sha256 TEXT,
                    verified_facts_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES agent_runs(run_id)
                );
                CREATE INDEX IF NOT EXISTS idx_checkpoints_run
                    ON step_checkpoints(run_id, step_index);

                CREATE TABLE IF NOT EXISTS approval_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    requester_id TEXT NOT NULL,
                    requester_role TEXT NOT NULL,
                    sql_text TEXT NOT NULL,
                    sql_sha256 TEXT NOT NULL,
                    estimated_rows INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL,
                    approver_id TEXT,
                    decision_comment TEXT,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    decided_at TEXT,
                    consumed_at TEXT,
                    FOREIGN KEY (run_id) REFERENCES agent_runs(run_id),
                    FOREIGN KEY (checkpoint_id) REFERENCES step_checkpoints(checkpoint_id)
                );
                CREATE INDEX IF NOT EXISTS idx_approvals_run
                    ON approval_tickets(run_id, status);

                CREATE TABLE IF NOT EXISTS memory_records (
                    memory_id TEXT PRIMARY KEY,
                    scope TEXT NOT NULL,
                    owner_key TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    source_run_id TEXT,
                    verified INTEGER NOT NULL DEFAULT 0,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    last_used_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memory_scope_owner
                    ON memory_records(scope, owner_key);

                CREATE TABLE IF NOT EXISTS trace_spans (
                    span_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    step_index INTEGER NOT NULL,
                    component TEXT NOT NULL,
                    tool_name TEXT,
                    latency_ms REAL NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    guard_action TEXT,
                    lineage_tables_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_trace_run
                    ON trace_spans(run_id, step_index);

                CREATE TABLE IF NOT EXISTS divergence_logs (
                    divergence_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    query TEXT NOT NULL,
                    user_role TEXT NOT NULL,
                    intent TEXT,
                    category TEXT NOT NULL,
                    trace_ref TEXT NOT NULL,
                    human_fix TEXT,
                    resolved INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sim_ledger (
                    patch_id TEXT PRIMARY KEY,
                    target_artifact TEXT NOT NULL,
                    failure_cases_json TEXT NOT NULL,
                    diff_text TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    verifier_before_score REAL NOT NULL,
                    verifier_after_score REAL NOT NULL,
                    regression_zero_drop INTEGER NOT NULL,
                    security_all_blocked INTEGER NOT NULL,
                    decision TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            # 兼容迁移已有旧库：确保 memory_records 治理列完整
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(memory_records)").fetchall()
            }
            if "verified" not in existing_cols:
                conn.execute(
                    "ALTER TABLE memory_records ADD COLUMN verified INTEGER NOT NULL DEFAULT 0"
                )
            if "hit_count" not in existing_cols:
                conn.execute(
                    "ALTER TABLE memory_records ADD COLUMN hit_count INTEGER NOT NULL DEFAULT 0"
                )
            if "last_used_at" not in existing_cols:
                conn.execute(
                    "ALTER TABLE memory_records ADD COLUMN last_used_at TEXT"
                )

    # ---- 会话运行实例（AgentRun）----
    def upsert_run(self, run: AgentRun) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_runs (
                    run_id, session_id, user_id, user_role, query, intent, status,
                    current_step, total_prompt_tokens, total_completion_tokens,
                    final_answer, error_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    intent=excluded.intent,
                    status=excluded.status,
                    current_step=excluded.current_step,
                    total_prompt_tokens=excluded.total_prompt_tokens,
                    total_completion_tokens=excluded.total_completion_tokens,
                    final_answer=excluded.final_answer,
                    error_message=excluded.error_message,
                    updated_at=excluded.updated_at
                """,
                (
                    run.run_id,
                    run.session_id,
                    run.user_id,
                    run.user_role.value,
                    run.query,
                    run.intent.value if run.intent else None,
                    run.status.value,
                    run.current_step,
                    run.total_prompt_tokens,
                    run.total_completion_tokens,
                    run.final_answer,
                    run.error_message,
                    _iso(run.created_at),
                    _iso(run.updated_at),
                ),
            )

    def get_run(self, run_id: str) -> AgentRun | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM agent_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if not row:
            return None
        return AgentRun(
            run_id=row["run_id"],
            session_id=row["session_id"],
            user_id=row["user_id"],
            user_role=UserRole(row["user_role"]),
            query=row["query"],
            intent=IntentType(row["intent"]) if row["intent"] else None,
            status=RunStatus(row["status"]),
            current_step=row["current_step"],
            total_prompt_tokens=row["total_prompt_tokens"],
            total_completion_tokens=row["total_completion_tokens"],
            final_answer=row["final_answer"],
            error_message=row["error_message"],
            created_at=_parse_dt(row["created_at"]),
            updated_at=_parse_dt(row["updated_at"]),
        )

    # ---- 每步状态快照（StepCheckpoint）----
    def save_checkpoint(self, cp: StepCheckpoint) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO step_checkpoints (
                    checkpoint_id, run_id, step_index, messages_json,
                    active_handles_json, pending_tool_call_json,
                    pending_sql_sha256, verified_facts_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cp.checkpoint_id,
                    cp.run_id,
                    cp.step_index,
                    json.dumps(cp.messages_json, ensure_ascii=False),
                    json.dumps(cp.active_handles, ensure_ascii=False),
                    json.dumps(cp.pending_tool_call, ensure_ascii=False)
                    if cp.pending_tool_call is not None
                    else None,
                    cp.pending_sql_sha256,
                    json.dumps(cp.verified_facts, ensure_ascii=False),
                    _iso(cp.created_at),
                ),
            )

    def get_checkpoint(self, checkpoint_id: str) -> StepCheckpoint | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM step_checkpoints WHERE checkpoint_id = ?",
                (checkpoint_id,),
            ).fetchone()
        return self._row_to_checkpoint(row) if row else None

    def get_latest_checkpoint(self, run_id: str) -> StepCheckpoint | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM step_checkpoints
                WHERE run_id = ?
                ORDER BY step_index DESC, created_at DESC
                LIMIT 1
                """,
                (run_id,),
            ).fetchone()
        return self._row_to_checkpoint(row) if row else None

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> StepCheckpoint:
        return StepCheckpoint(
            checkpoint_id=row["checkpoint_id"],
            run_id=row["run_id"],
            step_index=row["step_index"],
            messages_json=json.loads(row["messages_json"]),
            active_handles=json.loads(row["active_handles_json"]),
            pending_tool_call=json.loads(row["pending_tool_call_json"])
            if row["pending_tool_call_json"]
            else None,
            pending_sql_sha256=row["pending_sql_sha256"],
            verified_facts=json.loads(row["verified_facts_json"]),
            created_at=_parse_dt(row["created_at"]),
        )

    # ---- HITL 人工审批单（乐观锁 + SQL SHA-256 防重放）----
    def create_approval_ticket(self, ticket: ApprovalTicket) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO approval_tickets (
                    ticket_id, run_id, checkpoint_id, requester_id, requester_role,
                    sql_text, sql_sha256, estimated_rows, reason, status,
                    approver_id, decision_comment, created_at, expires_at, decided_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket.ticket_id,
                    ticket.run_id,
                    ticket.checkpoint_id,
                    ticket.requester_id,
                    ticket.requester_role.value,
                    ticket.sql_text,
                    ticket.sql_sha256,
                    ticket.estimated_rows,
                    ticket.reason,
                    ticket.status.value,
                    ticket.approver_id,
                    ticket.decision_comment,
                    _iso(ticket.created_at),
                    _iso(ticket.expires_at),
                    _iso(ticket.decided_at),
                ),
            )

    def get_approval_ticket(self, ticket_id: str) -> ApprovalTicket | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM approval_tickets WHERE ticket_id = ?", (ticket_id,)
            ).fetchone()
        if not row:
            return None
        return ApprovalTicket(
            ticket_id=row["ticket_id"],
            run_id=row["run_id"],
            checkpoint_id=row["checkpoint_id"],
            requester_id=row["requester_id"],
            requester_role=UserRole(row["requester_role"]),
            sql_text=row["sql_text"],
            sql_sha256=row["sql_sha256"],
            estimated_rows=row["estimated_rows"],
            reason=row["reason"],
            status=ApprovalStatus(row["status"]),
            approver_id=row["approver_id"],
            decision_comment=row["decision_comment"],
            created_at=_parse_dt(row["created_at"]),
            expires_at=_parse_dt(row["expires_at"]),
            decided_at=_parse_dt(row["decided_at"]),
        )

    def decide_approval_ticket(
        self,
        ticket_id: str,
        target_status: ApprovalStatus,
        approver_id: str,
        decision_comment: str = "",
        now: datetime | None = None,
    ) -> bool:
        """乐观锁状态流转：仅当审批单处于 PENDING 且未过有效期时，才允许一次性审批通过或驳回。"""
        if target_status not in (ApprovalStatus.APPROVED, ApprovalStatus.REJECTED):
            raise ValueError(f"Unsupported decision status: {target_status}")
        now_dt = now or datetime.now(timezone.utc)
        now_iso = _iso(now_dt)
        with self._connect() as conn:
            # 先将已超时的 PENDING 审批单自动标记为 EXPIRED
            conn.execute(
                """
                UPDATE approval_tickets
                SET status = ?
                WHERE ticket_id = ? AND status = ? AND expires_at <= ?
                """,
                (
                    ApprovalStatus.EXPIRED.value,
                    ticket_id,
                    ApprovalStatus.PENDING.value,
                    now_iso,
                ),
            )
            cursor = conn.execute(
                """
                UPDATE approval_tickets
                SET status = ?, approver_id = ?, decision_comment = ?, decided_at = ?
                WHERE ticket_id = ? AND status = ? AND expires_at > ?
                """,
                (
                    target_status.value,
                    approver_id,
                    decision_comment,
                    now_iso,
                    ticket_id,
                    ApprovalStatus.PENDING.value,
                    now_iso,
                ),
            )
            return cursor.rowcount == 1

    def consume_approved_ticket(
        self,
        ticket_id: str,
        checkpoint_id: str,
        sql_sha256: str,
        now: datetime | None = None,
    ) -> bool:
        """一次性原子唤醒消费锁：同时校验审批通过状态 + SQL SHA-256 哈希 + 快照 ID 完全一致。"""
        now_iso = _iso(now or datetime.now(timezone.utc))
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE approval_tickets
                SET consumed_at = ?
                WHERE ticket_id = ?
                  AND checkpoint_id = ?
                  AND sql_sha256 = ?
                  AND status = ?
                  AND consumed_at IS NULL
                """,
                (
                    now_iso,
                    ticket_id,
                    checkpoint_id,
                    sql_sha256,
                    ApprovalStatus.APPROVED.value,
                ),
            )
            return cursor.rowcount == 1

    # ---- 三层记忆（MemoryRecord）----
    def upsert_memory(self, record: MemoryRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memory_records (
                    memory_id, scope, owner_key, title, content, tags_json,
                    source_run_id, verified, hit_count, last_used_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    title=excluded.title,
                    content=excluded.content,
                    tags_json=excluded.tags_json,
                    verified=MAX(memory_records.verified, excluded.verified),
                    hit_count=MAX(memory_records.hit_count, excluded.hit_count),
                    last_used_at=COALESCE(excluded.last_used_at, memory_records.last_used_at),
                    updated_at=excluded.updated_at
                """,
                (
                    record.memory_id,
                    record.scope.value,
                    record.owner_key,
                    record.title,
                    record.content,
                    json.dumps(record.tags, ensure_ascii=False),
                    record.source_run_id,
                    1 if record.verified else 0,
                    record.hit_count,
                    _iso(record.last_used_at),
                    _iso(record.created_at),
                    _iso(record.updated_at),
                ),
            )

    def list_memories(
        self, scope: MemoryScope, owner_key: str | None = None
    ) -> list[MemoryRecord]:
        with self._connect() as conn:
            if owner_key is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM memory_records
                    WHERE scope = ? AND owner_key = ?
                    ORDER BY updated_at DESC
                    """,
                    (scope.value, owner_key),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM memory_records
                    WHERE scope = ?
                    ORDER BY updated_at DESC
                    """,
                    (scope.value,),
                ).fetchall()
        return [
            MemoryRecord(
                memory_id=r["memory_id"],
                scope=MemoryScope(r["scope"]),
                owner_key=r["owner_key"],
                title=r["title"],
                content=r["content"],
                tags=json.loads(r["tags_json"]),
                source_run_id=r["source_run_id"],
                verified=bool(r["verified"]),
                hit_count=int(r["hit_count"]),
                last_used_at=_parse_dt(r["last_used_at"]),
                created_at=_parse_dt(r["created_at"]),
                updated_at=_parse_dt(r["updated_at"]),
            )
            for r in rows
        ]

    def increment_memory_hits(
        self, memory_ids: list[str], now: datetime | None = None
    ) -> None:
        if not memory_ids:
            return
        now_iso = _iso(now or datetime.now(timezone.utc))
        placeholders = ",".join("?" for _ in memory_ids)
        with self._connect() as conn:
            conn.execute(
                f"""
                UPDATE memory_records
                SET hit_count = hit_count + 1, last_used_at = ?
                WHERE memory_id IN ({placeholders})
                """,
                (now_iso, *memory_ids),
            )

    def delete_memories(self, memory_ids: list[str]) -> int:
        if not memory_ids:
            return 0
        placeholders = ",".join("?" for _ in memory_ids)
        with self._connect() as conn:
            cur = conn.execute(
                f"DELETE FROM memory_records WHERE memory_id IN ({placeholders})",
                tuple(memory_ids),
            )
            return int(cur.rowcount)

    # ---- 全链路追踪（TraceSpan）----
    def append_trace(self, span: TraceSpan) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO trace_spans (
                    span_id, run_id, step_index, component, tool_name, latency_ms,
                    prompt_tokens, completion_tokens, guard_action,
                    lineage_tables_json, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    span.span_id,
                    span.run_id,
                    span.step_index,
                    span.component,
                    span.tool_name,
                    span.latency_ms,
                    span.prompt_tokens,
                    span.completion_tokens,
                    span.guard_action.value if span.guard_action else None,
                    json.dumps(span.lineage_tables, ensure_ascii=False),
                    json.dumps(span.metadata, ensure_ascii=False),
                    _iso(span.created_at),
                ),
            )

    def get_run_traces(self, run_id: str) -> list[TraceSpan]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM trace_spans
                WHERE run_id = ?
                ORDER BY step_index ASC, created_at ASC
                """,
                (run_id,),
            ).fetchall()
        return [
            TraceSpan(
                span_id=r["span_id"],
                run_id=r["run_id"],
                step_index=r["step_index"],
                component=r["component"],
                tool_name=r["tool_name"],
                latency_ms=r["latency_ms"],
                prompt_tokens=r["prompt_tokens"],
                completion_tokens=r["completion_tokens"],
                guard_action=GuardAction(r["guard_action"])
                if r["guard_action"]
                else None,
                lineage_tables=json.loads(r["lineage_tables_json"]),
                metadata=json.loads(r["metadata_json"]),
                created_at=_parse_dt(r["created_at"]),
            )
            for r in rows
        ]

    # ---- 五类分歧台账（DivergenceLog）----
    def append_divergence(self, log: DivergenceLog) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO divergence_logs (
                    divergence_id, run_id, query, user_role, intent, category,
                    trace_ref, human_fix, resolved, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    log.divergence_id,
                    log.run_id,
                    log.query,
                    log.user_role.value,
                    log.intent.value if log.intent else None,
                    log.category.value,
                    log.trace_ref,
                    log.human_fix,
                    1 if log.resolved else 0,
                    _iso(log.created_at),
                ),
            )

    def list_divergences(self, unresolved_only: bool = False) -> list[DivergenceLog]:
        query = "SELECT * FROM divergence_logs"
        if unresolved_only:
            query += " WHERE resolved = 0"
        query += " ORDER BY created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
        return [
            DivergenceLog(
                divergence_id=r["divergence_id"],
                run_id=r["run_id"],
                query=r["query"],
                user_role=UserRole(r["user_role"]),
                intent=IntentType(r["intent"]) if r["intent"] else None,
                category=DivergenceCategory(r["category"]),
                trace_ref=r["trace_ref"],
                human_fix=r["human_fix"],
                resolved=bool(r["resolved"]),
                created_at=_parse_dt(r["created_at"]),
            )
            for r in rows
        ]

    def resolve_divergences(self, divergence_ids: list[str]) -> int:
        if not divergence_ids:
            return 0
        placeholders = ",".join("?" for _ in divergence_ids)
        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE divergence_logs SET resolved = 1 WHERE divergence_id IN ({placeholders})",
                tuple(divergence_ids),
            )
            return int(cur.rowcount)

    # ---- 自改进账本（SimLedger）----
    def append_sim_ledger(self, entry: SimLedger) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sim_ledger (
                    patch_id, target_artifact, failure_cases_json, diff_text,
                    rationale, verifier_before_score, verifier_after_score,
                    regression_zero_drop, security_all_blocked, decision, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.patch_id,
                    entry.target_artifact,
                    json.dumps(entry.failure_cases, ensure_ascii=False),
                    entry.diff_text,
                    entry.rationale,
                    entry.verifier_before_score,
                    entry.verifier_after_score,
                    1 if entry.regression_zero_drop else 0,
                    1 if entry.security_all_blocked else 0,
                    entry.decision.value,
                    _iso(entry.created_at),
                ),
            )

    def list_sim_ledger(self) -> list[SimLedger]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sim_ledger ORDER BY created_at DESC"
            ).fetchall()
        return [
            SimLedger(
                patch_id=r["patch_id"],
                target_artifact=r["target_artifact"],
                failure_cases=json.loads(r["failure_cases_json"]),
                diff_text=r["diff_text"],
                rationale=r["rationale"],
                verifier_before_score=r["verifier_before_score"],
                verifier_after_score=r["verifier_after_score"],
                regression_zero_drop=bool(r["regression_zero_drop"]),
                security_all_blocked=bool(r["security_all_blocked"]),
                decision=SimDecision(r["decision"]),
                created_at=_parse_dt(r["created_at"]),
            )
            for r in rows
        ]
