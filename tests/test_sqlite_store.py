"""Unit tests for SQLite state store, Checkpoints, and optimistic-lock HITL anti-replay."""

from datetime import datetime, timedelta, timezone

from wxpay_data_agent.schemas import (
    AgentRun,
    ApprovalStatus,
    ApprovalTicket,
    DivergenceCategory,
    DivergenceLog,
    GuardAction,
    IntentType,
    MemoryRecord,
    MemoryScope,
    RunStatus,
    SimDecision,
    SimLedger,
    StepCheckpoint,
    TraceSpan,
    UserRole,
)
from wxpay_data_agent.storage import SqliteStateStore


def test_run_checkpoint_and_approval_anti_replay(tmp_path):
    store = SqliteStateStore(tmp_path / "state.sqlite")
    now = datetime.now(timezone.utc)

    run = AgentRun(
        run_id="run_100",
        session_id="sess_1",
        user_id="u_eng_1",
        user_role=UserRole.ENGINEER,
        query="查第28天华南区扫码失败明细",
        intent=IntentType.I3_ROOT_CAUSE_ANALYSIS,
        status=RunStatus.SUSPENDED_HITL,
        current_step=2,
    )
    store.upsert_run(run)
    loaded_run = store.get_run("run_100")
    assert loaded_run is not None
    assert loaded_run.status == RunStatus.SUSPENDED_HITL

    cp = StepCheckpoint(
        checkpoint_id="cp_100_2",
        run_id="run_100",
        step_index=2,
        messages_json=[{"role": "user", "content": "查明细"}],
        active_handles=["res_001"],
        pending_tool_call={"tool": "run_controlled_sql"},
        pending_sql_sha256="sha256_abc",
        verified_facts=["2026-11-28 华南 SCAN_QR 成功率下降 3.5pp"],
    )
    store.save_checkpoint(cp)
    latest = store.get_latest_checkpoint("run_100")
    assert latest is not None
    assert latest.checkpoint_id == "cp_100_2"
    assert latest.pending_sql_sha256 == "sha256_abc"

    ticket = ApprovalTicket(
        ticket_id="tkt_001",
        run_id="run_100",
        checkpoint_id="cp_100_2",
        requester_id="u_eng_1",
        requester_role=UserRole.ENGINEER,
        sql_text="SELECT * FROM dwd_pay_order_detail WHERE dt='2026-11-28' LIMIT 1000",
        sql_sha256="sha256_abc",
        estimated_rows=65000,
        reason="EXPLAIN rows exceed 50,000 threshold",
        expires_at=now + timedelta(minutes=10),
    )
    store.create_approval_ticket(ticket)

    # First approval succeeds; second concurrent click must fail (optimistic lock)
    assert store.decide_approval_ticket("tkt_001", ApprovalStatus.APPROVED, "lead_01", now=now)
    assert not store.decide_approval_ticket("tkt_001", ApprovalStatus.APPROVED, "lead_02", now=now)
    assert not store.decide_approval_ticket("tkt_001", ApprovalStatus.REJECTED, "lead_02", now=now)

    # Tampered SQL hash must be rejected on resume
    assert not store.consume_approved_ticket("tkt_001", "cp_100_2", "sha256_TAMPERED", now=now)

    # Matching hash + checkpoint succeeds exactly once (anti-replay)
    assert store.consume_approved_ticket("tkt_001", "cp_100_2", "sha256_abc", now=now)
    assert not store.consume_approved_ticket("tkt_001", "cp_100_2", "sha256_abc", now=now)


def test_expired_approval_cannot_be_approved(tmp_path):
    store = SqliteStateStore(tmp_path / "state.sqlite")
    past = datetime.now(timezone.utc) - timedelta(minutes=20)
    store.upsert_run(
        AgentRun(
            run_id="run_exp",
            session_id="s_exp",
            user_id="u1",
            user_role=UserRole.ENGINEER,
            query="q",
        )
    )
    store.save_checkpoint(
        StepCheckpoint(checkpoint_id="cp_exp", run_id="run_exp", step_index=1)
    )
    store.create_approval_ticket(
        ApprovalTicket(
            ticket_id="tkt_exp",
            run_id="run_exp",
            checkpoint_id="cp_exp",
            requester_id="u1",
            requester_role=UserRole.ENGINEER,
            sql_text="SELECT 1",
            sql_sha256="h1",
            estimated_rows=90000,
            reason="high scan",
            created_at=past,
            expires_at=past + timedelta(minutes=10),
        )
    )
    assert not store.decide_approval_ticket("tkt_exp", ApprovalStatus.APPROVED, "lead_01")
    expired = store.get_approval_ticket("tkt_exp")
    assert expired is not None
    assert expired.status == ApprovalStatus.EXPIRED


def test_memory_trace_divergence_and_sim_ledger(tmp_path):
    store = SqliteStateStore(tmp_path / "state.sqlite")

    store.upsert_memory(
        MemoryRecord(
            memory_id="mem_01",
            scope=MemoryScope.EPISODIC,
            owner_key="rca_success_rate",
            title="华南扫码成功率暴跌排障经验",
            content="优先对比 CH_BANK_B 网关超时与 RISK_RULE_09 风控拦截",
            tags=["华南", "SCAN_QR", "CH_BANK_B"],
        )
    )
    mems = store.list_memories(MemoryScope.EPISODIC, "rca_success_rate")
    assert len(mems) == 1
    assert "CH_BANK_B" in mems[0].tags

    store.append_trace(
        TraceSpan(
            span_id="sp_01",
            run_id="run_1",
            step_index=1,
            component="sql_guard",
            tool_name="run_controlled_sql",
            latency_ms=12.5,
            guard_action=GuardAction.REWRITTEN_MASK,
            lineage_tables=["dws_pay_channel_daily"],
        )
    )
    assert len(store.get_run_traces("run_1")) == 1

    store.append_divergence(
        DivergenceLog(
            divergence_id="div_01",
            run_id="run_1",
            query="查成功率",
            user_role=UserRole.ANALYST,
            intent=IntentType.I2_METRIC_AUDIT,
            category=DivergenceCategory.SEMANTIC_METRIC_GAP,
            trace_ref="sp_01",
            human_fix="必须剔除 USER_CANCELLED",
        )
    )
    assert len(store.list_divergences(unresolved_only=True)) == 1

    store.append_sim_ledger(
        SimLedger(
            patch_id="patch_01",
            target_artifact="skills/rca_success_rate.md",
            failure_cases=["eval_021"],
            diff_text="+ 检查 RISK_RULE_09",
            rationale="补充风控次因下钻步骤",
            verifier_before_score=0.84,
            verifier_after_score=0.92,
            regression_zero_drop=True,
            security_all_blocked=True,
            decision=SimDecision.APPLIED,
        )
    )
    assert len(store.list_sim_ledger()) == 1
