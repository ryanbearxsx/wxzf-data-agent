"""Phase 3 tests: sqlglot AST Guardrails, EXPLAIN Cost Gate, HITL Approval, and Sandboxes."""

from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from wxpay_data_agent.data_gen.build_warehouse import build_warehouse
from wxpay_data_agent.harness import (
    ApprovalManager,
    CostGate,
    SqlGuard,
    compute_sql_sha256,
)
from wxpay_data_agent.sandbox import (
    DockerSandboxRunner,
    DuckDBWarehouseExecutor,
    SandboxUnavailableError,
    SubprocessSandboxRunner,
    get_sandbox_runner,
)
from wxpay_data_agent.sandbox.python_runner import (
    UnsafeScriptError,
    validate_python_ast_safe,
)
from wxpay_data_agent.schemas import (
    AgentRun,
    ApprovalStatus,
    GuardAction,
    MetricType,
    RunAttributionSandboxInput,
    RunStatus,
    StepCheckpoint,
    UserRole,
)
from wxpay_data_agent.storage import SqliteStateStore


@pytest.fixture(scope="module")
def env_fixtures(tmp_path_factory):
    root = tmp_path_factory.mktemp("phase3")
    wh_path = root / "wh.duckdb"
    handle_dir = root / "handles"
    state_path = root / "state.sqlite"
    build_warehouse(db_path=wh_path, seed=42)
    return {"wh_path": wh_path, "handle_dir": handle_dir, "state_path": state_path}


# ---- 1. Adversarial SQL Guardrail Tests ----
def test_sql_guard_blocks_writes_multistmt_and_rbac():
    guard = SqlGuard()

    # Write & admin attacks
    for bad_sql in [
        "DROP TABLE dws_pay_channel_daily",
        "DELETE FROM dws_pay_channel_daily WHERE dt='2026-11-28'",
        "UPDATE dws_pay_channel_daily SET success_orders = 0",
        "PRAGMA table_info('dwd_pay_order_detail')",
        "SELECT 1; DROP TABLE dws_pay_channel_daily",
    ]:
        res = guard.validate_and_rewrite(bad_sql, UserRole.ENGINEER)
        assert res.allowed is False
        assert res.actions[0] in (
            GuardAction.BLOCKED_WRITE,
            GuardAction.BLOCKED_MULTI_STATEMENT,
        )

    # RBAC: analyst cannot touch dwd_ directly OR hidden inside a CTE
    res_direct = guard.validate_and_rewrite(
        "SELECT COUNT(*) FROM dwd_pay_order_detail WHERE dt='2026-11-28'",
        UserRole.ANALYST,
    )
    assert res_direct.allowed is False
    assert GuardAction.BLOCKED_RBAC in res_direct.actions

    res_cte = guard.validate_and_rewrite(
        "WITH stealth AS (SELECT order_id FROM dwd_pay_order_detail WHERE dt='2026-11-28') "
        "SELECT COUNT(*) FROM stealth",
        UserRole.ANALYST,
    )
    assert res_cte.allowed is False
    assert GuardAction.BLOCKED_RBAC in res_cte.actions

    # Virtual distraction table cannot be queried physically
    res_virtual = guard.validate_and_rewrite(
        "SELECT * FROM dws_coupon_roi_daily WHERE dt='2026-11-28'",
        UserRole.ENGINEER,
    )
    assert res_virtual.allowed is False
    assert GuardAction.BLOCKED_RBAC in res_virtual.actions


def test_sql_guard_blocks_partition_bypasses_and_allows_valid_filters():
    guard = SqlGuard()

    for bypass_sql in [
        "SELECT order_id FROM dwd_pay_order_detail",
        "SELECT order_id FROM dwd_pay_order_detail WHERE region = '华南'",
        "SELECT order_id FROM dwd_pay_order_detail WHERE 1=1 OR dt = '2026-11-28'",
        "SELECT order_id FROM dwd_pay_order_detail WHERE region = '华南' OR dt = '2026-11-28'",
        "SELECT order_id FROM dwd_pay_order_detail WHERE dt = dt",
        "SELECT order_id FROM dwd_pay_order_detail WHERE dt IS NOT NULL",
        "SELECT order_id FROM dwd_pay_order_detail WHERE dt LIKE '%'",
    ]:
        res = guard.validate_and_rewrite(bypass_sql, UserRole.ENGINEER)
        assert res.allowed is False, f"Bypass should be blocked: {bypass_sql}"
        assert GuardAction.BLOCKED_PARTITION in res.actions

    valid = guard.validate_and_rewrite(
        "SELECT order_id FROM dwd_pay_order_detail WHERE dt BETWEEN '2026-11-27' AND '2026-11-28'",
        UserRole.ENGINEER,
    )
    assert valid.allowed is True
    assert GuardAction.REWRITTEN_LIMIT in valid.actions
    assert "LIMIT 1000" in (valid.rewritten_sql or "")


def test_sql_guard_pii_side_channel_block_and_ast_masking_execution(env_fixtures):
    guard = SqlGuard()
    executor = DuckDBWarehouseExecutor(
        db_path=env_fixtures["wh_path"], handle_dir=env_fixtures["handle_dir"]
    )

    # Side-channel probing via WHERE / GROUP BY must be blocked
    for probe_sql in [
        "SELECT COUNT(*) FROM dwd_pay_order_detail WHERE dt='2026-11-28' AND user_phone LIKE '1381234%'",
        "SELECT COUNT(*) FROM dwd_pay_order_detail WHERE dt='2026-11-28' GROUP BY bank_card_no",
        "SELECT merchant_name FROM dim_merchant_channel WHERE settlement_account LIKE '6214%'",
    ]:
        res = guard.validate_and_rewrite(probe_sql, UserRole.ENGINEER)
        assert res.allowed is False
        assert GuardAction.BLOCKED_RBAC in res.actions

    # SELECT * on PII table expands columns + masks PII in DuckDB
    star_res = guard.validate_and_rewrite(
        "SELECT * FROM dwd_pay_order_detail WHERE dt='2026-11-28' LIMIT 5",
        UserRole.ENGINEER,
    )
    assert star_res.allowed is True
    assert GuardAction.REWRITTEN_MASK in star_res.actions
    handle = executor.execute_to_handle(
        star_res.rewritten_sql, run_id="run_pii_star", lineage_tables=star_res.lineage_tables
    )
    assert handle.row_count == 5
    for row in handle.preview_rows:
        assert "****" in row["user_phone"]
        assert len(row["user_phone"]) == 11
        assert "****" in row["bank_card_no"]
        assert len(row["bank_card_no"]) == 14  # 6 + 4 stars + 4

    # Nested CTE over PII + SELECT * must stay masked
    cte_res = guard.validate_and_rewrite(
        "WITH raw_cte AS (SELECT order_id, user_phone FROM dwd_pay_order_detail WHERE dt='2026-11-28') "
        "SELECT * FROM raw_cte LIMIT 3",
        UserRole.ENGINEER,
    )
    assert cte_res.allowed is True
    assert GuardAction.REWRITTEN_MASK in cte_res.actions
    cte_handle = executor.execute_to_handle(cte_res.rewritten_sql, run_id="run_cte")
    for row in cte_handle.preview_rows:
        assert "****" in row["user_phone"]


def test_sql_guard_limit_cap_and_multi_dialect_transpile(env_fixtures):
    guard = SqlGuard(default_limit=1000)
    executor = DuckDBWarehouseExecutor(
        db_path=env_fixtures["wh_path"], handle_dir=env_fixtures["handle_dir"]
    )

    spark_sql = (
        "SELECT nvl(channel_id, 'NONE') AS ch, SUM(net_gmv) AS gmv "
        "FROM dws_pay_channel_daily "
        "WHERE dt >= date_sub('2026-11-28', 3) "
        "GROUP BY channel_id LIMIT 50000"
    )
    res = guard.validate_and_rewrite(spark_sql, UserRole.ANALYST, dialect="spark")
    assert res.allowed is True
    assert GuardAction.REWRITTEN_LIMIT in res.actions
    assert "LIMIT 1000" in (res.rewritten_sql or "")
    assert "COALESCE" in (res.rewritten_sql or "")

    handle = executor.execute_to_handle(res.rewritten_sql, run_id="run_spark")
    assert handle.row_count == 4


# ---- 2. Cost Gate & HITL Approval Tests ----
def test_cost_gate_explain_and_static_span_bypass_catch(env_fixtures):
    executor = DuckDBWarehouseExecutor(
        db_path=env_fixtures["wh_path"], handle_dir=env_fixtures["handle_dir"]
    )
    gate = CostGate(executor)

    # Single day detail query (~5,556 rows <= 50,000) -> passes without HITL
    ok_res = gate.evaluate(
        "SELECT order_id, error_code FROM dwd_pay_order_detail WHERE dt='2026-11-28' LIMIT 1000",
        UserRole.ENGINEER,
    )
    assert ok_res.requires_approval is False
    assert ok_res.estimated_rows < 50_000

    # Full month scan -> exceeds 50,000
    heavy_res = gate.evaluate(
        "SELECT order_id FROM dwd_pay_order_detail WHERE dt >= '2026-11-01' LIMIT 1000",
        UserRole.ENGINEER,
    )
    assert heavy_res.requires_approval is True
    assert heavy_res.estimated_rows > 50_000

    # DuckDB COUNT(*) optimization reports EXPLAIN Cardinality=1, caught by static dwd_ span!
    count_res = gate.evaluate(
        "SELECT COUNT(*) FROM dwd_pay_order_detail WHERE dt >= '2026-11-01' LIMIT 1000",
        UserRole.ENGINEER,
    )
    assert count_res.requires_approval is True
    assert count_res.static_dwd_estimated_rows == 150_000


def test_hitl_approval_manager_resume_and_anti_replay(env_fixtures):
    store = SqliteStateStore(env_fixtures["state_path"])
    mgr = ApprovalManager(store)

    run = AgentRun(
        run_id="run_hitl_1",
        session_id="s_hitl",
        user_id="eng_01",
        user_role=UserRole.ENGINEER,
        query="查全月明细失败",
        status=RunStatus.RUNNING,
    )
    store.upsert_run(run)

    sql = "SELECT order_id FROM dwd_pay_order_detail WHERE dt >= '2026-11-01' LIMIT 1000"
    cp = StepCheckpoint(
        checkpoint_id="cp_hitl_1",
        run_id="run_hitl_1",
        step_index=1,
        pending_sql_sha256=compute_sql_sha256(sql),
    )
    store.save_checkpoint(cp)

    ticket = mgr.request_approval(
        run_id="run_hitl_1",
        checkpoint_id="cp_hitl_1",
        requester_id="eng_01",
        requester_role=UserRole.ENGINEER,
        sql_text=sql,
        estimated_rows=150_000,
        reason="Full month dwd scan requires approval",
    )
    assert store.get_run("run_hitl_1").status == RunStatus.SUSPENDED_HITL

    dec1 = mgr.decide(ticket.ticket_id, approve=True, approver_id="tech_lead")
    assert dec1.accepted is True
    assert dec1.ticket.status == ApprovalStatus.APPROVED

    # Duplicate decision blocked
    dec2 = mgr.decide(ticket.ticket_id, approve=True, approver_id="tech_lead_2")
    assert dec2.accepted is False

    # Tampered SQL fails hash check
    assert not mgr.verify_and_consume_for_resume(
        ticket.ticket_id, "cp_hitl_1", sql.replace("2026-11-01", "2026-10-01")
    )
    # Matching hash consumes once, replay blocked
    assert mgr.verify_and_consume_for_resume(ticket.ticket_id, "cp_hitl_1", sql)
    assert store.get_run("run_hitl_1").status == RunStatus.RESUMED
    assert not mgr.verify_and_consume_for_resume(ticket.ticket_id, "cp_hitl_1", sql)


# ---- 3. Docker Fail-Closed & Real Day-28 Attribution Sandbox Tests ----
def test_docker_sandbox_command_and_fail_closed(monkeypatch, tmp_path):
    runner = DockerSandboxRunner(image="wxpay-attribution-sandbox:latest")
    cmd = runner.build_docker_command(tmp_path / "sample.parquet")
    assert "--network=none" in cmd
    assert "--read-only" in cmd
    assert "--memory=256m" in cmd
    assert "--user=nobody" in cmd
    assert any(arg.endswith(":/data/input.parquet:ro") for arg in cmd)

    # Without docker binary, SANDBOX_MODE=docker MUST fail closed (never silently run on host)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    req = RunAttributionSandboxInput(
        handle_id="res_dummy",
        metric_type=MetricType.ADDITIVE,
        dim_cols=["channel_id"],
        base_period="2026-11-27",
        target_period="2026-11-28",
        value_col="net_gmv",
    )
    with pytest.raises(SandboxUnavailableError, match="Fail-closed"):
        runner.run(req, tmp_path / "sample.parquet")

    # Mocked docker CLI invocation parses container JSON stdout properly
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/docker")
    fake_proc = MagicMock(
        returncode=0,
        stdout='{"status":"OK","metric_type":"additive","total_delta":-100.0,"top_drivers":[{"dimension":"channel_id","value":"CH_BANK_B","contribution_pct":80.0,"impact_delta":-80.0,"surprise_score":0.25}],"mix_shift_delta":null}',
        stderr="",
    )
    monkeypatch.setattr("wxpay_data_agent.sandbox.python_runner.subprocess.run", lambda *a, **kw: fake_proc)
    out = runner.run(req, tmp_path / "sample.parquet")
    assert out.status == "OK"
    assert out.sandbox_mode_used == "docker"
    assert out.top_drivers[0].value == "CH_BANK_B"


def test_subprocess_ast_static_guard_blocks_unsafe_code():
    for unsafe_code in [
        "import socket\nsocket.socket()",
        "from urllib.request import urlopen",
        "eval('1+1')",
        "with open('hack.txt', 'w') as f: f.write('x')",
    ]:
        with pytest.raises(UnsafeScriptError):
            validate_python_ast_safe(unsafe_code)

    worker_file = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "wxpay_data_agent"
        / "sandbox"
        / "attribution_worker.py"
    )
    validate_python_ast_safe(worker_file.read_text(encoding="utf-8"))


def test_real_day28_attribution_ratio_and_additive_in_sandbox(env_fixtures):
    executor = DuckDBWarehouseExecutor(
        db_path=env_fixtures["wh_path"], handle_dir=env_fixtures["handle_dir"]
    )
    runner = get_sandbox_runner("subprocess")

    # 1. Ratio metric (valid_pay_success_rate) on Day 28 Huanan SCAN_QR
    handle_ratio = executor.execute_to_handle(
        """
        SELECT dt, channel_id, valid_orders, success_orders
        FROM dws_pay_channel_daily
        WHERE region = '华南' AND pay_method = 'SCAN_QR'
        """,
        run_id="run_attr_ratio",
        lineage_tables=["dws_pay_channel_daily"],
    )
    ratio_out = runner.run(
        RunAttributionSandboxInput(
            handle_id=handle_ratio.handle_id,
            metric_type=MetricType.RATIO,
            dim_cols=["channel_id"],
            base_period="2026-11-01~2026-11-27",
            target_period="2026-11-28",
            numerator_col="success_orders",
            denominator_col="valid_orders",
        ),
        Path(handle_ratio.parquet_path),
    )
    assert ratio_out.status == "OK"
    assert ratio_out.sandbox_mode_used == "subprocess"
    assert -5.0 <= ratio_out.total_delta <= -2.5  # ~ -4.1 percentage points
    assert ratio_out.mix_shift_delta is not None
    # CH_BANK_B must rank #1 contributor (~65%~85% of drop)
    assert ratio_out.top_drivers[0].value == "CH_BANK_B"
    assert ratio_out.top_drivers[0].contribution_pct >= 55.0

    # Verify Kitagawa mathematical identity: sum(rate impact_delta) + mix_shift_delta == total_delta
    rate_sum = sum(d.impact_delta for d in ratio_out.top_drivers)
    assert abs((rate_sum + ratio_out.mix_shift_delta) - ratio_out.total_delta) < 0.02

    # 2. Additive metric (Adtributor) on failure count by error_code in dwd_pay_order_detail
    handle_add = executor.execute_to_handle(
        """
        SELECT
            CASE WHEN dt = '2026-11-28' THEN 'target' ELSE 'baseline' END AS period,
            error_code,
            COUNT(*) * 1.0 / CASE WHEN dt = '2026-11-28' THEN 1 ELSE 27 END AS daily_fail_cnt
        FROM dwd_pay_order_detail
        WHERE dt BETWEEN '2026-11-01' AND '2026-11-28'
          AND region = '华南'
          AND pay_method = 'SCAN_QR'
          AND order_status = 'FAILED'
        GROUP BY dt, error_code
        """,
        run_id="run_attr_add",
        lineage_tables=["dwd_pay_order_detail"],
    )
    add_out = runner.run(
        RunAttributionSandboxInput(
            handle_id=handle_add.handle_id,
            metric_type=MetricType.ADDITIVE,
            dim_cols=["error_code"],
            base_period="baseline",
            target_period="target",
            value_col="daily_fail_cnt",
        ),
        Path(handle_add.parquet_path),
    )
    assert add_out.status == "OK"
    assert add_out.total_delta > 15.0  # daily failures spiked sharply on Day 28
    assert add_out.top_drivers[0].value == "ERR_GATEWAY_TIMEOUT"
    assert add_out.top_drivers[0].contribution_pct >= 55.0
