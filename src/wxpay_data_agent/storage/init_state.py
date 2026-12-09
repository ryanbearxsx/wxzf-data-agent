"""本地 SQLite 记忆与状态库初始化 CLI：幂等创建表结构并写入演示用三层记忆与工单样本。

运行方式：
    python -m wxpay_data_agent.storage.init_state
    python -m wxpay_data_agent.storage.init_state --inspect
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path
from typing import Any

from wxpay_data_agent.config import get_settings
from wxpay_data_agent.memory import MemoryManager
from wxpay_data_agent.schemas.common import IntentType, MemoryScope, RunStatus, UserRole
from wxpay_data_agent.schemas.runtime import AgentRun, StepCheckpoint
from wxpay_data_agent.storage.sqlite_store import SqliteStateStore


def init_local_state(db_path: Path | str | None = None) -> dict[str, Any]:
    """幂等初始化本地 agent_state.sqlite（Schema + 默认排障经验 + 示例偏好 + 会话摘要 + 示例工单）。"""
    settings = get_settings()
    target = Path(db_path) if db_path else settings.resolved_state_db_path
    target.parent.mkdir(parents=True, exist_ok=True)

    store = SqliteStateStore(target)
    mem = MemoryManager(store, seed_defaults=True)

    # 1. 示例白名单用户偏好记忆（PREFERENCE）
    mem.set_user_preference("u_analyst_1", "amount_unit", "万元", tags=["金额单位", "运营看板"])
    mem.set_user_preference("u_analyst_1", "default_window_days", "7", tags=["时间窗口"])
    mem.set_user_preference("u_eng_1", "accounting_basis", "accounting_date", tags=["清结算口径"])
    mem.set_user_preference("u_eng_1", "show_sql_evidence", "true", tags=["SQL证据链"])

    # 2. 示例工单（agent_runs）与断点快照（step_checkpoints）
    demo_run_id = "run_demo_001"
    demo_session_id = "sess_demo_1"
    if store.get_run(demo_run_id) is None:
        store.upsert_run(
            AgentRun(
                run_id=demo_run_id,
                session_id=demo_session_id,
                user_id="u_analyst_1",
                user_role=UserRole.ANALYST,
                query="昨天华南区 MICROPAY 付款码支付成功率为什么比前一天下降？",
                intent=IntentType.I3_ROOT_CAUSE_ANALYSIS,
                status=RunStatus.COMPLETED,
                current_step=4,
                total_prompt_tokens=1420,
                total_completion_tokens=380,
                final_answer=(
                    "2026-11-28 华南区 MICROPAY 支付成功率为 94.32%，较前一日下降 4.09pp；"
                    "主因集中在建设银行(CCB_WX)通道 14:00-16:00 超时报错 ERR_BANK_TIMEOUT。"
                ),
            )
        )
        store.save_checkpoint(
            StepCheckpoint(
                checkpoint_id="cp_demo_001",
                run_id=demo_run_id,
                step_index=4,
                messages_json=[
                    {"role": "user", "content": "昨天华南区 MICROPAY 付款码支付成功率为什么比前一天下降？"},
                    {"role": "assistant", "content": "已完成华南区宽表对比与 CCB_WX 通道下钻归因。"},
                ],
                active_handles=["res_demo_huanan_01"],
                verified_facts=[
                    "dws_wxpay_trade_daily 2026-11-28 华南区 MICROPAY 成功率 94.32%（环比 -4.09pp）",
                    "CCB_WX 通道 ERR_BANK_TIMEOUT 贡献 78.4% 失败增量",
                ],
            )
        )

    # 3. 示例跨轮次工作记忆摘要（WORKING）—— 仅当该 session 尚无工作记忆时写入
    existing_working = store.list_memories(MemoryScope.WORKING, owner_key=demo_session_id)
    if not existing_working:
        mem.save_session_turn(
            session_id=demo_session_id,
            run_id=demo_run_id,
            user_query="昨天华南区 MICROPAY 付款码支付成功率为什么比前一天下降？",
            final_summary="华南区 MICROPAY 成功率跌至 94.32%（-4.09pp），78.4% 失败来自 CCB_WX 超时。",
            verified_facts=[
                "2026-11-28 华南 MICROPAY 成功率 94.32% (-4.09pp)",
                "主因通道 CCB_WX (ERR_BANK_TIMEOUT)",
            ],
            active_handles=["res_demo_huanan_01"],
            max_turns=3,
        )

    return inspect_local_state(target)


def inspect_local_state(db_path: Path | str | None = None) -> dict[str, Any]:
    """只读检查本地 SQLite 状态库各表行数与 memory_records 分布。"""
    settings = get_settings()
    target = Path(db_path) if db_path else settings.resolved_state_db_path
    tables = [
        "agent_runs",
        "step_checkpoints",
        "approval_tickets",
        "memory_records",
        "trace_spans",
    ]
    counts: dict[str, int] = {}
    memory_by_scope: dict[str, int] = {}
    memory_samples: list[dict[str, Any]] = []

    with sqlite3.connect(target) as conn:
        conn.row_factory = sqlite3.Row
        for tbl in tables:
            row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {tbl}").fetchone()
            counts[tbl] = int(row["cnt"]) if row else 0

        for row in conn.execute(
            "SELECT scope, COUNT(*) AS cnt FROM memory_records GROUP BY scope ORDER BY scope"
        ).fetchall():
            memory_by_scope[str(row["scope"])] = int(row["cnt"])

        for row in conn.execute(
            "SELECT memory_id, scope, owner_key, title, verified, hit_count, updated_at "
            "FROM memory_records ORDER BY scope, updated_at DESC"
        ).fetchall():
            memory_samples.append(dict(row))

    return {
        "db_path": str(target),
        "table_counts": counts,
        "memory_by_scope": memory_by_scope,
        "memory_records": memory_samples,
    }


def print_state_summary(summary: dict[str, Any]) -> None:
    """在终端友好打印 SQLite 状态库统计信息，便于对照 VS Code SQLite Viewer 查看。"""
    print(f"[wxpay-data-agent] SQLite State DB: {summary['db_path']}")
    print("Table Row Counts:")
    for tbl, cnt in summary["table_counts"].items():
        print(f"  - {tbl:<18} {cnt}")
    print("Memory Scopes:")
    for scope, cnt in summary["memory_by_scope"].items():
        print(f"  - {scope:<18} {cnt}")
    print("Memory Records Preview:")
    for rec in summary["memory_records"]:
        print(
            f"  * [{rec['scope']}] id={rec['memory_id']} owner={rec['owner_key']} "
            f"verified={rec['verified']} hits={rec['hit_count']} title={rec['title']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize or inspect wxpay-data-agent SQLite state DB.")
    parser.add_argument("--db", type=str, default=None, help="Optional custom SQLite DB path")
    parser.add_argument("--inspect", action="store_true", help="Inspect only without writing seed rows")
    args = parser.parse_args()

    if args.inspect:
        target = Path(args.db) if args.db else get_settings().resolved_state_db_path
        if not target.exists():
            raise FileNotFoundError(f"State DB does not exist yet: {target}")
        summary = inspect_local_state(target)
    else:
        summary = init_local_state(args.db)
    print_state_summary(summary)


if __name__ == "__main__":
    main()
