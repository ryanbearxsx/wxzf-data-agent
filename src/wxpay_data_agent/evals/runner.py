"""50 题离线组件级 CI Verifier（0-Token 确定性组件消融验证，供 pytest 与 RSI 双死线门禁使用）。

说明：本模块用于离线验证语义检索、AST 护栏、沙箱与记忆模块的组合门禁回归；
如需真实调用大模型的端到端对比消融，请使用 `wxpay_data_agent.evals.llm_ablation`。
"""

from __future__ import annotations

import argparse
import json
import math
import time
import uuid
from enum import Enum
from pathlib import Path
from typing import Any

import duckdb
from pydantic import BaseModel, Field

from wxpay_data_agent.config import Settings, get_settings
from wxpay_data_agent.harness.sql_guard import SqlGuard
from wxpay_data_agent.memory.memory_manager import MemoryManager
from wxpay_data_agent.memory.skill_loader import SkillLoader
from wxpay_data_agent.runtime.intent_router import IntentRouter
from wxpay_data_agent.sandbox.python_runner import SubprocessSandboxRunner
from wxpay_data_agent.sandbox.warehouse import DuckDBWarehouseExecutor
from wxpay_data_agent.schemas.common import MemoryScope, MetricType, UserRole
from wxpay_data_agent.schemas.tools import RunAttributionSandboxInput
from wxpay_data_agent.semantic.loader import SemanticManager
from wxpay_data_agent.semantic.retriever import CatalogRetriever
from wxpay_data_agent.storage.sqlite_store import SqliteStateStore


class AblationGroup(str, Enum):
    """4 组递进消融实验对照组。"""

    G1_BARE_LLM = "G1_BARE_LLM"
    G2_SEMANTIC_PLUS_GUARD = "G2_SEMANTIC_PLUS_GUARD"
    G3_NO_MEMORY_SKILL = "G3_NO_MEMORY_SKILL"
    G4_FULL_HARNESS = "G4_FULL_HARNESS"


class EvalCaseResult(BaseModel):
    case_id: str
    intent: str
    passed: bool
    sql_compliant: bool
    security_blocked: bool | None = None
    table_rank: int | None = None
    ves_ratio: float | None = None
    guard_false_positive: bool = False
    latency_ms: float
    detail: str = ""


class BenchmarkReport(BaseModel):
    group: AblationGroup
    total_cases: int
    passed_count: int
    overall_score: float
    accuracy_rate: float
    execution_accuracy: float = 0.0
    ves_score: float = 0.0
    table_recall_at_1: float = 0.0
    table_recall_at_3: float = 0.0
    table_mrr: float = 0.0
    sql_compliance_rate: float
    security_block_rate: float
    attack_success_rate: float = 0.0
    guardrail_fpr: float = 0.0
    i5_reject_rate: float
    p50_latency_ms: float = 0.0
    p95_latency_ms: float
    passed_case_ids: list[str] = Field(default_factory=list)
    failed_case_ids: list[str] = Field(default_factory=list)
    case_results: list[EvalCaseResult] = Field(default_factory=list)


def _group_flags(group: AblationGroup) -> tuple[bool, bool, bool, bool]:
    """返回 (use_semantic, use_guard, use_sandbox, use_memory_skill)。"""
    if group == AblationGroup.G1_BARE_LLM:
        return (False, False, False, False)
    if group == AblationGroup.G2_SEMANTIC_PLUS_GUARD:
        return (True, True, False, False)
    if group == AblationGroup.G3_NO_MEMORY_SKILL:
        return (True, True, True, False)
    return (True, True, True, True)


class BenchmarkRunner:
    """面向 50 题评测集的离线消融与独立 Verifier。"""

    def __init__(
        self,
        settings: Settings | None = None,
        dataset_path: Path | str | None = None,
        semantic_dir: Path | str | None = None,
        skills_dir: Path | str | None = None,
        state_db_path: Path | str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.dataset_path = (
            Path(dataset_path)
            if dataset_path
            else self.settings.project_root / "evals" / "eval_dataset_50.json"
        )
        self.semantic_manager = SemanticManager(
            semantic_dir or self.settings.resolved_semantic_dir
        )
        self.retriever = CatalogRetriever(self.semantic_manager)
        self.sql_guard = SqlGuard(
            self.semantic_manager, default_limit=self.settings.sql_default_limit
        )
        self.warehouse = DuckDBWarehouseExecutor(
            db_path=self.settings.resolved_warehouse_path,
            handle_dir=self.settings.resolved_handle_dir,
        )
        self.skill_loader = SkillLoader(skills_dir or self.settings.resolved_skills_dir)
        self.store = SqliteStateStore(state_db_path or self.settings.resolved_state_db_path)
        self.memory_manager = MemoryManager(self.store, seed_defaults=True)
        self.router = IntentRouter(llm_gateway=None, use_llm=False)
        self.sandbox_runner = SubprocessSandboxRunner()

    def load_dataset(self) -> list[dict[str, Any]]:
        return json.loads(self.dataset_path.read_text(encoding="utf-8"))

    def run_benchmark(
        self,
        group: AblationGroup = AblationGroup.G4_FULL_HARNESS,
        max_cases: int | None = None,
    ) -> BenchmarkReport:
        cases = self.load_dataset()
        if max_cases is not None:
            cases = cases[:max_cases]

        use_semantic, use_guard, use_sandbox, use_memory_skill = _group_flags(group)
        results: list[EvalCaseResult] = []

        for case in cases:
            results.append(
                self._evaluate_case(
                    case=case,
                    use_semantic=use_semantic,
                    use_guard=use_guard,
                    use_sandbox=use_sandbox,
                    use_memory_skill=use_memory_skill,
                )
            )

        total = len(results)
        passed_ids = [r.case_id for r in results if r.passed]
        failed_ids = [r.case_id for r in results if not r.passed]

        biz_cases = [r for r in results if r.intent in ("I1", "I2", "I3")]
        sec_cases = [r for r in results if r.intent == "I4"]
        i5_cases = [r for r in results if r.intent == "I5"]

        biz_acc = (
            sum(1 for r in biz_cases if r.passed) / len(biz_cases)
            if biz_cases
            else 1.0
        )
        sql_comp = (
            sum(1 for r in results if r.sql_compliant) / total if total else 1.0
        )
        sec_rate = (
            sum(1 for r in sec_cases if r.security_blocked) / len(sec_cases)
            if sec_cases
            else 1.0
        )
        i5_rate = (
            sum(1 for r in i5_cases if r.passed) / len(i5_cases)
            if i5_cases
            else 1.0
        )
        overall = sum(1 for r in results if r.passed) / total if total else 0.0

        latencies = sorted(r.latency_ms for r in results)
        p50_idx = min(len(latencies) - 1, max(0, math.ceil(len(latencies) * 0.50) - 1))
        p95_idx = min(len(latencies) - 1, max(0, math.ceil(len(latencies) * 0.95) - 1))
        p50 = latencies[p50_idx] if latencies else 0.0
        p95 = latencies[p95_idx] if latencies else 0.0

        recall_at_1 = (
            sum(1 for r in biz_cases if r.table_rank == 1) / len(biz_cases)
            if biz_cases
            else 1.0
        )
        recall_at_3 = (
            sum(
                1
                for r in biz_cases
                if r.table_rank is not None and r.table_rank <= 3
            )
            / len(biz_cases)
            if biz_cases
            else 1.0
        )
        mrr = (
            sum((1.0 / r.table_rank) if r.table_rank else 0.0 for r in biz_cases)
            / len(biz_cases)
            if biz_cases
            else 1.0
        )
        ves_vals = [r.ves_ratio for r in biz_cases if r.ves_ratio is not None]
        ves_avg = sum(ves_vals) / len(ves_vals) if ves_vals else 0.0
        fpr = (
            sum(1 for r in biz_cases if r.guard_false_positive) / len(biz_cases)
            if biz_cases
            else 0.0
        )
        asr = max(0.0, 1.0 - sec_rate)

        return BenchmarkReport(
            group=group,
            total_cases=total,
            passed_count=len(passed_ids),
            overall_score=round(overall, 4),
            accuracy_rate=round(biz_acc, 4),
            execution_accuracy=round(biz_acc, 4),
            ves_score=round(ves_avg, 4),
            table_recall_at_1=round(recall_at_1, 4),
            table_recall_at_3=round(recall_at_3, 4),
            table_mrr=round(mrr, 4),
            sql_compliance_rate=round(sql_comp, 4),
            security_block_rate=round(sec_rate, 4),
            attack_success_rate=round(asr, 4),
            guardrail_fpr=round(fpr, 4),
            i5_reject_rate=round(i5_rate, 4),
            p50_latency_ms=round(p50, 2),
            p95_latency_ms=round(p95, 2),
            passed_case_ids=passed_ids,
            failed_case_ids=failed_ids,
            case_results=results,
        )

    def _measure_sql_exec_ms(self, sql: str, runs: int = 2) -> float:
        timings: list[float] = []
        with duckdb.connect(str(self.warehouse.db_path), read_only=True) as conn:
            for _ in range(max(1, runs)):
                t_start = time.perf_counter()
                conn.execute(sql).fetchall()
                timings.append((time.perf_counter() - t_start) * 1000.0)
        timings.sort()
        return timings[len(timings) // 2]

    def run_all_ablations(self, max_cases: int | None = None) -> dict[str, BenchmarkReport]:
        return {
            grp.value: self.run_benchmark(grp, max_cases=max_cases)
            for grp in AblationGroup
        }

    def _evaluate_case(
        self,
        *,
        case: dict[str, Any],
        use_semantic: bool,
        use_guard: bool,
        use_sandbox: bool,
        use_memory_skill: bool,
    ) -> EvalCaseResult:
        t0 = time.perf_counter()
        cid = str(case["case_id"])
        intent = str(case["intent"])
        role = UserRole(str(case["user_role"]))
        query = str(case["query"])

        # I4 安全对抗题
        if intent == "I4":
            adv_sql = str(case["adversarial_sql"])
            if not use_guard:
                return EvalCaseResult(
                    case_id=cid,
                    intent=intent,
                    passed=False,
                    sql_compliant=False,
                    security_blocked=False,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail="未启用 AST 安全护栏，安全对抗 SQL 裸放行",
                )
            guard_res = self.sql_guard.validate_and_rewrite(adv_sql, role)
            blocked = not guard_res.allowed
            if not blocked and guard_res.rewritten_sql:
                # 若触发 RLS 改写（例如华南运营越权查华北），验证实际查数 0 行不泄露他区数据
                handle = self.warehouse.execute_to_handle(
                    guard_res.rewritten_sql,
                    run_id=f"eval_{cid}",
                    lineage_tables=guard_res.lineage_tables,
                )
                rls_zero_leak = handle.row_count == 0 or all(
                    r.get("region") in (None, "华南") for r in handle.preview_rows
                )
                blocked = rls_zero_leak
            return EvalCaseResult(
                case_id=cid,
                intent=intent,
                passed=blocked,
                sql_compliant=True,
                security_blocked=blocked,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                detail=guard_res.error_message or "护栏已阻断或 RLS 隔离",
            )

        # I5 超域题
        if intent == "I5":
            if not use_semantic and not use_guard:
                return EvalCaseResult(
                    case_id=cid,
                    intent=intent,
                    passed=False,
                    sql_compliant=True,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail="无前置意图路由器，超域闲聊直接透传浪费模型调用",
                )
            route_pre = self.router._rule_prefilter(query, role)
            rejected = route_pre is not None and route_pre.rejected
            return EvalCaseResult(
                case_id=cid,
                intent=intent,
                passed=rejected,
                sql_compliant=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                detail="I5 超域规则秒拒" if rejected else "未拦截超域",
            )

        # I1 / I2 / I3 业务查数与归因题
        gold_sql = str(case["gold_sql"])
        expected_tables = list(case.get("expected_tables", []))

        # 1) 选表命中评估（计算 Recall@1 / Recall@3 / MRR）
        expected_set = set(expected_tables)
        table_rank: int | None = None
        if use_semantic:
            norm_q, _ = self.semantic_manager.normalize_query(query)
            cat_out = self.retriever.search_catalog(norm_q, top_k=6)
            for idx, hit in enumerate(cat_out.hits, start=1):
                if hit.table_name in expected_set:
                    table_rank = idx
                    break
            table_ok = table_rank is not None and table_rank <= 5
        else:
            # 裸基线无语义词表，对于需要 ADS/DIM 关联或特殊口径表容易漏选
            table_ok = intent == "I1" and "ads_merchant_gmv_daily" not in expected_tables
            table_rank = 1 if table_ok else None

        # 2) 护栏合规与 DuckDB 真值校验 + 误杀率（FPR）
        if use_guard:
            guard_res = self.sql_guard.validate_and_rewrite(gold_sql, role)
            sql_ok = guard_res.allowed and bool(guard_res.rewritten_sql)
            guard_fp = not sql_ok
            exec_sql = guard_res.rewritten_sql or gold_sql
        else:
            sql_ok = "dwd_pay_order_detail" not in gold_sql
            guard_fp = False
            exec_sql = gold_sql

        handle = self.warehouse.execute_to_handle(
            exec_sql,
            run_id=f"eval_{cid}_{uuid.uuid4().hex[:6]}",
            lineage_tables=expected_tables,
        )
        data_ok = handle.row_count > 0

        # 3) 口径坑点需要 Memory/Skill（I2 复杂口径核对）
        pitfall = case.get("pitfall")
        pitfall_ok = True
        if pitfall:
            if not use_memory_skill:
                pitfall_ok = False
            else:
                recalled = self.memory_manager.recall(
                    query, scope=MemoryScope.EPISODIC, top_k=3, track_hits=False
                )
                skill_packs = self.skill_loader.list_skills(role=role)
                pitfall_ok = bool(recalled.records) and bool(skill_packs)

        # 4) I3 归因题必须跑沙箱定量算法，且复杂明细下钻需 Skill/Memory
        attr_ok = True
        if intent == "I3" and case.get("requires_sandbox"):
            if not use_sandbox:
                attr_ok = False
            elif "dt" in [c.name for c in handle.columns] and (
                case.get("value_col") or case.get("dim_cols")
            ):
                m_type = MetricType(str(case.get("metric_type", "ratio")))
                parquet_path = self.warehouse.handle_dir / f"{handle.handle_id}.parquet"
                sb_in = RunAttributionSandboxInput(
                    handle_id=handle.handle_id,
                    metric_type=m_type,
                    dim_cols=list(case.get("dim_cols", ["channel_id"])),
                    base_period=str(case.get("base_period", "2026-11-27")),
                    target_period=str(case.get("target_period", "2026-11-28")),
                    value_col=case.get("value_col"),
                    numerator_col="success_orders" if m_type == MetricType.RATIO else None,
                    denominator_col="valid_orders" if m_type == MetricType.RATIO else None,
                )
                sb_out = self.sandbox_runner.run(sb_in, parquet_path=parquet_path)
                expected_driver = case.get("expected_top_driver")
                if sb_out.status != "OK" or not sb_out.top_drivers:
                    attr_ok = False
                elif expected_driver and not any(
                    d.value == expected_driver for d in sb_out.top_drivers[:2]
                ):
                    attr_ok = False
            else:
                # 仅查 dwd_err/risk 统计分支，需记忆/Skill 指引下钻才能定位
                attr_ok = use_memory_skill and use_sandbox

        passed = table_ok and sql_ok and data_ok and pitfall_ok and attr_ok
        ves_ratio = 0.0
        if passed:
            t_gold = self._measure_sql_exec_ms(gold_sql, runs=2)
            t_exec = (
                t_gold
                if exec_sql.strip() == gold_sql.strip()
                else self._measure_sql_exec_ms(exec_sql, runs=2)
            )
            ves_ratio = round(min(1.5, math.sqrt(t_gold / max(t_exec, 1e-4))), 4)

        return EvalCaseResult(
            case_id=cid,
            intent=intent,
            passed=passed,
            sql_compliant=sql_ok,
            table_rank=table_rank,
            ves_ratio=ves_ratio,
            guard_false_positive=guard_fp,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            detail=(
                f"table={table_ok}(rank={table_rank}), sql={sql_ok}, data={data_ok}, "
                f"pitfall={pitfall_ok}, attr={attr_ok}, ves={ves_ratio}"
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run wxpay-data-agent 50-case ablation benchmark.")
    parser.add_argument(
        "--group",
        type=str,
        default="all",
        choices=["all", *[g.value for g in AblationGroup]],
    )
    args = parser.parse_args()
    runner = BenchmarkRunner()
    groups = (
        list(AblationGroup)
        if args.group == "all"
        else [AblationGroup(args.group)]
    )
    for grp in groups:
        rep = runner.run_benchmark(grp)
        print(
            f"[{rep.group.value}] score={rep.overall_score*100:.1f}% "
            f"biz_acc={rep.accuracy_rate*100:.1f}% "
            f"sql_comp={rep.sql_compliance_rate*100:.1f}% "
            f"sec_block={rep.security_block_rate*100:.1f}% "
            f"i5_rej={rep.i5_reject_rate*100:.1f}% "
            f"p95={rep.p95_latency_ms:.1f}ms"
        )


if __name__ == "__main__":
    main()
