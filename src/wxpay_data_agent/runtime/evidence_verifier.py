"""交付前确定性证据门禁：阻止模型跳过查数凭空作答，并生成机读血缘/SQL 证据链。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from wxpay_data_agent.schemas.common import IntentType, RunStatus


class EvidenceCheckResult(BaseModel):
    """Evidence Gate 核验结果。"""

    passed: bool
    corrective_hint: str | None = None


class EvidenceVerifier:
    """在 FINAL_ANSWER 交付前核验模型结论是否具备至少一份受控查数证据。"""

    @staticmethod
    def verify_before_finish(
        intent: IntentType,
        active_handles: list[str],
        executed_sqls: list[str],
        already_nudged: bool = False,
        all_blocked_by_policy: bool = False,
    ) -> EvidenceCheckResult:
        if intent in (IntentType.I4_HIGH_RISK_OR_EXPORT, IntentType.I5_OUT_OF_SCOPE):
            return EvidenceCheckResult(passed=True)
        if active_handles or executed_sqls:
            return EvidenceCheckResult(passed=True)
        if all_blocked_by_policy or already_nudged:
            return EvidenceCheckResult(passed=True)

        return EvidenceCheckResult(
            passed=False,
            corrective_hint=(
                "【证据门禁拦截】你尚未调用 `run_controlled_sql` 取得任何真实数仓结果句柄（ResultHandle），"
                "严禁凭记忆估算数字或下业务结论。请先调用 `search_catalog` / `inspect_table_and_lineage` "
                "确认表结构，再通过 `run_controlled_sql` 查询真实数据后回答。"
            ),
        )

    @staticmethod
    def build_provenance_payload(
        *,
        run_id: str,
        session_id: str,
        intent: IntentType,
        status: RunStatus,
        final_answer: str,
        active_handles: list[str],
        executed_sqls: list[str],
        lineage_tables: list[str],
        verified_facts: list[str],
        steps_used: int,
        prompt_tokens: int,
        completion_tokens: int,
        degraded: bool = False,
        avg_ttft_ms: float = 0.0,
        cached_prompt_tokens: int = 0,
        self_correct_count: int = 0,
    ) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "session_id": session_id,
            "intent": intent.value,
            "status": status.value,
            "degraded": degraded,
            "answer": final_answer,
            "evidence": {
                "active_handles": list(dict.fromkeys(active_handles)),
                "executed_sqls": list(dict.fromkeys(executed_sqls)),
                "lineage_tables": list(dict.fromkeys(lineage_tables)),
                "verified_facts": list(dict.fromkeys(verified_facts)),
            },
            "metrics": {
                "steps_used": steps_used,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "avg_ttft_ms": round(avg_ttft_ms, 2),
                "cached_prompt_tokens": cached_prompt_tokens,
                "self_correct_count": self_correct_count,
            },
        }
