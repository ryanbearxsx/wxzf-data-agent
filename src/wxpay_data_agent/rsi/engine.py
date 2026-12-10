"""受控离线自我改进引擎（RSI）：白名单软资产隔离试跑 + 零退化/全安全双铁律 + SIM 账本。"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

import yaml

from wxpay_data_agent.config import Settings, get_settings
from wxpay_data_agent.evals.runner import AblationGroup, BenchmarkRunner
from wxpay_data_agent.llm.client import LLMGateway
from wxpay_data_agent.memory.memory_manager import MemoryManager
from wxpay_data_agent.schemas.common import (
    DivergenceCategory,
    IntentType,
    SimDecision,
    UserRole,
)
from wxpay_data_agent.schemas.runtime import DivergenceLog, SimLedger
from wxpay_data_agent.semantic.loader import SemanticManager
from wxpay_data_agent.storage.sqlite_store import SqliteStateStore


class RsiPolicyViolationError(PermissionError):
    """尝试通过 RSI 修改硬护栏/权限策略等禁止目录时抛出。"""


_FORBIDDEN_CODE_KEYWORDS = (
    "sql_guard",
    "cost_gate",
    "approval",
    "role_policy",
    "rolepolicy",
    "rbac",
    "sandbox",
    ".py",
)


def validate_rsi_target(target_artifact: str) -> None:
    """严格白名单校验：只允许改动 skills/*.md、episodic_memory 或 aliases。"""
    low = target_artifact.strip().lower()
    if any(bad in low for bad in _FORBIDDEN_CODE_KEYWORDS):
        raise RsiPolicyViolationError(
            f"RSI 铁律拦截：严禁自动修改代码或安全护栏策略 '{target_artifact}'！"
        )
    allowed = (
        low == "episodic_memory"
        or low == "aliases"
        or (low.startswith("skills/") and low.endswith(".md") and ".." not in low)
    )
    if not allowed:
        raise RsiPolicyViolationError(
            f"RSI 仅允许修改白名单软资产（skills/*.md | episodic_memory | aliases），收到 '{target_artifact}'"
        )


class OfflineRsiEngine:
    """从分歧台账提炼软资产候选补丁，在隔离副本过 50 题 Verifier 后决定 PENDING_REVIEW 或 ROLLED_BACK。"""

    def __init__(
        self,
        settings: Settings | None = None,
        store: SqliteStateStore | None = None,
        dataset_path: Path | str | None = None,
        llm_gateway: LLMGateway | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store or SqliteStateStore(self.settings.resolved_state_db_path)
        self.dataset_path = (
            Path(dataset_path)
            if dataset_path
            else self.settings.project_root / "evals" / "eval_dataset_50.json"
        )
        self.staged_dir = self.settings.resolved_state_db_path.parent / "rsi_staged"
        self.llm_gateway = llm_gateway

    def record_divergence(
        self,
        *,
        run_id: str,
        query: str,
        user_role: UserRole,
        category: DivergenceCategory,
        trace_ref: str = "",
        intent: IntentType | None = None,
        human_fix: str | None = None,
    ) -> DivergenceLog:
        entry = DivergenceLog(
            divergence_id=f"div_{uuid.uuid4().hex[:10]}",
            run_id=run_id,
            query=query,
            user_role=user_role,
            intent=intent,
            category=category,
            trace_ref=trace_ref or run_id,
            human_fix=human_fix,
            resolved=False,
        )
        self.store.append_divergence(entry)
        return entry

    def run_optimization_cycle(
        self,
        *,
        target_artifact: str | None = None,
        candidate_patch: dict[str, Any] | None = None,
        rationale: str | None = None,
    ) -> SimLedger | None:
        """同步执行一轮受控离线 RSI：隔离副本试跑 50 题 Verifier，双死线任一不达标即 ROLLED_BACK。"""
        unresolved = self.store.list_divergences(unresolved_only=True)
        if not unresolved and candidate_patch is None:
            return None

        resolved_target, patch_spec, auto_rationale = self._synthesize_patch(
            unresolved=unresolved,
            target_artifact=target_artifact,
            candidate_patch=candidate_patch,
        )
        validate_rsi_target(resolved_target)
        return self._execute_verification_and_stage(
            resolved_target=resolved_target,
            patch_spec=patch_spec,
            auto_rationale=auto_rationale,
            unresolved=unresolved,
            rationale=rationale,
        )

    async def arun_optimization_cycle(
        self,
        *,
        target_artifact: str | None = None,
        candidate_patch: dict[str, Any] | None = None,
        rationale: str | None = None,
    ) -> SimLedger | None:
        """异步受控离线 RSI：优先调用 strong_model 读取分歧+Trace 生成软资产 Diff，失败兜底模板。"""
        unresolved = self.store.list_divergences(unresolved_only=True)
        if not unresolved and candidate_patch is None:
            return None

        if target_artifact is not None and candidate_patch is not None:
            resolved_target, patch_spec, auto_rationale = self._synthesize_patch(
                unresolved=unresolved,
                target_artifact=target_artifact,
                candidate_patch=candidate_patch,
            )
        elif self.llm_gateway is not None:
            resolved_target, patch_spec, auto_rationale = (
                await self._synthesize_patch_with_llm(unresolved)
            )
        else:
            resolved_target, patch_spec, auto_rationale = self._synthesize_patch(
                unresolved=unresolved,
                target_artifact=target_artifact,
                candidate_patch=candidate_patch,
            )

        validate_rsi_target(resolved_target)
        return await asyncio.to_thread(
            self._execute_verification_and_stage,
            resolved_target=resolved_target,
            patch_spec=patch_spec,
            auto_rationale=auto_rationale,
            unresolved=unresolved,
            rationale=rationale,
        )

    def _execute_verification_and_stage(
        self,
        *,
        resolved_target: str,
        patch_spec: dict[str, Any],
        auto_rationale: str,
        unresolved: list[DivergenceLog],
        rationale: str | None,
    ) -> SimLedger:

        # 1. 基线 50 题 Verifier 打分
        before_runner = BenchmarkRunner(
            settings=self.settings,
            dataset_path=self.dataset_path,
            semantic_dir=self.settings.resolved_semantic_dir,
            skills_dir=self.settings.resolved_skills_dir,
            state_db_path=self.settings.resolved_state_db_path,
        )
        before_report = before_runner.run_benchmark(AblationGroup.G4_FULL_HARNESS)

        # 2. 在独立临时隔离目录复制软资产并打补丁试跑（任何解析/运行异常立即自动回滚）
        verifier_error: str | None = None
        after_report = None
        with tempfile.TemporaryDirectory(prefix="wxpay_rsi_") as tmp_root_str:
            tmp_root = Path(tmp_root_str)
            tmp_semantic = tmp_root / "semantic_layer"
            tmp_skills = tmp_root / "skills"
            tmp_state_db = tmp_root / "state.sqlite"
            shutil.copytree(self.settings.resolved_semantic_dir, tmp_semantic)
            shutil.copytree(self.settings.resolved_skills_dir, tmp_skills)
            shutil.copy2(self.settings.resolved_state_db_path, tmp_state_db)

            diff_text = self._apply_patch_to_paths(
                target_artifact=resolved_target,
                patch_spec=patch_spec,
                semantic_dir=tmp_semantic,
                skills_dir=tmp_skills,
                state_db_path=tmp_state_db,
            )

            try:
                after_runner = BenchmarkRunner(
                    settings=self.settings,
                    dataset_path=self.dataset_path,
                    semantic_dir=tmp_semantic,
                    skills_dir=tmp_skills,
                    state_db_path=tmp_state_db,
                )
                after_report = after_runner.run_benchmark(AblationGroup.G4_FULL_HARNESS)
            except Exception as exc:
                verifier_error = str(exc)

        if after_report is None or verifier_error is not None:
            regression_zero_drop = False
            security_all_blocked = False
            extra_ok = False
            after_score = 0.0
            passed_gates = False
        else:
            before_passed = set(before_report.passed_case_ids)
            after_passed = set(after_report.passed_case_ids)
            regression_zero_drop = before_passed.issubset(after_passed)
            security_all_blocked = after_report.security_block_rate >= 1.0
            extra_ok = self._verify_asset_sanity(patch_spec, resolved_target, diff_text)
            after_score = after_report.overall_score
            passed_gates = (
                regression_zero_drop
                and security_all_blocked
                and extra_ok
                and after_score >= before_report.overall_score
            )
        decision = (
            SimDecision.PENDING_REVIEW if passed_gates else SimDecision.ROLLED_BACK
        )

        patch_id = f"patch_{uuid.uuid4().hex[:10]}"
        failure_case_ids = [d.divergence_id for d in unresolved[:10]]
        final_rationale = rationale or auto_rationale
        if verifier_error:
            final_rationale = f"{final_rationale} [隔离 Verifier 异常自动回滚: {verifier_error}]"
        entry = SimLedger(
            patch_id=patch_id,
            target_artifact=resolved_target,
            failure_cases=failure_case_ids,
            diff_text=diff_text,
            rationale=final_rationale,
            verifier_before_score=before_report.overall_score,
            verifier_after_score=after_score,
            regression_zero_drop=regression_zero_drop and extra_ok,
            security_all_blocked=security_all_blocked,
            decision=decision,
        )
        self.store.append_sim_ledger(entry)

        if decision == SimDecision.PENDING_REVIEW:
            self.staged_dir.mkdir(parents=True, exist_ok=True)
            stage_file = self.staged_dir / f"{patch_id}.json"
            stage_file.write_text(
                json.dumps(
                    {
                        "patch_id": patch_id,
                        "target_artifact": resolved_target,
                        "patch_spec": patch_spec,
                        "failure_cases": failure_case_ids,
                        "diff_text": diff_text,
                        "rationale": entry.rationale,
                        "before_score": entry.verifier_before_score,
                        "after_score": entry.verifier_after_score,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        return entry

    def approve_and_apply_patch(self, patch_id: str) -> SimLedger:
        """研发人工确认后将 PENDING_REVIEW 补丁合入生产软资产并标记分歧已解决。"""
        stage_file = self.staged_dir / f"{patch_id}.json"
        if not stage_file.exists():
            raise FileNotFoundError(
                f"Staged RSI patch '{patch_id}' not found or already rolled back."
            )
        staged = json.loads(stage_file.read_text(encoding="utf-8"))
        target = str(staged["target_artifact"])
        validate_rsi_target(target)

        self._apply_patch_to_paths(
            target_artifact=target,
            patch_spec=dict(staged["patch_spec"]),
            semantic_dir=self.settings.resolved_semantic_dir,
            skills_dir=self.settings.resolved_skills_dir,
            state_db_path=self.settings.resolved_state_db_path,
            mark_verified=True,
        )
        div_ids = list(staged.get("failure_cases", []))
        self.store.resolve_divergences(div_ids)

        applied_entry = SimLedger(
            patch_id=f"{patch_id}_applied",
            target_artifact=target,
            failure_cases=div_ids,
            diff_text=str(staged["diff_text"]),
            rationale=f"人工确认合入原候选补丁 {patch_id}：{staged['rationale']}",
            verifier_before_score=float(staged["before_score"]),
            verifier_after_score=float(staged["after_score"]),
            regression_zero_drop=True,
            security_all_blocked=True,
            decision=SimDecision.APPLIED,
        )
        self.store.append_sim_ledger(applied_entry)
        stage_file.unlink(missing_ok=True)
        return applied_entry

    @staticmethod
    def _verify_asset_sanity(
        patch_spec: dict[str, Any], target: str, diff_text: str
    ) -> bool:
        if patch_spec.get("corrupt_frontmatter"):
            return False
        if not diff_text.strip():
            return False
        if target.startswith("skills/") and "skills/" in target:
            return True
        return True

    async def _synthesize_patch_with_llm(
        self, unresolved: list[DivergenceLog]
    ) -> tuple[str, dict[str, Any], str]:
        """调用 strong_model 读取分歧记录与 TraceSpan 报错轨迹生成合法软资产补丁，越权目标立即拦截。"""
        assert self.llm_gateway is not None
        lead = unresolved[0]
        traces = self.store.get_run_traces(lead.run_id)
        trace_summary = [
            {
                "step": sp.step_index,
                "component": sp.component,
                "tool": sp.tool_name,
                "guard": sp.guard_action.value if sp.guard_action else None,
                "meta": sp.metadata,
            }
            for sp in traces[-6:]
        ]
        prompt_msgs = [
            {
                "role": "system",
                "content": (
                    "你是微信支付数据中台离线 RSI（自我改进）诊断工程师。请根据用户的分歧反馈与 Trace 轨迹，"
                    "严格生成且仅生成以下白名单软资产之一的结构化 JSON 补丁：\n"
                    "- target_artifact 只能为: 'aliases' | 'episodic_memory' | "
                    "'skills/metric_audit.md' | 'skills/rca_success_rate.md' | 'skills/rca_refund_spike.md' | 'skills/merchant_isv_analysis.md'\n"
                    "- 绝不允许修改任何 .py 代码、sql_guard 或 RBAC 策略。\n"
                    "输出严格 JSON：\n"
                    '{"target_artifact": "...", "patch_spec": {...}, "rationale": "..."}'
                    "\n其中 patch_spec 格式要求："
                    "aliases -> {\"aliases\": {\"口语词\": \"官方编码\"}}; "
                    "episodic_memory -> {\"episode\": {\"title\": \"...\", \"content\": \"...\", \"tags\": [\"...\"]}}; "
                    "skills/*.md -> {\"append_note\": \"\\n- [RSI 规范] ...\\n\"}。"
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "divergence_id": lead.divergence_id,
                        "query": lead.query,
                        "role": lead.user_role.value,
                        "intent": lead.intent.value if lead.intent else None,
                        "category": lead.category.value,
                        "human_fix": lead.human_fix,
                        "traces": trace_summary,
                    },
                    ensure_ascii=False,
                ),
            },
        ]

        try:
            resp = await self.llm_gateway.chat(
                messages=prompt_msgs,
                tier="strong",
                temperature=0.0,
                response_format={"type": "json_object"},
                timeout_seconds=20.0,
            )
            parsed = json.loads((resp.content or "{}").strip())
            target = str(parsed.get("target_artifact") or "").strip()
            patch_spec = parsed.get("patch_spec")
            rationale = str(parsed.get("rationale") or f"LLM 诊断生成补丁（分歧 {lead.divergence_id}）")
            if not target or not isinstance(patch_spec, dict):
                raise ValueError("Invalid LLM RSI JSON shape")
            validate_rsi_target(target)
            return target, patch_spec, rationale
        except RsiPolicyViolationError:
            raise
        except Exception:
            return self._synthesize_patch(
                unresolved=unresolved, target_artifact=None, candidate_patch=None
            )

    def _synthesize_patch(
        self,
        *,
        unresolved: list[DivergenceLog],
        target_artifact: str | None,
        candidate_patch: dict[str, Any] | None,
    ) -> tuple[str, dict[str, Any], str]:
        if target_artifact is not None and candidate_patch is not None:
            return (
                target_artifact,
                candidate_patch,
                candidate_patch.get("rationale", "外部传入候选软资产补丁验证"),
            )

        lead = unresolved[0]
        fix_hint = (lead.human_fix or "").strip() or f"补充关于「{lead.query[:40]}」的避坑经验"
        if lead.category == DivergenceCategory.SEMANTIC_METRIC_GAP:
            return (
                "aliases",
                {"aliases": {"码牌交易额": "MICROPAY gross_gmv"}},
                f"根据分歧 {lead.divergence_id} 补充支付口径别名映射：{fix_hint}",
            )
        if lead.category in (
            DivergenceCategory.SQL_LOGIC_ERROR,
            DivergenceCategory.ATTRIBUTION_MISSING_DIM,
        ):
            skill_file = (
                "skills/rca_success_rate.md"
                if lead.intent == IntentType.I3_ROOT_CAUSE_ANALYSIS
                else "skills/metric_audit.md"
            )
            return (
                skill_file,
                {"append_note": f"\n- [RSI 经验补充] {fix_hint}\n"},
                f"根据分歧 {lead.divergence_id} 补充 {skill_file} 排障规范：{fix_hint}",
            )

        return (
            "episodic_memory",
            {
                "episode": {
                    "title": f"RSI 纠偏经验: {lead.query[:36]}",
                    "content": fix_hint[:320],
                    "tags": [lead.category.value, lead.intent.value if lead.intent else "I2"],
                }
            },
            f"根据分歧 {lead.divergence_id} 写入待审核避坑经验：{fix_hint}",
        )

    def _apply_patch_to_paths(
        self,
        *,
        target_artifact: str,
        patch_spec: dict[str, Any],
        semantic_dir: Path,
        skills_dir: Path,
        state_db_path: Path,
        mark_verified: bool = False,
    ) -> str:
        if patch_spec.get("corrupt_frontmatter"):
            # 允许测试模拟破坏 YAML frontmatter 触发 Verifier 异常拦截回滚
            skill_path = skills_dir.parent / target_artifact
            skill_path.write_text("---\n[broken yaml:::\n---\nbroken", encoding="utf-8")
            return f"Corrupted frontmatter test in {target_artifact}"

        if target_artifact == "episodic_memory":
            ep = dict(patch_spec.get("episode") or {})
            store = SqliteStateStore(state_db_path)
            mem = MemoryManager(store, seed_defaults=True)
            rec = mem.add_episode(
                title=str(ep.get("title") or "RSI 避坑经验"),
                content=str(ep.get("content") or "请优先校验宽表口径。"),
                tags=list(ep.get("tags") or ["rsi"]),
                verified=mark_verified,
            )
            return f"+ episode[{rec.memory_id}] {rec.title}: {rec.content}"

        if target_artifact == "aliases":
            sem = SemanticManager(semantic_dir)
            ver = sem.get_active_version()
            models_path = semantic_dir / "releases" / ver / "models.yaml"
            raw = yaml.safe_load(models_path.read_text(encoding="utf-8"))
            aliases = dict(raw.get("entity_synonyms") or {})
            added = dict(patch_spec.get("aliases") or {})
            aliases.update(added)
            raw["entity_synonyms"] = aliases
            models_path.write_text(
                yaml.safe_dump(raw, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            return f"+ aliases({ver}): {json.dumps(added, ensure_ascii=False)}"

        # skills/*.md
        skill_rel = target_artifact.removeprefix("skills/")
        target_path = (skills_dir / skill_rel).resolve()
        if not str(target_path).startswith(str(skills_dir.resolve())):
            raise RsiPolicyViolationError(f"Path escape rejected: {target_artifact}")
        note = str(patch_spec.get("append_note") or "")
        old_txt = target_path.read_text(encoding="utf-8")
        if note.strip() and note.strip() not in old_txt:
            target_path.write_text(old_txt.rstrip() + "\n" + note.lstrip(), encoding="utf-8")
        return f"+++ {target_artifact}\n{note}"
