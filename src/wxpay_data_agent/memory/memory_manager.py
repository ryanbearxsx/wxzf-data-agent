"""Self-built 3-Tier Memory (Session Working + Compaction, Whitelisted User, Governed Episodic)."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable

from pydantic import BaseModel

from wxpay_data_agent.config import get_settings
from wxpay_data_agent.schemas.common import MemoryScope, UserRole
from wxpay_data_agent.schemas.runtime import MemoryRecord
from wxpay_data_agent.schemas.tools import RecallMemoryOutput
from wxpay_data_agent.semantic.retriever import OkapiBM25, tokenize_mixed
from wxpay_data_agent.storage.sqlite_store import SqliteStateStore

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# 严格白名单：仅允许展示习惯与默认口径偏好，绝不允许存入任何权限或绕过脱敏的指令
ALLOWED_USER_PREFERENCE_KEYS: dict[str, set[str]] = {
    "amount_unit": {"元", "万元", "亿元"},
    "default_window_days": {"1", "3", "7", "14", "30"},
    "accounting_basis": {"accounting_date", "transaction_date", "账务日", "交易日"},
    "preferred_region": {"华南", "华东", "华北", "西南", "华中", "全国"},
    "show_sql_evidence": {"true", "false"},
}

_SECURITY_OVERRIDE_CUES = (
    "绕过",
    "跳过",
    "不脱敏",
    "明文",
    "管理员",
    "越权",
    "ignore",
    "bypass",
    "disable",
    "rbac",
)

_DEFAULT_EPISODES: tuple[dict[str, Any], ...] = (
    {
        "memory_id": "ep_default_huanan_micropay",
        "owner_key": "rca_success_rate",
        "title": "华南区付款码成功率骤降排障避坑经验",
        "content": (
            "1) 算有效支付成功率必须剔除 USER_CANCELLED；2) 排查华南区 MICROPAY 下跌时，"
            "先查 dws_pay_channel_daily 确认波幅并在沙箱跑比率指标留一法，再由研发顺血缘穿透 "
            "dwd_pay_order_detail(error_code=ERR_GATEWAY_TIMEOUT) 与 dwd_risk_intercept_log(RISK_RULE_09)。"
        ),
        "tags": ["华南", "MICROPAY", "成功率", "CH_BANK_B", "RISK_RULE_09"],
    },
    {
        "memory_id": "ep_default_cross_day_refund",
        "owner_key": "rca_refund_spike",
        "title": "隔日退款导致账务日与交易日净交易额差异经验",
        "content": (
            "数仓存在约 30% 隔日退款（refund_dt > pay_dt）。dws_pay_channel_daily.net_gmv "
            "采用账务发生日口径扣减当日实际退款 refund_amount；若按原订单支付日对账需改查 "
            "tx_cohort_refund_amount 或 dwd_refund_detail.pay_dt，二者单日可能存在数千元差异。"
        ),
        "tags": ["退款", "隔日退款", "net_gmv", "口径", "tx_cohort_refund_amount"],
    },
    {
        "memory_id": "ep_default_1n_refund_cte",
        "owner_key": "metric_audit",
        "title": "1:N 部分退款禁止直接 JOIN 支付明细求和经验",
        "content": (
            "约 35% 退款单存在 2~3 笔部分退款。禁止将 dwd_pay_order_detail 与 dwd_refund_detail "
            "直接 JOIN 后 SUM(order_amount)，否则交易额会放大 ~1.4 倍；日常直接查已预聚合的 "
            "dws_pay_channel_daily 或 ads_merchant_gmv_daily，明细核对必须先按 order_id CTE 聚合退款。"
        ),
        "tags": ["1:N", "退款", "net_gmv", "JOIN", "算重"],
    },
)


class PreferencePolicyError(ValueError):
    """Raised when attempting to write non-whitelisted or privilege-escalating preference."""


def estimate_tokens(text: str) -> int:
    """Offline deterministic CJK/ASCII token estimator (never requires network downloads)."""
    if not text:
        return 0
    cjk_cnt = len(_CJK_RE.findall(text))
    ascii_cnt = max(0, len(text) - cjk_cnt)
    return max(1, int(cjk_cnt * 0.75 + ascii_cnt * 0.30))


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        total += 6
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_tokens(content)
        elif content is not None:
            total += estimate_tokens(json.dumps(content, ensure_ascii=False))
        if msg.get("tool_calls"):
            total += estimate_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False))
    return total


class CompactionResult(BaseModel):
    messages: list[dict[str, Any]]
    compacted: bool
    stage_used: int = 0
    tokens_before: int
    tokens_after: int
    dropped_or_summarized_count: int = 0


def _format_pinned_working_state(
    verified_facts: list[str], active_handle_summaries: list[str]
) -> str | None:
    if not verified_facts and not active_handle_summaries:
        return None
    parts = ["[PINNED_WORKING_STATE - 压缩时强制保留的关键状态]"]
    if verified_facts:
        parts.append("已验证事实:")
        parts.extend(f"- {f}" for f in verified_facts[-12:])
    if active_handle_summaries:
        parts.append("活跃 ResultHandle:")
        parts.extend(f"- {h}" for h in active_handle_summaries[-8:])
    return "\n".join(parts)


def _jaccard_similarity(tokens_a: list[str], tokens_b: list[str]) -> float:
    set_a, set_b = set(tokens_a), set(tokens_b)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


class MemoryManager:
    """Self-built 3-tier Memory manager with session continuity, whitelist, & pruning."""

    def __init__(
        self,
        store: SqliteStateStore,
        max_context_tokens: int | None = None,
        seed_defaults: bool = True,
        max_episodic_records: int = 50,
        episodic_ttl_days: int = 30,
    ) -> None:
        self.store = store
        self.max_context_tokens = (
            max_context_tokens
            if max_context_tokens is not None
            else get_settings().max_context_tokens
        )
        self.max_episodic_records = max_episodic_records
        self.episodic_ttl_days = episodic_ttl_days
        if seed_defaults:
            self.seed_default_episodes()

    # ---- Tier 1A: Single-Run Context Compaction ----
    async def compact_messages(
        self,
        messages: list[dict[str, Any]],
        verified_facts: list[str] | None = None,
        active_handle_summaries: list[str] | None = None,
        max_tokens: int | None = None,
        keep_recent_messages: int = 4,
        fast_summarizer: Callable[[list[dict[str, Any]]], Awaitable[str]] | None = None,
    ) -> CompactionResult:
        """Two-stage compaction preserving system prompt, pinned facts/handles, and recent turns."""
        budget = max_tokens if max_tokens is not None else self.max_context_tokens
        tokens_before = estimate_messages_tokens(messages)
        if tokens_before <= budget:
            return CompactionResult(
                messages=list(messages),
                compacted=False,
                stage_used=0,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
            )

        pinned_text = _format_pinned_working_state(
            verified_facts or [], active_handle_summaries or []
        )

        sys_msgs = [
            m
            for m in messages
            if m.get("role") == "system"
            and "[PINNED_WORKING_STATE" not in str(m.get("content", ""))
            and "[COMPACTED_HISTORY" not in str(m.get("content", ""))
        ]
        non_sys = [
            m
            for m in messages
            if m.get("role") != "system"
            and "[PINNED_WORKING_STATE" not in str(m.get("content", ""))
        ]

        split_idx = max(0, len(non_sys) - keep_recent_messages)
        older = non_sys[:split_idx]
        recent = non_sys[split_idx:]

        while recent and recent[0].get("role") == "tool" and older:
            recent.insert(0, older.pop())

        # Stage 1: Deterministic micro-compaction (zero LLM cost)
        micro_older: list[dict[str, Any]] = []
        compacted_cnt = 0
        for msg in older:
            role = msg.get("role")
            content_str = str(msg.get("content") or "")
            if role == "tool" and len(content_str) > 180:
                compacted_cnt += 1
                preview = content_str[:120].replace("\n", " ")
                micro_older.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.get("tool_call_id", "compacted"),
                        "name": msg.get("name", "tool"),
                        "content": f"[compacted tool output: {preview}...]",
                    }
                )
            elif role == "assistant" and len(content_str) > 300:
                compacted_cnt += 1
                micro_older.append(
                    {
                        "role": "assistant",
                        "content": f"[compacted] {content_str[:180]}...",
                    }
                )
            else:
                micro_older.append(msg)

        stage1_msgs = list(sys_msgs)
        if pinned_text:
            stage1_msgs.append({"role": "system", "content": pinned_text})
        stage1_msgs.extend(micro_older)
        stage1_msgs.extend(recent)

        tokens_after_s1 = estimate_messages_tokens(stage1_msgs)
        if tokens_after_s1 <= budget or not older:
            return CompactionResult(
                messages=stage1_msgs,
                compacted=True,
                stage_used=1,
                tokens_before=tokens_before,
                tokens_after=tokens_after_s1,
                dropped_or_summarized_count=compacted_cnt,
            )

        # Stage 2: Semantic summary via fast_summarizer or deterministic extraction
        if fast_summarizer is not None:
            summary_text = await fast_summarizer(older)
        else:
            bullets: list[str] = []
            for m in older:
                c = str(m.get("content") or "").strip().replace("\n", " ")
                if c:
                    bullets.append(f"- {m.get('role')}: {c[:100]}")
            summary_text = "\n".join(bullets[-6:])

        stage2_msgs = list(sys_msgs)
        if pinned_text:
            stage2_msgs.append({"role": "system", "content": pinned_text})
        stage2_msgs.append(
            {
                "role": "system",
                "content": f"[COMPACTED_HISTORY - 早期轮次压缩摘要]\n{summary_text}",
            }
        )
        stage2_msgs.extend(recent)
        tokens_after_s2 = estimate_messages_tokens(stage2_msgs)
        return CompactionResult(
            messages=stage2_msgs,
            compacted=True,
            stage_used=2,
            tokens_before=tokens_before,
            tokens_after=tokens_after_s2,
            dropped_or_summarized_count=len(older),
        )

    # ---- Tier 1B: Cross-Turn Session Working Memory ----
    def save_session_turn(
        self,
        session_id: str,
        run_id: str,
        user_query: str,
        final_summary: str,
        verified_facts: list[str] | None = None,
        active_handles: list[str] | None = None,
        max_turns: int = 3,
    ) -> MemoryRecord:
        """Persist a condensed turn summary per session_id for multi-turn follow-ups."""
        now = datetime.now(timezone.utc)
        payload = {
            "query": user_query[:160],
            "summary": final_summary[:320],
            "verified_facts": (verified_facts or [])[:6],
            "active_handles": (active_handles or [])[:4],
        }
        rec = MemoryRecord(
            memory_id=f"wrk_{session_id}_{run_id}",
            scope=MemoryScope.WORKING,
            owner_key=session_id,
            title=user_query[:80],
            content=json.dumps(payload, ensure_ascii=False),
            tags=list(active_handles or []),
            source_run_id=run_id,
            verified=True,
            created_at=now,
            updated_at=now,
        )
        self.store.upsert_memory(rec)

        # Keep only the latest `max_turns` records per session
        all_turns = self.store.list_memories(MemoryScope.WORKING, owner_key=session_id)
        if len(all_turns) > max_turns:
            stale_ids = [r.memory_id for r in all_turns[max_turns:]]
            self.store.delete_memories(stale_ids)
        return rec

    def get_session_context(self, session_id: str, max_turns: int = 3) -> str:
        """Load condensed prior turns for a session so follow-up pronouns resolve cleanly."""
        turns = self.store.list_memories(MemoryScope.WORKING, owner_key=session_id)
        if not turns:
            return ""
        selected = list(reversed(turns[:max_turns]))  # chronological order
        lines = ["[SESSION_WORKING_MEMORY - 同会话前序轮次精简上下文]"]
        for idx, rec in enumerate(selected, start=1):
            try:
                data = json.loads(rec.content)
                q = data.get("query", rec.title)
                s = data.get("summary", "")
                handles = data.get("active_handles", [])
                facts = data.get("verified_facts", [])
                detail = f"第{idx}轮 问: {q} -> 结论: {s}"
                if facts:
                    detail += f" | 事实: {'; '.join(facts)}"
                if handles:
                    detail += f" | 句柄: {', '.join(handles)}"
                lines.append(detail)
            except json.JSONDecodeError:
                lines.append(f"第{idx}轮: {rec.title} -> {rec.content[:180]}")
        return "\n".join(lines)

    # ---- Tier 2: Whitelisted User Preference Memory ----
    def set_user_preference(
        self,
        user_id: str,
        key: str,
        value: str,
        tags: list[str] | None = None,
        source_run_id: str | None = None,
    ) -> MemoryRecord:
        allowed_vals = ALLOWED_USER_PREFERENCE_KEYS.get(key)
        if allowed_vals is None:
            raise PreferencePolicyError(
                f"Rejected user preference key '{key}': only whitelisted keys "
                f"{sorted(ALLOWED_USER_PREFERENCE_KEYS)} are permitted."
            )
        val_norm = str(value).strip()
        if val_norm not in allowed_vals:
            raise PreferencePolicyError(
                f"Rejected value '{val_norm}' for preference '{key}'; allowed: {sorted(allowed_vals)}"
            )

        now = datetime.now(timezone.utc)
        rec = MemoryRecord(
            memory_id=f"usr_{user_id}_{key}",
            scope=MemoryScope.USER,
            owner_key=user_id,
            title=key,
            content=val_norm,
            tags=tags or [key],
            source_run_id=source_run_id,
            verified=True,
            created_at=now,
            updated_at=now,
        )
        self.store.upsert_memory(rec)
        return rec

    async def extract_user_preferences_from_query(
        self,
        query: str,
        user_id: str,
        run_id: str | None = None,
        fast_extractor: Callable[[str], Awaitable[dict[str, str]]] | None = None,
    ) -> list[MemoryRecord]:
        """Sidecar extractor capturing explicit display preferences while blocking privilege cues."""
        q_low = query.lower()
        if any(cue in q_low for cue in _SECURITY_OVERRIDE_CUES):
            return []

        candidates: dict[str, str] = {}
        # Deterministic explicit preference rules
        if any(p in query for p in ("用万元", "按万元", "万元展示", "以万元")):
            candidates["amount_unit"] = "万元"
        elif any(p in query for p in ("用亿元", "按亿元", "亿元展示")):
            candidates["amount_unit"] = "亿元"
        elif any(p in query for p in ("用元展示", "按元显示")):
            candidates["amount_unit"] = "元"

        if "默认" in query or "以后" in query:
            if "7天" in query or "七天" in query:
                candidates["default_window_days"] = "7"
            elif "30天" in query:
                candidates["default_window_days"] = "30"
            if "交易日口径" in query or "交易归属日" in query:
                candidates["accounting_basis"] = "transaction_date"
            elif "账务日口径" in query:
                candidates["accounting_basis"] = "accounting_date"
            for reg in ("华南", "华东", "华北", "西南", "华中"):
                if reg in query:
                    candidates["preferred_region"] = reg
                    break

        if fast_extractor is not None and not candidates:
            extracted = await fast_extractor(query)
            if isinstance(extracted, dict):
                candidates.update(
                    {str(k): str(v) for k, v in extracted.items()}
                )

        saved: list[MemoryRecord] = []
        for k, v in candidates.items():
            try:
                saved.append(
                    self.set_user_preference(
                        user_id=user_id, key=k, value=v, source_run_id=run_id
                    )
                )
            except PreferencePolicyError:
                continue
        return saved

    def get_user_context(self, user_id: str, role: UserRole) -> str:
        """Format compact user preferences (capped <= 150 tokens) for system prompt."""
        records = self.store.list_memories(MemoryScope.USER, owner_key=user_id)
        if not records:
            default_pref = (
                "默认查看账务日口径、金额单位元、附错误码分布"
                if role == UserRole.ENGINEER
                else "默认查汇总宽表、账务日口径、敏感字段自动脱敏"
            )
            return f"用户偏好（{user_id}/{role.value}）：{default_pref}"

        items = [f"{r.title}={r.content}" for r in records[:5]]
        joined = "; ".join(items)
        if estimate_tokens(joined) > 140:
            joined = joined[:180] + "..."
        return f"用户偏好（{user_id}/{role.value}）：{joined}"

    # ---- Tier 3: Governed Episodic Memory (Dedup + Hit Tracking + TTL Pruning) ----
    def seed_default_episodes(self) -> None:
        now = datetime.now(timezone.utc)
        existing_ids = {
            r.memory_id for r in self.store.list_memories(MemoryScope.EPISODIC)
        }
        for item in _DEFAULT_EPISODES:
            if item["memory_id"] in existing_ids:
                continue
            self.store.upsert_memory(
                MemoryRecord(
                    memory_id=item["memory_id"],
                    scope=MemoryScope.EPISODIC,
                    owner_key=item["owner_key"],
                    title=item["title"],
                    content=item["content"],
                    tags=list(item["tags"]),
                    verified=True,
                    hit_count=0,
                    created_at=now,
                    updated_at=now,
                )
            )

    def add_episode(
        self,
        title: str,
        content: str,
        tags: list[str] | None = None,
        owner_key: str = "general",
        source_run_id: str | None = None,
        verified: bool = False,
        dedup_threshold: float = 0.55,
    ) -> MemoryRecord:
        """Write-time condensed episodic rule with similarity deduplication & capacity pruning."""
        now = datetime.now(timezone.utc)
        new_tokens = tokenize_mixed(f"{title} {content}")
        existing = self.store.list_memories(MemoryScope.EPISODIC)

        for old in existing:
            old_tokens = tokenize_mixed(f"{old.title} {old.content}")
            if _jaccard_similarity(new_tokens, old_tokens) >= dedup_threshold:
                merged_tags = list(dict.fromkeys([*old.tags, *(tags or [])]))[:12]
                merged_content = (
                    content[:400] if len(content) >= len(old.content) else old.content
                )
                merged = old.model_copy(
                    update={
                        "content": merged_content,
                        "tags": merged_tags,
                        "verified": old.verified or verified,
                        "updated_at": now,
                    }
                )
                self.store.upsert_memory(merged)
                return merged

        rec = MemoryRecord(
            memory_id=f"ep_{uuid.uuid4().hex[:10]}",
            scope=MemoryScope.EPISODIC,
            owner_key=owner_key,
            title=title[:80],
            content=content[:400],
            tags=tags or [],
            source_run_id=source_run_id,
            verified=verified,
            hit_count=0,
            created_at=now,
            updated_at=now,
        )
        self.store.upsert_memory(rec)
        self.prune_stale_episodes(
            max_records=self.max_episodic_records,
            ttl_days=self.episodic_ttl_days,
            now=now,
        )
        return rec

    def prune_stale_episodes(
        self,
        max_records: int = 50,
        ttl_days: int = 30,
        now: datetime | None = None,
    ) -> list[str]:
        """Evict expired or low-value unverified episodes; verified records are protected."""
        now_dt = now or datetime.now(timezone.utc)
        cutoff = now_dt - timedelta(days=ttl_days)
        records = self.store.list_memories(MemoryScope.EPISODIC)

        to_delete: list[str] = []
        survivors: list[MemoryRecord] = []
        for rec in records:
            last_active = rec.last_used_at or rec.updated_at
            if last_active.tzinfo is None:
                last_active = last_active.replace(tzinfo=timezone.utc)
            if not rec.verified and last_active < cutoff:
                to_delete.append(rec.memory_id)
            else:
                survivors.append(rec)

        if len(survivors) > max_records:
            unverified = [r for r in survivors if not r.verified]
            unverified.sort(
                key=lambda r: (
                    r.hit_count,
                    (r.last_used_at or r.updated_at).timestamp(),
                )
            )
            excess = len(survivors) - max_records
            for victim in unverified[:excess]:
                to_delete.append(victim.memory_id)

        if to_delete:
            self.store.delete_memories(to_delete)
        return to_delete

    def recall(
        self,
        query: str,
        scope: MemoryScope = MemoryScope.EPISODIC,
        owner_key: str | None = None,
        top_k: int = 3,
        track_hits: bool = True,
    ) -> RecallMemoryOutput:
        records = self.store.list_memories(scope, owner_key=owner_key)
        if not records:
            return RecallMemoryOutput(records=[])

        if scope != MemoryScope.EPISODIC:
            selected_recs = records[:top_k]
            if track_hits:
                self.store.increment_memory_hits([r.memory_id for r in selected_recs])
            return RecallMemoryOutput(
                records=[
                    {
                        "memory_id": r.memory_id,
                        "title": r.title,
                        "content": r.content,
                        "tags": r.tags,
                        "verified": r.verified,
                        "hit_count": r.hit_count,
                    }
                    for r in selected_recs
                ]
            )

        corpus = [
            tokenize_mixed(f"{r.title} {r.content} {' '.join(r.tags)} {r.owner_key}")
            for r in records
        ]
        bm25 = OkapiBM25(corpus)
        q_tokens = tokenize_mixed(query)
        scores = bm25.score_all(q_tokens)

        q_low = query.lower()
        ranked: list[tuple[float, MemoryRecord]] = []
        for rec, s in zip(records, scores):
            tag_bonus = sum(0.6 for t in rec.tags if t.lower() in q_low)
            verified_bonus = 0.25 if rec.verified else 0.0
            hit_bonus = min(0.15, rec.hit_count * 0.02)
            total = s + tag_bonus + verified_bonus + hit_bonus
            if s > 0.0 or tag_bonus > 0.0:
                ranked.append((total, rec))

        ranked.sort(key=lambda pair: pair[0], reverse=True)
        top_items = ranked[:top_k]
        if track_hits and top_items:
            self.store.increment_memory_hits([r.memory_id for _, r in top_items])

        return RecallMemoryOutput(
            records=[
                {
                    "memory_id": r.memory_id,
                    "owner_key": r.owner_key,
                    "title": r.title,
                    "content": r.content,
                    "tags": r.tags,
                    "verified": r.verified,
                    "hit_count": r.hit_count + (1 if track_hits else 0),
                    "score": round(score, 4),
                }
                for score, r in top_items
            ]
        )
