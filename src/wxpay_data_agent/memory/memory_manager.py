"""Self-built 3-Tier Memory (Working + Compaction, User, Episodic) over SQLite + BM25."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from pydantic import BaseModel, Field

from wxpay_data_agent.config import get_settings
from wxpay_data_agent.schemas.common import MemoryScope, UserRole
from wxpay_data_agent.schemas.runtime import MemoryRecord
from wxpay_data_agent.schemas.tools import RecallMemoryOutput
from wxpay_data_agent.semantic.retriever import OkapiBM25, tokenize_mixed
from wxpay_data_agent.storage.sqlite_store import SqliteStateStore

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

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
        total += 6  # role / JSON envelope overhead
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
    stage_used: int = 0  # 0=none, 1=deterministic micro-compaction, 2=semantic summary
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


class MemoryManager:
    """Self-built 3-tier Memory manager backed by SQLite + white-box BM25."""

    def __init__(
        self,
        store: SqliteStateStore,
        max_context_tokens: int | None = None,
        seed_defaults: bool = True,
    ) -> None:
        self.store = store
        self.max_context_tokens = (
            max_context_tokens
            if max_context_tokens is not None
            else get_settings().max_context_tokens
        )
        if seed_defaults:
            self.seed_default_episodes()

    # ---- Tier 1: Working Memory & Two-Stage Context Compaction ----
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

        # Partition messages: leading system messages + body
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

        # Ensure we don't orphan a trailing `tool` response without its assistant tool_call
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

        # Stage 2: Semantic summary of older history (fast_summarizer or extractive fallback)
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

    # ---- Tier 2: User Preference Memory ----
    def set_user_preference(
        self, user_id: str, key: str, value: str, tags: list[str] | None = None
    ) -> MemoryRecord:
        now = datetime.now(timezone.utc)
        rec = MemoryRecord(
            memory_id=f"usr_{user_id}_{key}",
            scope=MemoryScope.USER,
            owner_key=user_id,
            title=key,
            content=value,
            tags=tags or [key],
            created_at=now,
            updated_at=now,
        )
        self.store.upsert_memory(rec)
        return rec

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

    # ---- Tier 3: Episodic Memory (BM25 + Tag Retrieval) ----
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
    ) -> MemoryRecord:
        """Write-time condensed episodic rule (never raw chat transcript)."""
        now = datetime.now(timezone.utc)
        rec = MemoryRecord(
            memory_id=f"ep_{uuid.uuid4().hex[:10]}",
            scope=MemoryScope.EPISODIC,
            owner_key=owner_key,
            title=title[:80],
            content=content[:400],
            tags=tags or [],
            source_run_id=source_run_id,
            created_at=now,
            updated_at=now,
        )
        self.store.upsert_memory(rec)
        return rec

    def recall(
        self,
        query: str,
        scope: MemoryScope = MemoryScope.EPISODIC,
        owner_key: str | None = None,
        top_k: int = 3,
    ) -> RecallMemoryOutput:
        records = self.store.list_memories(scope, owner_key=owner_key)
        if not records:
            return RecallMemoryOutput(records=[])

        if scope != MemoryScope.EPISODIC:
            selected = [
                {
                    "memory_id": r.memory_id,
                    "title": r.title,
                    "content": r.content,
                    "tags": r.tags,
                }
                for r in records[:top_k]
            ]
            return RecallMemoryOutput(records=selected)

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
            total = s + tag_bonus
            if total > 0.0:
                ranked.append((total, rec))

        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return RecallMemoryOutput(
            records=[
                {
                    "memory_id": r.memory_id,
                    "owner_key": r.owner_key,
                    "title": r.title,
                    "content": r.content,
                    "tags": r.tags,
                    "score": round(score, 4),
                }
                for score, r in ranked[:top_k]
            ]
        )
