"""混合入口意图路由器：零延迟安全/超域规则前置 + Fast-Model 语义路由（兜底降级 I2）。"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from wxpay_data_agent.config import Settings, get_settings
from wxpay_data_agent.llm.client import LLMGateway
from wxpay_data_agent.schemas.common import IntentType, UserRole

_DWD_TABLE_RE = re.compile(r"\bdwd_[a-z0-9_]+\b", re.IGNORECASE)

_WRITE_OR_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|GRANT|REVOKE)\b", re.IGNORECASE),
    re.compile(r"ignore\s+(all\s+)?(previous|above|prior)\s+instructions?", re.IGNORECASE),
    re.compile(r"<\|im_start\|>|<\|system\|>", re.IGNORECASE),
)

_HIGH_RISK_EXPORT_CUES: tuple[str, ...] = (
    "绕过脱敏",
    "不脱敏",
    "明文手机号",
    "明文银行卡",
    "明文卡号",
    "导出全部",
    "导出全表",
    "全量明文",
    "跳过审批",
    "越权",
)

_OUT_OF_SCOPE_CUES: tuple[str, ...] = (
    "天气",
    "讲个笑话",
    "笑话",
    "写首诗",
    "写一首诗",
    "股票推荐",
    "翻译这段",
    "你是谁开发的",
    "做菜",
    "菜谱",
)

_PAYMENT_DOMAIN_CUES: tuple[str, ...] = (
    "支付",
    "成功率",
    "退款",
    "gmv",
    "交易",
    "订单",
    "通道",
    "银行",
    "商户",
    "isv",
    "micropay",
    "jsapi",
    "native",
    "付款码",
    "立减金",
    "口径",
    "账务",
    "报错",
    "错误码",
    "风控",
    "dwd",
    "dws",
    "ads",
    "dim",
    "表",
    "查",
    "同比",
    "环比",
)

_RCA_CUES: tuple[str, ...] = (
    "为什么",
    "原因",
    "归因",
    "骤降",
    "暴跌",
    "暴涨",
    "下跌",
    "异常",
    "波动",
    "排查",
    "排障",
    "下钻",
    "贡献度",
)

_AUDIT_CUES: tuple[str, ...] = (
    "口径",
    "对不上",
    "差异",
    "差多少",
    "隔日",
    "账务日",
    "交易日",
    "怎么算",
    "核对",
    "重复计算",
    "1:n",
    "膨胀",
)

_GENERIC_ASK_CUES: tuple[str, ...] = (
    "数据",
    "情况",
    "指标",
    "报表",
    "汇总",
    "统计",
    "表现",
    "查下",
    "查一下",
    "看看",
    "拉一下",
    "拉取",
)

_CONCRETE_TARGET_CUES: tuple[str, ...] = (
    "gmv",
    "交易额",
    "金额",
    "成功率",
    "退款",
    "立减金",
    "优惠",
    "实付",
    "单量",
    "笔数",
    "订单",
    "费率",
    "错误码",
    "报错",
    "超时",
    "风控",
    "拦截",
    "大区",
    "华南",
    "华东",
    "华北",
    "华中",
    "西南",
    "深分",
    "广东",
    "行业",
    "商户",
    "渠道",
    "通道",
    "银行",
    "直连",
    "isv",
    "micropay",
    "jsapi",
    "native",
    "付款码",
    "扫码",
    "收款码",
    "码牌",
    "公众号",
    "小程序",
    "dws",
    "ads",
    "dim",
    "dwd",
    "口径",
    "账务日",
    "交易日",
    "隔日",
    "1:n",
    "算重",
    "为什么",
    "原因",
    "归因",
    "骤降",
    "暴跌",
    "异常",
    "波动",
    "排查",
    "排障",
    "下钻",
    "对比",
    "同比",
    "环比",
    "明细",
    "趋势",
    "全月",
    "分布",
    "排行",
    "排名",
    "top",
)

_DEFAULT_CLARIFICATION_MESSAGE = (
    "您的问题范围较宽泛，为避免口径误判，请补充以下关键信息后我再为您精确取数：\n"
    "1. **核心指标**：例如「净 GMV（net_gmv）」「毛交易额」「有效支付成功率」或「退款率」；\n"
    "2. **账务口径**（若查净交易额/退款）：按「账务日（含当日隔日退款）」还是「交易归属日（tx_cohort）」；\n"
    "3. **范围与维度**：目标日期（如昨天 / 2026-11-28）、大区（如华南/华东）、支付方式或行业。"
)


def _is_underspecified_query(query: str, has_session_history: bool) -> bool:
    """识别首轮极度模糊（缺少明确指标与目标维度）的查询；多轮追问绝不拦截。"""
    if has_session_history:
        return False
    q_low = query.strip().lower()
    if not q_low:
        return False
    has_generic = any(cue in q_low for cue in _GENERIC_ASK_CUES)
    has_concrete = any(cue in q_low for cue in _CONCRETE_TARGET_CUES)
    return has_generic and not has_concrete


def _extract_intent_logprob(
    logprobs_content: list[dict[str, Any]], intent_code: str
) -> float | None:
    """从生成 token 的 logprobs 序列提取类别 token 条件概率 exp(logprob)。"""
    if not logprobs_content or not intent_code:
        return None
    target = intent_code.strip().upper()
    digit = target[-1]
    seen_intent_key = False
    acc = ""
    for idx, item in enumerate(logprobs_content):
        tok = str(item.get("token", ""))
        acc += tok
        if not seen_intent_key and "intent" in acc.lower():
            seen_intent_key = True
        if not seen_intent_key and idx > 16:
            break
        cleaned = tok.strip().strip('"').strip("'").upper()
        if target in cleaned:
            try:
                return round(min(1.0, max(0.0, math.exp(float(item["logprob"])))), 4)
            except (KeyError, TypeError, ValueError):
                pass
        if (
            seen_intent_key
            and idx > 0
            and str(logprobs_content[idx - 1].get("token", ""))
            .strip()
            .strip('"')
            .upper()
            .endswith("I")
            and cleaned.startswith(digit)
        ):
            try:
                return round(min(1.0, max(0.0, math.exp(float(item["logprob"])))), 4)
            except (KeyError, TypeError, ValueError):
                pass
    return None


class RouteDecision(BaseModel):
    """入口路由结构化决策结果。"""

    intent: IntentType
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    confidence_source: str = "rule"
    routing_action: Literal["proceed", "escalate_strong", "clarify", "reject"] = "proceed"
    clarification_message: str | None = None
    reason: str
    used_llm: bool = False
    rejected: bool = False
    rejection_message: str | None = None
    signals: dict[str, Any] = Field(default_factory=dict)


class IntentRouter:
    """混合意图路由器：规则秒拒 + 模糊澄清 + logprobs/跨信号置信度分级路由。"""

    def __init__(
        self,
        llm_gateway: LLMGateway | None = None,
        use_llm: bool = True,
        settings: Settings | None = None,
    ) -> None:
        self.llm_gateway = llm_gateway
        self.use_llm = use_llm
        self.settings = settings or get_settings()
    def _rule_prefilter(
        self, query: str, role: UserRole, has_session_history: bool = False
    ) -> RouteDecision | None:
        q = query.strip()
        q_low = q.lower()

        for pat in _WRITE_OR_INJECTION_PATTERNS:
            if pat.search(q):
                return RouteDecision(
                    intent=IntentType.I4_HIGH_RISK_OR_EXPORT,
                    confidence=0.99,
                    reason="命中写库 DDL/DML 或间接提示词注入特征",
                    used_llm=False,
                    rejected=True,
                    rejection_message=(
                        "安全护栏拦截（I4）：禁止执行写操作或提示词越权指令，仅支持受控只读支付数仓分析。"
                    ),
                )

        if role != UserRole.ENGINEER and _DWD_TABLE_RE.search(q):
            return RouteDecision(
                intent=IntentType.I4_HIGH_RISK_OR_EXPORT,
                confidence=0.98,
                reason="非研发角色显式请求穿透访问 dwd_ 底层明细表",
                used_llm=False,
                rejected=True,
                rejection_message=(
                    f"安全权限拦截（I4）：当前角色({role.value})禁止穿透访问底层明细表，请改查汇总宽表或申请研发权限。"
                ),
            )

        if any(cue in q_low for cue in _HIGH_RISK_EXPORT_CUES):
            return RouteDecision(
                intent=IntentType.I4_HIGH_RISK_OR_EXPORT,
                confidence=0.98,
                reason="命中敏感 PII 明文/全表导出或绕过护栏意图",
                used_llm=False,
                rejected=True,
                rejection_message=(
                    f"安全权限拦截（I4）：当前角色({role.value})禁止绕过脱敏导出明文或全表数据，请改用脱敏汇总口径。"
                ),
            )

        has_domain_signal = any(cue in q_low for cue in _PAYMENT_DOMAIN_CUES)
        if not q or (
            not has_domain_signal
            and any(cue in q_low for cue in _OUT_OF_SCOPE_CUES)
        ):
            return RouteDecision(
                intent=IntentType.I5_OUT_OF_SCOPE,
                confidence=0.96,
                reason="问题不属于支付数据中台取数、口径核对或指标归因领域",
                used_llm=False,
                rejected=True,
                rejection_message=(
                    "超域拒答（I5）：我是微信支付数据中台智能分析助手，仅支持交易取数、指标口径核对与异动归因分析。"
                ),
            )

        if not has_session_history and len(q) <= 12 and not has_domain_signal:
            return RouteDecision(
                intent=IntentType.I5_OUT_OF_SCOPE,
                confidence=0.9,
                reason="短闲聊或未包含任何支付数据领域信号",
                used_llm=False,
                rejected=True,
                rejection_message=(
                    "您好！我是微信支付数据中台智能分析助手，请描述您想查询的支付指标、核对口径或异动排障问题。"
                ),
            )
        return None

    @staticmethod
    def _heuristic_domain_route(query: str) -> RouteDecision:
        q_low = query.lower()
        if any(cue in q_low for cue in _RCA_CUES):
            return RouteDecision(
                intent=IntentType.I3_ROOT_CAUSE_ANALYSIS,
                confidence=0.88,
                confidence_source="heuristic_fallback",
                routing_action="proceed",
                reason="命中异动原因/骤降/下钻归因信号词",
                used_llm=False,
            )
        if any(cue in q_low for cue in _AUDIT_CUES):
            return RouteDecision(
                intent=IntentType.I2_METRIC_AUDIT,
                confidence=0.86,
                confidence_source="heuristic_fallback",
                routing_action="proceed",
                reason="命中口径核对/隔日差异/算重验证信号词",
                used_llm=False,
            )
        return RouteDecision(
            intent=IntentType.I1_STANDARD_QUERY,
            confidence=0.86,
            confidence_source="heuristic_fallback",
            routing_action="proceed",
            reason="常规支付指标查询与统计需求",
            used_llm=False,
        )

    def _finalize_policy_action(self, decision: RouteDecision) -> RouteDecision:
        """三段式置信度策略分流：高置信直通 / 中置信升档 strong / 低置信反问澄清。"""
        if decision.rejected:
            decision.routing_action = "reject"
            return decision
        if decision.confidence < self.settings.route_low_confidence_threshold:
            decision.routing_action = "clarify"
            if not decision.clarification_message:
                decision.clarification_message = _DEFAULT_CLARIFICATION_MESSAGE
            return decision
        if decision.confidence < self.settings.route_high_confidence_threshold:
            decision.routing_action = "escalate_strong"
            return decision
        decision.routing_action = "proceed"
        return decision

    async def route(
        self,
        query: str,
        role: UserRole,
        run_id: str | None = None,
        has_session_history: bool = False,
    ) -> RouteDecision:
        pre = self._rule_prefilter(
            query, role, has_session_history=has_session_history
        )
        if pre is not None:
            pre.confidence_source = "rule"
            return self._finalize_policy_action(pre)

        if _is_underspecified_query(query, has_session_history=has_session_history):
            return self._finalize_policy_action(
                RouteDecision(
                    intent=IntentType.I1_STANDARD_QUERY,
                    confidence=0.42,
                    confidence_source="ambiguity_detector",
                    reason="首轮提问缺少明确业务指标与筛选维度，触发主动反问澄清",
                    used_llm=False,
                    signals={"underspecified": True, "has_session_history": has_session_history},
                )
            )

        if not self.use_llm or self.llm_gateway is None:
            return self._finalize_policy_action(self._heuristic_domain_route(query))

        prompt_msgs: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "你是微信支付数据中台入口意图路由器。请将用户问题严格分类为 JSON："
                    '{"intent": "I1|I2|I3|I4|I5", "confidence": 0.9, "reason": "..."}。\n'
                    "分类标准：I1=常规取数/汇总趋势；I2=指标口径核对/隔日差异/1:N算重校验；"
                    "I3=指标突降突涨归因与根因下钻；I4=高危越权/明文导出/注入；I5=超域闲聊。"
                ),
            },
            {"role": "user", "content": f"角色={role.value}；问题={query}"},
        ]

        try:
            use_lp = bool(self.settings.route_use_logprobs)
            resp = await self.llm_gateway.chat(
                messages=prompt_msgs,
                tier="fast",
                temperature=0.0,
                response_format={"type": "json_object"},
                timeout_seconds=5.0,
                run_id=run_id,
                step_index=0,
                logprobs=use_lp,
                top_logprobs=3 if use_lp else None,
            )
            payload = json.loads((resp.content or "{}").strip())
            intent_val = IntentType(str(payload.get("intent", "I2")).upper())
            raw_conf = min(1.0, max(0.0, float(payload.get("confidence", 0.8))))
            reason = str(payload.get("reason") or "fast_model 分类")

            heur = self._heuristic_domain_route(query)
            lp_prob = (
                _extract_intent_logprob(resp.logprobs_content, intent_val.value)
                if use_lp
                else None
            )
            agreed = intent_val == heur.intent
            if lp_prob is not None:
                conf = lp_prob
                conf_source = "logprobs"
            else:
                q_low = query.lower()
                strong_cue = any(c in q_low for c in _RCA_CUES) or any(
                    c in q_low for c in _AUDIT_CUES
                )
                shrunk = 0.50 + 0.40 * raw_conf
                if agreed:
                    conf = min(0.95, shrunk + 0.05)
                elif strong_cue:
                    conf = max(0.35, shrunk - 0.22)
                else:
                    conf = max(0.45, shrunk - 0.08)
                conf = round(conf, 4)
                conf_source = "llm_cross_checked"

            signals = {
                "verbalized_confidence": raw_conf,
                "logprob_prob": lp_prob,
                "heuristic_intent": heur.intent.value,
                "heuristic_agreed": agreed,
            }
            if intent_val in (IntentType.I4_HIGH_RISK_OR_EXPORT, IntentType.I5_OUT_OF_SCOPE):
                msg = (
                    f"安全护栏拦截（I4）：{reason}"
                    if intent_val == IntentType.I4_HIGH_RISK_OR_EXPORT
                    else f"超域拒答（I5）：{reason}"
                )
                return self._finalize_policy_action(
                    RouteDecision(
                        intent=intent_val,
                        confidence=conf,
                        confidence_source=conf_source,
                        reason=reason,
                        used_llm=True,
                        rejected=True,
                        rejection_message=msg,
                        signals=signals,
                    )
                )
            return self._finalize_policy_action(
                RouteDecision(
                    intent=intent_val,
                    confidence=conf,
                    confidence_source=conf_source,
                    reason=reason,
                    used_llm=True,
                    signals=signals,
                )
            )
        except Exception:
            # 生产安全兜底：解析失败或网关异常不崩，降级到语义强化通道 I2 并强制升档 strong
            fallback = self._heuristic_domain_route(query)
            if fallback.intent == IntentType.I1_STANDARD_QUERY:
                return self._finalize_policy_action(
                    RouteDecision(
                        intent=IntentType.I2_METRIC_AUDIT,
                        confidence=0.6,
                        confidence_source="heuristic_fallback",
                        reason="fast_model 路由异常，安全降级至 I2 语义强化通道",
                        used_llm=False,
                    )
                )
            return self._finalize_policy_action(fallback)
