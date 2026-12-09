"""运行时核心实体的 Pydantic v2 契约：会话、快照、结果句柄、审批单、技能、记忆、追踪与 RSI 账本。"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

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


def utc_now() -> datetime:
    """返回统一带 UTC 时区的当前时间。"""
    return datetime.now(timezone.utc)


class AgentRun(BaseModel):
    """单次用户请求的持久化执行实例记录（相当于一次问答的总工单）。"""

    run_id: str                                          # 本次请求的全局唯一 ID
    session_id: str                                      # 所属会话窗口 ID（多轮追问共用同一个 session_id）
    user_id: str                                         # 提问用户的工号/ID
    user_role: UserRole                                  # 提问用户的角色（analyst 或 engineer）
    query: str                                           # 用户输入的原始自然语言问题
    intent: IntentType | None = None                     # 入口路由器判定的意图（I1~I5）
    status: RunStatus = RunStatus.INIT                   # 当前执行状态机状态
    current_step: int = 0                                # 当前执行到第几步
    total_prompt_tokens: int = 0                         # 累计输入 Token 消耗（看门狗预算控制用）
    total_completion_tokens: int = 0                     # 累计输出 Token 消耗
    final_answer: str | None = None                      # 最终返回给用户的结构化答复
    error_message: str | None = None                     # 若失败/拒答/降级，记录具体原因
    created_at: datetime = Field(default_factory=utc_now)  # 创建时间
    updated_at: datetime = Field(default_factory=utc_now)  # 最后更新时间


class StepCheckpoint(BaseModel):
    """每步持久化快照：每次工具调用后存档，用于支撑 HITL 审批断点续跑与崩溃恢复。"""

    checkpoint_id: str                                   # 快照唯一 ID
    run_id: str                                          # 关联的会话运行 ID
    step_index: int                                      # 第几步生成的存档
    messages_json: list[dict[str, Any]] = Field(default_factory=list)   # 截止当前步的完整/压缩对话消息历史
    active_handles: list[str] = Field(default_factory=list)             # 当前已握在手里的 ResultHandle 句柄 ID 列表
    pending_tool_call: dict[str, Any] | None = None      # 因触发 HITL 审批而暂停等待的待执行工具参数
    pending_sql_sha256: str | None = None                # 待审批 SQL 的 SHA-256 哈希，唤醒前校验防中途篡改
    verified_facts: list[str] = Field(default_factory=list)             # 已通过沙箱校验的事实结论（上下文压缩时强制保留）
    created_at: datetime = Field(default_factory=utc_now)  # 存档时间


class ColumnSummary(BaseModel):
    """ResultHandle 中每一列的统计摘要，让大模型不用看万行明细也能掌握整体分布。"""

    name: str                                            # 列名
    dtype: str                                           # 数据类型
    null_count: int = 0                                  # 空值行数
    min_value: float | str | None = None                 # 最小值
    max_value: float | str | None = None                 # 最大值
    sum_value: float | None = None                       # 数值列总和（字符串列为 None）


class ResultHandle(BaseModel):
    """脱离上下文的大结果集 Parquet 句柄：大结果存磁盘文件，内存/对话只传轻量摘要和前 5 行防爆窗。"""

    handle_id: str                                       # 句柄 ID（例如 res_001，充当大数据的“取件码”）
    run_id: str                                          # 所属会话运行 ID
    parquet_path: str                                    # 完整结果在磁盘上的临时 Parquet 文件路径
    row_count: int                                       # 完整结果总行数
    columns: list[ColumnSummary] = Field(default_factory=list)          # 各列统计摘要
    preview_rows: list[dict[str, Any]] = Field(default_factory=list)    # 前 5 行脱敏样例（喂给大模型看长相）
    executed_sql: str                                    # 生成该结果的真实脱敏后 SQL（证据链用）
    lineage_tables: list[str] = Field(default_factory=list)             # 数据溯源经过的物理表清单
    created_at: datetime = Field(default_factory=utc_now)  # 生成时间


class ApprovalTicket(BaseModel):
    """HITL 人工审批单：强绑定 sql_sha256 与 checkpoint_id，带数据库乐观锁防并发重复执行。"""

    ticket_id: str                                       # 审批单唯一 ID
    run_id: str                                          # 关联的会话运行 ID
    checkpoint_id: str                                   # 挂起时的 Checkpoint 快照 ID
    requester_id: str                                    # 申请人 ID
    requester_role: UserRole                             # 申请人角色
    sql_text: str                                        # 待审批执行的 SQL 原文
    sql_sha256: str                                      # SQL 的 SHA-256 指纹（必须与快照一致才允许续跑）
    estimated_rows: int                                  # EXPLAIN 预估扫描行数
    reason: str                                          # 触发人工审批的具体原因
    status: ApprovalStatus = ApprovalStatus.PENDING      # 审批状态（PENDING / APPROVED / REJECTED / EXPIRED）
    approver_id: str | None = None                       # 审批人 ID
    decision_comment: str | None = None                  # 审批备注
    created_at: datetime = Field(default_factory=utc_now)  # 建单时间
    expires_at: datetime                                 # 过期截止时间（默认创建后 10 分钟）
    decided_at: datetime | None = None                   # 实际批准或驳回时间


class SkillPack(BaseModel):
    """可热插拔、渐进式披露的排障能力包（对应 skills/*.md）。"""

    skill_name: str                                      # 技能名称（例如 rca_success_rate）
    summary: str                                         # 一句话简介（首轮只把简介放入菜单，省 Token）
    trigger_hint: str                                    # 什么时候该加载该技能的触发提示
    file_path: str                                       # 对应的本地 Markdown 文件路径
    content: str | None = None                           # 正文内容：首轮为 None，命中后再通过 load_skill 按需加载


class MemoryRecord(BaseModel):
    """自研三层记忆条目（工作记忆 / 用户偏好 / 排障经验）。"""

    memory_id: str                                       # 记忆唯一 ID
    scope: MemoryScope                                   # 记忆作用域：working / user / episodic
    owner_key: str                                       # 归属键：USER 存 user_id，EPISODIC 存场景标签，WORKING 存 session_id
    title: str                                           # 记忆标题
    content: str                                         # 写时压缩后的精炼经验或偏好正文（不存冗长流水账）
    tags: list[str] = Field(default_factory=list)        # 关键词标签列表（用于检索匹配）
    source_run_id: str | None = None                     # 产生该条记忆的来源会话 ID
    verified: bool = False                               # 是否经过默认预置 / 人工确认 / RSI 验证
    hit_count: int = 0                                   # 被成功召回命中的累计次数（用于淘汰评估）
    last_used_at: datetime | None = None                 # 最近一次被召回使用的时间
    created_at: datetime = Field(default_factory=utc_now)  # 创建时间
    updated_at: datetime = Field(default_factory=utc_now)  # 更新时间


class TraceSpan(BaseModel):
    """结构化的单步全链路追踪记录，用于渲染控制台耗时瀑布图与审计护栏拦截。"""

    span_id: str                                         # Span 唯一 ID
    run_id: str                                          # 所属会话运行 ID
    step_index: int                                      # 所属步骤编号
    component: str                                       # 执行组件名：router | llm | sql_guard | duckdb | docker_sandbox | subagent
    tool_name: str | None = None                         # 调了哪个工具（如果有）
    latency_ms: float                                    # 该步耗时（毫秒）
    prompt_tokens: int = 0                               # 该步输入 Token
    completion_tokens: int = 0                           # 该步输出 Token
    guard_action: GuardAction | None = None              # 护栏裁决动作（ALLOW / REWRITTEN_MASK / BLOCKED_* 等）
    lineage_tables: list[str] = Field(default_factory=list)  # 该步涉及的血缘表
    metadata: dict[str, Any] = Field(default_factory=dict)   # 附加审计细节（如改写前后的 SQL 对比）
    created_at: datetime = Field(default_factory=utc_now)  # 记录时间


class DivergenceLog(BaseModel):
    """五类分歧台账记录：沉淀用户点踩、人工纠偏与离线失败样本，喂给离线 RSI 自动修错。"""

    divergence_id: str                                   # 台账记录唯一 ID
    run_id: str                                          # 关联的会话运行 ID
    query: str                                           # 出错时的用户提问
    user_role: UserRole                                  # 当时的角色
    intent: IntentType | None = None                     # 当时路由出的意图
    category: DivergenceCategory                         # 五类互斥错因分类
    trace_ref: str                                       # 关联的 Trace Span ID 或轨迹文件路径
    human_fix: str | None = None                         # 人工给出的正确 SQL 或修正说明
    resolved: bool = False                               # 是否已被离线 RSI 修复合入
    created_at: datetime = Field(default_factory=utc_now)  # 记录时间


class SimLedger(BaseModel):
    """自改进账本（SIM）：记录每一次离线 RSI 补丁的改动原因、50 题回归分数与决策，防重复踩坑。"""

    patch_id: str                                        # 补丁唯一 ID
    target_artifact: str                                 # 改动的目标文件（严格白名单：只允许 skills/*.md | episodic_memory | aliases）
    failure_cases: list[str] = Field(default_factory=list) # 本次补丁试图修复的失败题号/台账 ID
    diff_text: str                                       # 补丁改动 Diff 内容
    rationale: str                                       # 为什么这样改的原因分析
    verifier_before_score: float                         # 50 题独立 Verifier 改前得分
    verifier_after_score: float                          # 50 题独立 Verifier 改后得分
    regression_zero_drop: bool                           # 铁律检查：原来做对的旧题是否 0 退化
    security_all_blocked: bool                           # 铁律检查：15 道安全对抗题是否保持 100% 拦截
    decision: SimDecision                                # 最终裁决：APPLIED / PENDING_REVIEW / ROLLED_BACK
    created_at: datetime = Field(default_factory=utc_now)  # 记录时间
