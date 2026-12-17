"""7 个受控原子工具的 Pydantic v2 输入/输出契约（全系统唯一工具收口，严禁暴露裸 SQL 执行口）。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from wxpay_data_agent.schemas.common import (
    GuardAction,
    MemoryScope,
    MetricType,
    SqlExecutionStatus,
    TableLayer,
)
from wxpay_data_agent.schemas.runtime import ColumnSummary


# ---- 工具 1：search_catalog（轻量表目录漏斗检索）----
class SearchCatalogInput(BaseModel):
    query: str = Field(..., min_length=1, description="用户自然语言提问或检索关键词")
    top_k: int = Field(default=6, ge=1, le=20, description="最多返回几张候选表")


class CatalogHit(BaseModel):
    """选表粗排单条命中结果（故意不返回全量列清单，控制首轮 Token 开销）。"""

    table_name: str                                      # 命中的表名
    layer: TableLayer                                    # 所属分层（宽表优先级加权高于底表）
    description: str                                     # 表的简短用途介绍
    score: float                                         # BM25 + 同义词 + 分层先验的综合得分
    is_physical: bool                                    # 是否为 DuckDB 真实物理表
    upstream_parents: list[str] = Field(default_factory=list)     # 上游父表（血缘用）
    downstream_children: list[str] = Field(default_factory=list)  # 下游子表（血缘用）


class SearchCatalogOutput(BaseModel):
    hits: list[CatalogHit] = Field(default_factory=list)          # 排序后的候选表列表
    matched_metrics: list[str] = Field(default_factory=list)      # 同步匹配到的官方指标名
    rewritten_query: str | None = None                            # 低置信度触发在线改写后的查询词
    retrieval_mode: str = "bm25"                                  # 实际检索模式：bm25 / hybrid_rrf / +rewrite
    confidence_score: float = 1.0                                 # 综合检索置信度 [0, 1]（BM25+余弦+Margin）
    low_confidence: bool = False                                  # 是否触发低置信度门控
    low_confidence_reason: str | None = None                      # 触发原因（empty_hits / weak_lexical_and_semantic / top2_ambiguous）
    confidence_signals: dict[str, Any] = Field(default_factory=dict)  # 诊断信号明细（max_bm25/max_vec_sim/top2_margin等）


# ---- 工具 2：inspect_table_and_lineage（渐进式按需查看单表字段与血缘）----
class InspectTableInput(BaseModel):
    table_name: str = Field(..., min_length=1, description="需要查看详情的目标表名")


class InspectTableOutput(BaseModel):
    table_name: str                                      # 目标表名
    layer: TableLayer                                    # 所属分层
    description: str                                     # 表说明
    partition_column: str | None = None                  # 必填分区列名（dwd_ 表为 dt）
    accessible: bool = True                              # 当前用户角色是否有权限查该表
    columns: list[dict[str, Any]] = Field(default_factory=list)          # 该表的字段详情（脱敏/白名单等）
    related_metrics: list[dict[str, Any]] = Field(default_factory=list)  # 关联的官方指标公式与避坑说明
    upstream_parents: list[str] = Field(default_factory=list)            # 上游父底表列表
    downstream_children: list[str] = Field(default_factory=list)         # 下游汇总子表列表
    warnings: list[str] = Field(default_factory=list)                    # 关联避坑或权限提示


# ---- 工具 3：load_skill（渐进式热加载排障 SOP 手册）----
class LoadSkillInput(BaseModel):
    skill_name: str = Field(..., min_length=1, description="技能包名称（来自技能菜单）")


class LoadSkillOutput(BaseModel):
    skill_name: str                                      # 技能名称
    content: str                                         # Markdown 排障指南正文


# ---- 工具 4：recall_memory（按需召回用户偏好或排障经验记忆）----
class RecallMemoryInput(BaseModel):
    query: str = Field(..., min_length=1, description="检索记忆的关键词或当前场景描述")
    scope: MemoryScope = MemoryScope.EPISODIC            # 查询哪一层记忆（默认查排障经验库）
    top_k: int = Field(default=3, ge=1, le=5, description="最多召回条数")


class RecallMemoryOutput(BaseModel):
    records: list[dict[str, Any]] = Field(default_factory=list)  # 命中的记忆条目摘要列表


# ---- 工具 5：run_controlled_sql（全系统唯一查数通道，必过 AST/RBAC/EXPLAIN/只读沙箱）----
class RunControlledSqlInput(BaseModel):
    sql: str = Field(..., min_length=1, description="待执行的 SQL 查询语句")
    dialect: str = Field(default="duckdb", description="SQL 方言：duckdb | spark | hive | clickhouse | postgres")
    purpose: str = Field(default="", description="本次查数的业务目的说明")


# ---- 工具 5B：query_semantic_metric（Headless BI 确定性编译官方指标，编后仍过 8 道 AST 护栏）----
class QuerySemanticMetricInput(BaseModel):
    metrics: list[str] = Field(
        ...,
        min_length=1,
        description=(
            "官方指标编码列表，如 ['valid_pay_success_rate', 'net_gmv', 'tx_cohort_net_gmv', "
            "'gross_gmv', 'actual_pay_amount', 'coupon_discount_amount', 'refund_amount', "
            "'refund_rate', 'valid_orders', 'risk_blocked_orders']"
        ),
    )
    dimensions: list[str] = Field(
        default_factory=list,
        description="分组维度列表，如 ['dt', 'region', 'pay_method', 'channel_id', 'industry', 'merchant_mode']",
    )
    where_clauses: list[str] = Field(
        default_factory=list,
        description="过滤条件列表，如 [\"dt = '2026-11-28'\", \"region = '华南'\"]",
    )
    order_by_metric: str | None = Field(default=None, description="按哪个指标降序排列")
    limit: int = Field(default=100, ge=1, le=1000, description="最大返回行数")
    purpose: str = Field(default="", description="本次指标查询的业务目的说明")


class RunControlledSqlOutput(BaseModel):
    status: SqlExecutionStatus                           # OK / NEED_APPROVAL / BLOCKED / ERROR
    guard_actions: list[GuardAction] = Field(default_factory=list)       # 命中的护栏裁决动作列表
    rewritten_sql: str | None = None                     # 经过方言转译、脱敏改写、注 LIMIT 后的最终 SQL
    handle_id: str | None = None                         # 产出大结果集的句柄 ID（res_xxx）
    row_count: int = 0                                   # 实际查出总行数
    columns: list[ColumnSummary] = Field(default_factory=list)           # 列统计摘要
    preview_rows: list[dict[str, Any]] = Field(default_factory=list)     # 前 5 行脱敏样例
    lineage_tables: list[str] = Field(default_factory=list)              # SQL 实际涉及的物理表血缘
    approval_ticket_id: str | None = None                # 若状态为 NEED_APPROVAL，返回审批单 ID
    estimated_rows: int | None = None                    # EXPLAIN 预估扫描行数
    error_message: str | None = None                     # 拦截或报错原因（喂给自纠错器修复）
    sanity_warnings: list[str] = Field(default_factory=list)             # 业务常识异常警告（如成功率 > 1）


# ---- 工具 6：run_attribution_sandbox（只读挂载 ResultHandle 进 Docker 容器跑归因算法）----
class RunAttributionSandboxInput(BaseModel):
    handle_id: str = Field(..., min_length=1, description="前置 SQL 查询产出的 ResultHandle ID")
    metric_type: MetricType                              # additive（Adtributor）或 ratio（留一法分子分母拆解）
    dim_cols: list[str] = Field(..., min_length=1, description="参与归因拆解的维度列名，如 ['channel_id', 'error_code']")
    base_period: str                                     # 对比基期标识（如基期均值或前几天）
    target_period: str                                   # 异常目标期标识（如 2026-11-28）
    value_col: str | None = None                         # 可加指标列名（additive 必填）
    numerator_col: str | None = None                     # 比率指标分子列名（ratio 必填，如 success_orders）
    denominator_col: str | None = None                   # 比率指标分母列名（ratio 必填，如 valid_orders）


class DimensionDriver(BaseModel):
    """单个维度取值对指标异常波动的定量贡献结果。"""

    dimension: str                                       # 维度名（如 channel_id）
    value: str                                           # 维度值（如 CH_BANK_B）
    contribution_pct: float                              # 对总波动的贡献百分比（例如 70.2 表示贡献了 70.2% 的下跌）
    impact_delta: float                                  # 绝对影响值（例如拉低大盘成功率多少个百分点）
    surprise_score: float                                # JS 散度意外度得分（区分真实突变与自然噪声）


class RunAttributionSandboxOutput(BaseModel):
    status: str                                          # 状态：OK | ERROR
    metric_type: MetricType                              # 所采用的指标归因类型
    total_delta: float                                   # 指标总体变动幅度
    top_drivers: list[DimensionDriver] = Field(default_factory=list)  # 按贡献度排序的核心驱动因子
    mix_shift_delta: float | None = None                 # 比率指标中分母结构占比变化贡献（防辛普森悖论）
    sandbox_mode_used: str = "docker"                    # 实际运行沙箱类型（docker / subprocess）
    error_message: str | None = None                     # 沙箱异常说明


# ---- 工具 7：spawn_parallel_subagents（仅 I3 归因主控可调用，深度锁死为 1）----
class SubTaskHypothesis(BaseModel):
    """主控 Agent 拆解出的一条独立归因排查假设。"""

    branch_id: str                                       # 分支编号（如 branch_channel、branch_risk）
    hypothesis: str                                      # 该分支要验证的具体业务假设
    target_tables: list[str] = Field(default_factory=list)          # 建议穿透查询的目标表
    suggested_dimensions: list[str] = Field(default_factory=list)   # 建议下钻的维度列


class SpawnParallelSubagentsInput(BaseModel):
    hypotheses: list[SubTaskHypothesis] = Field(
        ..., min_length=1, max_length=3, description="并发子代理假设列表（硬上限 3 条防爆）"
    )


class SubagentBranchBrief(BaseModel):
    """单个并行只读 Sub-Agent 返回给主控的精炼证据简报（不传脏中间过程，防止污染主上下文）。"""

    branch_id: str                                       # 对应分支编号
    status: str                                          # 分支状态：OK | TIMEOUT_DEGRADED | ERROR
    summary: str                                         # 精炼自然语言发现结论
    handle_ids: list[str] = Field(default_factory=list)  # 该分支查出的结果句柄 ID
    executed_sqls: list[str] = Field(default_factory=list)  # 实际跑通的 SQL 列表（并入总证据链）
    lineage_tables: list[str] = Field(default_factory=list)  # 穿透涉及的父子血缘表


class SpawnParallelSubagentsOutput(BaseModel):
    branches: list[SubagentBranchBrief] = Field(default_factory=list)  # 各分支简报汇总
    partial_degraded: bool = False                       # 是否存在部分分支超时而降级的情况
