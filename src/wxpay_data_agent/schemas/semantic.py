"""语义层（MDL）、血缘关系图（Lineage DAG）与角色权限策略的 Pydantic v2 契约定义。"""

from __future__ import annotations

from pydantic import BaseModel, Field

from wxpay_data_agent.schemas.common import MetricType, TableLayer, UserRole


class ColumnSpec(BaseModel):
    """单列说明书：描述物理表中某一个字段的业务含义、键属性、敏感等级和合法值。"""

    name: str                                            # 物理列名（例如 user_phone、order_status）
    data_type: str                                       # 数据类型（例如 VARCHAR、DOUBLE、BIGINT）
    description: str                                     # 中文业务说明（让大模型看懂这列代表什么）
    is_pk: bool = False                                  # 是否为主键（Primary Key）
    is_fk: bool = False                                  # 是否为外键（Foreign Key，用于关联其他表）
    is_partition: bool = False                           # 是否为日期分区列（例如 dt，查大表必带过滤条件）
    is_pii: bool = False                                 # 是否为个人金融敏感列（手机号、银行卡号、结算账号）
    mask_strategy: str | None = None                     # AST 自动脱敏策略名（例如保留前3后4中间打星）
    allowed_values: list[str] = Field(default_factory=list)  # 合法枚举值白名单（防大模型编造地名或状态值）


class TableModel(BaseModel):
    """单张表说明书：描述某张物理表或目录表的分层、主键、别名及所含列。"""

    name: str                                            # 表名（例如 dws_pay_channel_daily）
    layer: TableLayer                                    # 所属数仓分层（dwd / dws / ads / dim）
    description: str                                     # 表的业务用途说明
    is_physical: bool = True                             # True=DuckDB 真实物理表(6张)；False=50张虚拟干扰表（压测选表用）
    partition_column: str | None = None                  # 分区列名（dwd_ 表为 "dt"，护栏强制检查是否过滤）
    primary_keys: list[str] = Field(default_factory=list)  # 主键列名列表
    aliases: list[str] = Field(default_factory=list)       # 业务俗称/别名（例如“渠道日汇总宽表”）
    columns: list[ColumnSpec] = Field(default_factory=list)  # 该表包含的列说明书列表


class MetricDef(BaseModel):
    """官方指标口径定义：把财务/运营口径翻译成大模型可直接抄用的标准 SQL 表达式。"""

    name: str                                            # 指标英文唯一标识（例如 valid_pay_success_rate）
    display_name: str                                    # 中文指标名称（例如“有效支付成功率”）
    metric_type: MetricType                              # 可加指标（additive）或比率指标（ratio），决定归因算法
    formula_sql: str                                     # 标准 SQL 公式（如 SUM(success_orders)/NULLIF(SUM(valid_orders),0)）
    preferred_table: str                                 # 优先路由查询哪张表（宽表优先，避免直接扫底表）
    description: str                                     # 口径文字解释
    aliases: list[str] = Field(default_factory=list)       # 业务常叫的别称（如“支付转化率”“成功率”）
    pitfalls: list[str] = Field(default_factory=list)      # 显式避坑提示（如“必须剔除 USER_CANCELLED”）
    source_tables: list[str] = Field(default_factory=list)  # 该指标依赖的上游表清单


class JoinRelationship(BaseModel):
    """表间标准关联路径：防止大模型乱写关联键或忽视 1:N 算重陷阱。"""

    left_table: str                                      # 左表名
    right_table: str                                     # 右表名
    join_keys: list[str]                                 # 标准关联键列表（例如 ["order_id"]）
    cardinality: str                                     # 关联基数："1:1" | "1:N" | "N:1"（1:N 时提醒先聚合再 JOIN）
    warning: str | None = None                           # 关联避坑警告文本


class LineageEdge(BaseModel):
    """父子表血缘有向边：描述上游父底表如何加工生成下游汇总子表。"""

    parent_table: str                                    # 上游父表（例如 dwd_pay_order_detail）
    child_table: str                                     # 下游子表（例如 dws_pay_channel_daily）
    transform_summary: str                               # 加工逻辑说明（用来做下钻穿透和结论血缘溯源）


class RolePolicy(BaseModel):
    """某个 RBAC 角色在数据安全与成本门禁上的权限策略。"""

    role: UserRole                                       # 角色（analyst 普通分析员 / engineer 数据研发）
    allowed_layers: list[TableLayer]                     # 允许查询的数仓分层白名单
    allow_lineage_drilldown_to_dwd: bool                 # 异动归因时是否允许顺血缘向下穿透 dwd_ 明细父表
    force_pii_masking: bool = True                       # 是否强制对敏感列执行 AST 脱敏改写
    require_dt_partition_on_dwd: bool = True             # 查询 dwd_ 大表时是否强制要求带 dt 日期分区过滤
    explain_row_approval_threshold: int | None = None    # EXPLAIN 预估扫描行数超过多少时触发审批（如 50000）
    allow_hitl_approval: bool = False                    # 超阈值时是否允许走人工审批放行（False 则直接硬拒绝）


class SemanticCatalog(BaseModel):
    """顶层版本化语义与血缘总目录（MDL）：从 YAML 加载并支持 5 分钟热回滚。"""

    version: str                                         # 语义层版本号（例如 "v1.0.0"，用于回滚切换）
    tables: list[TableModel] = Field(default_factory=list)             # 所有表目录（6 真表 + 50 虚拟表）
    metrics: list[MetricDef] = Field(default_factory=list)             # 所有官方指标口径定义
    relationships: list[JoinRelationship] = Field(default_factory=list)  # 表间关联规则
    lineage_edges: list[LineageEdge] = Field(default_factory=list)     # 父子血缘 DAG 边集合
    policies: list[RolePolicy] = Field(default_factory=list)           # 各角色安全与门禁策略
    entity_synonyms: dict[str, str] = Field(default_factory=dict)      # 口语同义词归一化字典（如 "深分" -> "华南"）
