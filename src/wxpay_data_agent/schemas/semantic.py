"""语义层（MDL）、多维度指标绑定、字段级血缘图与角色 RLS/RBAC 策略契约。"""

from __future__ import annotations

from pydantic import BaseModel, Field

from wxpay_data_agent.schemas.common import (
    MetricType,
    TableGrain,
    TableLayer,
    TableStatus,
    UserRole,
)


class ColumnSpec(BaseModel):
    """单列说明书：描述物理表中某一个字段的业务含义、键属性、敏感等级和合法值。"""

    name: str
    data_type: str
    description: str
    is_pk: bool = False
    is_fk: bool = False
    is_partition: bool = False
    is_pii: bool = False
    mask_strategy: str | None = None
    allowed_values: list[str] = Field(default_factory=list)


class TableModel(BaseModel):
    """单张表说明书：描述某张物理表或目录表的分层、状态、粒度、主键及所含列。"""

    name: str
    layer: TableLayer
    status: TableStatus = TableStatus.ACTIVE
    grain: TableGrain = TableGrain.DAILY
    description: str
    is_physical: bool = True
    partition_column: str | None = None
    primary_keys: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    columns: list[ColumnSpec] = Field(default_factory=list)


class MetricTableBinding(BaseModel):
    """某项官方指标在特定物理表上的可执行口径绑定（Headless BI 编译用）。"""

    table_name: str
    supported_dimensions: list[str] = Field(default_factory=list)
    formula_sql: str
    priority: int = 10  # 数字越小优先级越高（例如 dws_=1, ads_=2, dwd_=3）
    where_guard: str | None = None


class MetricDef(BaseModel):
    """官方指标口径定义：支持维度感知路由与跨层 SQL 编译。"""

    name: str
    display_name: str
    metric_type: MetricType
    formula_sql: str
    preferred_table: str
    accounting_basis: str | None = None  # 例如 accounting_date（账务日） vs transaction_date（交易日）
    description: str
    aliases: list[str] = Field(default_factory=list)
    pitfalls: list[str] = Field(default_factory=list)
    source_tables: list[str] = Field(default_factory=list)
    candidate_tables: list[MetricTableBinding] = Field(default_factory=list)


class JoinRelationship(BaseModel):
    """表间标准关联路径：防止大模型乱写关联键或忽视 1:N 算重陷阱。"""

    left_table: str
    right_table: str
    join_keys: list[str]
    cardinality: str  # "1:1" | "1:N" | "N:1"
    warning: str | None = None


class LineageEdge(BaseModel):
    """父子表血缘有向边：描述上游父底表如何加工生成下游汇总子表。"""

    parent_table: str
    child_table: str
    transform_summary: str


class ColumnLineageEdge(BaseModel):
    """字段级血缘有向边：支撑指标级/列级可信溯源与影响分析。"""

    target_table: str
    target_column: str
    source_table: str
    source_column: str
    expression: str


class RolePolicy(BaseModel):
    """某个 RBAC 角色在表分层、行级 RLS 与成本门禁上的权限策略。"""

    role: UserRole
    allowed_layers: list[TableLayer]
    allow_lineage_drilldown_to_dwd: bool
    force_pii_masking: bool = True
    require_dt_partition_on_dwd: bool = True
    row_filter: str | None = None  # 行级 RLS 过滤谓词（例如 "region = '华南'"）
    explain_row_approval_threshold: int | None = None
    allow_hitl_approval: bool = False


class SemanticCatalog(BaseModel):
    """顶层版本化语义与血缘总目录（MDL）：从 YAML 加载并支持 5 分钟热回滚。"""

    version: str
    tables: list[TableModel] = Field(default_factory=list)
    metrics: list[MetricDef] = Field(default_factory=list)
    relationships: list[JoinRelationship] = Field(default_factory=list)
    lineage_edges: list[LineageEdge] = Field(default_factory=list)
    column_lineage: list[ColumnLineageEdge] = Field(default_factory=list)
    policies: list[RolePolicy] = Field(default_factory=list)
    entity_synonyms: dict[str, str] = Field(default_factory=dict)
