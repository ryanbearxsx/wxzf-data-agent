"""Pydantic v2 contracts for the Semantic Layer (MDL), Lineage DAG, and Policies."""

from __future__ import annotations

from pydantic import BaseModel, Field

from wxpay_data_agent.schemas.common import MetricType, TableLayer, UserRole


class ColumnSpec(BaseModel):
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
    name: str
    layer: TableLayer
    description: str
    is_physical: bool = True  # False for the 50 virtual catalog stress-test entries
    partition_column: str | None = None
    primary_keys: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    columns: list[ColumnSpec] = Field(default_factory=list)


class MetricDef(BaseModel):
    name: str
    display_name: str
    metric_type: MetricType
    formula_sql: str
    preferred_table: str
    description: str
    aliases: list[str] = Field(default_factory=list)
    pitfalls: list[str] = Field(default_factory=list)
    source_tables: list[str] = Field(default_factory=list)


class JoinRelationship(BaseModel):
    left_table: str
    right_table: str
    join_keys: list[str]
    cardinality: str  # "1:1" | "1:N" | "N:1"
    warning: str | None = None


class LineageEdge(BaseModel):
    parent_table: str
    child_table: str
    transform_summary: str


class RolePolicy(BaseModel):
    role: UserRole
    allowed_layers: list[TableLayer]
    allow_lineage_drilldown_to_dwd: bool
    force_pii_masking: bool = True
    require_dt_partition_on_dwd: bool = True
    explain_row_approval_threshold: int | None = None
    allow_hitl_approval: bool = False


class SemanticCatalog(BaseModel):
    """Top-level versioned semantic & lineage catalog (MDL)."""

    version: str
    tables: list[TableModel] = Field(default_factory=list)
    metrics: list[MetricDef] = Field(default_factory=list)
    relationships: list[JoinRelationship] = Field(default_factory=list)
    lineage_edges: list[LineageEdge] = Field(default_factory=list)
    policies: list[RolePolicy] = Field(default_factory=list)
    entity_synonyms: dict[str, str] = Field(default_factory=dict)
