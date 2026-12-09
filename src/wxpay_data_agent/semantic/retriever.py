"""White-box Okapi BM25 + Dimension-Aware Funnel Catalog Retriever & Inspector.

Ranks purely on semantic signals, TableStatus, TableGrain, Layer Prior, and
Metric-Dimension binding coverage — with ZERO is_physical bias.
"""

from __future__ import annotations

import math
import re
import threading
from collections import Counter
from typing import Iterable

import jieba

from wxpay_data_agent.schemas.common import (
    TableGrain,
    TableLayer,
    TableStatus,
    UserRole,
)
from wxpay_data_agent.schemas.semantic import TableModel
from wxpay_data_agent.schemas.tools import (
    CatalogHit,
    InspectTableOutput,
    SearchCatalogOutput,
)
from wxpay_data_agent.semantic.loader import SemanticManager

jieba.setLogLevel(jieba.logging.WARNING)

_LAYER_PRIOR: dict[TableLayer, float] = {
    TableLayer.DWS: 0.35,
    TableLayer.ADS: 0.30,
    TableLayer.DIM: 0.10,
    TableLayer.DWD: 0.00,
}

_STATUS_ADJUSTMENT: dict[TableStatus, float] = {
    TableStatus.ACTIVE: 0.00,
    TableStatus.DRAFT: -0.45,
    TableStatus.DEPRECATED: -0.85,
}

_GRAIN_ADJUSTMENT: dict[TableGrain, float] = {
    TableGrain.DAILY: 0.15,
    TableGrain.DIM: 0.10,
    TableGrain.DETAIL: 0.00,
    TableGrain.HOURLY: -0.25,
    TableGrain.MONTHLY: -0.25,
}

_DIM_KEYWORDS: dict[str, tuple[str, ...]] = {
    "industry": ("行业", "类目", "餐饮", "零售", "交通出行", "医疗健康", "生活服务", "电商"),
    "merchant_mode": ("服务商", "直连", "间连", "isv", "direct"),
    "merchant_id": ("商户号", "头部商户", "商户排名", "merchant_id"),
    "channel_id": ("通道", "渠道", "银行", "工行", "建行", "招行", "网联", "channel"),
    "pay_method": ("支付方式", "支付产品", "付款码", "扫码", "小程序", "micropay", "jsapi", "native"),
    "error_code": ("错误码", "失败原因", "网关超时", "error_code"),
    "risk_rule_id": ("风控规则", "误杀", "risk_rule"),
    "pay_dt": ("隔日退款", "支付日", "归属日", "pay_dt"),
}

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]+")


def tokenize_mixed(text: str) -> list[str]:
    """Tokenize mixed Chinese prose and underscore-separated SQL identifiers."""
    tokens: list[str] = []
    for seg in _TOKEN_RE.findall(text.lower()):
        if seg.isascii():
            tokens.append(seg)
        else:
            tokens.extend(t for t in jieba.cut_for_search(seg) if t.strip())
    return tokens


def detect_requested_dimensions(query: str) -> list[str]:
    """Infer structured physical dimension names implied by user's Chinese/English query."""
    q_low = query.lower()
    detected: list[str] = []
    for dim, keywords in _DIM_KEYWORDS.items():
        if any(kw in q_low for kw in keywords):
            detected.append(dim)
    return detected


class OkapiBM25:
    """Pure Python white-box Okapi BM25 retriever."""

    def __init__(
        self,
        corpus_tokens: list[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.doc_count = len(corpus_tokens)
        self.doc_freqs: list[Counter[str]] = [Counter(doc) for doc in corpus_tokens]
        self.doc_lens = [len(doc) for doc in corpus_tokens]
        self.avg_dl = (
            sum(self.doc_lens) / self.doc_count if self.doc_count > 0 else 1.0
        )

        df: Counter[str] = Counter()
        for freq in self.doc_freqs:
            for term in freq:
                df[term] += 1

        self.idf: dict[str, float] = {
            term: math.log((self.doc_count - n_q + 0.5) / (n_q + 0.5) + 1.0)
            for term, n_q in df.items()
        }

    def score_all(self, query_tokens: Iterable[str]) -> list[float]:
        q_terms = list(query_tokens)
        if not q_terms or self.doc_count == 0:
            return [0.0] * self.doc_count

        scores: list[float] = []
        for idx, tf_map in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx]
            norm = 1.0 - self.b + self.b * (dl / self.avg_dl)
            score = 0.0
            for term in q_terms:
                if term not in tf_map:
                    continue
                tf = tf_map[term]
                idf = self.idf.get(term, 0.0)
                score += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
            scores.append(score)
        return scores


class CatalogRetriever:
    """Thread-safe progressive disclosure & dimension-aware catalog retriever."""

    def __init__(self, manager: SemanticManager | None = None) -> None:
        self.manager = manager or SemanticManager()
        self._lock = threading.RLock()
        self._indexed_version: str | None = None
        self._tables: list[TableModel] = []
        self._bm25: OkapiBM25 | None = None

    def _ensure_index(self) -> None:
        with self._lock:
            catalog = self.manager.get_catalog()
            if self._bm25 is not None and self._indexed_version == catalog.version:
                return

            self._tables = catalog.tables
            metric_by_table: dict[str, list[str]] = {}
            for m in catalog.metrics:
                bound_names = (
                    {b.table_name for b in m.candidate_tables}
                    if m.candidate_tables
                    else set(m.source_tables)
                )
                for tbl in bound_names:
                    metric_by_table.setdefault(tbl, []).append(
                        f"{m.name} {m.display_name} {' '.join(m.aliases)}"
                    )

            corpus_tokens: list[list[str]] = []
            for t in self._tables:
                # 仅索引列名（不拼冗长列注释），避免宽表因字段文档详尽而被 BM25 文档长度惩罚稀释权重
                col_names = " ".join(c.name for c in t.columns)
                doc_text = " ".join(
                    [
                        t.name,
                        t.name,
                        t.layer.value,
                        t.grain.value,
                        " ".join(t.aliases),
                        t.description,
                        col_names,
                        " ".join(metric_by_table.get(t.name, [])),
                    ]
                )
                corpus_tokens.append(tokenize_mixed(doc_text))

            self._bm25 = OkapiBM25(corpus_tokens)
            self._indexed_version = catalog.version

    def _expand_query_tokens(self, query: str) -> tuple[list[str], list[str], list[str]]:
        catalog = self.manager.get_catalog()
        normalized_query, applied = self.manager.normalize_query(query)
        tokens = tokenize_mixed(normalized_query)
        req_dims = detect_requested_dimensions(query)

        matched_metrics: list[str] = []
        target_values = set(applied.values())
        for m in catalog.metrics:
            candidates = [m.name, m.display_name, *m.aliases]
            if m.name in target_values or any(c in query for c in candidates):
                matched_metrics.append(m.name)
                tokens.extend(tokenize_mixed(f"{m.name} {m.display_name}"))
        return tokens, matched_metrics, req_dims

    def search_catalog(self, query: str, top_k: int = 6) -> SearchCatalogOutput:
        """Funnel coarse retrieval using BM25 + Status + Grain + Dimension coverage."""
        with self._lock:
            self._ensure_index()
            assert self._bm25 is not None
            tables_snapshot = list(self._tables)

        q_tokens, matched_metrics, req_dims = self._expand_query_tokens(query)
        raw_scores = self._bm25.score_all(q_tokens)
        max_bm25 = max(raw_scores) if raw_scores else 0.0
        catalog = self.manager.get_catalog()

        # Compute dimension-aware metric binding boost on normalized scale (no is_physical cheating!)
        binding_boost: dict[str, float] = {}
        for m in catalog.metrics:
            if m.name not in matched_metrics:
                continue
            if m.candidate_tables:
                for b in m.candidate_tables:
                    dims_set = set(b.supported_dimensions)
                    if all(d in dims_set for d in req_dims):
                        boost = max(0.25, 0.85 - 0.15 * b.priority)
                    elif req_dims:
                        boost = 0.02
                    else:
                        boost = max(0.25, 0.70 - 0.15 * b.priority)
                    binding_boost[b.table_name] = max(
                        binding_boost.get(b.table_name, 0.0), boost
                    )
            else:
                binding_boost[m.preferred_table] = max(
                    binding_boost.get(m.preferred_table, 0.0), 0.55
                )

        wants_hourly = "小时" in query or "hourly" in query.lower()
        wants_monthly = "月度" in query or "月报" in query or "monthly" in query.lower()
        wants_legacy = any(
            w in query.lower() for w in ("历史", "旧版", "legacy", "备份", "废弃", "v1")
        )

        scored_hits: list[CatalogHit] = []
        for table, bm25_raw in zip(tables_snapshot, raw_scores):
            b_boost = binding_boost.get(table.name, 0.0)
            if bm25_raw <= 0.0 and b_boost <= 0.0:
                continue

            bm25_norm = (bm25_raw / max_bm25) if max_bm25 > 0.0 else 0.0
            total_score = bm25_norm + _LAYER_PRIOR.get(table.layer, 0.0) + b_boost
            status_adj = _STATUS_ADJUSTMENT.get(table.status, 0.0)
            if table.status == TableStatus.DEPRECATED and wants_legacy:
                status_adj = 0.25
            total_score += status_adj

            grain_adj = _GRAIN_ADJUSTMENT.get(table.grain, 0.0)
            if table.grain == TableGrain.HOURLY and wants_hourly:
                grain_adj = 0.25
            elif table.grain == TableGrain.MONTHLY and wants_monthly:
                grain_adj = 0.25
            total_score += grain_adj

            # Boost if table's declared columns cover all requested dimensions
            if req_dims and table.columns:
                tbl_col_names = {c.name for c in table.columns}
                if all(d in tbl_col_names for d in req_dims):
                    total_score += 0.20

            scored_hits.append(
                CatalogHit(
                    table_name=table.name,
                    layer=table.layer,
                    description=table.description,
                    score=round(max(total_score, 0.01), 4),
                    is_physical=table.is_physical,
                    upstream_parents=self.manager.get_upstream_parents(table.name),
                    downstream_children=self.manager.get_downstream_children(
                        table.name
                    ),
                )
            )

        scored_hits.sort(key=lambda h: h.score, reverse=True)
        return SearchCatalogOutput(
            hits=scored_hits[:top_k], matched_metrics=matched_metrics
        )

    def inspect_table(
        self, table_name: str, role: UserRole
    ) -> InspectTableOutput:
        """Progressive disclosure step 2: inspect columns, formulas, RLS, and lineage."""
        table = self.manager.get_table(table_name)
        if table is None:
            raise KeyError(f"Unknown table in SemanticCatalog: {table_name}")

        policy = self.manager.get_policy(role)
        upstream = self.manager.get_upstream_parents(table_name)
        downstream = self.manager.get_downstream_children(table_name)

        if table.layer not in policy.allowed_layers:
            alt_msg = (
                f"可改查下游汇总表: {', '.join(downstream)}"
                if downstream
                else "请转数据研发角色排查"
            )
            return InspectTableOutput(
                table_name=table.name,
                layer=table.layer,
                description=table.description,
                partition_column=table.partition_column,
                accessible=False,
                columns=[],
                related_metrics=[],
                upstream_parents=upstream,
                downstream_children=downstream,
                warnings=[
                    f"RBAC 权限拦截：当前角色 {role.value} 无权访问 {table.layer.value} 层表 {table.name}。{alt_msg}"
                ],
            )

        col_dicts = [
            {
                "name": c.name,
                "data_type": c.data_type,
                "description": c.description,
                "is_pk": c.is_pk,
                "is_fk": c.is_fk,
                "is_partition": c.is_partition,
                "is_pii": c.is_pii,
                "mask_strategy": c.mask_strategy,
                "allowed_values": c.allowed_values,
            }
            for c in table.columns
        ]

        related_metrics = []
        for m in self.manager.get_catalog().metrics:
            matching_binding = next(
                (b for b in m.candidate_tables if b.table_name == table_name), None
            )
            if (
                matching_binding is not None
                or table_name in m.source_tables
                or m.preferred_table == table_name
            ):
                related_metrics.append(
                    {
                        "name": m.name,
                        "display_name": m.display_name,
                        "metric_type": m.metric_type.value,
                        "formula_sql": matching_binding.formula_sql
                        if matching_binding
                        else m.formula_sql,
                        "supported_dimensions": matching_binding.supported_dimensions
                        if matching_binding
                        else [],
                        "accounting_basis": m.accounting_basis,
                        "preferred_table": m.preferred_table,
                        "pitfalls": m.pitfalls,
                    }
                )

        warnings: list[str] = []
        if not table.is_physical:
            warnings.append(
                f"注意：{table.name} 为目录模拟表，当前 DuckDB 物理数仓尚未接入该域实表。"
            )
        if policy.row_filter:
            warnings.append(
                f"RLS 行级过滤生效：当前角色查询时系统将自动注入过滤条件 ({policy.row_filter})。"
            )
        if table.partition_column:
            warnings.append(
                f"查询 {table.name} 建议显式过滤分区列 {table.partition_column}（dwd_ 层强制必带）。"
            )
        for rel in self.manager.get_relationships_for_table(table_name):
            if rel.warning:
                warnings.append(
                    f"[{rel.left_table} <-> {rel.right_table} ({rel.cardinality})] {rel.warning}"
                )

        return InspectTableOutput(
            table_name=table.name,
            layer=table.layer,
            description=table.description,
            partition_column=table.partition_column,
            accessible=True,
            columns=col_dicts,
            related_metrics=related_metrics,
            upstream_parents=upstream,
            downstream_children=downstream,
            warnings=warnings,
        )
