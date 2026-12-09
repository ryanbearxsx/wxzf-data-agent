"""White-box Okapi BM25 + Wide-Table-First Funnel Catalog Retriever & Inspector."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

import jieba

from wxpay_data_agent.schemas.common import TableLayer, UserRole
from wxpay_data_agent.schemas.semantic import TableModel
from wxpay_data_agent.schemas.tools import (
    CatalogHit,
    InspectTableOutput,
    SearchCatalogOutput,
)
from wxpay_data_agent.semantic.loader import SemanticManager

# Suppress verbose jieba startup logs
jieba.setLogLevel(jieba.logging.WARNING)

_LAYER_PRIOR: dict[TableLayer, float] = {
    TableLayer.DWS: 0.45,
    TableLayer.ADS: 0.40,
    TableLayer.DIM: 0.15,
    TableLayer.DWD: 0.00,
}

_DEPRECATED_MARKERS = (
    "_bak",
    "_legacy",
    "_v1",
    "_raw_ods",
    "_hourly",
    "_monthly",
    "_snapshot",
    "已归档",
    "已下线",
    "已废弃",
    "历史封存",
    "草稿表",
)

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


class OkapiBM25:
    """Pure Python white-box Okapi BM25 retriever (zero external black-box rankers)."""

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
    """Two-stage progressive disclosure retriever over 50+ semantic tables & lineage."""

    def __init__(self, manager: SemanticManager | None = None) -> None:
        self.manager = manager or SemanticManager()
        self._indexed_version: str | None = None
        self._tables: list[TableModel] = []
        self._bm25: OkapiBM25 | None = None

    def _ensure_index(self) -> None:
        catalog = self.manager.get_catalog()
        if self._bm25 is not None and self._indexed_version == catalog.version:
            return

        self._tables = catalog.tables
        metric_by_table: dict[str, list[str]] = {}
        for m in catalog.metrics:
            for tbl in m.source_tables:
                metric_by_table.setdefault(tbl, []).append(
                    f"{m.name} {m.display_name} {' '.join(m.aliases)}"
                )

        corpus_tokens: list[list[str]] = []
        for t in self._tables:
            # Repeat table name and aliases slightly to give strong identifier weight
            doc_text = " ".join(
                [
                    t.name,
                    t.name,
                    t.layer.value,
                    " ".join(t.aliases),
                    t.description,
                    " ".join(metric_by_table.get(t.name, [])),
                ]
            )
            corpus_tokens.append(tokenize_mixed(doc_text))

        self._bm25 = OkapiBM25(corpus_tokens)
        self._indexed_version = catalog.version

    def _expand_query_tokens(self, query: str) -> tuple[list[str], list[str]]:
        catalog = self.manager.get_catalog()
        normalized_query, applied = self.manager.normalize_query(query)
        tokens = tokenize_mixed(normalized_query)

        # Match canonical metrics directly from query or applied synonym targets
        matched_metrics: list[str] = []
        target_values = set(applied.values())
        for m in catalog.metrics:
            candidates = [m.name, m.display_name, *m.aliases]
            if m.name in target_values or any(c in query for c in candidates):
                matched_metrics.append(m.name)
                tokens.extend(tokenize_mixed(f"{m.name} {m.display_name} {m.preferred_table}"))
        return tokens, matched_metrics

    @staticmethod
    def _is_deprecated_or_distractor(t: TableModel) -> bool:
        haystack = f"{t.name.lower()} {t.description.lower()}"
        return any(marker in haystack for marker in _DEPRECATED_MARKERS)

    def search_catalog(self, query: str, top_k: int = 6) -> SearchCatalogOutput:
        """Funnel coarse retrieval: returns lightweight table summaries & lineage tags only."""
        self._ensure_index()
        assert self._bm25 is not None

        q_tokens, matched_metrics = self._expand_query_tokens(query)
        raw_scores = self._bm25.score_all(q_tokens)
        catalog = self.manager.get_catalog()
        preferred_tables = {
            m.preferred_table for m in catalog.metrics if m.name in matched_metrics
        }

        scored_hits: list[CatalogHit] = []
        for table, bm25_score in zip(self._tables, raw_scores):
            if bm25_score <= 0.0 and table.name not in preferred_tables:
                continue

            total_score = bm25_score + _LAYER_PRIOR.get(table.layer, 0.0)
            if table.is_physical:
                total_score += 0.35
            if table.name in preferred_tables:
                total_score += 0.85
            if self._is_deprecated_or_distractor(table):
                total_score -= 0.75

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
        """Progressive disclosure step 2: inspect schema, metrics, and RBAC boundary."""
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

        related_metrics = [
            {
                "name": m.name,
                "display_name": m.display_name,
                "metric_type": m.metric_type.value,
                "formula_sql": m.formula_sql,
                "preferred_table": m.preferred_table,
                "pitfalls": m.pitfalls,
            }
            for m in self.manager.get_catalog().metrics
            if table_name in m.source_tables or m.preferred_table == table_name
        ]

        warnings: list[str] = []
        if not table.is_physical:
            warnings.append(
                f"注意：{table.name} 为目录模拟表，当前 DuckDB 物理数仓尚未接入该域实表。"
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
