"""Headless BI Semantic Compiler: compiles (metrics + dimensions + filters + role) -> SQL."""

from __future__ import annotations

from pydantic import BaseModel, Field

from wxpay_data_agent.schemas.common import UserRole
from wxpay_data_agent.schemas.semantic import MetricTableBinding
from wxpay_data_agent.semantic.loader import SemanticManager


class CompiledQueryResult(BaseModel):
    sql: str
    target_table: str
    joined_tables: list[str] = Field(default_factory=list)
    metrics_used: list[str] = Field(default_factory=list)
    dimensions_used: list[str] = Field(default_factory=list)
    column_lineage_chain: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SemanticCompiler:
    """Deterministic MQL-to-SQL compiler respecting RBAC layers, dimension coverage, & JOIN paths."""

    def __init__(self, manager: SemanticManager | None = None) -> None:
        self.manager = manager or SemanticManager()

    def _resolve_metric(self, raw_name: str):
        exact = self.manager.get_metric(raw_name)
        if exact is not None:
            return exact
        cleaned = raw_name.strip().lower()
        catalog = self.manager.get_catalog()
        syn_mapped = catalog.entity_synonyms.get(raw_name.strip())
        if syn_mapped:
            mapped_metric = self.manager.get_metric(syn_mapped)
            if mapped_metric is not None:
                return mapped_metric
        for m in catalog.metrics:
            if m.display_name.lower() == cleaned or any(
                a.lower() == cleaned for a in m.aliases
            ):
                return m
        valid_names = [m.name for m in catalog.metrics]
        raise KeyError(
            f"Unknown official metric: '{raw_name}'. Valid metrics: {valid_names}"
        )

    def _select_binding(
        self,
        metric_names: list[str],
        dimensions: list[str],
        role: UserRole,
    ) -> tuple[str, dict[str, str], list[str], list[str], list[str]]:
        policy = self.manager.get_policy(role)
        dim_set = set(dimensions)
        candidate_sets: list[dict[str, MetricTableBinding]] = []
        canonical_names: list[str] = []

        for raw_name in metric_names:
            metric = self._resolve_metric(raw_name)
            canonical_names.append(metric.name)
            if metric.candidate_tables:
                per_tbl = {b.table_name: b for b in metric.candidate_tables}
            else:
                tbl = self.manager.get_table(metric.preferred_table)
                dims = [c.name for c in tbl.columns] if tbl else []
                per_tbl = {
                    metric.preferred_table: MetricTableBinding(
                        table_name=metric.preferred_table,
                        supported_dimensions=dims,
                        formula_sql=metric.formula_sql,
                        priority=1,
                    )
                }
            candidate_sets.append(per_tbl)

        common_tables = set.intersection(*(set(cs.keys()) for cs in candidate_sets))
        accessible_exact: list[tuple[int, str]] = []
        accessible_via_dim_join: list[tuple[int, str]] = []

        dim_table = self.manager.get_table("dim_merchant_channel")
        dim_table_cols = {c.name for c in dim_table.columns} if dim_table else set()

        for tname in common_tables:
            tmeta = self.manager.get_table(tname)
            if tmeta is None or not tmeta.is_physical:
                continue
            if tmeta.layer not in policy.allowed_layers:
                continue

            bindings = [cs[tname] for cs in candidate_sets]
            priority_score = sum(b.priority for b in bindings)
            supported_all = set.intersection(
                *(set(b.supported_dimensions) for b in bindings)
            )
            if dim_set.issubset(supported_all):
                accessible_exact.append((priority_score, tname))
            elif (
                dim_set.issubset(supported_all | dim_table_cols)
                and self.manager.find_join_path(tname, "dim_merchant_channel")
            ):
                accessible_via_dim_join.append((priority_score + 10, tname))

        joined_tables: list[str] = []
        warnings: list[str] = []
        if accessible_exact:
            accessible_exact.sort()
            chosen_table = accessible_exact[0][1]
        elif accessible_via_dim_join:
            accessible_via_dim_join.sort()
            chosen_table = accessible_via_dim_join[0][1]
            joined_tables.append("dim_merchant_channel")
        else:
            raise ValueError(
                f"No accessible semantic table for role='{role.value}' covers metrics={metric_names} and dimensions={dimensions}."
            )

        formulas = {
            mname: cs[chosen_table].formula_sql
            for mname, cs in zip(canonical_names, candidate_sets)
        }
        return chosen_table, formulas, joined_tables, warnings, canonical_names

    def compile_query(
        self,
        metrics: list[str],
        dimensions: list[str] | None = None,
        where_clauses: list[str] | None = None,
        role: UserRole = UserRole.ANALYST,
        order_by_metric: str | None = None,
        limit: int = 100,
    ) -> CompiledQueryResult:
        dims = list(dimensions or [])
        chosen_table, formulas, joined_tables, warnings, canonical_metrics = self._select_binding(
            metrics, dims, role
        )

        # Build column qualification if joining dim_merchant_channel
        chosen_meta = self.manager.get_table(chosen_table)
        chosen_cols = {c.name for c in chosen_meta.columns} if chosen_meta else set()
        use_alias = bool(joined_tables)

        select_parts: list[str] = []
        group_parts: list[str] = []
        for d in dims:
            if use_alias:
                prefix = "t" if d in chosen_cols else "dim"
                col_expr = f"{prefix}.{d}"
            else:
                col_expr = d
            select_parts.append(col_expr)
            group_parts.append(col_expr)

        for mname, formula in formulas.items():
            select_parts.append(f"{formula} AS {mname}")

        from_sql = f"{chosen_table} t" if use_alias else chosen_table
        if use_alias and "dim_merchant_channel" in joined_tables:
            rels = self.manager.find_join_path(chosen_table, "dim_merchant_channel")
            join_key = rels[0].join_keys[0] if rels else "merchant_id"
            for r in rels:
                if r.warning:
                    warnings.append(r.warning)
            from_sql += f" JOIN dim_merchant_channel dim ON t.{join_key} = dim.{join_key}"

        sql_parts = [f"SELECT {', '.join(select_parts)}", f"FROM {from_sql}"]
        if where_clauses:
            qualified_wheres = list(where_clauses)
            if use_alias:
                # Qualify dt cleanly if ambiguous
                qualified_wheres = [
                    w.replace("dt ", "t.dt ").replace("dt=", "t.dt=")
                    if "dt" in w and "t.dt" not in w
                    else w
                    for w in qualified_wheres
                ]
            sql_parts.append(f"WHERE {' AND '.join(qualified_wheres)}")
        if group_parts:
            sql_parts.append(f"GROUP BY {', '.join(group_parts)}")
        order_target = (
            self._resolve_metric(order_by_metric).name
            if order_by_metric
            else canonical_metrics[0]
        )
        sql_parts.append(f"ORDER BY {order_target} DESC")
        sql_parts.append(f"LIMIT {int(limit)}")

        # Collect column lineage trace
        lineage_chain: list[str] = []
        for mname in canonical_metrics:
            edges = self.manager.trace_column_lineage(chosen_table, mname)
            for e in edges:
                lineage_chain.append(
                    f"{e.target_table}.{e.target_column} <- {e.source_table}.{e.source_column}"
                )

        return CompiledQueryResult(
            sql=" ".join(sql_parts),
            target_table=chosen_table,
            joined_tables=[chosen_table, *joined_tables],
            metrics_used=canonical_metrics,
            dimensions_used=dims,
            column_lineage_chain=lineage_chain,
            warnings=warnings,
        )
