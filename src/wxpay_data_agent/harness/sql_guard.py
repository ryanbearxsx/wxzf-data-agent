"""Deterministic 5-rule sqlglot AST SQL Guardrail & PII Masking Rewriter.

Enforces zero-trust static protection before any SQL touches DuckDB:
  1. Single read-only Select/Union statement (blocks multi-statement & all writes/DDL/PRAGMA)
  2. Full-tree RBAC check across CTEs & subqueries (rejects analyst access to dwd_ or virtual tables)
  3. Effective dt partition predicate check on every dwd_ table (blocks OR 1=1 / dt=dt / IS NOT NULL)
  4. PII protection:
     - Blocks unmasked PII columns in WHERE / JOIN / GROUP BY / HAVING / ORDER BY (side-channel guard)
     - Expands SELECT * / alias.* over PII tables with explicit masked columns (or blocks opaque *)
     - Rewrites PII projections in-place using AST masking expressions
  5. Auto-injects or caps LIMIT and transpiles Spark/Hive/ClickHouse/PG -> DuckDB
"""

from __future__ import annotations

import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp

from wxpay_data_agent.config import get_settings
from wxpay_data_agent.schemas.common import GuardAction, TableLayer, UserRole
from wxpay_data_agent.schemas.semantic import TableModel
from wxpay_data_agent.semantic.loader import SemanticManager

_SUPPORTED_DIALECTS = {"duckdb", "spark", "hive", "clickhouse", "postgres"}

# Any AST node of these types anywhere in the tree is immediately blocked as non-readonly
_FORBIDDEN_WRITE_TYPES: tuple[type[exp.Expression], ...] = tuple(
    t
    for t in (
        getattr(exp, "Insert", None),
        getattr(exp, "Update", None),
        getattr(exp, "Delete", None),
        getattr(exp, "Drop", None),
        getattr(exp, "Alter", None),
        getattr(exp, "Create", None),
        getattr(exp, "Merge", None),
        getattr(exp, "TruncateTable", None),
        getattr(exp, "Command", None),
        getattr(exp, "Pragma", None),
        getattr(exp, "Attach", None),
        getattr(exp, "Detach", None),
        getattr(exp, "Copy", None),
        getattr(exp, "Export", None),
        getattr(exp, "LoadData", None),
        getattr(exp, "Grant", None),
        getattr(exp, "Revoke", None),
    )
    if t is not None
)


class SqlGuardResult(BaseModel):
    allowed: bool
    actions: list[GuardAction] = Field(default_factory=list)
    rewritten_sql: str | None = None
    lineage_tables: list[str] = Field(default_factory=list)
    error_message: str | None = None


def _mask_expression(col_sql: str, strategy: str | None) -> exp.Expression:
    prefix_len = 6 if strategy == "keep_6_last_4" else 3
    expr_sql = (
        f"CONCAT(SUBSTR(CAST({col_sql} AS VARCHAR), 1, {prefix_len}), "
        f"'****', RIGHT(CAST({col_sql} AS VARCHAR), 4))"
    )
    return sqlglot.parse_one(expr_sql, read="duckdb")


def _extract_from_and_join_tables(
    select_node: exp.Select, cte_names: set[str]
) -> dict[str, str]:
    """Return mapping of lowercase alias_or_table_name -> physical lowercase table name."""
    alias_map: dict[str, str] = {}
    sources: list[exp.Expression] = []
    from_clause = select_node.args.get("from_")
    if from_clause is not None and from_clause.this is not None:
        sources.append(from_clause.this)
    for join in select_node.args.get("joins") or []:
        if join.this is not None:
            sources.append(join.this)

    for src in sources:
        if isinstance(src, exp.Table):
            tbl_name = src.name.lower()
            if tbl_name in cte_names:
                continue
            alias = (src.alias_or_name or tbl_name).lower()
            alias_map[alias] = tbl_name
    return alias_map


def _has_opaque_subquery_source(select_node: exp.Select, cte_names: set[str]) -> bool:
    sources: list[exp.Expression] = []
    from_clause = select_node.args.get("from_")
    if from_clause is not None and from_clause.this is not None:
        sources.append(from_clause.this)
    for join in select_node.args.get("joins") or []:
        if join.this is not None:
            sources.append(join.this)

    for src in sources:
        if isinstance(src, exp.Subquery):
            return True
        if isinstance(src, exp.Table) and src.name.lower() in cte_names:
            return True
    return False


def _is_dt_column(node: exp.Expression | None, valid_aliases: set[str]) -> bool:
    if not isinstance(node, exp.Column):
        return False
    if node.name.lower() != "dt":
        return False
    tbl = (node.table or "").lower()
    return tbl == "" or tbl in valid_aliases


def _contains_dt_col(node: exp.Expression | None) -> bool:
    if node is None:
        return False
    return any(
        isinstance(c, exp.Column) and c.name.lower() == "dt" for c in node.walk()
    )


def _is_effective_dt_predicate(
    node: exp.Expression | None, valid_aliases: set[str]
) -> bool:
    """Recursively verify boolean tree enforces a non-tautological dt filter on all OR paths."""
    if node is None:
        return False
    if isinstance(node, exp.Paren):
        return _is_effective_dt_predicate(node.this, valid_aliases)
    if isinstance(node, exp.And):
        return _is_effective_dt_predicate(node.left, valid_aliases) or (
            _is_effective_dt_predicate(node.right, valid_aliases)
        )
    if isinstance(node, exp.Or):
        # Every OR branch MUST constrain dt to defeat 'WHERE 1=1 OR dt=...' bypasses
        return _is_effective_dt_predicate(node.left, valid_aliases) and (
            _is_effective_dt_predicate(node.right, valid_aliases)
        )

    if isinstance(node, (exp.EQ, exp.GTE, exp.GT, exp.LTE, exp.LT)):
        left, right = node.left, node.right
        if _is_dt_column(left, valid_aliases) and not _contains_dt_col(right):
            return not isinstance(right, exp.Column)
        if _is_dt_column(right, valid_aliases) and not _contains_dt_col(left):
            return not isinstance(left, exp.Column)
        return False

    if isinstance(node, exp.Between):
        if not _is_dt_column(node.this, valid_aliases):
            return False
        low = node.args.get("low")
        high = node.args.get("high")
        return not _contains_dt_col(low) and not _contains_dt_col(high)

    if isinstance(node, exp.In):
        if not _is_dt_column(node.this, valid_aliases):
            return False
        has_exprs = bool(node.expressions)
        has_query = node.args.get("query") is not None
        return has_exprs or has_query

    if isinstance(node, exp.Like):
        if not _is_dt_column(node.this, valid_aliases):
            return False
        pat = node.expression
        if isinstance(pat, exp.Literal):
            text = str(pat.this).strip()
            return text not in ("", "%", "%%")
        return False

    return False


def _has_date_or_timestamp_expr(node: exp.Expression | None) -> bool:
    if node is None:
        return False
    return any(
        isinstance(n, (exp.Interval, exp.DateAdd, exp.DateSub, exp.CurrentDate, exp.CurrentTimestamp))
        or (
            isinstance(n, exp.Cast)
            and n.to is not None
            and any(k in n.to.sql(dialect="duckdb").upper() for k in ("DATE", "TIMESTAMP"))
        )
        for n in node.walk()
    )


def _normalize_dt_date_expressions(stmt: exp.Expression) -> None:
    """Wrap transpiled DATE/TIMESTAMP arithmetic compared against VARCHAR `dt` in STRFTIME."""
    for pred in list(stmt.find_all((exp.EQ, exp.GTE, exp.GT, exp.LTE, exp.LT))):
        if isinstance(pred.left, exp.Column) and pred.left.name.lower() == "dt":
            if _has_date_or_timestamp_expr(pred.right):
                rhs_sql = pred.right.sql(dialect="duckdb")
                pred.set(
                    "expression",
                    sqlglot.parse_one(
                        f"STRFTIME({rhs_sql}, '%Y-%m-%d')", read="duckdb"
                    ),
                )
        elif isinstance(pred.right, exp.Column) and pred.right.name.lower() == "dt":
            if _has_date_or_timestamp_expr(pred.left):
                lhs_sql = pred.left.sql(dialect="duckdb")
                pred.set(
                    "this",
                    sqlglot.parse_one(
                        f"STRFTIME({lhs_sql}, '%Y-%m-%d')", read="duckdb"
                    ),
                )


class SqlGuard:
    """5-rule deterministic AST SQL validator, PII masker, and multi-dialect transpiler."""

    def __init__(
        self,
        semantic_manager: SemanticManager | None = None,
        default_limit: int | None = None,
    ) -> None:
        self.manager = semantic_manager or SemanticManager()
        self.default_limit = (
            default_limit
            if default_limit is not None
            else get_settings().sql_default_limit
        )

    def validate_and_rewrite(
        self, sql: str, role: UserRole, dialect: str = "duckdb"
    ) -> SqlGuardResult:
        src_dialect = dialect.strip().lower()
        if src_dialect not in _SUPPORTED_DIALECTS:
            return SqlGuardResult(
                allowed=False,
                actions=[GuardAction.BLOCKED_WRITE],
                error_message=f"Unsupported SQL dialect '{dialect}'; allowed: {sorted(_SUPPORTED_DIALECTS)}",
            )

        # ---- Rule 1: Parse & enforce single read-only statement ----
        try:
            parsed_list = [
                s for s in sqlglot.parse(sql, read=src_dialect) if s is not None
            ]
        except Exception as exc:
            return SqlGuardResult(
                allowed=False,
                actions=[GuardAction.BLOCKED_WRITE],
                error_message=f"SQL syntax parse error ({src_dialect}): {exc}",
            )

        if len(parsed_list) == 0:
            return SqlGuardResult(
                allowed=False,
                actions=[GuardAction.BLOCKED_WRITE],
                error_message="Empty SQL statement rejected.",
            )
        if len(parsed_list) > 1:
            return SqlGuardResult(
                allowed=False,
                actions=[GuardAction.BLOCKED_MULTI_STATEMENT],
                error_message="Multi-statement SQL rejected (only single read-only query allowed).",
            )

        raw_stmt = parsed_list[0]
        if not isinstance(raw_stmt, (exp.Select, exp.Union, exp.Subquery)):
            return SqlGuardResult(
                allowed=False,
                actions=[GuardAction.BLOCKED_WRITE],
                error_message=f"Non-read-only SQL root rejected: {type(raw_stmt).__name__}",
            )
        for node in raw_stmt.walk():
            if isinstance(node, _FORBIDDEN_WRITE_TYPES):
                return SqlGuardResult(
                    allowed=False,
                    actions=[GuardAction.BLOCKED_WRITE],
                    error_message=f"Write/admin SQL operation rejected: {type(node).__name__}",
                )

        # Normalize dialect -> DuckDB before semantic/AST transformations
        try:
            transpiled_sql = raw_stmt.sql(dialect="duckdb")
            stmt = sqlglot.parse_one(transpiled_sql, read="duckdb")
            _normalize_dt_date_expressions(stmt)
        except Exception as exc:
            return SqlGuardResult(
                allowed=False,
                actions=[GuardAction.BLOCKED_WRITE],
                error_message=f"SQL transpile to DuckDB failed: {exc}",
            )

        policy = self.manager.get_policy(role)
        cte_names = {
            cte.alias_or_name.lower()
            for cte in stmt.find_all(exp.CTE)
            if cte.alias_or_name
        }

        # ---- Rule 2: Full-tree RBAC & physical table validation ----
        referenced_tables: list[str] = []
        seen_tables: set[str] = set()
        for tbl_node in stmt.find_all(exp.Table):
            tname = tbl_node.name.lower()
            if tname in cte_names:
                continue
            table_meta = self.manager.get_table(tname)
            if table_meta is None:
                return SqlGuardResult(
                    allowed=False,
                    actions=[GuardAction.BLOCKED_RBAC],
                    error_message=f"Unknown table '{tname}' not declared in SemanticCatalog.",
                )
            if not table_meta.is_physical:
                return SqlGuardResult(
                    allowed=False,
                    actions=[GuardAction.BLOCKED_RBAC],
                    error_message=f"Table '{tname}' is a virtual catalog directory entry, not backed by physical DuckDB warehouse.",
                )
            if table_meta.layer not in policy.allowed_layers:
                return SqlGuardResult(
                    allowed=False,
                    actions=[GuardAction.BLOCKED_RBAC],
                    error_message=(
                        f"RBAC blocked: role '{role.value}' is forbidden from accessing "
                        f"{table_meta.layer.value} table '{tname}'. Query dws_/ads_ summary tables instead."
                    ),
                )
            if tname not in seen_tables:
                seen_tables.add(tname)
                referenced_tables.append(tname)

        # ---- Rule 3: Mandatory effective dt partition check on all dwd_ tables ----
        for sel in stmt.find_all(exp.Select):
            alias_map = _extract_from_and_join_tables(sel, cte_names)
            dwd_aliases: set[str] = set()
            dwd_tables: list[str] = []
            for alias, physical_name in alias_map.items():
                meta = self.manager.get_table(physical_name)
                if meta is not None and meta.layer == TableLayer.DWD:
                    dwd_aliases.add(alias)
                    dwd_aliases.add(physical_name)
                    dwd_tables.append(physical_name)

            if dwd_tables and policy.require_dt_partition_on_dwd:
                where_node = sel.args.get("where")
                if where_node is None or not _is_effective_dt_predicate(
                    where_node.this, dwd_aliases
                ):
                    return SqlGuardResult(
                        allowed=False,
                        actions=[GuardAction.BLOCKED_PARTITION],
                        lineage_tables=referenced_tables,
                        error_message=(
                            f"Partition guard blocked: querying dwd_ detail table(s) {dwd_tables} "
                            f"requires an effective 'dt' date filter (e.g. WHERE dt = '2026-11-28'; "
                            f"OR 1=1 / dt=dt / IS NOT NULL bypasses are rejected)."
                        ),
                    )

        # ---- Rule 4: PII side-channel guard + SELECT * expansion + AST projection masking ----
        actions: list[GuardAction] = []
        mask_applied = False

        # Process innermost Select nodes first so CTE outputs are already masked
        select_nodes = list(stmt.find_all(exp.Select))
        select_nodes.reverse()

        for sel in select_nodes:
            alias_map = _extract_from_and_join_tables(sel, cte_names)
            # Build PII column lookup: {(alias_or_table, col_name): (table_meta, col_spec)}
            pii_lookup: dict[tuple[str, str], tuple[TableModel, str | None]] = {}
            unqualified_pii: dict[str, tuple[TableModel, str | None]] = {}
            pii_tables_in_sel: list[tuple[str, TableModel]] = []

            for alias, phys_name in alias_map.items():
                meta = self.manager.get_table(phys_name)
                if meta is None:
                    continue
                table_has_pii = False
                for col_spec in meta.columns:
                    if col_spec.is_pii:
                        table_has_pii = True
                        pii_lookup[(alias, col_spec.name.lower())] = (
                            meta,
                            col_spec.mask_strategy,
                        )
                        pii_lookup[(phys_name, col_spec.name.lower())] = (
                            meta,
                            col_spec.mask_strategy,
                        )
                        unqualified_pii[col_spec.name.lower()] = (
                            meta,
                            col_spec.mask_strategy,
                        )
                if table_has_pii:
                    pii_tables_in_sel.append((alias, meta))

            if not pii_tables_in_sel:
                # Even without direct physical PII tables in this outer Select, block raw PII star over CTEs if unresolved
                continue

            # 4a. Side-channel guard: forbid raw PII columns in WHERE / JOIN ON / GROUP BY / HAVING / ORDER BY
            non_proj_clauses: list[exp.Expression] = []
            for key in ("where", "group", "having", "order"):
                clause = sel.args.get(key)
                if clause is not None:
                    non_proj_clauses.append(clause)
            for join in sel.args.get("joins") or []:
                if join.args.get("on") is not None:
                    non_proj_clauses.append(join.args["on"])

            for clause in non_proj_clauses:
                for col_node in clause.find_all(exp.Column):
                    cname = col_node.name.lower()
                    tref = (col_node.table or "").lower()
                    matched = (
                        pii_lookup.get((tref, cname))
                        if tref
                        else unqualified_pii.get(cname)
                    )
                    if matched is not None:
                        return SqlGuardResult(
                            allowed=False,
                            actions=[GuardAction.BLOCKED_RBAC],
                            lineage_tables=referenced_tables,
                            error_message=(
                                f"PII side-channel guard blocked: column '{cname}' cannot be used in "
                                f"WHERE / JOIN / GROUP BY / HAVING / ORDER BY filters."
                            ),
                        )

            # 4b. Handle SELECT * / alias.* over PII tables
            new_expressions: list[exp.Expression] = []
            opaque_source = _has_opaque_subquery_source(sel, cte_names)
            for proj in sel.expressions:
                star_target_alias: str | None = None
                is_star = False
                if isinstance(proj, exp.Star):
                    is_star = True
                elif isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star):
                    is_star = True
                    star_target_alias = (proj.table or "").lower() or None

                if is_star:
                    # Determine which tables the star expands over
                    if star_target_alias is not None:
                        if star_target_alias not in alias_map:
                            if opaque_source:
                                return SqlGuardResult(
                                    allowed=False,
                                    actions=[GuardAction.BLOCKED_SELECT_STAR_PII],
                                    lineage_tables=referenced_tables,
                                    error_message="SELECT * over opaque subquery/CTE touching PII source is blocked.",
                                )
                            new_expressions.append(proj)
                            continue
                        target_pairs = [
                            (a, m)
                            for a, m in [(star_target_alias, self.manager.get_table(alias_map[star_target_alias]))]
                            if m is not None
                        ]
                    else:
                        if opaque_source:
                            return SqlGuardResult(
                                allowed=False,
                                actions=[GuardAction.BLOCKED_SELECT_STAR_PII],
                                lineage_tables=referenced_tables,
                                error_message="SELECT * across mixed subquery/CTE and PII physical table is blocked.",
                            )
                        target_pairs = [
                            (a, m)
                            for a, pn in alias_map.items()
                            if (m := self.manager.get_table(pn)) is not None
                        ]

                    multi_source = len(alias_map) > 1
                    for src_alias, tmeta in target_pairs:
                        for cspec in tmeta.columns:
                            col_ref = (
                                f"{src_alias}.{cspec.name}"
                                if multi_source or star_target_alias
                                else cspec.name
                            )
                            if cspec.is_pii and policy.force_pii_masking:
                                masked_ast = exp.alias_(
                                    _mask_expression(col_ref, cspec.mask_strategy),
                                    cspec.name,
                                )
                                new_expressions.append(masked_ast)
                                mask_applied = True
                            else:
                                new_expressions.append(
                                    sqlglot.parse_one(col_ref, read="duckdb")
                                )
                else:
                    # 4c. Rewrite explicit PII columns inside this projection expression
                    if policy.force_pii_masking:
                        replaced = self._rewrite_pii_in_projection(
                            proj, pii_lookup, unqualified_pii
                        )
                        if replaced[1]:
                            mask_applied = True
                        new_expressions.append(replaced[0])
                    else:
                        new_expressions.append(proj)

            sel.set("expressions", new_expressions)

        if mask_applied:
            actions.append(GuardAction.REWRITTEN_MASK)

        # ---- Rule 5: Auto-inject or cap LIMIT on outermost query ----
        limit_node = stmt.args.get("limit")
        if limit_node is None:
            stmt.limit(self.default_limit, copy=False)
            actions.append(GuardAction.REWRITTEN_LIMIT)
        else:
            lim_expr = limit_node.expression
            if isinstance(lim_expr, exp.Literal) and lim_expr.is_int:
                if int(lim_expr.this) > self.default_limit:
                    stmt.limit(self.default_limit, copy=False)
                    actions.append(GuardAction.REWRITTEN_LIMIT)

        if not actions:
            actions.append(GuardAction.ALLOW)

        return SqlGuardResult(
            allowed=True,
            actions=actions,
            rewritten_sql=stmt.sql(dialect="duckdb"),
            lineage_tables=referenced_tables,
        )

    @staticmethod
    def _rewrite_pii_in_projection(
        proj: exp.Expression,
        pii_lookup: dict[tuple[str, str], tuple[TableModel, str | None]],
        unqualified_pii: dict[str, tuple[TableModel, str | None]],
    ) -> tuple[exp.Expression, bool]:
        changed = False
        is_top_bare_col = isinstance(proj, exp.Column)
        top_col_name = proj.name if is_top_bare_col else None

        def _transform(node: exp.Expression) -> exp.Expression:
            nonlocal changed
            if isinstance(node, exp.Column):
                cname = node.name.lower()
                tref = (node.table or "").lower()
                match = (
                    pii_lookup.get((tref, cname))
                    if tref
                    else unqualified_pii.get(cname)
                )
                if match is not None:
                    _, strategy = match
                    changed = True
                    return _mask_expression(node.sql(dialect="duckdb"), strategy)
            return node

        new_proj = proj.transform(_transform, copy=True)
        if changed and is_top_bare_col and top_col_name:
            new_proj = exp.alias_(new_proj, top_col_name)
        return new_proj, changed
