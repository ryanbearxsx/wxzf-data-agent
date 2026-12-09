"""EXPLAIN (FORMAT JSON) + static dwd_ date-span Cost Gate."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

import sqlglot
from pydantic import BaseModel
from sqlglot import exp

from wxpay_data_agent.config import get_settings
from wxpay_data_agent.schemas.common import TableLayer, UserRole
from wxpay_data_agent.sandbox.warehouse import WarehouseExecutor
from wxpay_data_agent.semantic.loader import SemanticManager

_DATE_LITERAL_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DWD_EST_ROWS_PER_DAY = 5000
_DWD_FULL_MONTH_DAYS = 30
_DWD_SPAN_APPROVAL_DAYS = 10


class CostGateResult(BaseModel):
    requires_approval: bool
    estimated_rows: int
    explain_estimated_rows: int
    static_dwd_estimated_rows: int
    reason: str | None = None


def _max_cardinality_from_plan(nodes: list[dict[str, Any]]) -> int:
    max_rows = 0
    stack = list(nodes)
    while stack:
        node = stack.pop()
        extra = node.get("extra_info") or {}
        est_raw = extra.get("Estimated Cardinality")
        if est_raw is not None:
            try:
                max_rows = max(max_rows, int(float(str(est_raw).replace(",", ""))))
            except ValueError:
                pass
        for child in node.get("children") or []:
            if isinstance(child, dict):
                stack.append(child)
    return max_rows


def _estimate_dwd_span_days(stmt: exp.Expression, manager: SemanticManager) -> int:
    """Conservatively estimate days scanned on any dwd_ table from AST WHERE predicates."""
    cte_names = {
        c.alias_or_name.lower() for c in stmt.find_all(exp.CTE) if c.alias_or_name
    }
    max_days = 0

    for sel in stmt.find_all(exp.Select):
        has_dwd = False
        from_clause = sel.args.get("from_")
        srcs = [from_clause.this] if from_clause and from_clause.this else []
        srcs.extend(j.this for j in (sel.args.get("joins") or []) if j.this)
        for src in srcs:
            if isinstance(src, exp.Table) and src.name.lower() not in cte_names:
                meta = manager.get_table(src.name.lower())
                if meta is not None and meta.layer == TableLayer.DWD:
                    has_dwd = True
                    break
        if not has_dwd:
            continue

        where_node = sel.args.get("where")
        if where_node is None:
            return _DWD_FULL_MONTH_DAYS

        eq_dates: set[str] = set()
        min_date: date | None = None
        max_date: date | None = None
        bounded_upper = False
        bounded_lower = False

        for pred in where_node.find_all(
            (exp.EQ, exp.Between, exp.In, exp.GTE, exp.GT, exp.LTE, exp.LT)
        ):
            if isinstance(pred, exp.EQ) and isinstance(pred.left, exp.Column) and pred.left.name.lower() == "dt":
                if isinstance(pred.right, exp.Literal) and _DATE_LITERAL_RE.match(str(pred.right.this)):
                    eq_dates.add(str(pred.right.this))
            elif isinstance(pred, exp.In) and isinstance(pred.this, exp.Column) and pred.this.name.lower() == "dt":
                for e in pred.expressions:
                    if isinstance(e, exp.Literal) and _DATE_LITERAL_RE.match(str(e.this)):
                        eq_dates.add(str(e.this))
            elif isinstance(pred, exp.Between) and isinstance(pred.this, exp.Column) and pred.this.name.lower() == "dt":
                low, high = pred.args.get("low"), pred.args.get("high")
                if (
                    isinstance(low, exp.Literal)
                    and isinstance(high, exp.Literal)
                    and _DATE_LITERAL_RE.match(str(low.this))
                    and _DATE_LITERAL_RE.match(str(high.this))
                ):
                    d1 = date.fromisoformat(str(low.this))
                    d2 = date.fromisoformat(str(high.this))
                    max_days = max(max_days, abs((d2 - d1).days) + 1)
                    bounded_lower = True
                    bounded_upper = True
            elif isinstance(pred, (exp.GTE, exp.GT)) and isinstance(pred.left, exp.Column) and pred.left.name.lower() == "dt":
                bounded_lower = True
                if isinstance(pred.right, exp.Literal) and _DATE_LITERAL_RE.match(str(pred.right.this)):
                    d = date.fromisoformat(str(pred.right.this))
                    min_date = d if min_date is None else max(min_date, d)
            elif isinstance(pred, (exp.LTE, exp.LT)) and isinstance(pred.left, exp.Column) and pred.left.name.lower() == "dt":
                bounded_upper = True
                if isinstance(pred.right, exp.Literal) and _DATE_LITERAL_RE.match(str(pred.right.this)):
                    d = date.fromisoformat(str(pred.right.this))
                    max_date = d if max_date is None else min(max_date, d)

        if eq_dates and not (bounded_lower and not bounded_upper):
            max_days = max(max_days, len(eq_dates))
        elif min_date is not None and max_date is not None:
            max_days = max(max_days, abs((max_date - min_date).days) + 1)
        elif min_date is not None and not bounded_upper:
            # e.g., dt >= '2026-11-01' without upper bound -> span to 2026-11-30
            end_of_month = date(2026, 11, 30)
            span = max(1, (end_of_month - min_date).days + 1)
            max_days = max(max_days, min(_DWD_FULL_MONTH_DAYS, span))
        elif not bounded_lower and not eq_dates:
            max_days = max(max_days, _DWD_FULL_MONTH_DAYS)
        else:
            max_days = max(max_days, 1)

    return max_days


class CostGate:
    """Dual-check cost gate combining DuckDB EXPLAIN plan cardinality & dwd_ date span."""

    def __init__(
        self,
        warehouse: WarehouseExecutor,
        semantic_manager: SemanticManager | None = None,
        default_threshold: int | None = None,
    ) -> None:
        self.warehouse = warehouse
        self.manager = semantic_manager or SemanticManager()
        self.default_threshold = (
            default_threshold
            if default_threshold is not None
            else get_settings().explain_approval_row_threshold
        )

    def evaluate(self, sql: str, role: UserRole) -> CostGateResult:
        policy = self.manager.get_policy(role)
        threshold = policy.explain_row_approval_threshold or self.default_threshold

        plan_nodes = self.warehouse.explain_json(sql)
        explain_rows = _max_cardinality_from_plan(plan_nodes)

        stmt = sqlglot.parse_one(sql, read="duckdb")
        dwd_days = _estimate_dwd_span_days(stmt, self.manager)
        static_dwd_rows = dwd_days * _DWD_EST_ROWS_PER_DAY
        effective_rows = max(explain_rows, static_dwd_rows)

        if effective_rows > threshold or dwd_days > _DWD_SPAN_APPROVAL_DAYS:
            reason = (
                f"Estimated scan rows={effective_rows:,} (EXPLAIN={explain_rows:,}, "
                f"dwd_span={dwd_days}d≈{static_dwd_rows:,}) exceeds threshold {threshold:,}."
            )
            return CostGateResult(
                requires_approval=True,
                estimated_rows=effective_rows,
                explain_estimated_rows=explain_rows,
                static_dwd_estimated_rows=static_dwd_rows,
                reason=reason,
            )

        return CostGateResult(
            requires_approval=False,
            estimated_rows=effective_rows,
            explain_estimated_rows=explain_rows,
            static_dwd_estimated_rows=static_dwd_rows,
        )
