"""Offline CI quality gate for Semantic Layer releases (5 hard checks including Cross-Layer Parity)."""

from __future__ import annotations

import argparse
import math
import sys
from collections import deque
from pathlib import Path

import duckdb
from pydantic import BaseModel, Field

from wxpay_data_agent.config import get_settings
from wxpay_data_agent.schemas.common import TableLayer
from wxpay_data_agent.semantic.loader import GoldenSqlCase, SemanticManager


class ValidationCheckResult(BaseModel):
    check_name: str
    passed: bool
    details: list[str] = Field(default_factory=list)


class SemanticValidationReport(BaseModel):
    version: str
    passed: bool
    checks: list[ValidationCheckResult] = Field(default_factory=list)


def _check_schema_integrity(
    manager: SemanticManager, version: str
) -> tuple[ValidationCheckResult, object | None, list[GoldenSqlCase]]:
    errors: list[str] = []
    try:
        catalog, golden_cases = manager.load_version(version)
    except Exception as exc:
        return (
            ValidationCheckResult(
                check_name="1_schema_validation",
                passed=False,
                details=[f"YAML/Pydantic schema parse failed: {exc}"],
            ),
            None,
            [],
        )

    table_names = [t.name for t in catalog.tables]
    if len(table_names) != len(set(table_names)):
        errors.append("Duplicate table names detected in models.yaml")

    metric_names = [m.name for m in catalog.metrics]
    if len(metric_names) != len(set(metric_names)):
        errors.append("Duplicate metric names detected in metrics.yaml")

    roles = [p.role for p in catalog.policies]
    if len(roles) != len(set(roles)):
        errors.append("Duplicate role policies detected in policies.yaml")

    table_map = {t.name: t for t in catalog.tables}
    for m in catalog.metrics:
        if m.preferred_table not in table_map:
            errors.append(
                f"Metric {m.name} references unknown preferred_table: {m.preferred_table}"
            )
        for src in m.source_tables:
            if src not in table_map:
                errors.append(f"Metric {m.name} references unknown source_table: {src}")
        for binding in m.candidate_tables:
            tmeta = table_map.get(binding.table_name)
            if tmeta is None:
                errors.append(
                    f"Metric {m.name} binding references unknown table: {binding.table_name}"
                )
            elif tmeta.columns:
                valid_cols = {c.name for c in tmeta.columns}
                for dim in binding.supported_dimensions:
                    if dim not in valid_cols:
                        errors.append(
                            f"Metric {m.name} binding for {binding.table_name} references unknown dim '{dim}'"
                        )

    if not catalog.entity_synonyms:
        errors.append("entity_synonyms must not be empty")

    return (
        ValidationCheckResult(
            check_name="1_schema_validation",
            passed=len(errors) == 0,
            details=errors
            if errors
            else [
                f"Validated {len(catalog.tables)} tables, {len(catalog.metrics)} metrics, {len(catalog.policies)} policies"
            ],
        ),
        catalog,
        golden_cases,
    )


def _check_physical_warehouse(catalog, db_path: Path) -> ValidationCheckResult:
    if not db_path.exists():
        return ValidationCheckResult(
            check_name="2_physical_warehouse_sync",
            passed=False,
            details=[f"Warehouse DuckDB file not found: {db_path}"],
        )

    errors: list[str] = []
    checked_tables = 0
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        existing_tables = {
            row[0] for row in conn.execute("SHOW TABLES").fetchall()
        }
        for tbl in catalog.tables:
            if not tbl.is_physical:
                continue
            checked_tables += 1
            if tbl.name not in existing_tables:
                errors.append(
                    f"Physical table '{tbl.name}' declared in models.yaml does not exist in DuckDB"
                )
                continue

            physical_cols = {
                row[0] for row in conn.execute(f"DESCRIBE {tbl.name}").fetchall()
            }
            declared_cols = {c.name for c in tbl.columns}
            for col in tbl.columns:
                if col.name not in physical_cols:
                    errors.append(
                        f"Column '{tbl.name}.{col.name}' missing from physical DuckDB table"
                    )
            if tbl.partition_column:
                if tbl.partition_column not in physical_cols:
                    errors.append(
                        f"Partition column '{tbl.name}.{tbl.partition_column}' missing in DuckDB"
                    )
                if tbl.partition_column not in declared_cols:
                    errors.append(
                        f"Partition column '{tbl.name}.{tbl.partition_column}' missing from YAML columns"
                    )
    finally:
        conn.close()

    return ValidationCheckResult(
        check_name="2_physical_warehouse_sync",
        passed=len(errors) == 0,
        details=errors
        if errors
        else [f"All {checked_tables} physical tables and columns match DuckDB 100%"],
    )


def _check_lineage_dag(catalog) -> ValidationCheckResult:
    errors: list[str] = []
    table_map = {t.name: t for t in catalog.tables}
    adj: dict[str, list[str]] = {}
    in_degree: dict[str, int] = {}

    for edge in catalog.lineage_edges:
        if edge.parent_table not in table_map:
            errors.append(f"Lineage parent_table unknown: {edge.parent_table}")
        if edge.child_table not in table_map:
            errors.append(f"Lineage child_table unknown: {edge.child_table}")
        if edge.parent_table == edge.child_table:
            errors.append(f"Self-loop lineage edge detected on {edge.parent_table}")
        adj.setdefault(edge.parent_table, []).append(edge.child_table)
        in_degree.setdefault(edge.parent_table, 0)
        in_degree[edge.child_table] = in_degree.get(edge.child_table, 0) + 1

    queue = deque([node for node, deg in in_degree.items() if deg == 0])
    visited = 0
    while queue:
        node = queue.popleft()
        visited += 1
        for nxt in adj.get(node, []):
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if visited != len(in_degree):
        errors.append("Cycle detected in parent-child lineage DAG!")

    # Validate column-level lineage endpoints
    for ce in catalog.column_lineage:
        for tname, cname in [
            (ce.target_table, ce.target_column),
            (ce.source_table, ce.source_column),
        ]:
            tmeta = table_map.get(tname)
            if tmeta is None:
                errors.append(f"Column lineage references unknown table: {tname}")
            elif tmeta.columns and cname not in {c.name for c in tmeta.columns}:
                errors.append(
                    f"Column lineage references unknown column '{tname}.{cname}'"
                )

    return ValidationCheckResult(
        check_name="3_lineage_dag_acyclic",
        passed=len(errors) == 0,
        details=errors
        if errors
        else [
            f"Verified acyclic lineage DAG ({len(catalog.lineage_edges)} table edges, {len(catalog.column_lineage)} column edges)"
        ],
    )


def _check_golden_sqls(
    golden_cases: list[GoldenSqlCase], db_path: Path
) -> ValidationCheckResult:
    if not golden_cases:
        return ValidationCheckResult(
            check_name="4_golden_sql_regression",
            passed=False,
            details=["golden_sqls.yaml must contain at least 1 regression query"],
        )
    if not db_path.exists():
        return ValidationCheckResult(
            check_name="4_golden_sql_regression",
            passed=False,
            details=[f"Warehouse DuckDB file not found: {db_path}"],
        )

    errors: list[str] = []
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        for case in golden_cases:
            try:
                cur = conn.execute(case.sql)
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
            except Exception as exc:
                errors.append(f"[{case.id}] SQL execution error: {exc}")
                continue

            if len(rows) < case.min_rows:
                errors.append(
                    f"[{case.id}] Expected >= {case.min_rows} rows, got {len(rows)}"
                )
                continue

            if case.assert_col:
                if case.assert_col not in cols:
                    errors.append(
                        f"[{case.id}] Missing assert_col '{case.assert_col}' in result columns {cols}"
                    )
                    continue
                idx = cols.index(case.assert_col)
                for row_i, row in enumerate(rows):
                    val = row[idx]
                    if val is None or (isinstance(val, float) and math.isnan(val)):
                        errors.append(
                            f"[{case.id}] Row {row_i} has NULL/NaN in '{case.assert_col}'"
                        )
                        break
                    num_val = float(val)
                    if case.min_value is not None and num_val < case.min_value:
                        errors.append(
                            f"[{case.id}] {case.assert_col}={num_val} < min_value {case.min_value}"
                        )
                        break
                    if case.max_value is not None and num_val > case.max_value:
                        errors.append(
                            f"[{case.id}] {case.assert_col}={num_val} > max_value {case.max_value}"
                        )
                        break
    finally:
        conn.close()

    return ValidationCheckResult(
        check_name="4_golden_sql_regression",
        passed=len(errors) == 0,
        details=errors
        if errors
        else [f"All {len(golden_cases)} Golden SQL checks passed"],
    )


def _check_cross_layer_metric_parity(
    catalog, db_path: Path, sample_dt: str = "2026-11-28"
) -> ValidationCheckResult:
    """Verify multi-layer metric bindings (dws_/ads_ vs dwd_) compute identical values."""
    if not db_path.exists():
        return ValidationCheckResult(
            check_name="5_cross_layer_metric_parity",
            passed=False,
            details=[f"Warehouse DuckDB file not found: {db_path}"],
        )

    table_map = {t.name: t for t in catalog.tables}
    errors: list[str] = []
    verified_pairs = 0
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        for metric in catalog.metrics:
            if len(metric.candidate_tables) < 2:
                continue
            values_by_table: dict[str, float] = {}
            for binding in metric.candidate_tables:
                tmeta = table_map.get(binding.table_name)
                if tmeta is None or not tmeta.is_physical:
                    continue
                sql = f"SELECT {binding.formula_sql} FROM {binding.table_name} WHERE dt = '{sample_dt}'"
                try:
                    raw_val = conn.execute(sql).fetchone()[0]
                    values_by_table[binding.table_name] = float(raw_val or 0.0)
                except Exception as exc:
                    errors.append(
                        f"[{metric.name} @ {binding.table_name}] execution failed: {exc}"
                    )

            if len(values_by_table) >= 2:
                items = list(values_by_table.items())
                ref_name, ref_val = items[0]
                for other_name, other_val in items[1:]:
                    verified_pairs += 1
                    if abs(ref_val - other_val) > 0.05:
                        errors.append(
                            f"Cross-layer drift for '{metric.name}' on {sample_dt}: "
                            f"{ref_name}={ref_val} vs {other_name}={other_val}"
                        )
    finally:
        conn.close()

    return ValidationCheckResult(
        check_name="5_cross_layer_metric_parity",
        passed=len(errors) == 0,
        details=errors
        if errors
        else [
            f"Verified cross-layer formula parity across {verified_pairs} binding pairs on {sample_dt}"
            if verified_pairs > 0
            else "No multi-layer bindings declared in this release (skipped cleanly)"
        ],
    )


def validate_semantic_release(
    version: str | None = None,
    semantic_dir: Path | str | None = None,
    warehouse_db_path: Path | str | None = None,
    run_golden: bool = True,
) -> SemanticValidationReport:
    """Run all 5 offline CI checks against a Semantic Layer release version."""
    settings = get_settings()
    manager = SemanticManager(semantic_dir=semantic_dir)
    target_ver = version or manager.get_active_version()
    db_path = (
        Path(warehouse_db_path)
        if warehouse_db_path
        else settings.resolved_warehouse_path
    )

    checks: list[ValidationCheckResult] = []
    schema_res, catalog, golden_cases = _check_schema_integrity(manager, target_ver)
    checks.append(schema_res)

    if catalog is not None:
        checks.append(_check_physical_warehouse(catalog, db_path))
        checks.append(_check_lineage_dag(catalog))
        if run_golden:
            checks.append(_check_golden_sqls(golden_cases, db_path))
            checks.append(_check_cross_layer_metric_parity(catalog, db_path))

    all_passed = all(c.passed for c in checks)
    return SemanticValidationReport(
        version=target_ver, passed=all_passed, checks=checks
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Layer CI Validation Gate")
    parser.add_argument(
        "--version", type=str, default=None, help="Target version (default: active)"
    )
    args = parser.parse_args()
    report = validate_semantic_release(version=args.version)
    print(report.model_dump_json(indent=2))
    if not report.passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
