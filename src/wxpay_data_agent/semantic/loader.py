"""Versioned Semantic Layer (MDL) loader with RLock concurrency & atomic 5-min rollback."""

from __future__ import annotations

import argparse
import os
import tempfile
import threading
from collections import deque
from pathlib import Path
from typing import Callable

import yaml
from pydantic import BaseModel

from wxpay_data_agent.config import get_settings
from wxpay_data_agent.schemas.common import UserRole
from wxpay_data_agent.schemas.semantic import (
    ColumnLineageEdge,
    JoinRelationship,
    LineageEdge,
    MetricDef,
    RolePolicy,
    SemanticCatalog,
    TableModel,
)


class GoldenSqlCase(BaseModel):
    """Single Golden SQL regression assertion stored alongside a semantic release."""

    id: str
    description: str
    sql: str
    min_rows: int = 1
    assert_col: str | None = None
    min_value: float | None = None
    max_value: float | None = None
    must_succeed: bool = True


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing semantic config file: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def _version_sort_key(ver: str) -> tuple[int, ...]:
    cleaned = ver.lstrip("vV")
    parts: list[int] = []
    for seg in cleaned.split("."):
        try:
            parts.append(int(seg))
        except ValueError:
            parts.append(0)
    return tuple(parts)


class SemanticManager:
    """Thread-safe manager for versioned MDL YAML releases, lineage DAGs & rollback."""

    def __init__(self, semantic_dir: Path | str | None = None) -> None:
        self.semantic_dir = (
            Path(semantic_dir) if semantic_dir else get_settings().resolved_semantic_dir
        )
        self.releases_dir = self.semantic_dir / "releases"
        self.active_pointer_path = self.semantic_dir / "ACTIVE_VERSION"
        self._lock = threading.RLock()
        self._cached_version: str | None = None
        self._cached_catalog: SemanticCatalog | None = None

    def get_active_version(self) -> str:
        with self._lock:
            if not self.active_pointer_path.exists():
                raise FileNotFoundError(
                    f"ACTIVE_VERSION pointer not found: {self.active_pointer_path}"
                )
            ver = self.active_pointer_path.read_text(encoding="utf-8").strip()
            if not ver:
                raise ValueError("ACTIVE_VERSION pointer file is empty")
            return ver

    def list_versions(self) -> list[str]:
        if not self.releases_dir.exists():
            return []
        versions = [p.name for p in self.releases_dir.iterdir() if p.is_dir()]
        return sorted(versions, key=_version_sort_key)

    def load_version(
        self, version: str
    ) -> tuple[SemanticCatalog, list[GoldenSqlCase]]:
        rel_dir = self.releases_dir / version
        if not rel_dir.is_dir():
            raise FileNotFoundError(f"Semantic release directory not found: {rel_dir}")

        models_raw = _load_yaml(rel_dir / "models.yaml")
        metrics_raw = _load_yaml(rel_dir / "metrics.yaml")
        rels_raw = _load_yaml(rel_dir / "relationships.yaml")
        policies_raw = _load_yaml(rel_dir / "policies.yaml")
        golden_raw = _load_yaml(rel_dir / "golden_sqls.yaml")

        catalog = SemanticCatalog(
            version=str(models_raw.get("version") or version),
            tables=[TableModel(**t) for t in models_raw.get("tables", [])],
            metrics=[MetricDef(**m) for m in metrics_raw.get("metrics", [])],
            relationships=[
                JoinRelationship(**r) for r in rels_raw.get("relationships", [])
            ],
            lineage_edges=[
                LineageEdge(**e) for e in rels_raw.get("lineage_edges", [])
            ],
            column_lineage=[
                ColumnLineageEdge(**ce) for ce in rels_raw.get("column_lineage", [])
            ],
            policies=[RolePolicy(**p) for p in policies_raw.get("policies", [])],
            entity_synonyms=models_raw.get("entity_synonyms", {}),
        )
        golden_cases = [
            GoldenSqlCase(**g) for g in golden_raw.get("golden_sqls", [])
        ]
        return catalog, golden_cases

    def get_catalog(self, reload: bool = False) -> SemanticCatalog:
        with self._lock:
            active_ver = self.get_active_version()
            if (
                reload
                or self._cached_catalog is None
                or self._cached_version != active_ver
            ):
                catalog, _ = self.load_version(active_ver)
                self._cached_catalog = catalog
                self._cached_version = active_ver
            return self._cached_catalog

    def get_golden_sqls(self, version: str | None = None) -> list[GoldenSqlCase]:
        ver = version or self.get_active_version()
        _, cases = self.load_version(ver)
        return cases

    def reload(self) -> SemanticCatalog:
        return self.get_catalog(reload=True)

    def switch_version(
        self,
        target_version: str,
        validator_fn: Callable[[str], bool] | None = None,
    ) -> str:
        """Atomically switch ACTIVE_VERSION under RLock after optional CI gate."""
        with self._lock:
            rel_dir = self.releases_dir / target_version
            if not rel_dir.is_dir():
                raise FileNotFoundError(
                    f"Target version does not exist: {target_version}"
                )
            if validator_fn is not None and not validator_fn(target_version):
                raise ValueError(
                    f"Validation gate rejected target semantic version: {target_version}"
                )
            self.load_version(target_version)
            self._atomic_write_pointer(target_version)
            self.reload()
            return target_version

    def rollback(
        self,
        target_version: str | None = None,
        validator_fn: Callable[[str], bool] | None = None,
    ) -> tuple[str, str]:
        """Atomically roll back ACTIVE_VERSION to an explicit or immediate prior version."""
        with self._lock:
            current = self.get_active_version()
            versions = self.list_versions()
            if target_version is None:
                candidates = [v for v in versions if v != current]
                if not candidates:
                    raise ValueError(
                        f"No previous release available to rollback from {current}"
                    )
                prior = [
                    v
                    for v in candidates
                    if _version_sort_key(v) < _version_sort_key(current)
                ]
                target_version = prior[-1] if prior else candidates[-1]

            self.switch_version(target_version, validator_fn=validator_fn)
            return current, target_version

    def _atomic_write_pointer(self, version: str) -> None:
        self.semantic_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.semantic_dir), prefix=".ACTIVE_VERSION_", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(f"{version}\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.active_pointer_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    # ---- 查询辅助方法 ----
    def get_table(self, table_name: str) -> TableModel | None:
        t_low = table_name.lower()
        for t in self.get_catalog().tables:
            if t.name.lower() == t_low:
                return t
        return None

    def get_metric(self, metric_name: str) -> MetricDef | None:
        m_low = metric_name.lower()
        for m in self.get_catalog().metrics:
            if m.name.lower() == m_low:
                return m
        return None

    def get_policy(self, role: UserRole) -> RolePolicy:
        for p in self.get_catalog().policies:
            if p.role == role:
                return p
        raise KeyError(f"Policy not defined for role: {role.value}")

    def get_upstream_parents(self, table_name: str) -> list[str]:
        return [
            e.parent_table
            for e in self.get_catalog().lineage_edges
            if e.child_table == table_name
        ]

    def get_downstream_children(self, table_name: str) -> list[str]:
        return [
            e.child_table
            for e in self.get_catalog().lineage_edges
            if e.parent_table == table_name
        ]

    def get_relationships_for_table(self, table_name: str) -> list[JoinRelationship]:
        return [
            r
            for r in self.get_catalog().relationships
            if r.left_table == table_name or r.right_table == table_name
        ]

    def trace_column_lineage(
        self, table_name: str, column_name: str
    ) -> list[ColumnLineageEdge]:
        """BFS upstream column-level lineage from a downstream metric/column."""
        edges = self.get_catalog().column_lineage
        visited: set[tuple[str, str]] = {(table_name, column_name)}
        queue: deque[tuple[str, str]] = deque([(table_name, column_name)])
        result: list[ColumnLineageEdge] = []

        while queue:
            cur_tbl, cur_col = queue.popleft()
            for edge in edges:
                if edge.target_table == cur_tbl and edge.target_column == cur_col:
                    result.append(edge)
                    src_node = (edge.source_table, edge.source_column)
                    if src_node not in visited:
                        visited.add(src_node)
                        queue.append(src_node)
        return result

    def find_join_path(
        self, src_table: str, dst_table: str
    ) -> list[JoinRelationship]:
        """Find shortest standard JOIN path between two tables via BFS."""
        if src_table == dst_table:
            return []
        rels = self.get_catalog().relationships
        adj: dict[str, list[tuple[str, JoinRelationship]]] = {}
        for r in rels:
            adj.setdefault(r.left_table, []).append((r.right_table, r))
            adj.setdefault(r.right_table, []).append((r.left_table, r))

        visited: set[str] = {src_table}
        queue: deque[tuple[str, list[JoinRelationship]]] = deque([(src_table, [])])
        while queue:
            cur, path = queue.popleft()
            for nxt, rel in adj.get(cur, []):
                if nxt == dst_table:
                    return [*path, rel]
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, [*path, rel]))
        return []

    def normalize_query(self, query: str) -> tuple[str, dict[str, str]]:
        """Normalize spoken entity aliases in user query using entity_synonyms."""
        synonyms = self.get_catalog().entity_synonyms
        normalized = query
        applied: dict[str, str] = {}
        for src in sorted(synonyms.keys(), key=len, reverse=True):
            dst = synonyms[src]
            if src in normalized:
                applied[src] = dst
                if dst not in normalized:
                    normalized = normalized.replace(src, f"{src}({dst})")
        return normalized, applied


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Layer version & rollback CLI")
    parser.add_argument("--list", action="store_true", help="List available versions")
    parser.add_argument("--switch", type=str, help="Switch ACTIVE_VERSION to target")
    parser.add_argument(
        "--rollback",
        nargs="?",
        const="__AUTO__",
        help="Rollback to previous or specified version",
    )
    args = parser.parse_args()
    mgr = SemanticManager()
    if args.list:
        print("Active:", mgr.get_active_version(), "All:", mgr.list_versions())
    elif args.switch:
        ver = mgr.switch_version(args.switch)
        print(f"Switched active semantic version to {ver}")
    elif args.rollback:
        target = None if args.rollback == "__AUTO__" else args.rollback
        old_ver, new_ver = mgr.rollback(target_version=target)
        print(f"Rolled back semantic version: {old_ver} -> {new_ver}")
    else:
        print("Active semantic version:", mgr.get_active_version())


if __name__ == "__main__":
    main()
