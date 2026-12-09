"""Pluggable WarehouseExecutor interface & DuckDB read-only sandbox with ResultHandle."""

from __future__ import annotations

import json
import threading
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from wxpay_data_agent.config import get_settings
from wxpay_data_agent.schemas.runtime import ColumnSummary, ResultHandle


class WarehouseQueryTimeoutError(TimeoutError):
    """Raised when a warehouse SQL query exceeds its hard execution timeout."""


class WarehouseExecutor(ABC):
    """Pluggable OLAP engine abstraction (DuckDB locally; ClickHouse/Hive/PG in prod)."""

    @abstractmethod
    def explain_json(self, sql: str) -> list[dict[str, Any]]:
        """Return parsed JSON execution plan nodes for cost estimation."""

    @abstractmethod
    def execute_to_handle(
        self,
        sql: str,
        run_id: str,
        lineage_tables: list[str] | None = None,
        timeout_seconds: float = 5.0,
    ) -> ResultHandle:
        """Execute read-only SQL, persist result as Parquet ResultHandle, return metadata."""


def _summarize_dataframe(df: pd.DataFrame) -> list[ColumnSummary]:
    summaries: list[ColumnSummary] = []
    for col in df.columns:
        series = df[col]
        null_cnt = int(series.isna().sum())
        dtype_str = str(series.dtype)
        non_null = series.dropna()
        min_v: float | str | None = None
        max_v: float | str | None = None
        sum_v: float | None = None

        if len(non_null) > 0:
            if pd.api.types.is_bool_dtype(series):
                min_v = str(bool(non_null.min()))
                max_v = str(bool(non_null.max()))
            elif pd.api.types.is_numeric_dtype(series):
                min_v = round(float(non_null.min()), 6)
                max_v = round(float(non_null.max()), 6)
                sum_v = round(float(non_null.sum()), 6)
            else:
                min_v = str(non_null.astype(str).min())[:64]
                max_v = str(non_null.astype(str).max())[:64]

        summaries.append(
            ColumnSummary(
                name=str(col),
                dtype=dtype_str,
                null_count=null_cnt,
                min_value=min_v,
                max_value=max_v,
                sum_value=sum_v,
            )
        )
    return summaries


class DuckDBWarehouseExecutor(WarehouseExecutor):
    """Read-only, memory-capped DuckDB executor with interrupt timeout protection."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        handle_dir: Path | str | None = None,
        memory_limit: str = "512MB",
        threads: int = 2,
    ) -> None:
        settings = get_settings()
        self.db_path = Path(db_path) if db_path else settings.resolved_warehouse_path
        self.handle_dir = (
            Path(handle_dir) if handle_dir else settings.resolved_handle_dir
        )
        self.handle_dir.mkdir(parents=True, exist_ok=True)
        self.memory_limit = memory_limit
        self.threads = threads

    def _open_readonly(self) -> duckdb.DuckDBPyConnection:
        if not self.db_path.exists():
            raise FileNotFoundError(f"DuckDB warehouse not found: {self.db_path}")
        conn = duckdb.connect(str(self.db_path), read_only=True)
        conn.execute(f"SET memory_limit='{self.memory_limit}'")
        conn.execute(f"SET threads={self.threads}")
        return conn

    def explain_json(self, sql: str) -> list[dict[str, Any]]:
        conn = self._open_readonly()
        try:
            rows = conn.execute(f"EXPLAIN (FORMAT JSON) {sql}").fetchall()
            for _plan_type, plan_json in rows:
                parsed = json.loads(plan_json)
                if isinstance(parsed, list):
                    return parsed
                if isinstance(parsed, dict):
                    return [parsed]
            return []
        finally:
            conn.close()

    def execute_to_handle(
        self,
        sql: str,
        run_id: str,
        lineage_tables: list[str] | None = None,
        timeout_seconds: float = 5.0,
    ) -> ResultHandle:
        conn = self._open_readonly()
        timed_out = threading.Event()

        def _abort() -> None:
            timed_out.set()
            try:
                conn.interrupt()
            except Exception:
                pass

        timer = threading.Timer(timeout_seconds, _abort)
        timer.daemon = True
        timer.start()
        try:
            cur = conn.execute(sql)
            df = cur.fetchdf()
        except Exception as exc:
            if timed_out.is_set():
                raise WarehouseQueryTimeoutError(
                    f"DuckDB query exceeded {timeout_seconds}s hard timeout and was interrupted"
                ) from exc
            raise
        finally:
            timer.cancel()
            conn.close()

        handle_id = f"res_{uuid.uuid4().hex[:12]}"
        parquet_path = self.handle_dir / f"{handle_id}.parquet"
        df.to_parquet(parquet_path, index=False)

        col_summaries = _summarize_dataframe(df)
        preview_df = df.head(5)
        preview_rows: list[dict[str, Any]] = []
        for record in preview_df.to_dict(orient="records"):
            cleaned: dict[str, Any] = {}
            for k, v in record.items():
                if pd.isna(v):
                    cleaned[str(k)] = None
                elif hasattr(v, "item"):
                    cleaned[str(k)] = v.item()
                else:
                    cleaned[str(k)] = v
            preview_rows.append(cleaned)

        return ResultHandle(
            handle_id=handle_id,
            run_id=run_id,
            parquet_path=str(parquet_path),
            row_count=int(len(df)),
            columns=col_summaries,
            preview_rows=preview_rows,
            executed_sql=sql,
            lineage_tables=lineage_tables or [],
        )
