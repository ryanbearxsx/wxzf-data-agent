"""Production OLAP Adapter skeleton for ClickHouse / StarRocks / TCHouse.

Demonstrates how wxpay-data-agent swaps DuckDBWarehouseExecutor for an enterprise
distributed OLAP backend without changing any Harness, AST Guardrail, or Memory code.
"""

from __future__ import annotations

from typing import Any

import httpx
import sqlglot

from wxpay_data_agent.sandbox.warehouse import WarehouseExecutor
from wxpay_data_agent.schemas.runtime import ResultHandle


class ClickHouseStarRocksAdapter(WarehouseExecutor):
    """Pluggable remote OLAP executor translating verified AST SQL to ClickHouse/StarRocks."""

    def __init__(
        self,
        endpoint: str,
        database: str = "wxpay_dw",
        target_dialect: str = "clickhouse",
        auth_token: str | None = None,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.database = database
        self.target_dialect = target_dialect
        self.auth_token = auth_token

    def translate_sql(self, duckdb_sql: str) -> str:
        return sqlglot.transpile(
            duckdb_sql, read="duckdb", write=self.target_dialect
        )[0]

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        return headers

    def explain_json(self, sql: str) -> list[dict[str, Any]]:
        target_sql = self.translate_sql(sql)
        with httpx.Client(timeout=5.0) as client:
            resp = client.post(
                f"{self.endpoint}/",
                params={"database": self.database, "default_format": "JSON"},
                content=f"EXPLAIN json = 1 {target_sql}",
                headers=self._headers(),
            )
            resp.raise_for_status()
            payload = resp.json()
            return payload if isinstance(payload, list) else [payload]

    def execute_to_handle(
        self,
        sql: str,
        run_id: str,
        lineage_tables: list[str] | None = None,
        timeout_seconds: float = 5.0,
    ) -> ResultHandle:
        raise NotImplementedError(
            "ClickHouseStarRocksAdapter is an enterprise integration stub; "
            "use DuckDBWarehouseExecutor for local execution."
        )
