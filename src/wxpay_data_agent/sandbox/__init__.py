"""Isolated Data Sandboxes (DuckDB read-only warehouse & Docker/restricted Python runner)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "DockerSandboxRunner",
    "DuckDBWarehouseExecutor",
    "SandboxUnavailableError",
    "SubprocessSandboxRunner",
    "WarehouseExecutor",
    "get_sandbox_runner",
]


def __getattr__(name: str) -> Any:
    if name in ("DuckDBWarehouseExecutor", "WarehouseExecutor"):
        from wxpay_data_agent.sandbox.warehouse import (
            DuckDBWarehouseExecutor,
            WarehouseExecutor,
        )

        return {
            "DuckDBWarehouseExecutor": DuckDBWarehouseExecutor,
            "WarehouseExecutor": WarehouseExecutor,
        }[name]
    if name in (
        "DockerSandboxRunner",
        "SandboxUnavailableError",
        "SubprocessSandboxRunner",
        "get_sandbox_runner",
    ):
        from wxpay_data_agent.sandbox.python_runner import (
            DockerSandboxRunner,
            SandboxUnavailableError,
            SubprocessSandboxRunner,
            get_sandbox_runner,
        )

        return {
            "DockerSandboxRunner": DockerSandboxRunner,
            "SandboxUnavailableError": SandboxUnavailableError,
            "SubprocessSandboxRunner": SubprocessSandboxRunner,
            "get_sandbox_runner": get_sandbox_runner,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
