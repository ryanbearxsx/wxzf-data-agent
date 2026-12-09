"""Deterministic Agent Harness control plane (SQL Guard, Cost Gate, HITL Approval)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "ApprovalDecisionResult",
    "ApprovalManager",
    "CostGate",
    "CostGateResult",
    "SqlGuard",
    "SqlGuardResult",
    "compute_sql_sha256",
]


def __getattr__(name: str) -> Any:
    if name in ("SqlGuard", "SqlGuardResult"):
        from wxpay_data_agent.harness.sql_guard import SqlGuard, SqlGuardResult

        return {"SqlGuard": SqlGuard, "SqlGuardResult": SqlGuardResult}[name]
    if name in ("CostGate", "CostGateResult"):
        from wxpay_data_agent.harness.cost_gate import CostGate, CostGateResult

        return {"CostGate": CostGate, "CostGateResult": CostGateResult}[name]
    if name in ("ApprovalDecisionResult", "ApprovalManager", "compute_sql_sha256"):
        from wxpay_data_agent.harness.approval import (
            ApprovalDecisionResult,
            ApprovalManager,
            compute_sql_sha256,
        )

        return {
            "ApprovalDecisionResult": ApprovalDecisionResult,
            "ApprovalManager": ApprovalManager,
            "compute_sql_sha256": compute_sql_sha256,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
