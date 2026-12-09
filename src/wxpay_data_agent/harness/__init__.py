"""Deterministic Agent Harness control plane (SQL Guard, Cost Gate, HITL, Sanitizer, Sanity)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "ApprovalDecisionResult",
    "ApprovalManager",
    "CostGate",
    "CostGateResult",
    "SqlGuard",
    "SqlGuardResult",
    "check_result_sanity",
    "compute_sql_sha256",
    "sanitize_preview_rows",
    "sanitize_text",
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
    if name in ("sanitize_preview_rows", "sanitize_text"):
        from wxpay_data_agent.harness.sanitizer import (
            sanitize_preview_rows,
            sanitize_text,
        )

        return {
            "sanitize_preview_rows": sanitize_preview_rows,
            "sanitize_text": sanitize_text,
        }[name]
    if name == "check_result_sanity":
        from wxpay_data_agent.harness.sanity_checker import check_result_sanity

        return check_result_sanity
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
