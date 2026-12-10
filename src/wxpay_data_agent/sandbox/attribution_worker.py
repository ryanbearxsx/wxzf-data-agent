"""Standalone deterministic attribution worker executed inside isolated sandbox.

Reads a read-only Parquet ResultHandle and computes:
  - ADDITIVE metrics: Adtributor contribution % + Jensen-Shannon surprise score
  - RATIO metrics: Leave-One-Out counterfactual rate impact + Kitagawa mix-shift delta

Outputs a JSON payload matching RunAttributionSandboxOutput to stdout.
"""

from __future__ import annotations

import json
import math
import sys
from typing import Any

import numpy as np
import pandas as pd


def _match_period_mask(series: pd.Series, spec: str) -> pd.Series:
    """Match exact period, inclusive date range (A~B / A..B), or comma list."""
    s = series.astype(str)
    spec = spec.strip()
    if "~" in spec:
        start, end = [p.strip() for p in spec.split("~", 1)]
        return (s >= start) & (s <= end)
    if ".." in spec:
        start, end = [p.strip() for p in spec.split("..", 1)]
        return (s >= start) & (s <= end)
    if "," in spec:
        vals = {p.strip() for p in spec.split(",") if p.strip()}
        return s.isin(vals)
    return s == spec


def _pick_period_column(df: pd.DataFrame) -> str:
    for candidate in ("period", "dt"):
        if candidate in df.columns:
            return candidate
    raise ValueError(
        f"Parquet ResultHandle must contain 'period' or 'dt' column to split base vs target, got {list(df.columns)}"
    )


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Bounded Jensen-Shannon divergence [0, 1] used as Adtributor surprise score."""
    eps = 1e-12
    p_sum = float(np.sum(np.abs(p)))
    q_sum = float(np.sum(np.abs(q)))
    if p_sum <= eps or q_sum <= eps:
        return 0.0
    p_dist = np.abs(p) / p_sum + eps
    q_dist = np.abs(q) / q_sum + eps
    p_dist = p_dist / np.sum(p_dist)
    q_dist = q_dist / np.sum(q_dist)
    m = 0.5 * (p_dist + q_dist)
    kl_pm = float(np.sum(p_dist * np.log2(p_dist / m)))
    kl_qm = float(np.sum(q_dist * np.log2(q_dist / m)))
    return round(max(0.0, 0.5 * (kl_pm + kl_qm)), 6)


def _run_additive(
    base_df: pd.DataFrame,
    target_df: pd.DataFrame,
    dim_cols: list[str],
    value_col: str,
) -> dict[str, Any]:
    if value_col not in base_df.columns:
        raise ValueError(f"Missing additive value_col '{value_col}'")

    v_base_total = float(base_df[value_col].sum())
    v_target_total = float(target_df[value_col].sum())
    total_delta = v_target_total - v_base_total

    drivers: list[dict[str, Any]] = []
    for dim in dim_cols:
        if dim not in base_df.columns:
            raise ValueError(f"Missing dimension column '{dim}'")
        b_grp = base_df.groupby(dim, dropna=False)[value_col].sum()
        t_grp = target_df.groupby(dim, dropna=False)[value_col].sum()
        all_vals = sorted(set(b_grp.index).union(set(t_grp.index)), key=str)

        b_vec = np.array([float(b_grp.get(v, 0.0)) for v in all_vals], dtype=float)
        t_vec = np.array([float(t_grp.get(v, 0.0)) for v in all_vals], dtype=float)
        dim_js = _js_divergence(b_vec, t_vec)

        for val, b_val, t_val in zip(all_vals, b_vec, t_vec):
            delta = float(t_val - b_val)
            contrib_pct = (
                (delta / total_delta * 100.0) if abs(total_delta) > 1e-12 else 0.0
            )
            # Slice surprise weights JS divergence by share shift magnitude
            b_share = b_val / v_base_total if abs(v_base_total) > 1e-12 else 0.0
            t_share = t_val / v_target_total if abs(v_target_total) > 1e-12 else 0.0
            slice_surprise = round(dim_js * (1.0 + abs(t_share - b_share) * 5.0), 4)
            drivers.append(
                {
                    "dimension": dim,
                    "value": str(val),
                    "contribution_pct": round(contrib_pct, 2),
                    "impact_delta": round(delta, 4),
                    "surprise_score": slice_surprise,
                }
            )

    # Sort primarily by directional contribution % descending (same-sign main drivers first)
    drivers.sort(
        key=lambda d: (d["contribution_pct"], abs(d["impact_delta"])), reverse=True
    )
    return {
        "status": "OK",
        "metric_type": "additive",
        "total_delta": round(total_delta, 4),
        "top_drivers": drivers[:10],
        "mix_shift_delta": None,
    }


def _run_ratio(
    base_df: pd.DataFrame,
    target_df: pd.DataFrame,
    dim_cols: list[str],
    numerator_col: str,
    denominator_col: str,
) -> dict[str, Any]:
    for col in (numerator_col, denominator_col):
        if col not in base_df.columns:
            raise ValueError(f"Missing ratio column '{col}'")

    s_base = float(base_df[numerator_col].sum())
    n_base = float(base_df[denominator_col].sum())
    s_target = float(target_df[numerator_col].sum())
    n_target = float(target_df[denominator_col].sum())

    if n_base <= 0 or n_target <= 0:
        raise ValueError(
            f"Denominator sums must be positive (base={n_base}, target={n_target})"
        )

    r_base = s_base / n_base
    r_target = s_target / n_target
    total_delta_pp = (r_target - r_base) * 100.0

    drivers: list[dict[str, Any]] = []
    primary_mix_shift_pp: float | None = None

    for dim in dim_cols:
        if dim not in base_df.columns:
            raise ValueError(f"Missing dimension column '{dim}'")
        b_s = base_df.groupby(dim, dropna=False)[numerator_col].sum()
        b_n = base_df.groupby(dim, dropna=False)[denominator_col].sum()
        t_s = target_df.groupby(dim, dropna=False)[numerator_col].sum()
        t_n = target_df.groupby(dim, dropna=False)[denominator_col].sum()
        all_vals = sorted(
            set(b_n.index).union(set(t_n.index)), key=str
        )

        # Fail counts per slice capture JS surprise on anomaly spikes cleanly
        b_fail_vec = np.array(
            [max(0.0, float(b_n.get(v, 0.0)) - float(b_s.get(v, 0.0))) for v in all_vals]
        )
        t_fail_vec = np.array(
            [max(0.0, float(t_n.get(v, 0.0)) - float(t_s.get(v, 0.0))) for v in all_vals]
        )
        dim_js = _js_divergence(b_fail_vec, t_fail_vec)

        dim_mix_shift_pp = 0.0
        for idx, val in enumerate(all_vals):
            ni_b = float(b_n.get(val, 0.0))
            si_b = float(b_s.get(val, 0.0))
            ni_t = float(t_n.get(val, 0.0))
            si_t = float(t_s.get(val, 0.0))

            ri_b = (si_b / ni_b) if ni_b > 0 else r_base
            ri_t = (si_t / ni_t) if ni_t > 0 else ri_b

            # Leave-One-Out counterfactual impact in percentage points:
            # restoring slice i from ri_t to ri_base shifts global rate by -impact_pp
            impact_pp = (ni_t * (ri_t - ri_b) / n_target) * 100.0
            wi_b = ni_b / n_base
            wi_t = ni_t / n_target
            dim_mix_shift_pp += (wi_t - wi_b) * ri_b * 100.0

            contrib_pct = (
                (impact_pp / total_delta_pp * 100.0)
                if abs(total_delta_pp) > 1e-12
                else 0.0
            )

            b_fail_share = (
                b_fail_vec[idx] / float(np.sum(b_fail_vec))
                if np.sum(b_fail_vec) > 0
                else 0.0
            )
            t_fail_share = (
                t_fail_vec[idx] / float(np.sum(t_fail_vec))
                if np.sum(t_fail_vec) > 0
                else 0.0
            )
            slice_surprise = round(
                dim_js * (1.0 + abs(t_fail_share - b_fail_share) * 5.0), 4
            )

            drivers.append(
                {
                    "dimension": dim,
                    "value": str(val),
                    "contribution_pct": round(contrib_pct, 2),
                    "impact_delta": round(impact_pp, 4),
                    "surprise_score": slice_surprise,
                }
            )

        if primary_mix_shift_pp is None:
            primary_mix_shift_pp = round(dim_mix_shift_pp, 4)

    drivers.sort(
        key=lambda d: (d["contribution_pct"], abs(d["impact_delta"])), reverse=True
    )
    return {
        "status": "OK",
        "metric_type": "ratio",
        "total_delta": round(total_delta_pp, 4),
        "top_drivers": drivers[:10],
        "mix_shift_delta": primary_mix_shift_pp,
    }


def _load_parquet_df(parquet_path: str) -> pd.DataFrame:
    try:
        return pd.read_parquet(parquet_path)
    except ImportError:
        import duckdb

        with duckdb.connect(":memory:") as conn:
            return conn.read_parquet(parquet_path).fetchdf()


def compute_attribution(payload: dict[str, Any]) -> dict[str, Any]:
    df = _load_parquet_df(payload["parquet_path"])
    period_col = _pick_period_column(df)
    base_df = df[_match_period_mask(df[period_col], payload["base_period"])]
    target_df = df[_match_period_mask(df[period_col], payload["target_period"])]

    if base_df.empty or target_df.empty:
        raise ValueError(
            f"Empty period slice (base_rows={len(base_df)}, target_rows={len(target_df)}) "
            f"for col '{period_col}' with base='{payload['base_period']}', target='{payload['target_period']}'"
        )

    mtype = payload["metric_type"]
    dim_cols = payload["dim_cols"]
    if mtype == "additive":
        return _run_additive(base_df, target_df, dim_cols, payload["value_col"])
    if mtype == "ratio":
        return _run_ratio(
            base_df,
            target_df,
            dim_cols,
            payload["numerator_col"],
            payload["denominator_col"],
        )
    raise ValueError(f"Unsupported metric_type: {mtype}")


def main() -> None:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw)
        result = compute_attribution(payload)
        print(json.dumps(result, ensure_ascii=True))
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "ERROR",
                    "metric_type": "additive",
                    "total_delta": 0.0,
                    "top_drivers": [],
                    "mix_shift_delta": None,
                    "error_message": str(exc),
                },
                ensure_ascii=True,
            )
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
