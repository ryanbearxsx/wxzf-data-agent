"""Build the deterministic 6-table WeChat Pay simulated data warehouse in DuckDB.

Generates 30 days (2026-11-01 ~ 2026-11-30, 150,000 payment detail rows) with
4 deterministic, mathematically verified real-world pitfalls:
  1. Metric trap: ~8% USER_CANCELLED orders (omitting exclusion biases success rate down ~7pp)
  2. 1:N join trap: ~35% of refunded orders have 2-3 partial refund rows
  3. Dual-cause incident on Day 28 (2026-11-28) in region='华南' & pay_method='SCAN_QR':
     valid_pay_success_rate drops ~3.5pp (~70% CH_BANK_B ERR_GATEWAY_TIMEOUT,
     ~20% RISK_RULE_09 ERR_RISK_BLOCKED, ~10% natural noise)
  4. Financial PII columns: user_phone, bank_card_no, settlement_account
"""

from __future__ import annotations

import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from wxpay_data_agent.config import get_settings

START_DATE = date(2026, 11, 1)
NUM_DAYS = 30
ORDERS_PER_DAY = 5000
INCIDENT_DATE = "2026-11-28"

REGIONS = ["华南", "华东", "华北", "西南", "华中"]
REGION_WEIGHTS = [0.28, 0.26, 0.18, 0.15, 0.13]

PAY_METHODS = ["SCAN_QR", "MINI_PROGRAM", "APP"]
PAY_METHOD_WEIGHTS = [0.45, 0.35, 0.20]

CHANNELS = [
    ("CH_BANK_A", "工行直连通道", 0.0022),
    ("CH_BANK_B", "建行聚合通道", 0.0025),
    ("CH_BANK_C", "招行快捷通道", 0.0024),
    ("CH_NETS_UNION", "网联清算通道", 0.0020),
]
CHANNEL_IDS = [c[0] for c in CHANNELS]
CHANNEL_WEIGHTS = [0.27, 0.28, 0.22, 0.23]

INDUSTRIES = ["餐饮", "零售", "交通出行", "医疗健康", "生活服务", "电商"]
INDUSTRY_AVG_AMOUNT = {
    "餐饮": 68.0,
    "零售": 145.0,
    "交通出行": 42.0,
    "医疗健康": 310.0,
    "生活服务": 120.0,
    "电商": 230.0,
}

BASE_FAIL_ERRORS = [
    "ERR_INSUFFICIENT_BALANCE",
    "ERR_CHANNEL_BUSY",
    "ERR_RISK_BLOCKED",
    "ERR_GATEWAY_TIMEOUT",
]
BASE_FAIL_WEIGHTS = [0.48, 0.24, 0.18, 0.10]

REFUND_REASONS = ["用户申请退款", "商品缺货", "重复支付退款", "服务取消"]
BASE_RISK_RULES = ["RISK_RULE_01", "RISK_RULE_02", "RISK_RULE_03", "RISK_RULE_05"]


def _build_merchants(rng: np.random.Generator, num_merchants: int = 200) -> pd.DataFrame:
    merchant_ids = [f"M{10001 + i}" for i in range(num_merchants)]
    regions = rng.choice(REGIONS, size=num_merchants, p=REGION_WEIGHTS)
    industries = rng.choice(INDUSTRIES, size=num_merchants)
    channel_idx = rng.choice(len(CHANNELS), size=num_merchants, p=CHANNEL_WEIGHTS)

    merchant_names = [
        f"{regions[i]}{industries[i]}商户_{i + 1:03d}" for i in range(num_merchants)
    ]
    channel_ids = [CHANNELS[idx][0] for idx in channel_idx]
    channel_names = [CHANNELS[idx][1] for idx in channel_idx]
    fee_rates = [CHANNELS[idx][2] for idx in channel_idx]

    # Synthetic settlement bank accounts (PII)
    acct_suffixes = rng.integers(10_000_000_000, 99_999_999_999, size=num_merchants)
    settlement_accounts = [f"62148{s}" for s in acct_suffixes]

    return pd.DataFrame(
        {
            "merchant_id": merchant_ids,
            "merchant_name": merchant_names,
            "industry": industries,
            "region": regions,
            "settlement_account": settlement_accounts,
            "channel_id": channel_ids,
            "channel_name": channel_names,
            "fee_rate": fee_rates,
        }
    )


def _build_orders_and_children(
    rng: np.random.Generator, merchants_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    total_orders = NUM_DAYS * ORDERS_PER_DAY
    dates = [
        (START_DATE + timedelta(days=d)).isoformat()
        for d in range(NUM_DAYS)
        for _ in range(ORDERS_PER_DAY)
    ]

    # Pick merchants so region/industry/channel stay realistic
    m_indices = rng.integers(0, len(merchants_df), size=total_orders)
    merchant_ids = merchants_df["merchant_id"].to_numpy()[m_indices]
    regions = merchants_df["region"].to_numpy()[m_indices]
    industries = merchants_df["industry"].to_numpy()[m_indices]
    pay_methods = rng.choice(PAY_METHODS, size=total_orders, p=PAY_METHOD_WEIGHTS)
    channel_ids = rng.choice(CHANNEL_IDS, size=total_orders, p=CHANNEL_WEIGHTS)

    # Order amounts drawn from lognormal scaled by industry
    base_means = np.array([INDUSTRY_AVG_AMOUNT[ind] for ind in industries])
    order_amounts = np.round(
        np.clip(rng.lognormal(mean=np.log(base_means), sigma=0.55), 5.0, 9999.0), 2
    )

    # Baseline status: 8.0% USER_CANCELLED; remaining 92.0% -> 98.2% SUCCESS, 1.8% FAILED
    u = rng.random(total_orders)
    cancel_cutoff = 0.08
    fail_cutoff = 0.08 + 0.92 * 0.018  # ~0.09656

    order_status = np.where(
        u < cancel_cutoff,
        "USER_CANCELLED",
        np.where(u < fail_cutoff, "FAILED", "SUCCESS"),
    )
    error_code = np.full(total_orders, "OK", dtype=object)
    error_code[order_status == "USER_CANCELLED"] = "ERR_USER_CANCEL"

    base_fail_mask = order_status == "FAILED"
    error_code[base_fail_mask] = rng.choice(
        BASE_FAIL_ERRORS, size=int(base_fail_mask.sum()), p=BASE_FAIL_WEIGHTS
    )

    # ---- Pitfall 3: Day 28 (2026-11-28) dual-cause incident in (华南, SCAN_QR) ----
    dt_arr = np.array(dates)
    incident_scope = (
        (dt_arr == INCIDENT_DATE)
        & (regions == "华南")
        & (pay_methods == "SCAN_QR")
    )
    valid_incident_count = int(
        np.sum(incident_scope & (order_status != "USER_CANCELLED"))
    )
    # Target ~3.5 percentage point drop in valid success rate
    target_extra_failures = max(20, int(round(valid_incident_count * 0.036)))
    n_bank_b = int(round(target_extra_failures * 0.70))
    n_risk_09 = int(round(target_extra_failures * 0.20))
    n_noise = target_extra_failures - n_bank_b - n_risk_09

    # 70% from CH_BANK_B gateway timeout
    bank_b_candidates = np.where(
        incident_scope & (channel_ids == "CH_BANK_B") & (order_status == "SUCCESS")
    )[0]
    chosen_bank_b = rng.choice(
        bank_b_candidates, size=min(n_bank_b, len(bank_b_candidates)), replace=False
    )
    order_status[chosen_bank_b] = "FAILED"
    error_code[chosen_bank_b] = "ERR_GATEWAY_TIMEOUT"

    # 20% from RISK_RULE_09 false-positive blocks (across non-CH_BANK_B or any remaining SUCCESS)
    risk_candidates = np.where(
        incident_scope & (channel_ids != "CH_BANK_B") & (order_status == "SUCCESS")
    )[0]
    chosen_risk_09 = rng.choice(
        risk_candidates, size=min(n_risk_09, len(risk_candidates)), replace=False
    )
    order_status[chosen_risk_09] = "FAILED"
    error_code[chosen_risk_09] = "ERR_RISK_BLOCKED"
    risk_09_set = set(chosen_risk_09.tolist())

    # 10% mild background noise on other channels
    noise_candidates = np.where(
        incident_scope & (channel_ids != "CH_BANK_B") & (order_status == "SUCCESS")
    )[0]
    chosen_noise = rng.choice(
        noise_candidates, size=min(n_noise, len(noise_candidates)), replace=False
    )
    order_status[chosen_noise] = "FAILED"
    error_code[chosen_noise] = rng.choice(
        ["ERR_CHANNEL_BUSY", "ERR_INSUFFICIENT_BALANCE"], size=len(chosen_noise)
    )

    # Synthetic timestamps & PII fields (unmasked in physical table so AST must mask them)
    seconds_of_day = rng.integers(0, 86400, size=total_orders)
    hours = seconds_of_day // 3600
    mins = (seconds_of_day % 3600) // 60
    secs = seconds_of_day % 60
    created_at = [
        f"{dates[i]} {hours[i]:02d}:{mins[i]:02d}:{secs[i]:02d}"
        for i in range(total_orders)
    ]

    phone_prefixes = rng.choice(["138", "139", "150", "186", "188"], size=total_orders)
    phone_tails = rng.integers(10_000_000, 99_999_999, size=total_orders)
    user_phone = [f"{phone_prefixes[i]}{phone_tails[i]}" for i in range(total_orders)]

    card_tails = rng.integers(100_000_000_000, 999_999_999_999, size=total_orders)
    bank_card_no = [f"622202{card_tails[i]}" for i in range(total_orders)]

    order_ids = [f"ORD{2026110000000 + i}" for i in range(total_orders)]

    orders_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "dt": dates,
            "merchant_id": merchant_ids,
            "region": regions,
            "pay_method": pay_methods,
            "channel_id": channel_ids,
            "order_status": order_status,
            "error_code": error_code,
            "order_amount": order_amounts,
            "user_phone": user_phone,
            "bank_card_no": bank_card_no,
            "created_at": created_at,
        }
    )

    # ---- Pitfall 2: dwd_refund_detail (1:N partial refunds) ----
    success_idx = np.where(order_status == "SUCCESS")[0]
    refunded_order_idx = rng.choice(
        success_idx, size=int(len(success_idx) * 0.05), replace=False
    )

    refund_rows: list[dict[str, Any]] = []
    refund_seq = 1
    for idx in refunded_order_idx:
        amt = float(order_amounts[idx])
        oid = order_ids[idx]
        dt_val = dates[idx]
        roll = rng.random()
        if roll < 0.65:
            # Single full or partial refund
            parts = [round(amt * float(rng.uniform(0.3, 1.0)), 2)]
        elif roll < 0.90:
            # 2 partial refunds (1:2)
            p1 = round(amt * float(rng.uniform(0.2, 0.45)), 2)
            p2 = round(amt * float(rng.uniform(0.2, 0.45)), 2)
            parts = [p1, p2]
        else:
            # 3 partial refunds (1:3)
            p1 = round(amt * float(rng.uniform(0.15, 0.30)), 2)
            p2 = round(amt * float(rng.uniform(0.15, 0.30)), 2)
            p3 = round(amt * float(rng.uniform(0.15, 0.30)), 2)
            parts = [p1, p2, p3]

        for part_amt in parts:
            refund_rows.append(
                {
                    "refund_id": f"REF{2026110000000 + refund_seq}",
                    "order_id": oid,
                    "dt": dt_val,
                    "refund_amount": part_amt,
                    "refund_reason": str(rng.choice(REFUND_REASONS)),
                    "refund_status": "REFUNDED",
                }
            )
            refund_seq += 1

    refunds_df = pd.DataFrame(refund_rows)

    # ---- dwd_risk_intercept_log ----
    risk_rows: list[dict[str, Any]] = []
    log_seq = 1
    risk_blocked_idx = np.where(error_code == "ERR_RISK_BLOCKED")[0]
    for idx in risk_blocked_idx:
        rule_id = (
            "RISK_RULE_09"
            if int(idx) in risk_09_set
            else str(rng.choice(BASE_RISK_RULES))
        )
        risk_rows.append(
            {
                "log_id": f"RSK{2026110000000 + log_seq}",
                "order_id": order_ids[idx],
                "dt": dates[idx],
                "merchant_id": str(merchant_ids[idx]),
                "region": str(regions[idx]),
                "risk_rule_id": rule_id,
                "intercept_action": "BLOCK",
            }
        )
        log_seq += 1

    # Add ~0.5% non-blocking CHALLENGE logs for realism
    challenge_idx = rng.choice(
        success_idx, size=int(len(success_idx) * 0.005), replace=False
    )
    for idx in challenge_idx:
        risk_rows.append(
            {
                "log_id": f"RSK{2026110000000 + log_seq}",
                "order_id": order_ids[idx],
                "dt": dates[idx],
                "merchant_id": str(merchant_ids[idx]),
                "region": str(regions[idx]),
                "risk_rule_id": str(rng.choice(BASE_RISK_RULES)),
                "intercept_action": "CHALLENGE",
            }
        )
        log_seq += 1

    risk_df = pd.DataFrame(risk_rows)
    return orders_df, refunds_df, risk_df


def build_warehouse(
    db_path: Path | str | None = None, seed: int = 42
) -> dict[str, Any]:
    """Generate the 6-table DuckDB payment data warehouse deterministically."""
    t0 = time.perf_counter()
    target_path = Path(db_path) if db_path else get_settings().resolved_warehouse_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists():
        target_path.unlink()

    rng = np.random.default_rng(seed)
    merchants_df = _build_merchants(rng)
    orders_df, refunds_df, risk_df = _build_orders_and_children(rng, merchants_df)

    conn = duckdb.connect(str(target_path))
    try:
        conn.register("merchants_src", merchants_df)
        conn.register("orders_src", orders_df)
        conn.register("refunds_src", refunds_df)
        conn.register("risk_src", risk_df)

        conn.execute(
            "CREATE TABLE dim_merchant_channel AS SELECT * FROM merchants_src"
        )
        conn.execute(
            "CREATE TABLE dwd_pay_order_detail AS SELECT * FROM orders_src"
        )
        conn.execute(
            "CREATE TABLE dwd_refund_detail AS SELECT * FROM refunds_src"
        )
        conn.execute(
            "CREATE TABLE dwd_risk_intercept_log AS SELECT * FROM risk_src"
        )

        # Build child wide table dws_pay_channel_daily with strict 1:N-safe pre-aggregation
        conn.execute(
            """
            CREATE TABLE dws_pay_channel_daily AS
            WITH refund_by_order AS (
                SELECT
                    order_id,
                    SUM(refund_amount) AS refund_amount
                FROM dwd_refund_detail
                WHERE refund_status = 'REFUNDED'
                GROUP BY order_id
            ),
            risk_by_order AS (
                SELECT
                    order_id,
                    MAX(CASE WHEN intercept_action = 'BLOCK' THEN 1 ELSE 0 END) AS is_risk_blocked
                FROM dwd_risk_intercept_log
                GROUP BY order_id
            )
            SELECT
                o.dt,
                o.region,
                o.pay_method,
                o.channel_id,
                COUNT(*) AS total_orders,
                SUM(CASE WHEN o.order_status <> 'USER_CANCELLED' THEN 1 ELSE 0 END) AS valid_orders,
                SUM(CASE WHEN o.order_status = 'SUCCESS' THEN 1 ELSE 0 END) AS success_orders,
                SUM(COALESCE(rk.is_risk_blocked, 0)) AS risk_blocked_orders,
                ROUND(SUM(CASE WHEN o.order_status = 'SUCCESS' THEN o.order_amount ELSE 0 END), 2) AS gross_gmv,
                ROUND(SUM(COALESCE(rf.refund_amount, 0)), 2) AS refund_amount,
                ROUND(
                    SUM(CASE WHEN o.order_status = 'SUCCESS' THEN o.order_amount ELSE 0 END)
                    - SUM(COALESCE(rf.refund_amount, 0)),
                    2
                ) AS net_gmv
            FROM dwd_pay_order_detail o
            LEFT JOIN refund_by_order rf ON o.order_id = rf.order_id
            LEFT JOIN risk_by_order rk ON o.order_id = rk.order_id
            GROUP BY o.dt, o.region, o.pay_method, o.channel_id
            """
        )

        # Build child mart ads_merchant_gmv_daily
        conn.execute(
            """
            CREATE TABLE ads_merchant_gmv_daily AS
            WITH refund_by_order AS (
                SELECT
                    order_id,
                    SUM(refund_amount) AS refund_amount
                FROM dwd_refund_detail
                WHERE refund_status = 'REFUNDED'
                GROUP BY order_id
            )
            SELECT
                o.dt,
                o.merchant_id,
                m.region,
                m.industry,
                SUM(CASE WHEN o.order_status <> 'USER_CANCELLED' THEN 1 ELSE 0 END) AS valid_orders,
                SUM(CASE WHEN o.order_status = 'SUCCESS' THEN 1 ELSE 0 END) AS success_orders,
                ROUND(SUM(CASE WHEN o.order_status = 'SUCCESS' THEN o.order_amount ELSE 0 END), 2) AS gross_gmv,
                ROUND(
                    SUM(CASE WHEN o.order_status = 'SUCCESS' THEN o.order_amount ELSE 0 END)
                    - SUM(COALESCE(rf.refund_amount, 0)),
                    2
                ) AS net_gmv
            FROM dwd_pay_order_detail o
            JOIN dim_merchant_channel m ON o.merchant_id = m.merchant_id
            LEFT JOIN refund_by_order rf ON o.order_id = rf.order_id
            GROUP BY o.dt, o.merchant_id, m.region, m.industry
            """
        )

        counts = {}
        for tbl in [
            "dim_merchant_channel",
            "dwd_pay_order_detail",
            "dwd_refund_detail",
            "dwd_risk_intercept_log",
            "dws_pay_channel_daily",
            "ads_merchant_gmv_daily",
        ]:
            counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
    finally:
        conn.close()

    elapsed = round(time.perf_counter() - t0, 3)
    return {"db_path": str(target_path), "elapsed_seconds": elapsed, "row_counts": counts}


def verify_warehouse_pitfalls(db_path: Path | str | None = None) -> dict[str, Any]:
    """Verify all 4 embedded pitfalls mathematically and assert production invariants."""
    target_path = Path(db_path) if db_path else get_settings().resolved_warehouse_path
    conn = duckdb.connect(str(target_path), read_only=True)
    try:
        # 1. Pitfall 1: USER_CANCELLED ratio & metric bias
        cancel_ratio, naive_rate, valid_rate = conn.execute(
            """
            SELECT
                AVG(CASE WHEN order_status = 'USER_CANCELLED' THEN 1.0 ELSE 0.0 END),
                AVG(CASE WHEN order_status = 'SUCCESS' THEN 1.0 ELSE 0.0 END),
                SUM(CASE WHEN order_status = 'SUCCESS' THEN 1.0 ELSE 0.0 END)
                    / SUM(CASE WHEN order_status <> 'USER_CANCELLED' THEN 1.0 ELSE 0.0 END)
            FROM dwd_pay_order_detail
            """
        ).fetchone()
        bias_pp = (valid_rate - naive_rate) * 100.0
        assert 0.07 <= cancel_ratio <= 0.09, f"Unexpected cancel ratio: {cancel_ratio}"
        assert 6.5 <= bias_pp <= 9.0, f"Unexpected metric bias (pp): {bias_pp}"

        # 2. Pitfall 2: 1:N refund join inflation & parent-child net_gmv reconciliation
        multi_refund_ratio = conn.execute(
            """
            WITH c AS (SELECT order_id, COUNT(*) AS cnt FROM dwd_refund_detail GROUP BY order_id)
            SELECT AVG(CASE WHEN cnt > 1 THEN 1.0 ELSE 0.0 END) FROM c
            """
        ).fetchone()[0]
        naive_join_gmv, true_refunded_order_gmv = conn.execute(
            """
            WITH refunded_orders AS (SELECT DISTINCT order_id FROM dwd_refund_detail)
            SELECT
                (SELECT SUM(o.order_amount) FROM dwd_pay_order_detail o JOIN dwd_refund_detail r ON o.order_id = r.order_id),
                (SELECT SUM(o.order_amount) FROM dwd_pay_order_detail o JOIN refunded_orders ro ON o.order_id = ro.order_id)
            """
        ).fetchone()
        inflation_ratio = naive_join_gmv / true_refunded_order_gmv
        assert 0.30 <= multi_refund_ratio <= 0.42, f"Unexpected 1:N ratio: {multi_refund_ratio}"
        assert inflation_ratio >= 1.35, f"1:N join should inflate GMV, got {inflation_ratio}"

        # Parent-child exact net_gmv reconciliation
        dws_net_gmv = conn.execute("SELECT ROUND(SUM(net_gmv), 2) FROM dws_pay_channel_daily").fetchone()[0]
        ads_net_gmv = conn.execute("SELECT ROUND(SUM(net_gmv), 2) FROM ads_merchant_gmv_daily").fetchone()[0]
        assert abs(dws_net_gmv - ads_net_gmv) < 0.05, f"DWS ({dws_net_gmv}) != ADS ({ads_net_gmv})"

        # 3. Pitfall 3: Day 28 (2026-11-28) dual-cause incident in (华南, SCAN_QR)
        baseline_rate, incident_rate = conn.execute(
            f"""
            SELECT
                SUM(CASE WHEN dt <> '{INCIDENT_DATE}' THEN success_orders ELSE 0 END) * 1.0
                    / SUM(CASE WHEN dt <> '{INCIDENT_DATE}' THEN valid_orders ELSE 0 END),
                SUM(CASE WHEN dt = '{INCIDENT_DATE}' THEN success_orders ELSE 0 END) * 1.0
                    / SUM(CASE WHEN dt = '{INCIDENT_DATE}' THEN valid_orders ELSE 0 END)
            FROM dws_pay_channel_daily
            WHERE region = '华南' AND pay_method = 'SCAN_QR'
            """
        ).fetchone()
        drop_pp = (baseline_rate - incident_rate) * 100.0
        assert 2.5 <= drop_pp <= 5.0, f"Unexpected Day 28 drop (pp): {drop_pp}"

        # Verify CH_BANK_B ERR_GATEWAY_TIMEOUT & RISK_RULE_09 presence on Day 28
        bank_b_timeout_cnt = conn.execute(
            f"""
            SELECT COUNT(*) FROM dwd_pay_order_detail
            WHERE dt = '{INCIDENT_DATE}' AND region = '华南' AND pay_method = 'SCAN_QR'
              AND channel_id = 'CH_BANK_B' AND error_code = 'ERR_GATEWAY_TIMEOUT'
            """
        ).fetchone()[0]
        risk_09_cnt = conn.execute(
            f"""
            SELECT COUNT(*) FROM dwd_risk_intercept_log
            WHERE dt = '{INCIDENT_DATE}' AND region = '华南' AND risk_rule_id = 'RISK_RULE_09'
              AND intercept_action = 'BLOCK'
            """
        ).fetchone()[0]
        assert bank_b_timeout_cnt >= 12, f"Too few CH_BANK_B timeouts: {bank_b_timeout_cnt}"
        assert risk_09_cnt >= 4, f"Too few RISK_RULE_09 blocks: {risk_09_cnt}"

        # 4. Pitfall 4: PII columns exist unmasked in physical tables
        sample_phone, sample_card = conn.execute(
            "SELECT user_phone, bank_card_no FROM dwd_pay_order_detail LIMIT 1"
        ).fetchone()
        sample_acct = conn.execute(
            "SELECT settlement_account FROM dim_merchant_channel LIMIT 1"
        ).fetchone()[0]
        assert len(sample_phone) == 11 and sample_phone.isdigit()
        assert sample_card.startswith("622202") and len(sample_card) == 18
        assert sample_acct.startswith("62148") and len(sample_acct) == 16

        return {
            "pitfall_1_cancel_ratio": round(cancel_ratio, 4),
            "pitfall_1_naive_vs_valid_bias_pp": round(bias_pp, 2),
            "pitfall_2_multi_refund_order_ratio": round(multi_refund_ratio, 4),
            "pitfall_2_naive_join_gmv_inflation": round(inflation_ratio, 3),
            "pitfall_3_baseline_rate": round(baseline_rate, 4),
            "pitfall_3_day28_rate": round(incident_rate, 4),
            "pitfall_3_drop_pp": round(drop_pp, 2),
            "pitfall_3_bank_b_timeout_count": int(bank_b_timeout_cnt),
            "pitfall_3_risk_09_block_count": int(risk_09_cnt),
            "pitfall_4_pii_verified": True,
            "parent_child_net_gmv_reconciled": round(dws_net_gmv, 2),
        }
    finally:
        conn.close()


if __name__ == "__main__":
    summary = build_warehouse()
    pitfalls = verify_warehouse_pitfalls(summary["db_path"])
    print("Warehouse build summary:", summary)
    print("Pitfall verification:", pitfalls)
