"""在 DuckDB 中确定性生成 6 张微信支付仿真数仓表（近 30 天、15 万行流水）。

固定随机种子生成，并精确预埋 4 个真实业务坑点：
  1. 口径陷阱：约 8% 的 USER_CANCELLED（用户主动取消）订单，漏剔除会让成功率偏差约 7 个百分点
  2. 1:N 关联算重陷阱：约 35% 的退款订单拆成 2~3 笔部分退款（直接 JOIN 求和会放大交易额）
  3. 第 28 天（2026-11-28）华南区扫码支付双因异动：有效成功率骤降约 3.5~4.1 个百分点
     （约 70% 来自 CH_BANK_B 通道 ERR_GATEWAY_TIMEOUT，约 20% 来自 RISK_RULE_09 误杀，约 10% 自然波动）
  4. 金融 PII 敏感列：user_phone、bank_card_no、settlement_account 保留原始格式供护栏脱敏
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

    # 生成高仿真商户结算账号（PII 敏感列）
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

    # 关联维表抽取商户地区与行业，贴近真实分布
    m_indices = rng.integers(0, len(merchants_df), size=total_orders)
    merchant_ids = merchants_df["merchant_id"].to_numpy()[m_indices]
    regions = merchants_df["region"].to_numpy()[m_indices]
    industries = merchants_df["industry"].to_numpy()[m_indices]
    pay_methods = rng.choice(PAY_METHODS, size=total_orders, p=PAY_METHOD_WEIGHTS)
    channel_ids = rng.choice(CHANNEL_IDS, size=total_orders, p=CHANNEL_WEIGHTS)

    # 按行业均值生成对数正态分布的订单金额
    base_means = np.array([INDUSTRY_AVG_AMOUNT[ind] for ind in industries])
    order_amounts = np.round(
        np.clip(rng.lognormal(mean=np.log(base_means), sigma=0.55), 5.0, 9999.0), 2
    )

    # 基线订单状态分布：8.0% 用户主动取消；剩余 92.0% 中 98.2% 成功、1.8% 失败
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

    # ---- 坑点 3：第 28 天（2026-11-28）在（华南, SCAN_QR）注入双因交织异动 ----
    dt_arr = np.array(dates)
    incident_scope = (
        (dt_arr == INCIDENT_DATE)
        & (regions == "华南")
        & (pay_methods == "SCAN_QR")
    )
    valid_incident_count = int(
        np.sum(incident_scope & (order_status != "USER_CANCELLED"))
    )
    # 目标制造约 3.5 个百分点左右的有效成功率下跌
    target_extra_failures = max(20, int(round(valid_incident_count * 0.036)))
    n_bank_b = int(round(target_extra_failures * 0.70))
    n_risk_09 = int(round(target_extra_failures * 0.20))
    n_noise = target_extra_failures - n_bank_b - n_risk_09

    # 70% 来自 CH_BANK_B 银行通道网关超时
    bank_b_candidates = np.where(
        incident_scope & (channel_ids == "CH_BANK_B") & (order_status == "SUCCESS")
    )[0]
    chosen_bank_b = rng.choice(
        bank_b_candidates, size=min(n_bank_b, len(bank_b_candidates)), replace=False
    )
    order_status[chosen_bank_b] = "FAILED"
    error_code[chosen_bank_b] = "ERR_GATEWAY_TIMEOUT"

    # 20% 来自风控新规则 RISK_RULE_09 误杀拦截
    risk_candidates = np.where(
        incident_scope & (channel_ids != "CH_BANK_B") & (order_status == "SUCCESS")
    )[0]
    chosen_risk_09 = rng.choice(
        risk_candidates, size=min(n_risk_09, len(risk_candidates)), replace=False
    )
    order_status[chosen_risk_09] = "FAILED"
    error_code[chosen_risk_09] = "ERR_RISK_BLOCKED"
    risk_09_set = set(chosen_risk_09.tolist())

    # 10% 其余通道的轻微背景波动噪音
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

    # 生成高仿真下单时间戳与未脱敏 PII 字段（专门留给后续 AST 护栏自动改写脱敏）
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

    # ---- 坑点 2：生成 dwd_refund_detail（1:N 多笔部分退款陷阱）----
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
            # 65% 为单笔全额或单笔部分退款
            parts = [round(amt * float(rng.uniform(0.3, 1.0)), 2)]
        elif roll < 0.90:
            # 25% 拆分成 2 笔部分退款（1:2）
            p1 = round(amt * float(rng.uniform(0.2, 0.45)), 2)
            p2 = round(amt * float(rng.uniform(0.2, 0.45)), 2)
            parts = [p1, p2]
        else:
            # 10% 拆分成 3 笔部分退款（1:3）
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

    # ---- 生成风控拦截日志表 dwd_risk_intercept_log ----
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

    # 额外抽 0.5% 成功单生成 CHALLENGE（二次验证通过）日志增加真实感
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
    """确定性构建 6 张表构成的 DuckDB 支付仿真数仓。"""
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

        # 使用 CTE 先把 1:N 退款表和风控表按 order_id 压平为 1:1，再与主表关联生成汇总宽表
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

        # 生成商户维度应用子表 ads_merchant_gmv_daily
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
    """数学核验 4 个预埋业务坑点与父子表指标对账是否全部准确。"""
    target_path = Path(db_path) if db_path else get_settings().resolved_warehouse_path
    conn = duckdb.connect(str(target_path), read_only=True)
    try:
        # 1. 坑点 1：验证 USER_CANCELLED 占比及漏剔除导致的成功率偏差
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

        # 2. 坑点 2：验证 1:N 退款直接 JOIN 的虚高倍数，以及 dws 与 ads 子表净 GMV 精确对账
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

        # 父子表 net_gmv 必须精确对账一致
        dws_net_gmv = conn.execute("SELECT ROUND(SUM(net_gmv), 2) FROM dws_pay_channel_daily").fetchone()[0]
        ads_net_gmv = conn.execute("SELECT ROUND(SUM(net_gmv), 2) FROM ads_merchant_gmv_daily").fetchone()[0]
        assert abs(dws_net_gmv - ads_net_gmv) < 0.05, f"DWS ({dws_net_gmv}) != ADS ({ads_net_gmv})"

        # 3. 坑点 3：验证第 28 天（2026-11-28）华南扫码成功率下跌及双因明细计数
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

        # 核验明细父表中的 CH_BANK_B 超时与 RISK_RULE_09 误杀记录数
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

        # 4. 坑点 4：核验物理底表/维表中保留了原始未脱敏的金融 PII 字段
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
