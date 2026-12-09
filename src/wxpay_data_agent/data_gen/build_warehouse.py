"""在 DuckDB 中确定性生成 6 张微信支付仿真数仓表（支持 small=15万 / medium=150万 / large=300万 行）。

固定随机种子生成，并精确预埋 5 个真实业务坑点：
  1. 口径陷阱：约 8% 的 USER_CANCELLED（用户主动取消）订单，漏剔除会让成功率偏差约 7~8 个百分点
  2. 1:N 关联算重陷阱：约 35% 的退款订单拆成 2~3 笔部分退款（直接 JOIN 求和会放大交易额）
  3. 第 28 天（2026-11-28）华南区 MICROPAY（付款码）双因异动：有效成功率骤降约 3.5~4.5 个百分点
     （约 70% 来自 CH_BANK_B 通道 ERR_GATEWAY_TIMEOUT，约 20% 来自 RISK_RULE_09 误杀，约 10% 自然波动）
  4. 金融 PII 敏感列：user_phone、bank_card_no、settlement_account 保留原始格式供护栏脱敏
  5. 微信支付真账务坑点：约 30% 退款为隔日退款（refund_dt > pay_dt），且包含立减金优惠与实付金额拆解；
     账务发生日口径净交易额（net_gmv）与交易归属日口径（tx_cohort_net_gmv）在单日对账存在显著差异
"""

from __future__ import annotations

import argparse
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
END_DATE_STR = (START_DATE + timedelta(days=NUM_DAYS - 1)).isoformat()
INCIDENT_DATE = "2026-11-28"

SCALE_PRESETS: dict[str, tuple[int, int]] = {
    "small": (5_000, 200),     # 15 万行，~1s 建库（日常单测与 CI 默认）
    "medium": (50_000, 500),   # 150 万行（并发与内存压测）
    "large": (100_000, 1000),  # 300 万行（极限 EXPLAIN 与超时熔断压测）
}

REGIONS = ["华南", "华东", "华北", "西南", "华中"]
REGION_WEIGHTS = [0.28, 0.26, 0.18, 0.15, 0.13]

# 微信支付真实支付产品编码（付款码 / 小程序公众号 / Native扫码 / App）
PAY_METHODS = ["MICROPAY", "JSAPI", "NATIVE", "APP"]
PAY_METHOD_WEIGHTS = [0.35, 0.35, 0.15, 0.15]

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

ISV_IDS = ["ISV_001", "ISV_002", "ISV_003", "ISV_004", "ISV_005"]

BASE_FAIL_ERRORS = [
    "ERR_INSUFFICIENT_BALANCE",
    "ERR_CHANNEL_BUSY",
    "ERR_RISK_BLOCKED",
    "ERR_GATEWAY_TIMEOUT",
]
BASE_FAIL_WEIGHTS = [0.48, 0.24, 0.18, 0.10]

REFUND_REASONS = ["用户申请退款", "商品缺货", "重复支付退款", "服务取消"]
BASE_RISK_RULES = ["RISK_RULE_01", "RISK_RULE_02", "RISK_RULE_03", "RISK_RULE_05"]


def _build_merchants(rng: np.random.Generator, num_merchants: int) -> pd.DataFrame:
    merchant_ids = [f"M{10001 + i}" for i in range(num_merchants)]
    regions = rng.choice(REGIONS, size=num_merchants, p=REGION_WEIGHTS)
    industries = rng.choice(INDUSTRIES, size=num_merchants)
    channel_idx = rng.choice(len(CHANNELS), size=num_merchants, p=CHANNEL_WEIGHTS)
    merchant_modes = rng.choice(["DIRECT", "ISV"], size=num_merchants, p=[0.65, 0.35])
    isv_choices = rng.choice(ISV_IDS, size=num_merchants)
    isv_ids = np.where(merchant_modes == "ISV", isv_choices, "NONE")

    merchant_names = [
        f"{regions[i]}{industries[i]}商户_{i + 1:03d}" for i in range(num_merchants)
    ]
    channel_ids = [CHANNELS[idx][0] for idx in channel_idx]
    channel_names = [CHANNELS[idx][1] for idx in channel_idx]
    fee_rates = [CHANNELS[idx][2] for idx in channel_idx]

    acct_suffixes = rng.integers(10_000_000_000, 99_999_999_999, size=num_merchants)
    settlement_accounts = [f"62148{s}" for s in acct_suffixes]

    return pd.DataFrame(
        {
            "merchant_id": merchant_ids,
            "merchant_name": merchant_names,
            "industry": industries,
            "region": regions,
            "merchant_mode": merchant_modes,
            "isv_id": isv_ids,
            "settlement_account": settlement_accounts,
            "channel_id": channel_ids,
            "channel_name": channel_names,
            "fee_rate": fee_rates,
        }
    )


def _build_orders_and_children(
    rng: np.random.Generator, merchants_df: pd.DataFrame, orders_per_day: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    total_orders = NUM_DAYS * orders_per_day
    day_strs = [(START_DATE + timedelta(days=d)).isoformat() for d in range(NUM_DAYS)]
    day_indices = np.repeat(np.arange(NUM_DAYS), orders_per_day)
    dates = np.array(day_strs, dtype=object)[day_indices]

    m_indices = rng.integers(0, len(merchants_df), size=total_orders)
    merchant_ids = merchants_df["merchant_id"].to_numpy()[m_indices]
    regions = merchants_df["region"].to_numpy()[m_indices]
    industries = merchants_df["industry"].to_numpy()[m_indices]
    pay_methods = rng.choice(PAY_METHODS, size=total_orders, p=PAY_METHOD_WEIGHTS)
    channel_ids = rng.choice(CHANNEL_IDS, size=total_orders, p=CHANNEL_WEIGHTS)

    base_means = np.array([INDUSTRY_AVG_AMOUNT[ind] for ind in industries])
    order_amounts = np.round(
        np.clip(rng.lognormal(mean=np.log(base_means), sigma=0.55), 5.0, 9999.0), 2
    )

    # 立减金优惠券拆解：~25% 订单享受立减金补贴，封顶订单金额 30%
    has_coupon = rng.random(total_orders) < 0.25
    raw_discounts = np.round(rng.uniform(1.0, 15.0, size=total_orders), 2)
    coupon_discount_amount = np.where(
        has_coupon,
        np.round(np.minimum(raw_discounts, order_amounts * 0.30), 2),
        0.0,
    )
    actual_pay_amount = np.round(order_amounts - coupon_discount_amount, 2)

    # 基准终态分布：8.0% USER_CANCELLED；其余 92.0% -> 98.2% SUCCESS, 1.8% FAILED
    u = rng.random(total_orders)
    cancel_cutoff = 0.08
    fail_cutoff = 0.08 + 0.92 * 0.018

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

    # ---- 坑点 3：第 28 天（2026-11-28）华南区 MICROPAY 双因异动 ----
    incident_scope = (
        (dates == INCIDENT_DATE)
        & (regions == "华南")
        & (pay_methods == "MICROPAY")
    )
    valid_incident_count = int(
        np.sum(incident_scope & (order_status != "USER_CANCELLED"))
    )
    # 稳定锚定 Day 28 正常基线失败率在 ~1.8%，再精确注入 ~3.8pp 的双因故障
    baseline_target_fails = max(1, int(round(valid_incident_count * 0.018)))
    existing_fail_idx = np.where(incident_scope & (order_status == "FAILED"))[0]
    if len(existing_fail_idx) > baseline_target_fails:
        restore_cnt = len(existing_fail_idx) - baseline_target_fails
        restore_idx = rng.choice(existing_fail_idx, size=restore_cnt, replace=False)
        order_status[restore_idx] = "SUCCESS"
        error_code[restore_idx] = "OK"

    target_extra_failures = max(18, int(round(valid_incident_count * 0.038)))
    n_bank_b = int(round(target_extra_failures * 0.70))
    n_risk_09 = max(4, int(round(target_extra_failures * 0.22)))
    n_noise = max(0, target_extra_failures - n_bank_b - n_risk_09)

    bank_b_candidates = np.where(
        incident_scope & (channel_ids == "CH_BANK_B") & (order_status == "SUCCESS")
    )[0]
    chosen_bank_b = rng.choice(
        bank_b_candidates, size=min(n_bank_b, len(bank_b_candidates)), replace=False
    )
    order_status[chosen_bank_b] = "FAILED"
    error_code[chosen_bank_b] = "ERR_GATEWAY_TIMEOUT"

    risk_candidates = np.where(
        incident_scope & (channel_ids != "CH_BANK_B") & (order_status == "SUCCESS")
    )[0]
    chosen_risk_09 = rng.choice(
        risk_candidates, size=min(n_risk_09, len(risk_candidates)), replace=False
    )
    order_status[chosen_risk_09] = "FAILED"
    error_code[chosen_risk_09] = "ERR_RISK_BLOCKED"
    risk_09_mask = np.zeros(total_orders, dtype=bool)
    risk_09_mask[chosen_risk_09] = True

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

    # 向量化构造时间戳与未脱敏 PII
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

    order_ids = [f"ORD{20261100000000 + i}" for i in range(total_orders)]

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
            "coupon_discount_amount": coupon_discount_amount,
            "actual_pay_amount": actual_pay_amount,
            "user_phone": user_phone,
            "bank_card_no": bank_card_no,
            "created_at": created_at,
        }
    )

    # ---- 坑点 2 & 5：dwd_refund_detail（1:N 部分退款 + 约 30% 隔日退款）----
    success_idx = np.where(order_status == "SUCCESS")[0]
    refunded_order_idx = rng.choice(
        success_idx, size=int(len(success_idx) * 0.05), replace=False
    )
    n_ref_orders = len(refunded_order_idx)
    parts_count = rng.choice([1, 2, 3], size=n_ref_orders, p=[0.65, 0.25, 0.10])
    total_refund_rows = int(parts_count.sum())

    rep_order_idx = np.repeat(refunded_order_idx, parts_count)
    rep_counts = np.repeat(parts_count, parts_count)
    base_amts = order_amounts[rep_order_idx]
    ratios = np.where(
        rep_counts == 1,
        rng.uniform(0.30, 1.00, size=total_refund_rows),
        np.where(
            rep_counts == 2,
            rng.uniform(0.20, 0.45, size=total_refund_rows),
            rng.uniform(0.15, 0.30, size=total_refund_rows),
        ),
    )
    refund_amts = np.round(base_amts * ratios, 2)

    # 约 30% 退款发生在支付日 +1 ~ +3 天（封顶 2026-11-30）
    lags = rng.choice([0, 1, 2, 3], size=total_refund_rows, p=[0.70, 0.15, 0.10, 0.05])
    ref_day_idx = np.minimum(NUM_DAYS - 1, day_indices[rep_order_idx] + lags)
    refund_dts = np.array(day_strs, dtype=object)[ref_day_idx]
    pay_dts = dates[rep_order_idx]

    refunds_df = pd.DataFrame(
        {
            "refund_id": [f"REF{20261100000000 + i}" for i in range(1, total_refund_rows + 1)],
            "order_id": np.array(order_ids, dtype=object)[rep_order_idx],
            "dt": refund_dts,
            "pay_dt": pay_dts,
            "refund_amount": refund_amts,
            "refund_reason": rng.choice(REFUND_REASONS, size=total_refund_rows),
            "refund_status": np.full(total_refund_rows, "REFUNDED", dtype=object),
        }
    )

    # ---- dwd_risk_intercept_log ----
    risk_blocked_idx = np.where(error_code == "ERR_RISK_BLOCKED")[0]
    challenge_idx = rng.choice(
        success_idx, size=int(len(success_idx) * 0.005), replace=False
    )
    all_risk_idx = np.concatenate([risk_blocked_idx, challenge_idx])
    n_risk = len(all_risk_idx)

    rule_choices = rng.choice(BASE_RISK_RULES, size=n_risk)
    is_block = np.concatenate(
        [
            np.ones(len(risk_blocked_idx), dtype=bool),
            np.zeros(len(challenge_idx), dtype=bool),
        ]
    )
    risk_rules = np.where(
        risk_09_mask[all_risk_idx], "RISK_RULE_09", rule_choices
    )
    actions = np.where(is_block, "BLOCK", "CHALLENGE")

    risk_df = pd.DataFrame(
        {
            "log_id": [f"RSK{20261100000000 + i}" for i in range(1, n_risk + 1)],
            "order_id": np.array(order_ids, dtype=object)[all_risk_idx],
            "dt": dates[all_risk_idx],
            "merchant_id": merchant_ids[all_risk_idx],
            "region": regions[all_risk_idx],
            "risk_rule_id": risk_rules,
            "intercept_action": actions,
        }
    )
    return orders_df, refunds_df, risk_df


def build_warehouse(
    db_path: Path | str | None = None, seed: int = 42, scale: str = "small"
) -> dict[str, Any]:
    """构建 6 张 DuckDB 分层数仓表并生成账务日/交易日双重聚合宽表。"""
    if scale not in SCALE_PRESETS:
        raise ValueError(
            f"Unsupported scale '{scale}', expected one of {list(SCALE_PRESETS)}"
        )
    orders_per_day, num_merchants = SCALE_PRESETS[scale]
    t0 = time.perf_counter()

    target_path = Path(db_path) if db_path else get_settings().resolved_warehouse_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists():
        target_path.unlink()

    rng = np.random.default_rng(seed)
    merchants_df = _build_merchants(rng, num_merchants=num_merchants)
    orders_df, refunds_df, risk_df = _build_orders_and_children(
        rng, merchants_df, orders_per_day=orders_per_day
    )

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

        # 构建 dws_pay_channel_daily：同时提供账务日退款 refund_amount 与交易归属日退款 tx_cohort_refund_amount
        conn.execute(
            """
            CREATE TABLE dws_pay_channel_daily AS
            WITH order_daily AS (
                SELECT
                    o.dt,
                    o.region,
                    o.pay_method,
                    o.channel_id,
                    COUNT(*) AS total_orders,
                    SUM(CASE WHEN o.order_status <> 'USER_CANCELLED' THEN 1 ELSE 0 END) AS valid_orders,
                    SUM(CASE WHEN o.order_status = 'SUCCESS' THEN 1 ELSE 0 END) AS success_orders,
                    ROUND(SUM(CASE WHEN o.order_status = 'SUCCESS' THEN o.order_amount ELSE 0 END), 2) AS gross_gmv,
                    ROUND(SUM(CASE WHEN o.order_status = 'SUCCESS' THEN o.coupon_discount_amount ELSE 0 END), 2) AS coupon_discount_amount,
                    ROUND(SUM(CASE WHEN o.order_status = 'SUCCESS' THEN o.actual_pay_amount ELSE 0 END), 2) AS actual_pay_amount
                FROM dwd_pay_order_detail o
                GROUP BY o.dt, o.region, o.pay_method, o.channel_id
            ),
            risk_daily AS (
                SELECT
                    o.dt,
                    o.region,
                    o.pay_method,
                    o.channel_id,
                    COUNT(DISTINCT rk.order_id) AS risk_blocked_orders
                FROM dwd_risk_intercept_log rk
                JOIN dwd_pay_order_detail o ON rk.order_id = o.order_id
                WHERE rk.intercept_action = 'BLOCK'
                GROUP BY o.dt, o.region, o.pay_method, o.channel_id
            ),
            refund_accounting_daily AS (
                SELECT
                    r.dt,
                    o.region,
                    o.pay_method,
                    o.channel_id,
                    ROUND(SUM(r.refund_amount), 2) AS refund_amount
                FROM dwd_refund_detail r
                JOIN dwd_pay_order_detail o ON r.order_id = o.order_id
                WHERE r.refund_status = 'REFUNDED'
                GROUP BY r.dt, o.region, o.pay_method, o.channel_id
            ),
            refund_cohort_daily AS (
                SELECT
                    r.pay_dt AS dt,
                    o.region,
                    o.pay_method,
                    o.channel_id,
                    ROUND(SUM(r.refund_amount), 2) AS tx_cohort_refund_amount
                FROM dwd_refund_detail r
                JOIN dwd_pay_order_detail o ON r.order_id = o.order_id
                WHERE r.refund_status = 'REFUNDED'
                GROUP BY r.pay_dt, o.region, o.pay_method, o.channel_id
            )
            SELECT
                od.dt,
                od.region,
                od.pay_method,
                od.channel_id,
                od.total_orders,
                od.valid_orders,
                od.success_orders,
                COALESCE(rk.risk_blocked_orders, 0) AS risk_blocked_orders,
                od.gross_gmv,
                od.coupon_discount_amount,
                od.actual_pay_amount,
                COALESCE(ra.refund_amount, 0.0) AS refund_amount,
                ROUND(od.gross_gmv - COALESCE(ra.refund_amount, 0.0), 2) AS net_gmv,
                COALESCE(rc.tx_cohort_refund_amount, 0.0) AS tx_cohort_refund_amount
            FROM order_daily od
            LEFT JOIN risk_daily rk
              ON od.dt = rk.dt AND od.region = rk.region
             AND od.pay_method = rk.pay_method AND od.channel_id = rk.channel_id
            LEFT JOIN refund_accounting_daily ra
              ON od.dt = ra.dt AND od.region = ra.region
             AND od.pay_method = ra.pay_method AND od.channel_id = ra.channel_id
            LEFT JOIN refund_cohort_daily rc
              ON od.dt = rc.dt AND od.region = rc.region
             AND od.pay_method = rc.pay_method AND od.channel_id = rc.channel_id
            """
        )

        # 构建 ads_merchant_gmv_daily：按 FULL OUTER JOIN 保证账务发生日退款在商户侧与渠道宽表严格平账
        conn.execute(
            """
            CREATE TABLE ads_merchant_gmv_daily AS
            WITH order_m AS (
                SELECT
                    o.dt,
                    o.merchant_id,
                    SUM(CASE WHEN o.order_status <> 'USER_CANCELLED' THEN 1 ELSE 0 END) AS valid_orders,
                    SUM(CASE WHEN o.order_status = 'SUCCESS' THEN 1 ELSE 0 END) AS success_orders,
                    ROUND(SUM(CASE WHEN o.order_status = 'SUCCESS' THEN o.order_amount ELSE 0 END), 2) AS gross_gmv,
                    ROUND(SUM(CASE WHEN o.order_status = 'SUCCESS' THEN o.coupon_discount_amount ELSE 0 END), 2) AS coupon_discount_amount,
                    ROUND(SUM(CASE WHEN o.order_status = 'SUCCESS' THEN o.actual_pay_amount ELSE 0 END), 2) AS actual_pay_amount
                FROM dwd_pay_order_detail o
                GROUP BY o.dt, o.merchant_id
            ),
            refund_m AS (
                SELECT
                    r.dt,
                    o.merchant_id,
                    ROUND(SUM(r.refund_amount), 2) AS refund_amount
                FROM dwd_refund_detail r
                JOIN dwd_pay_order_detail o ON r.order_id = o.order_id
                WHERE r.refund_status = 'REFUNDED'
                GROUP BY r.dt, o.merchant_id
            ),
            merged AS (
                SELECT
                    COALESCE(om.dt, rm.dt) AS dt,
                    COALESCE(om.merchant_id, rm.merchant_id) AS merchant_id,
                    COALESCE(om.valid_orders, 0) AS valid_orders,
                    COALESCE(om.success_orders, 0) AS success_orders,
                    COALESCE(om.gross_gmv, 0.0) AS gross_gmv,
                    COALESCE(om.coupon_discount_amount, 0.0) AS coupon_discount_amount,
                    COALESCE(om.actual_pay_amount, 0.0) AS actual_pay_amount,
                    COALESCE(rm.refund_amount, 0.0) AS refund_amount
                FROM order_m om
                FULL OUTER JOIN refund_m rm
                  ON om.dt = rm.dt AND om.merchant_id = rm.merchant_id
            )
            SELECT
                mg.dt,
                mg.merchant_id,
                m.region,
                m.industry,
                m.merchant_mode,
                mg.valid_orders,
                mg.success_orders,
                mg.gross_gmv,
                mg.coupon_discount_amount,
                mg.actual_pay_amount,
                mg.refund_amount,
                ROUND(mg.gross_gmv - mg.refund_amount, 2) AS net_gmv
            FROM merged mg
            JOIN dim_merchant_channel m ON mg.merchant_id = m.merchant_id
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
    return {
        "db_path": str(target_path),
        "scale": scale,
        "elapsed_seconds": elapsed,
        "row_counts": counts,
    }


def verify_warehouse_pitfalls(db_path: Path | str | None = None) -> dict[str, Any]:
    """用数学断言验证 5 大预埋业务坑点与母子表精确平账。"""
    target_path = Path(db_path) if db_path else get_settings().resolved_warehouse_path
    conn = duckdb.connect(str(target_path), read_only=True)
    try:
        # 1. USER_CANCELLED 口径陷阱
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

        # 2. 1:N 退款算重陷阱与母子表精确平账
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
        assert 0.30 <= multi_refund_ratio <= 0.42
        assert inflation_ratio >= 1.35

        dws_net_gmv = conn.execute(
            "SELECT ROUND(SUM(net_gmv), 2) FROM dws_pay_channel_daily"
        ).fetchone()[0]
        ads_net_gmv = conn.execute(
            "SELECT ROUND(SUM(net_gmv), 2) FROM ads_merchant_gmv_daily"
        ).fetchone()[0]
        assert abs(dws_net_gmv - ads_net_gmv) < 0.05, f"DWS={dws_net_gmv}, ADS={ads_net_gmv}"

        # 3. 第 28 天（2026-11-28）华南 MICROPAY 双因异动
        baseline_rate, incident_rate = conn.execute(
            f"""
            SELECT
                SUM(CASE WHEN dt <> '{INCIDENT_DATE}' THEN success_orders ELSE 0 END) * 1.0
                    / SUM(CASE WHEN dt <> '{INCIDENT_DATE}' THEN valid_orders ELSE 0 END),
                SUM(CASE WHEN dt = '{INCIDENT_DATE}' THEN success_orders ELSE 0 END) * 1.0
                    / SUM(CASE WHEN dt = '{INCIDENT_DATE}' THEN valid_orders ELSE 0 END)
            FROM dws_pay_channel_daily
            WHERE region = '华南' AND pay_method = 'MICROPAY'
            """
        ).fetchone()
        drop_pp = (baseline_rate - incident_rate) * 100.0
        assert 2.5 <= drop_pp <= 5.5, f"Unexpected Day 28 drop (pp): {drop_pp}"

        bank_b_timeout_cnt = conn.execute(
            f"""
            SELECT COUNT(*) FROM dwd_pay_order_detail
            WHERE dt = '{INCIDENT_DATE}' AND region = '华南' AND pay_method = 'MICROPAY'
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
        assert bank_b_timeout_cnt >= 10
        assert risk_09_cnt >= 3

        # 4. PII 敏感列未脱敏确认
        sample_phone, sample_card = conn.execute(
            "SELECT user_phone, bank_card_no FROM dwd_pay_order_detail LIMIT 1"
        ).fetchone()
        sample_acct = conn.execute(
            "SELECT settlement_account FROM dim_merchant_channel LIMIT 1"
        ).fetchone()[0]
        assert len(sample_phone) == 11 and sample_phone.isdigit()
        assert sample_card.startswith("622202") and len(sample_card) == 18
        assert sample_acct.startswith("62148") and len(sample_acct) == 16

        # 5. 隔日退款与立减金拆解校验
        cross_day_ratio = conn.execute(
            "SELECT AVG(CASE WHEN dt > pay_dt THEN 1.0 ELSE 0.0 END) FROM dwd_refund_detail"
        ).fetchone()[0]
        acct_ref_day28, cohort_ref_day28 = conn.execute(
            f"""
            SELECT ROUND(SUM(refund_amount), 2), ROUND(SUM(tx_cohort_refund_amount), 2)
            FROM dws_pay_channel_daily
            WHERE dt = '{INCIDENT_DATE}'
            """
        ).fetchone()
        coupon_sum, actual_sum, gross_sum = conn.execute(
            "SELECT ROUND(SUM(coupon_discount_amount), 2), ROUND(SUM(actual_pay_amount), 2), ROUND(SUM(gross_gmv), 2) FROM dws_pay_channel_daily"
        ).fetchone()
        assert 0.22 <= cross_day_ratio <= 0.36
        assert abs(acct_ref_day28 - cohort_ref_day28) > 1.0
        assert abs((coupon_sum + actual_sum) - gross_sum) < 1.0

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
            "pitfall_5_cross_day_refund_ratio": round(cross_day_ratio, 4),
            "pitfall_5_day28_accounting_vs_cohort_refund": [acct_ref_day28, cohort_ref_day28],
            "pitfall_5_coupon_discount_total": coupon_sum,
            "parent_child_net_gmv_reconciled": round(dws_net_gmv, 2),
        }
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build WeChat Pay simulated DuckDB warehouse")
    parser.add_argument(
        "--scale",
        choices=list(SCALE_PRESETS),
        default="small",
        help="Warehouse data scale: small=150k, medium=1.5M, large=3M orders",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = build_warehouse(seed=args.seed, scale=args.scale)
    pitfalls = verify_warehouse_pitfalls(summary["db_path"])
    print("Warehouse build summary:", summary)
    print("Pitfall verification:", pitfalls)


if __name__ == "__main__":
    main()
