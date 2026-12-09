"""Business-invariant Sanity Checker for ResultHandles (feeds Self-Corrector)."""

from __future__ import annotations

from wxpay_data_agent.schemas.runtime import ResultHandle

_RATE_KEYWORDS = ("rate", "ratio", "成功率", "退款率", "占比")
_NON_NEGATIVE_AMOUNT_COLS = {
    "gross_gmv",
    "actual_pay_amount",
    "coupon_discount_amount",
    "refund_amount",
    "tx_cohort_refund_amount",
    "order_amount",
}


def check_result_sanity(handle: ResultHandle) -> list[str]:
    """Inspect ResultHandle stats & preview rows for mathematical/domain anomalies."""
    warnings: list[str] = []
    if handle.row_count == 0:
        warnings.append(
            "查询返回 0 行结果：请检查 dt 日期是否在 2026-11-01~2026-11-30 范围内，或确认 RLS 区域权限与维度枚举是否精确匹配。"
        )
        return warnings

    for col in handle.columns:
        cname = col.name.lower()
        if any(kw in cname for kw in _RATE_KEYWORDS):
            if isinstance(col.max_value, (int, float)) and col.max_value > 1.0001:
                warnings.append(
                    f"指标常识异常：列 '{col.name}' 最大值={col.max_value} > 1.0，"
                    f"疑似分子分母写反或因 1:N JOIN 算重分子，请检查 SQL 口径。"
                )
            if isinstance(col.min_value, (int, float)) and col.min_value < -1e-6:
                warnings.append(
                    f"指标常识异常：比率列 '{col.name}' 存在负值 ({col.min_value})，请核查计算逻辑。"
                )

        if cname in _NON_NEGATIVE_AMOUNT_COLS:
            if isinstance(col.min_value, (int, float)) and col.min_value < -0.01:
                warnings.append(
                    f"金额常识异常：列 '{col.name}' 出现负值 ({col.min_value})，请检查减法顺序或异常数据。"
                )

    for idx, row in enumerate(handle.preview_rows):
        gross = row.get("gross_gmv")
        net = row.get("net_gmv")
        if (
            isinstance(gross, (int, float))
            and isinstance(net, (int, float))
            and net > gross + 0.01
        ):
            warnings.append(
                f"口径常识异常（样例第 {idx + 1} 行）：net_gmv({net}) > gross_gmv({gross})，"
                f"疑似退款符号错误或 1:N 关联放大，请核查关联聚合方式。"
            )
            break

    return warnings
