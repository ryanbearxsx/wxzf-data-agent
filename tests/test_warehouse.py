"""Phase 1 tests: deterministic DuckDB warehouse builder, 5 pitfalls, and scale presets."""

from wxpay_data_agent.data_gen.build_warehouse import (
    build_warehouse,
    verify_warehouse_pitfalls,
)


def test_build_and_verify_five_embedded_pitfalls(tmp_path):
    db_path = tmp_path / "test_wxpay.duckdb"
    summary = build_warehouse(db_path=db_path, seed=42, scale="small")

    assert summary["scale"] == "small"
    assert summary["elapsed_seconds"] < 15.0
    counts = summary["row_counts"]
    assert counts["dim_merchant_channel"] == 200
    assert counts["dwd_pay_order_detail"] == 150_000
    assert counts["dwd_refund_detail"] > 6_000
    assert counts["dwd_risk_intercept_log"] > 800
    assert counts["dws_pay_channel_daily"] > 1_500
    assert counts["ads_merchant_gmv_daily"] > 5_000

    pitfalls = verify_warehouse_pitfalls(db_path=db_path)
    assert pitfalls["pitfall_4_pii_verified"] is True
    assert 6.5 <= pitfalls["pitfall_1_naive_vs_valid_bias_pp"] <= 9.0
    assert pitfalls["pitfall_2_naive_join_gmv_inflation"] >= 1.35
    assert 2.5 <= pitfalls["pitfall_3_drop_pp"] <= 5.5
    assert pitfalls["pitfall_3_bank_b_timeout_count"] >= 10
    assert pitfalls["pitfall_3_risk_09_block_count"] >= 3
    assert 0.22 <= pitfalls["pitfall_5_cross_day_refund_ratio"] <= 0.36
    assert pitfalls["pitfall_5_coupon_discount_total"] > 100_000.0
