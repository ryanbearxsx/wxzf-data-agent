---
skill_name: metric_audit
summary: 官方核心指标口径核对与防误算检查清单 SOP
trigger_hint: 当用户询问指标怎么算、口径差异（有效成功率、净GMV、实付金额与立减金）时调用 load_skill("metric_audit")
allowed_roles: [analyst, analyst_huanan, engineer]
preferred_tables: [dws_pay_channel_daily, ads_merchant_gmv_daily]
---

# 微信支付核心指标口径核对 SOP

## 1. 纯定义咨询处理原则
- 若用户仅询问定义/公式、无需查实际数值，直接依据 `SemanticCatalog` 的官方公式、避坑说明与字段级血缘作答，**不触发 SQL 执行**。

## 2. 四项必核口径对照
1. **有效支付成功率（`valid_pay_success_rate`）**
   - 分子：`success_orders`；分母：`valid_orders`（必须剔除 `USER_CANCELLED`）。
2. **订单面额 vs 立减金补贴 vs 用户实付**
   - `gross_gmv`（订单面额）= `actual_pay_amount`（用户实付）+ `coupon_discount_amount`（立减金营销补贴）。
3. **账务日净交易额（`net_gmv`）vs 交易归属日净交易额（`tx_cohort_net_gmv`）**
   - 前者扣减当日实际发生退款 `refund_amount`，后者扣减当日订单后续累计退款 `tx_cohort_refund_amount`；核对单日净额时须显式声明所采用的口径。
4. **跨表 1:N 关联安全**
   - 如涉及 `dwd_refund_detail` 与支付明细关联，必须先按 `order_id` 预聚合再 `LEFT JOIN`。
