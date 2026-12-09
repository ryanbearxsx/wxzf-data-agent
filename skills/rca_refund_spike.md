---
skill_name: rca_refund_spike
summary: 退款金额/退款率飙升与隔日退款口径对账 SOP
trigger_hint: 当用户提问退款突然增加、退款率上升或交易日与账务日净额对不上时调用 load_skill("rca_refund_spike")
allowed_roles: [analyst, analyst_huanan, engineer]
preferred_tables: [dws_pay_channel_daily, ads_merchant_gmv_daily, dwd_refund_detail]
---

# 退款飙升与隔日退款对账 SOP

## 1. 先分辨两大真实坑点
- **坑点 A：账务发生日口径 vs 交易归属日口径**
  - 本数仓约 30% 退款为隔日退款（`dwd_refund_detail.dt > pay_dt`）。
  - `dws_pay_channel_daily.refund_amount` 与 `net_gmv` 为**账务日口径**（按实际退款日 `r.dt` 扣减）；`tx_cohort_refund_amount` 为**交易归属日口径**（按原支付单日 `r.pay_dt` 统计）。
- **坑点 B：1:N 多笔部分退款防算重**
  - 一笔支付单可拆成 2~3 笔退款，**绝对禁止**直接将 `dwd_pay_order_detail` 与 `dwd_refund_detail` `JOIN` 后对 `order_amount` 求和；必须先在 CTE 中按 `order_id` 预聚合 `dwd_refund_detail`。

## 2. 标准排查步骤
1. 先在 `dws_pay_channel_daily` 对比目标日与基期的 `refund_amount`、`tx_cohort_refund_amount` 及 `refund_rate`，判断飙升是否由跨日集中退款引发；
2. 若需分行业/商户定位异常退款，改查 `ads_merchant_gmv_daily` 并用 `run_attribution_sandbox(metric_type="additive", value_col="refund_amount")` 算贡献度；
3. 若研发角色需查看退款原因分布，带 `dt` 分区穿透 `dwd_refund_detail` 按 `refund_reason` 聚合统计。
