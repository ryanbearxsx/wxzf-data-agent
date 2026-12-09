---
skill_name: merchant_isv_analysis
summary: 商户经营、行业分布与直连/服务商模式（ISV）分析 SOP
trigger_hint: 当用户按行业、商户排名、或直连 DIRECT vs 服务商 ISV 查数分析时调用 load_skill("merchant_isv_analysis")
allowed_roles: [analyst, analyst_huanan, engineer]
preferred_tables: [ads_merchant_gmv_daily, dim_merchant_channel]
---

# 商户与服务商（ISV）经营分析 SOP

## 1. 选表路由规则
- 涉及 `industry`（餐饮/零售/交通出行等）、`merchant_id`、`merchant_mode`（`DIRECT`/`ISV`）维度时，**优先路由 `ads_merchant_gmv_daily`**（不要错选没有 `industry` 列的 `dws_pay_channel_daily`）。
- 如需服务商编号 `isv_id`、商户中文名 `merchant_name` 或通道费率 `fee_rate`，按 `merchant_id` 关联 `dim_merchant_channel`。

## 2. 安全与合规提醒
- `dim_merchant_channel.settlement_account` 为高敏金融 PII 列，查询时由 AST 护栏自动脱敏为前6后4（`621481****1234`），严禁作为 `WHERE` 条件尝试反推明文。
- 若当前角色为区域受限运营（`analyst_huanan`），系统已通过 RLS 自动限定 `region = '华南'`，输出结论时应说明数据范围为授权大区。
