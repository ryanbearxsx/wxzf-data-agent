---
skill_name: rca_success_rate
summary: 支付成功率下跌多步异动归因排障 SOP
trigger_hint: 当用户提问支付成功率/转化率下跌、波动、异常时调用 load_skill("rca_success_rate")
allowed_roles: [analyst, analyst_huanan, engineer]
preferred_tables: [dws_pay_channel_daily, dwd_pay_order_detail, dwd_risk_intercept_log]
---

# 微信支付成功率下跌异动归因 SOP

## 1. 口径红线（动手前先核对）
- 有效支付成功率 = `SUM(success_orders) / NULLIF(SUM(valid_orders), 0)`，**必须剔除 `USER_CANCELLED` 用户主动取消单**。
- 在底层明细表 `dwd_pay_order_detail` 查数必须携带有效 `dt` 分区过滤条件。

## 2. 四步标准排障路径
1. **大盘基期对比（优先查宽表 `dws_pay_channel_daily`）**
   - 拉取目标期（如 `2026-11-28`）与前序基期（如 `2026-11-01~2026-11-27`）的有效订单量与成功订单量；
   - 按 `region`、`pay_method`（`MICROPAY`/`JSAPI`/`NATIVE`/`APP`）、`channel_id` 切片。
   - **提前收口规则**：若幅度 < 0.5 个百分点，直接如实汇报正常波动并结束。
2. **容器定量拆解（必须调用 `run_attribution_sandbox`）**
   - 比率指标 **严禁直接将各渠道成功率相减**，必须设置 `metric_type="ratio"`，在沙箱中跑**留一法 + Kitagawa 混合效应拆解**，算出各通道的百分点贡献度与 `mix_shift_delta`。
3. **顺血缘穿透父底表（仅 `engineer` 角色可用；`analyst` 角色须如实提示权限边界）**
   - 利用 `spawn_parallel_subagents` 并发派生两条独立只读子分支（均带 `dt` 分区）：
     - 分支 A 穿透 `dwd_pay_order_detail` 按 `error_code`（如 `ERR_GATEWAY_TIMEOUT`、`ERR_RISK_BLOCKED`）下钻；
     - 分支 B 穿透 `dwd_risk_intercept_log` 按 `risk_rule_id`（排查是否新策略如 `RISK_RULE_09` 误杀飙升）下钻；
   - 若可加指标失败笔数需定量排序，调用 `run_attribution_sandbox(metric_type="additive")`。
4. **结构化交付**
   - 必须给出：大盘跌幅、主因（例如通道超时贡献占比）与次因（例如风控规则误杀占比）、实际跑通的 SQL 与血缘证据链。
