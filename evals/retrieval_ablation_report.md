# wxpay-data-agent 三组选表检索实测消融报告

> 生成时间：`2026-12-17T05:38:45.183051+00:00` | 语义层版本：`v1.1.0`（56 张混杂表） | 向量模型：`BAAI/bge-m3`（56 表目录冷编码耗时：`1561.32ms`，后续稳态复用 `.npz` 缓存） | 改写模型：`Qwen/Qwen2.5-32B-Instruct`

## 1. 规范基准集（30 道业务题 `standard_30`，含 56 张混杂表）

| 实验组 | 样本数 | `Recall@1` | `Recall@3` | `MRR` | `ΔRecall@1 (vs R1)` | `ΔMRR (vs R1)` | 挽回 / 退化 | 改写触发率 | `P50 / P95` 延迟 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R1_BM25_ONLY` | 30 | **100.0%** | 100.0% | **1.0000** | - | - | - | 0.0% (0/30) | 19.72 / 43.72 |
| `R2_BM25_BGE_M3_RRF` | 30 | **100.0%** | 100.0% | **1.0000** | +0.0% | +0.0000 | +0 / -0 | 0.0% (0/30) | 297.11 / 377.04 |
| `R3_HYBRID_RRF_REWRITE` | 30 | **100.0%** | 100.0% | **1.0000** | +0.0% | +0.0000 | +0 / -0 | 3.3% (1/30) | 297.76 / 553.86 |

## 2. 长尾口语集（20 道低词面重合口语 `longtail_20`，覆盖全 6 张物理真表）

| 实验组 | 样本数 | `Recall@1` | `Recall@3` | `MRR` | `ΔRecall@1 (vs R1)` | `ΔMRR (vs R1)` | 挽回 / 退化 | 改写触发率 | `P50 / P95` 延迟 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R1_BM25_ONLY` | 20 | **25.0%** | 55.0% | **0.3875** | - | - | - | 0.0% (0/20) | 7.22 / 13.46 |
| `R2_BM25_BGE_M3_RRF` | 20 | **40.0%** | 80.0% | **0.6000** | +15.0% | +0.2125 | +3 / -0 | 0.0% (0/20) | 302.31 / 395.03 |
| `R3_HYBRID_RRF_REWRITE` | 20 | **75.0%** | 100.0% | **0.8750** | +50.0% | +0.4875 | +10 / -0 | 75.0% (15/20) | 1419.74 / 1879.06 |

## 3. 规范集 Rank 变化明细（验证混合召回与改写是否误伤规范查询）

- 三组在 `standard_30` 上每道题的命中排名完全一致，**0 例退化**。

## 4. 长尾口语 20 题逐题对照（`R1` vs `R2` vs `R3`）

| 题号 | 目标真表 | R1 纯BM25 (Top1/rank) | R2 +BGE-M3 RRF (Top1/rank) | R3 +低置信改写 (Top1/rank) | 触发原因 / 改写关键词 |
| --- | --- | --- | --- | --- | --- |
| `LT01` | `dws_pay_channel_daily` | `dws_settlement_recon_daily (#None)` | `dws_settlement_recon_daily (#3)` | `dws_pay_channel_daily (#1)` | `weak_lexical_and_semantic` / NATIVE 华南 valid_pay_success_rate pay_method region |
| `LT02` | `dws_pay_channel_daily` | `dws_crossborder_gmv_daily (#None)` | `dws_crossborder_gmv_daily (#2)` | `dws_pay_channel_daily (#1)` | `weak_lexical_and_semantic` / valid_pay_success_rate pay_method JSAPI region 华南 pay_dt |
| `LT03` | `dws_pay_channel_daily` | `dws_pay_channel_daily (#1)` | `dws_pay_channel_daily (#1)` | `dws_pay_channel_daily (#1)` | `confident` / - |
| `LT04` | `dws_pay_channel_daily` | `ads_clearing_delay_monitor (#None)` | `ads_clearing_delay_monitor (#4)` | `dwd_pay_order_detail (#2)` | `weak_lexical_and_semantic` / pay_dt error_code NATIVE |
| `LT05` | `dws_pay_channel_daily` | `ads_coupon_campaign_effect (#None)` | `ads_coupon_campaign_effect (#None)` | `ads_merchant_gmv_daily (#2)` | `weak_lexical_and_semantic` / coupon_discount_amount pay_dt |
| `LT06` | `dws_pay_channel_daily` | `ads_channel_risk_profile (#None)` | `ads_merchant_fraud_score (#4)` | `dwd_risk_intercept_log (#2)` | `weak_lexical_and_semantic` / pay_dt risk_blocked_orders region risk_rule_id |
| `LT07` | `ads_merchant_gmv_daily` | `ads_merchant_gmv_monthly (#None)` | `dws_merchant_payout_daily (#3)` | `ads_merchant_gmv_daily (#1)` | `weak_lexical_and_semantic` / valid_pay_success_rate pay_dt 华南 industry |
| `LT08` | `ads_merchant_gmv_daily` | `dws_crossborder_gmv_daily (#None)` | `dws_crossborder_gmv_daily (#6)` | `ads_merchant_gmv_daily (#1)` | `weak_lexical_and_semantic` / gross_gmv industry pay_dt |
| `LT09` | `ads_merchant_gmv_daily` | `dws_crossborder_gmv_daily (#None)` | `dws_crossborder_gmv_daily (#3)` | `ads_merchant_gmv_daily (#1)` | `weak_lexical_and_semantic` / merchant_mode valid_orders gross_gmv |
| `LT10` | `ads_merchant_gmv_daily` | `dws_marketing_subsidy_daily (#3)` | `dws_marketing_subsidy_daily (#3)` | `ads_merchant_gmv_daily (#1)` | `weak_lexical_and_semantic` / coupon_discount_amount industry merchant_mode pay_dt |
| `LT11` | `ads_merchant_gmv_daily` | `dws_crossborder_gmv_daily (#2)` | `ads_merchant_gmv_daily (#1)` | `ads_merchant_gmv_daily (#1)` | `weak_lexical_and_semantic` / actual_pay_amount industry |
| `LT12` | `dwd_pay_order_detail` | `dwd_pay_refund_apply_detail (#2)` | `dwd_pay_refund_apply_detail (#2)` | `dwd_pay_order_detail (#1)` | `weak_lexical_and_semantic` / pay_dt error_code JSAPI |
| `LT13` | `dwd_pay_order_detail` | `dws_crossborder_gmv_daily (#4)` | `dwd_pay_order_detail (#1)` | `dwd_pay_order_detail (#1)` | `top2_ambiguous` / error_code pay_dt valid_orders |
| `LT14` | `dwd_refund_detail` | `dwd_pay_refund_apply_detail (#3)` | `dwd_pay_refund_apply_detail (#2)` | `dwd_pay_refund_apply_detail (#2)` | `confident` / - |
| `LT15` | `dwd_refund_detail` | `dwd_refund_detail (#1)` | `dwd_refund_detail (#1)` | `dwd_refund_detail (#1)` | `confident` / - |
| `LT16` | `dwd_refund_detail` | `dws_crossborder_gmv_daily (#3)` | `dwd_refund_detail (#1)` | `dwd_refund_detail (#1)` | `weak_lexical_and_semantic` / refund_reason pay_dt |
| `LT17` | `dwd_risk_intercept_log` | `dwd_risk_intercept_log (#1)` | `dwd_risk_intercept_log (#1)` | `dwd_risk_intercept_log (#1)` | `weak_lexical_and_semantic` / pay_dt risk_rule_id risk_blocked_orders 华南 |
| `LT18` | `dwd_risk_intercept_log` | `dwd_risk_intercept_log (#1)` | `dwd_risk_intercept_log (#1)` | `dwd_risk_intercept_log (#1)` | `confident` / - |
| `LT19` | `dim_merchant_channel` | `dws_channel_fee_cost_daily (#2)` | `dws_channel_fee_cost_daily (#2)` | `dws_channel_fee_cost_daily (#2)` | `confident` / - |
| `LT20` | `dim_merchant_channel` | `dim_merchant_channel (#1)` | `dim_merchant_channel (#1)` | `dim_merchant_channel (#1)` | `weak_lexical_and_semantic` / dim_merchant_channel merchant_mode channel_id |
