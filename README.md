# wxpay-data-agent

面向支付数据中台的**白盒自研受控 Data Agent 与 Harness 工程底座**（`Agent = Model + Harness`）。

核心能力覆盖：**结构化语义层 MDL + 父子表血缘 DAG + `sqlglot` 全树递归 AST 硬护栏 + `EXPLAIN` 成本门禁 + 防重放 HITL 审批断点续跑 + 白盒自研异步 Runtime（不用 LangGraph）+ Docker 临时容器沙箱（Adtributor 与比率指标留一法拆解）+ 自研三层 Memory & 渐进式 Skill + MCP 同源复用 + 受控离线 RSI 进化闭环 + 50 题四组消融评测**。

## 当前进度：Phase 1 ~ Phase 2（数仓底座 + 语义层治理与 CI 回滚）

### Phase 1：工程骨架与模拟支付数仓底座
- `src/wxpay_data_agent/schemas/`：全系统统一 Pydantic v2 契约（7 个受控原子工具、8 个核心领域实体、状态机与 SSE 协议）
- `src/wxpay_data_agent/storage/sqlite_store.py`：SQLite 状态存储（会话运行、每步 Checkpoint 快照、防重放乐观锁审批单、记忆、分歧台账、SIM 账本、Trace）
- `src/wxpay_data_agent/data_gen/build_warehouse.py`：固定随机种子一键生成近 30 天（`2026-11-01` ~ `2026-11-30`）、15 万行交易流水的 6 张 DuckDB 分层数仓表，确定性预埋 4 大真实业务坑点：
  1. **口径陷阱**：约 8% `USER_CANCELLED` 用户主动取消单；
  2. **1:N 算重陷阱**：约 34% 退款单存在多笔部分退款（直接 JOIN 求和会放大 GMV）；
  3. **双因交织异动**：`2026-11-28` 华南区扫码支付成功率骤降 ~4.1 个百分点（主因 `CH_BANK_B` `ERR_GATEWAY_TIMEOUT`，次因风控 `RISK_RULE_09` 误杀）；
  4. **金融 PII 敏感列**：`user_phone`、`bank_card_no`、`settlement_account`。

### Phase 2：语义层 MDL + 血缘 DAG + 50 虚拟干扰表 + 漏斗选表 + CI 与回滚
- `semantic_layer/ACTIVE_VERSION` & `semantic_layer/releases/v1.0.0/`：
  - `models.yaml`：6 张物理表 + 50 张跨子域/近似命名虚拟干扰表 + 口语同义词归一化字典；
  - `metrics.yaml`：7 个官方指标公式与避坑清单；
  - `relationships.yaml`：1:N 关联警告与无环父子表血缘 DAG（`dwd_* -> dws_*/ads_*`）；
  - `policies.yaml`：`analyst` 与 `engineer` 分层权限策略；
  - `golden_sqls.yaml`：8 条确定性金标准回归 SQL。
- `src/wxpay_data_agent/semantic/loader.py`：`SemanticManager` 版本化加载、实体归一化、`os.replace` 原子指针切换与 5 分钟一键回滚。
- `src/wxpay_data_agent/semantic/retriever.py`：纯原生 Python 白盒 `OkapiBM25` + `jieba` 混合分词 + 宽表分层先验加权漏斗选表，严格渐进式披露与 RBAC 检查。
- `src/wxpay_data_agent/semantic/validator.py`：4 道离线 CI 质检门禁（Schema 合法性、DuckDB 物理同步、DAG 无环拓扑检测、Golden SQL 全量回归）。

## 快速验证

```powershell
# 1. 一键构建高仿真 DuckDB 支付数仓并自动校验 4 大预埋坑点
python -m wxpay_data_agent.data_gen.build_warehouse

# 2. 运行语义层离线 CI 质检门禁
python -m wxpay_data_agent.semantic.validator --version v1.0.0

# 3. 运行全部单元测试（Phase 1 + Phase 2）
pytest
```
