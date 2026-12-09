# wxpay-data-agent

面向支付数据中台的**白盒自研受控 Data Agent 与 Harness 工程底座**（`Agent = Model + Harness`）。

核心能力覆盖：**Headless BI 语义层（维度感知路由 + MQL 编译器 + 字段级血缘 + 跨层口径校验）+ 8 道 `sqlglot` AST 硬护栏（含行级 RLS、1:N 禁直连、白名单/列名静检、PII 自动脱敏）+ `EXPLAIN` 成本门禁 + 防重放 HITL 审批断点续跑 + 白盒自研异步 Runtime（不用 LangGraph）+ Docker 临时容器沙箱（Adtributor 与比率指标留一法拆解）+ 自研三层 Memory & 渐进式 Skill + MCP 同源复用 + 受控离线 RSI 进化闭环 + 50 题四组消融评测**。

## 当前进度：Phase 1 ~ Phase 4（底座 + 语义层 + 护栏双沙箱 + 记忆/技能/模型网关/7 工具收口）

### Phase 1：工程骨架与微信支付高仿真数仓底座
- `src/wxpay_data_agent/schemas/`：全系统统一 Pydantic v2 契约（含三档 RBAC+RLS 角色、指标表绑定与字段血缘契约）
- `src/wxpay_data_agent/storage/sqlite_store.py`：SQLite 状态存储（会话运行、每步 Checkpoint 快照、防重放乐观锁审批单、记忆、分歧台账、SIM 账本、Trace）
- `src/wxpay_data_agent/data_gen/build_warehouse.py`：支持 `--scale small(15万) | medium(150万) | large(300万)` 一键生成 6 张 DuckDB 分层数仓表，采用微信支付真实编码（`MICROPAY`/`JSAPI`/`NATIVE`/`APP` + `DIRECT`/`ISV` 服务商模式），确定性预埋 **5 大真实业务坑点**：
  1. **口径陷阱**：约 8% `USER_CANCELLED` 用户主动取消单（漏剔除偏差 ~7.8pp）；
  2. **1:N 算重陷阱**：约 35% 退款单存在多笔部分退款；
  3. **第 28 天双因异动**：`2026-11-28` 华南区 `MICROPAY` 有效成功率骤降 ~4.1pp（主因 `CH_BANK_B` `ERR_GATEWAY_TIMEOUT`，次因 `RISK_RULE_09`）；
  4. **金融 PII 敏感列**：`user_phone`、`bank_card_no`、`settlement_account`；
  5. **微信支付账务口径坑点**：约 30% 退款为隔日退款（`refund_dt > pay_dt`），区分账务发生日 `net_gmv` 与交易归属日 `tx_cohort_refund_amount`，并拆解 `order_amount` / `coupon_discount_amount`（立减金）/ `actual_pay_amount`。

### Phase 2：Headless BI 语义层（`v1.1.0`）+ 维度感知选表 + 字段血缘 + 5 道 CI 门禁
- `semantic_layer/ACTIVE_VERSION`（当前 `v1.1.0`，保留 `v1.0.0` 支持 5 分钟一键回滚）
- `src/wxpay_data_agent/semantic/retriever.py`：完全移除 `is_physical` 偏置，纯粹靠 Okapi BM25 + `TableStatus`/`TableGrain` + 分层先验 + **指标×维度覆盖度路由**（如问行业自动选 `ads_merchant_gmv_daily`，问通道自动选 `dws_pay_channel_daily`）
- `src/wxpay_data_agent/semantic/compiler.py`：`SemanticCompiler` 确定性 MQL-to-SQL 编译器与 BFS 多表关联寻路、字段级血缘溯源
- `src/wxpay_data_agent/semantic/validator.py`：5 道离线 CI 硬检查（Schema 合法性、DuckDB 物理同步、表+列级无环血缘、8 条 Golden SQL 回归、**跨层 `dws_`/`ads_`/`dwd_` 指标公式结果一致性校验**）

### Phase 3：8 道确定性 SQL 硬护栏 + EXPLAIN 门禁 + HITL 审批 + 双沙箱归因与中间件
- `src/wxpay_data_agent/harness/sql_guard.py`：8 道 `sqlglot` 全树递归 AST 规则（单句只读、CTE 级 RBAC、有效 `dt` 分区、**幻觉列名与枚举白名单静检**、**未聚合 1:N 裸 JOIN 求和静态拦截**、**行级 RLS 谓词 AST 自动注入**、PII 侧信道阻断 + `SELECT *` 展开/Projection 自动脱敏、自动 `LIMIT 1000` 与多方言日期对齐转译）
- `src/wxpay_data_agent/harness/cost_gate.py`：`EXPLAIN (FORMAT JSON)` + `dwd_` 静态日期跨度双保险门禁
- `src/wxpay_data_agent/harness/approval.py`：`sql_sha256` + `checkpoint_id` 强绑定与数据库乐观锁防重放审批
- `src/wxpay_data_agent/sandbox/`：`DuckDBWarehouseExecutor`（并发信号量 + TTL 查询缓存 + Parquet 句柄 GC）；`ClickHouseStarRocksAdapter` 多引擎适配器骨架；`DockerSandboxRunner`（fail-closed）& `SubprocessSandboxRunner`；`attribution_worker.py`（Adtributor + 比率指标 Kitagawa 留一法拆解）

### Phase 4：上下文工程 + 自研三层 Memory & Skill + 模型网关 + 7 工具收口
- `skills/`（4 份微信支付 SOP）：`rca_success_rate.md`、`rca_refund_spike.md`、`metric_audit.md`、`merchant_isv_analysis.md`
- `src/wxpay_data_agent/memory/`：`SkillLoader`（~100 Token 渐进式菜单 + 白名单防穿越加载）；`MemoryManager`（离线 Token 估算 + 两阶段上下文压缩 + 跨轮次工作记忆 `save_session_turn`/`get_session_context` 滚动最近 3 轮 + 白名单用户偏好 `ALLOWED_USER_PREFERENCE_KEYS` 与旁路偏好提取防提权 + BM25 排障经验记忆：Jaccard 去重、`hit_count` 命中追踪、`verified` 防删与 TTL/容量淘汰 `prune_stale_episodes`）
- `src/wxpay_data_agent/storage/init_state.py`：一键幂等初始化本地 `data/agent_state.sqlite` 并打印各表行数与三层记忆分布
- `src/wxpay_data_agent/harness/sanitizer.py` & `sanity_checker.py`：防间接 Prompt 注入清洗（`<untrusted_data>` 边界包裹）与业务常识异常校验（成功率 >1、净额 > 毛额）
- `src/wxpay_data_agent/llm/`：`LLMGateway`（快慢双模型路由 + 指数退避重试）与 `ReplayRecorder`（规范化哈希零 Token 录制回放）
- `src/wxpay_data_agent/tools/registry.py`：`ToolExecutor` 统一 7 个受控原子工具执行漏斗（串联 AST 护栏、CostGate/HITL 断点审批、DuckDB、沙箱归因与深度=1 子代理约束）

## 快速验证

```powershell
# 1. 一键构建 DuckDB 支付数仓并验证 5 大坑点（压测可用 --scale medium）
python -m wxpay_data_agent.data_gen.build_warehouse --scale small

# 2. 运行语义层 5 道离线 CI 质检门禁
python -m wxpay_data_agent.semantic.validator --version v1.1.0

# 3. 幂等初始化本地 SQLite 记忆与状态库（生成 data/agent_state.sqlite，可在 VS Code SQLite Viewer 查看）
python -m wxpay_data_agent.storage.init_state

# 4. 运行全部单元测试（32 项）
pytest
```
