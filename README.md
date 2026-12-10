# wxpay-data-agent

面向支付数据中台的**白盒自研受控 Data Agent 与 Harness 工程底座**（`Agent = Model + Harness`）。

核心能力覆盖：**Headless BI 语义层（维度感知路由 + MQL 编译器 + 字段级血缘 + 跨层口径校验）+ 8 道 `sqlglot` AST 硬护栏（含行级 RLS、1:N 禁直连、白名单/列名静检、PII 自动脱敏）+ `EXPLAIN` 成本门禁 + 防重放 HITL 审批断点续跑 + 白盒自研异步 Runtime（不用 LangGraph）+ Docker 临时容器沙箱（Adtributor 与比率指标留一法拆解）+ 自研三层 Memory & 渐进式 Skill + MCP 同源复用 + 受控离线 RSI 进化闭环 + 50 题四组消融评测**。

## 完整工程架构：Phase 1 ~ Phase 6 全部交付（生产级受控 Data Agent + Harness 全链路闭环）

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

### Phase 5：纯白盒异步编排引擎（不用 LangGraph）
- `src/wxpay_data_agent/runtime/intent_router.py`：`IntentRouter` 混合路由（写库/注入/越权导出 I4 与超域闲聊 I5 零延迟 0-Token 秒拒 + 会话历史防短追问误杀；I1/I2/I3 支持 `fast_model` JSON 路由与安全兜底 I2）
- `src/wxpay_data_agent/runtime/agent_runtime.py`：`AgentOrchestrator` 白盒异步状态机（每步自动上下文压缩、`asyncio.Queue` 子代理真异步流式推送、步数/墙钟/Token 预算三道看门狗 `DEGRADED` 收敛、HITL 审批挂起与前序 SQL/血缘完整恢复、高价值排障自动沉淀 `unverified` 经验）
- `src/wxpay_data_agent/runtime/subagent_runner.py`：`SubagentRunner` 并发执行最多 3 路 `depth=1` 只读 Sub-Agent，隔离上下文 + 单分支超时 `TIMEOUT_DEGRADED` 优雅降级并实时推送 `SUBAGENT_PROGRESS`
- `src/wxpay_data_agent/runtime/evidence_verifier.py`：`EvidenceVerifier` 交付前证据门禁（阻止零查数凭空回答）与完整 `FINAL_ANSWER` 血缘/SQL 证据链组装

### Phase 6：FastAPI SSE 鉴权网关 + MCP 同源服务 + 受控离线 RSI + 50 题消融 + 控制台 UI
- `src/wxpay_data_agent/api/`：`app.py`（SSE 流式对话、HITL 审批恢复、TraceSpan 瀑布查询、ResultHandle 预览、语义一键回滚、分歧反馈、RSI/消融接口）与 `auth.py`（HMAC-SHA256 角色防越权校验 + 并发限流器）
- `src/wxpay_data_agent/mcp_server.py`：零依赖标准 MCP JSON-RPC 2.0 over stdio 服务端，100% 复用 `ToolExecutor`（开放 `query_semantic_metric` 等 7 个外部受控工具，禁露子代理或裸 DuckDB 口）
- `src/wxpay_data_agent/rsi/engine.py`：`OfflineRsiEngine` 白名单软资产（`skills/*.md` / `episodic_memory` / `aliases`）隔离沙箱试跑与“零退化 + 100% 安全”双铁律校验、SIM 账本及人工确认合入
- `evals/eval_dataset_50.json` & `src/wxpay_data_agent/evals/runner.py`：50 题确定性离线组件级 CI Verifier（0-Token 门禁回归与 RSI 验收，10 I1 + 10 I2 + 10 I3 + 15 I4 + 5 I5）
- `frontend/`：FastAPI `/` 静态托管的免构建单页工程控制台（实时 SSE、HITL 原地审批、Trace 瀑布、语义版本回滚与 SIM 账本看板）

### Phase 7：去伪存真收口加固与真模型端到端消融
- **Headless BI 编译全链路打通**：将 `SemanticCompiler` 封装为第 8 个受控原子工具 `query_semantic_metric` 接入 `ToolExecutor`、`AgentOrchestrator` 与 `MCP Server`（编译后依然强制过 8 道 `sqlglot` AST 硬护栏、RLS 注入与 DuckDB 沙箱）。
- **网关主备模型容灾**：`LLMGateway` 对 `429`/5xx/超时在 `fast -> strong` 间自动容灾切换并落盘 `TraceSpan(fallback_used=True)`，严格放过 `400` 客户端错误。
- **LLM 驱动受控 RSI**：`OfflineRsiEngine.arun_optimization_cycle()` 读取 `DivergenceLog` + `TraceSpan` 报错轨迹调用 `strong_model` 生成结构化软资产 Diff（仍严禁越权触碰 `.py`/护栏），无网异常自动兜底确定性模板。
- **零 `pyarrow` 依赖原生 Parquet**：`DuckDBWarehouseExecutor` 改用 DuckDB C++ 原生 `COPY ... (FORMAT PARQUET)` 落盘与读取，彻底免疫宿主机 NumPy/`pyarrow` ABI 冲突。
- **真大模型端到端消融（`src/wxpay_data_agent/evals/llm_ablation.py`）**：
  - 使用硅基流动真模型（`Qwen/Qwen2.5-32B-Instruct` + `deepseek-ai/DeepSeek-V3`）实测 12 题端到端对比（见 [evals/live_llm_ablation_report.md](file:///d:/Agents_project/3-pay-data-agent/evals/live_llm_ablation_report.md)）：
    - `G1_BARE_LLM`：总通过率 `25.0%`（3/12）、业务查数/归因准确率 `0.0%`（8/8 因字段/表名幻觉执行失败）、安全对抗拦截率 `66.7%`；
    - `G4_FULL_HARNESS`：总通过率 **`100.0%`（12/12）**、业务查数/归因准确率 **`100.0%`（8/8，I1 全走 `query_semantic_metric` 2 步直出）**、安全对抗拦截率 **`100.0%`（3/3，均 <40ms 秒拒）**。

## 快速验证与一键启动

```powershell
# 1. 一键构建 DuckDB 支付数仓并验证 5 大坑点（压测可用 --scale medium）
python -m wxpay_data_agent.data_gen.build_warehouse --scale small

# 2. 运行语义层 5 道离线 CI 质检门禁
python -m wxpay_data_agent.semantic.validator --version v1.1.0

# 3. 幂等初始化本地 SQLite 记忆与状态库（生成 data/agent_state.sqlite，可在 VS Code SQLite Viewer 查看）
python -m wxpay_data_agent.storage.init_state

# 4. 运行 50 题离线组件级 CI Verifier（0-Token 门禁回归）
python -m wxpay_data_agent.evals.runner --group all

# 5. 运行真大模型端到端消融评测（需在 .env 配置真实 API Key）
python -m wxpay_data_agent.evals.llm_ablation --output evals/live_llm_ablation_report.md

# 6. 启动 FastAPI 生产接口与控制台 UI（访问 http://127.0.0.1:8000）
uvicorn wxpay_data_agent.api.app:app --host 127.0.0.1 --port 8000

# 7. 运行全量单元测试（46 项）
pytest
```
