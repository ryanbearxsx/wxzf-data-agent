# wxpay-data-agent

面向支付数据中台的**白盒自研受控 Data Agent 与 Harness 工程底座**（`Agent = Model + Harness`）。

核心能力覆盖：**结构化语义层 MDL + 父子表血缘 DAG + `sqlglot` 全树递归 AST 硬护栏 + `EXPLAIN` 成本门禁 + 防重放 HITL 审批断点续跑 + 白盒自研异步 Runtime（不用 LangGraph）+ Docker 临时容器沙箱（Adtributor 与比率指标留一法拆解）+ 自研三层 Memory & 渐进式 Skill + MCP 同源复用 + 受控离线 RSI 进化闭环 + 50 题四组消融评测**。

## 当前进度：Phase 1 ~ Phase 3（数仓底座 + 语义层治理 + 护栏与双沙箱归因）

### Phase 1：工程骨架与模拟支付数仓底座
- `src/wxpay_data_agent/schemas/`：全系统统一 Pydantic v2 契约（7 个受控原子工具、8 个核心领域实体、状态机与 SSE 协议）
- `src/wxpay_data_agent/storage/sqlite_store.py`：SQLite 状态存储（会话运行、每步 Checkpoint 快照、防重放乐观锁审批单、记忆、分歧台账、SIM 账本、Trace）
- `src/wxpay_data_agent/data_gen/build_warehouse.py`：固定随机种子一键生成近 30 天（`2026-11-01` ~ `2026-11-30`）、15 万行交易流水的 6 张 DuckDB 分层数仓表，确定性预埋 4 大真实业务坑点（8% 取消单口径陷阱、34% 1:N 部分退款、第 28 天 70%/20% 双因异动、PII 敏感列）

### Phase 2：语义层 MDL + 血缘 DAG + 50 虚拟干扰表 + 漏斗选表 + CI 与回滚
- `semantic_layer/ACTIVE_VERSION` & `semantic_layer/releases/v1.0.0/`：6 张物理表 + 50 张虚拟干扰表、7 个官方指标、无环父子血缘 DAG、RBAC 策略及 8 条 Golden SQL
- `src/wxpay_data_agent/semantic/`：`SemanticManager`（`os.replace` 原子切换与 5 分钟回滚）、白盒 `OkapiBM25` + `jieba` 宽表优先漏斗选表、`validate_semantic_release`（4 道离线 CI 硬检）

### Phase 3：确定性 SQL 硬护栏 + EXPLAIN 门禁 + HITL 审批 + 双沙箱归因
- `src/wxpay_data_agent/harness/sql_guard.py`：5 道 `sqlglot` 全树递归 AST 规则（单句只读、CTE/子查询级 RBAC、有效 `dt` 分区拦截 `OR 1=1`/`dt=dt`、PII 侧信道阻断 + `SELECT *` 展开/Projection 自动脱敏改写、自动 `LIMIT 1000` 与多方言转译）
- `src/wxpay_data_agent/harness/cost_gate.py`：`EXPLAIN (FORMAT JSON)` 算子树基数 + `dwd_` 静态日期跨度双保险门禁（绕开 DuckDB `COUNT(*)` 优化器估算盲区）
- `src/wxpay_data_agent/harness/approval.py`：`ApprovalManager`（`sql_sha256` + `checkpoint_id` 强绑定与数据库乐观锁单次消费防重放）
- `src/wxpay_data_agent/sandbox/`：`DuckDBWarehouseExecutor`（只读限额 + 线程定时 `interrupt()` 超时熔断 + Parquet `ResultHandle`）；`Dockerfile.sandbox` & `DockerSandboxRunner`（无网只读限额临时容器，无 Docker 严格 fail-closed）；`SubprocessSandboxRunner`（AST 静态白名单扫描 + 隔离环境）；`attribution_worker.py`（Adtributor + 比率指标留一法 / Kitagawa 分子分母拆解）

## 快速验证

```powershell
# 1. 一键构建高仿真 DuckDB 支付数仓并自动校验 4 大预埋坑点
python -m wxpay_data_agent.data_gen.build_warehouse

# 2. 运行语义层离线 CI 质检门禁
python -m wxpay_data_agent.semantic.validator --version v1.0.0

# 3. 运行全部单元测试（Phase 1 ~ Phase 3）
pytest
```
