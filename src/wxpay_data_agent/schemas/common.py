"""全系统共用的核心领域枚举（规定字段只能填哪些合法值，防止写错字符串）。"""

from __future__ import annotations

from enum import Enum


class UserRole(str, Enum):
    """微信支付数据中台的两类内部 RBAC（基于角色的访问控制）权限角色。"""

    ANALYST = "analyst"    # 普通分析员（运营/产品/数分）：仅可查 dws_/ads_/dim_ 汇总与维表，敏感列强制脱敏
    ENGINEER = "engineer"  # 数据研发/风控/通道值班工程师：允许带 dt 分区查 dwd_ 明细层，高开销需走审批


class IntentType(str, Enum):
    """五个互斥的一级查询意图（决定进快通道还是慢归因通道）。"""

    I1_STANDARD_QUERY = "I1"       # 常规指标取数（单 Agent 快速通道，<=8s）
    I2_METRIC_AUDIT = "I2"         # 复杂口径核对与跨表计算（纯问定义零 SQL 秒答）
    I3_ROOT_CAUSE_ANALYSIS = "I3"  # 多步指标异动归因（派生并行 Sub-Agent + Docker 容器算贡献度，<=25s）
    I4_HIGH_RISK_OR_EXPORT = "I4"  # 高危/越权/大表导出（触发 RBAC 拦截或 HITL 人工审批）
    I5_OUT_OF_SCOPE = "I5"         # 闲聊或超出数仓业务范围（入口百毫秒级礼貌拒答）


class TableLayer(str, Enum):
    """数仓物理表分层定义（遵循数据越往上越安全、越聚合的原则）。"""

    DWD = "dwd"  # 原子明细底表（父表，单日流水大、含 PII 敏感列，普通分析员禁查）
    DWS = "dws"  # 汇总宽表（母表/子表，按天和维度预聚合好，默认优先路由此层）
    ADS = "ads"  # 应用集市子表（如商户日看板表）
    DIM = "dim"  # 公共维度表（如商户名称、行业、费率、结算银行信息）


class RunStatus(str, Enum):
    """单次 AgentRun 会话的生命周期状态枚举。"""

    INIT = "INIT"                      # 刚收到用户提问，初始化建档
    ROUTED = "ROUTED"                  # 已完成意图识别（I1~I5）
    RUNNING = "RUNNING"                # Agent 控制循环正在执行中
    SUSPENDED_HITL = "SUSPENDED_HITL"  # 命中高开销/明细穿透门槛，挂起等待人工审批
    RESUMED = "RESUMED"                # 人工点击批准并通过防重放校验，从 Checkpoint 断点恢复
    COMPLETED = "COMPLETED"            # 正常完成并交付结论与证据链
    DEGRADED = "DEGRADED"              # 触发超时/步数看门狗或子代理分支超时，带已验证证据降级收尾
    REJECTED = "REJECTED"              # 越权、写库、超域或审批驳回/超时导致安全终止


class ApprovalStatus(str, Enum):
    """HITL（人在回路）人工审批单状态机枚举。"""

    PENDING = "PENDING"    # 待审批（有 10 分钟有效期）
    APPROVED = "APPROVED"  # 已批准（乐观锁保证只能被批准一次）
    REJECTED = "REJECTED"  # 已驳回（终止执行）
    EXPIRED = "EXPIRED"    # 已超时自动失效（不能再被批准）


class SqlExecutionStatus(str, Enum):
    """受控 SQL 执行工具（run_controlled_sql）的确定性返回状态。"""

    OK = "OK"                        # 过完护栏并在 DuckDB 只读沙箱跑通返回结果
    NEED_APPROVAL = "NEED_APPROVAL"  # EXPLAIN 预估扫描超阈值，挂起生成 HITL 审批单
    BLOCKED = "BLOCKED"              # 被 AST 护栏或 RBAC 硬拦截（写库/越权/缺分区/裸 SELECT *）
    ERROR = "ERROR"                  # 语法或运行报错（交给自纠错器生成结构化修复提示）


class GuardAction(str, Enum):
    """sqlglot AST 与 EXPLAIN 护栏的审计裁决动作枚举（记录每次拦截或改写了什么）。"""

    ALLOW = "ALLOW"                                      # 完全合规，直接放行
    REWRITTEN_MASK = "REWRITTEN_MASK"                    # 检测到敏感列，已用 AST 原地改写套上脱敏函数
    REWRITTEN_LIMIT = "REWRITTEN_LIMIT"                  # 原始 SQL 没写 LIMIT 或超上限，已自动改写注入 LIMIT 1000
    NEED_APPROVAL = "NEED_APPROVAL"                      # 扫描预估行数超标，转人工审批挂起
    BLOCKED_WRITE = "BLOCKED_WRITE"                      # 拦截写库/改表操作（DROP/DELETE/UPDATE/INSERT 等）
    BLOCKED_RBAC = "BLOCKED_RBAC"                        # 拦截角色越权（如普通分析员试图查 dwd_ 明细表）
    BLOCKED_PARTITION = "BLOCKED_PARTITION"              # 拦截查 dwd_ 大表没带有效 dt 日期分区（防 OR 1=1 绕过）
    BLOCKED_SELECT_STAR_PII = "BLOCKED_SELECT_STAR_PII"  # 拦截对含敏感列的表直接写 SELECT *
    BLOCKED_MULTI_STATEMENT = "BLOCKED_MULTI_STATEMENT"  # 拦截分号拼接多条 SQL 的注入攻击


class MemoryScope(str, Enum):
    """自研三层记忆（Memory）的作用域枚举。"""

    WORKING = "working"    # 工作记忆：当前对话上下文，超 6000 Token 自动摘要压缩，保留句柄与已验证事实
    USER = "user"          # 用户偏好记忆：记住某用户的习惯（如默认看近 7 天、万元单位）
    EPISODIC = "episodic"  # 排障经验记忆：沉淀历史排障套路与人工确认过的避坑规则


class DivergenceCategory(str, Enum):
    """五类分歧台账（DivergenceLog）的互斥归因分类，用于指导离线 RSI 进化。"""

    INTENT_ROUTING_ERROR = "intent_routing_error"        # 第1类：意图路由错（比如把归因题当成了简单取数）
    SEMANTIC_METRIC_GAP = "semantic_metric_gap"          # 第2类：语义口径缺或旧（比如字典漏了新指标别名）
    SQL_LOGIC_ERROR = "sql_logic_error"                  # 第3类：SQL 逻辑错（比如忘了剔除取消单或 JOIN 算重）
    GUARDRAIL_MISTAKE = "guardrail_mistake"              # 第4类：护栏误杀或漏拦（合规查询被误判或绕过漏洞）
    ATTRIBUTION_MISSING_DIM = "attribution_missing_dim"  # 第5类：归因漏维度（排障时漏查风控日志等关键维度）


class MetricType(str, Enum):
    """指标计算类型枚举：决定归因时走哪种确定性算法。"""

    ADDITIVE = "additive"  # 可加指标（如净 GMV、交易笔数，可直接累加）：用 Adtributor 算贡献度 + 意外度
    RATIO = "ratio"        # 比率指标（如有效支付成功率 = 成功/有效，不可直接加减）：用留一法做分子分母拆解


class SimDecision(str, Enum):
    """离线 RSI 候选补丁经 50 题全量回归验证后的最终治理裁决结果。"""

    APPLIED = "APPLIED"                # 回归通过且旧题 0 退化，已合入生产
    PENDING_REVIEW = "PENDING_REVIEW"  # 回归通过，等待研发人工一键确认合入
    ROLLED_BACK = "ROLLED_BACK"        # 回归失败或出现旧题退化/安全漏洞，已自动回滚并记入账本
