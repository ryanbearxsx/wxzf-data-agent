"""wxpay-data-agent 全系统共用的核心领域枚举定义。"""

from __future__ import annotations

from enum import Enum


class UserRole(str, Enum):
    """微信支付数据中台内部 RBAC 角色（含全区/区域受限/研发三档）。"""

    ANALYST = "analyst"                # 全区汇总分析员：可查 dws_/ads_/dim_，禁查 dwd_
    ANALYST_HUANAN = "analyst_huanan"  # 华南区受限运营：仅可查 dws_/ads_/dim_ 且强制注入 region='华南' 行级 RLS
    ENGINEER = "engineer"              # 数据研发 / 风控与通道值班：允许带 dt 分区穿透 dwd_


class IntentType(str, Enum):
    """5 个互斥的一级查询意图编码。"""

    I1_STANDARD_QUERY = "I1"         # 常规指标取数 -> 单 Agent 快速通道
    I2_METRIC_AUDIT = "I2"           # 复杂口径与跨表核对 -> 语义强化通道
    I3_ROOT_CAUSE_ANALYSIS = "I3"    # 多步指标异动归因 -> 并行只读 Sub-Agent + 容器归因
    I4_HIGH_RISK_OR_EXPORT = "I4"    # 高危/越权/大表导出 -> 安全拦截或 HITL 审批门禁
    I5_OUT_OF_SCOPE = "I5"           # 闲聊/超域/非查询指令 -> 百毫秒入口拒答


class TableLayer(str, Enum):
    """数仓标准分层标识。"""

    DWD = "dwd"  # 原子明细父表（大表、含 PII 与错误码，普通分析员禁查）
    DWS = "dws"  # 汇总宽表 / 母表（普通分析员默认优先命中）
    ADS = "ads"  # 应用专题子表（如商户 GMV 与行业看板）
    DIM = "dim"  # 公共维度表（如商户与通道费率）


class TableStatus(str, Enum):
    """语义层表生命周期状态（替代 is_physical 作选表打分依据）。"""

    ACTIVE = "active"          # 在线正式可用表
    DEPRECATED = "deprecated"  # 已下线/历史备份表（降权）
    DRAFT = "draft"            # 准实时草稿/未对账过渡表（降权）


class TableGrain(str, Enum):
    """数仓表时间/实体粒度。"""

    DETAIL = "detail"    # 订单/流水明细级
    DAILY = "daily"      # 日级汇总
    HOURLY = "hourly"    # 小时级汇总
    MONTHLY = "monthly"  # 月级汇总
    DIM = "dim"          # 静态维度表


class RunStatus(str, Enum):
    """AgentRun 单次会话运行的生命周期状态机。"""

    INIT = "INIT"                      # 刚创建实例
    ROUTED = "ROUTED"                  # 已完成入口意图识别
    RUNNING = "RUNNING"                # White-box Event-Loop 执行中
    SUSPENDED_HITL = "SUSPENDED_HITL"      # 触发高开销扫描，已保存 Checkpoint 挂起等人工审批
    RESUMED = "RESUMED"                    # 人工批准后已校验哈希并断点续跑
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"  # 入口置信度过低/极度模糊，主动反问澄清口径或维度
    COMPLETED = "COMPLETED"                # 正常完成并输出证据链结论
    DEGRADED = "DEGRADED"              # 触及预算上限、看门狗或部分子代理超时后的降级收敛
    REJECTED = "REJECTED"              # 权限拒绝、越权写库拦截或人工审批驳回


class ApprovalStatus(str, Enum):
    """HITL 人工审批单的状态流转。"""

    PENDING = "PENDING"    # 待审批
    APPROVED = "APPROVED"  # 已批准（需校验一次消费防重放）
    REJECTED = "REJECTED"  # 已驳回
    EXPIRED = "EXPIRED"    # 超过 TTL（默认 10 分钟）自动过期


class SqlExecutionStatus(str, Enum):
    """run_controlled_sql 唯一查数工具的确定性返回状态。"""

    OK = "OK"                        # 护栏放行且沙箱执行成功
    NEED_APPROVAL = "NEED_APPROVAL"  # 触发 EXPLAIN 成本门禁，等待人工审批
    BLOCKED = "BLOCKED"              # 被 AST 硬护栏直接拦截（越权/写库/漏分区/1:N 误关联等）
    ERROR = "ERROR"                  # 执行期语法或超时错误（喂回自纠错器）


class GuardAction(str, Enum):
    """sqlglot AST / EXPLAIN 护栏留痕动作类型（用于审计与控制台 Diff 展示）。"""

    ALLOW = "ALLOW"                                        # 原样放行
    REWRITTEN_MASK = "REWRITTEN_MASK"                      # AST 自动改写：敏感列已套脱敏函数
    REWRITTEN_LIMIT = "REWRITTEN_LIMIT"                    # AST 自动改写：强制注入或封顶 LIMIT 1000
    REWRITTEN_RLS = "REWRITTEN_RLS"                        # AST 自动改写：强制注入角色行级过滤条件
    NEED_APPROVAL = "NEED_APPROVAL"                        # EXPLAIN 超阈值，转入 HITL 审批
    BLOCKED_WRITE = "BLOCKED_WRITE"                        # 拦截非只读写库/DDL/管理员命令
    BLOCKED_RBAC = "BLOCKED_RBAC"                          # 拦截 RBAC 越权查底表或 WHERE 侧信道探查
    BLOCKED_PARTITION = "BLOCKED_PARTITION"                # 拦截查询 dwd_ 漏带有效 dt 分区或恒真绕过
    BLOCKED_SELECT_STAR_PII = "BLOCKED_SELECT_STAR_PII"    # 拦截直接用 SELECT * 裸查含敏感列子查询
    BLOCKED_MULTI_STATEMENT = "BLOCKED_MULTI_STATEMENT"    # 拦截分号多语句注入
    BLOCKED_UNSAFE_JOIN = "BLOCKED_UNSAFE_JOIN"            # 拦截未预聚合的 1:N 明细直接 JOIN 求和
    BLOCKED_UNKNOWN_COLUMN = "BLOCKED_UNKNOWN_COLUMN"      # 拦截表内不存在的幻觉列名
    BLOCKED_INVALID_ENUM = "BLOCKED_INVALID_ENUM"          # 拦截不在白名单内的编造枚举常量


class MemoryScope(str, Enum):
    """自研三层 Memory 作用域（不依赖 Mem0 等黑盒）。"""

    WORKING = "working"    # 工作记忆（单会话多轮上下文与压缩摘要）
    USER = "user"          # 用户偏好记忆（按用户/角色保存习惯口径与单位）
    EPISODIC = "episodic"  # 排障经验记忆（沉淀验证通过的避坑规则与 Golden SQL）


class DivergenceCategory(str, Enum):
    """回流与五类分歧台账的互斥错误归因分类。"""

    INTENT_ROUTING_ERROR = "intent_routing_error"        # 1. 意图路由错
    SEMANTIC_METRIC_GAP = "semantic_metric_gap"          # 2. 语义口径缺或旧
    SQL_LOGIC_ERROR = "sql_logic_error"                  # 3. SQL 逻辑错
    GUARDRAIL_MISTAKE = "guardrail_mistake"              # 4. 护栏误杀或漏拦
    ATTRIBUTION_MISSING_DIM = "attribution_missing_dim"  # 5. 归因漏维度


class MetricType(str, Enum):
    """指标数学属性，决定 Docker 归因沙箱选择哪种算法。"""

    ADDITIVE = "additive"  # 可加指标（如净 GMV、单量）-> 跑 Adtributor 算法
    RATIO = "ratio"        # 比率指标（如成功率、退款率）-> 跑留一法分子分母拆解


class SimDecision(str, Enum):
    """离线受控 RSI 补丁的回归验收裁定结果（SIM 账本）。"""

    APPLIED = "APPLIED"                # 回归全过并已合入生产软资产
    PENDING_REVIEW = "PENDING_REVIEW"  # 回归全过，等待研发人工一键确认
    ROLLED_BACK = "ROLLED_BACK"        # 触发旧题退化或安全不达标，自动回滚
