"""Core domain enums shared across the entire wxpay-data-agent system."""

from __future__ import annotations

from enum import Enum


class UserRole(str, Enum):
    """Two internal RBAC personas for WeChat Pay Data Platform."""

    ANALYST = "analyst"    # Business ops / PM / analyst: dws_/ads_/dim_ only
    ENGINEER = "engineer"  # Data R&D / risk / channel on-call: dwd_ allowed with dt partition


class IntentType(str, Enum):
    """Five mutually exclusive Level-1 query intents."""

    I1_STANDARD_QUERY = "I1"
    I2_METRIC_AUDIT = "I2"
    I3_ROOT_CAUSE_ANALYSIS = "I3"
    I4_HIGH_RISK_OR_EXPORT = "I4"
    I5_OUT_OF_SCOPE = "I5"


class TableLayer(str, Enum):
    """Data warehouse stratification layers."""

    DWD = "dwd"  # Atomic detail parent tables
    DWS = "dws"  # Summary wide / mother tables
    ADS = "ads"  # Application mart child tables
    DIM = "dim"  # Dimension tables


class RunStatus(str, Enum):
    """Lifecycle states of an AgentRun."""

    INIT = "INIT"
    ROUTED = "ROUTED"
    RUNNING = "RUNNING"
    SUSPENDED_HITL = "SUSPENDED_HITL"
    RESUMED = "RESUMED"
    COMPLETED = "COMPLETED"
    DEGRADED = "DEGRADED"
    REJECTED = "REJECTED"


class ApprovalStatus(str, Enum):
    """HITL approval ticket state machine."""

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class SqlExecutionStatus(str, Enum):
    """Deterministic outcomes of run_controlled_sql."""

    OK = "OK"
    NEED_APPROVAL = "NEED_APPROVAL"
    BLOCKED = "BLOCKED"
    ERROR = "ERROR"


class GuardAction(str, Enum):
    """Audit verdict recorded by sqlglot AST / EXPLAIN guardrails."""

    ALLOW = "ALLOW"
    REWRITTEN_MASK = "REWRITTEN_MASK"
    REWRITTEN_LIMIT = "REWRITTEN_LIMIT"
    NEED_APPROVAL = "NEED_APPROVAL"
    BLOCKED_WRITE = "BLOCKED_WRITE"
    BLOCKED_RBAC = "BLOCKED_RBAC"
    BLOCKED_PARTITION = "BLOCKED_PARTITION"
    BLOCKED_SELECT_STAR_PII = "BLOCKED_SELECT_STAR_PII"
    BLOCKED_MULTI_STATEMENT = "BLOCKED_MULTI_STATEMENT"


class MemoryScope(str, Enum):
    """Self-built three-tier memory scopes."""

    WORKING = "working"
    USER = "user"
    EPISODIC = "episodic"


class DivergenceCategory(str, Enum):
    """Five mutually exclusive root-cause categories in the divergence ledger."""

    INTENT_ROUTING_ERROR = "intent_routing_error"
    SEMANTIC_METRIC_GAP = "semantic_metric_gap"
    SQL_LOGIC_ERROR = "sql_logic_error"
    GUARDRAIL_MISTAKE = "guardrail_mistake"
    ATTRIBUTION_MISSING_DIM = "attribution_missing_dim"


class MetricType(str, Enum):
    """Determines whether Adtributor or Leave-One-Out ratio decomposition is used."""

    ADDITIVE = "additive"
    RATIO = "ratio"


class SimDecision(str, Enum):
    """Final governance verdict of an offline RSI patch candidate."""

    APPLIED = "APPLIED"
    PENDING_REVIEW = "PENDING_REVIEW"
    ROLLED_BACK = "ROLLED_BACK"
