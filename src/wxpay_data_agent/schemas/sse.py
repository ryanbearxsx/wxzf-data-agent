"""FastAPI SSE（Server-Sent Events）实时流式推送事件的 Pydantic v2 契约。"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SseEventType(str, Enum):
    """前端控制台实时监听的 8 类流式执行阶段事件。"""

    ROUTING = "routing"                      # 入口意图识别结果推送
    TOOL_CALL = "tool_call"                  # Agent 发起某次工具调用
    GUARD_DECISION = "guard_decision"        # SQL 护栏审计决策（放行/脱敏改写/拦截）
    APPROVAL_REQUIRED = "approval_required"  # 触发高开销门禁，原地弹出人工审批卡片
    SUBAGENT_PROGRESS = "subagent_progress"  # I3 并行只读子代理各分支进度
    SELF_CORRECT = "self_correct"            # SQL 报错/常识反常触发结构化自纠错
    FINAL_ANSWER = "final_answer"            # 最终业务结论 + SQL 与血缘证据链交付
    ERROR = "error"                          # 异常终止或降级告警


class SseEvent(BaseModel):
    """单条 SSE 推送消息体。"""

    event: SseEventType                                  # 事件类型枚举
    run_id: str                                          # 关联会话运行 ID
    step_index: int = 0                                  # 当前步骤编号
    payload: dict[str, Any] = Field(default_factory=dict)  # 前端渲染所需的具体业务载荷
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))  # 事件时间戳

    def to_sse_wire(self) -> str:
        """序列化为浏览器 EventSource 可直接解析的标准 SSE 文本协议格式。"""
        return f"event: {self.event.value}\ndata: {self.model_dump_json()}\n\n"
