"""I3 多步归因并行只读 Sub-Agent 调度器（深度=1、上下文隔离、单分支超时优雅降级）。"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable

from wxpay_data_agent.config import Settings
from wxpay_data_agent.llm.client import LLMGateway
from wxpay_data_agent.schemas.sse import SseEvent, SseEventType
from wxpay_data_agent.schemas.tools import (
    SpawnParallelSubagentsInput,
    SpawnParallelSubagentsOutput,
    SubagentBranchBrief,
    SubTaskHypothesis,
)
from wxpay_data_agent.tools.registry import (
    ToolExecutionContext,
    ToolExecutor,
    get_openai_tool_schemas,
)


def _to_assistant_msg(content: str | None, tool_calls: list[Any]) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
    if tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                },
            }
            for tc in tool_calls
        ]
    return msg


class SubagentRunner:
    """运行最多 3 路浅层（depth=1）并行只读排障子代理，只向上汇总精简证据简报。"""

    def __init__(
        self,
        executor: ToolExecutor,
        llm_gateway: LLMGateway,
        settings: Settings | None = None,
    ) -> None:
        self.executor = executor
        self.llm_gateway = llm_gateway
        self.settings = settings or executor.settings

    async def run_parallel(
        self,
        inp: SpawnParallelSubagentsInput,
        parent_ctx: ToolExecutionContext,
        on_progress: Callable[[SseEvent], None] | None = None,
    ) -> SpawnParallelSubagentsOutput:
        if parent_ctx.is_subagent:
            raise PermissionError(
                "Depth limit = 1 violated: nested Sub-Agent spawning is prohibited."
            )

        branches = await asyncio.gather(
            *[
                self._run_branch_with_timeout(hyp, parent_ctx, on_progress)
                for hyp in inp.hypotheses
            ]
        )
        partial_degraded = any(b.status != "OK" for b in branches)
        return SpawnParallelSubagentsOutput(
            branches=list(branches),
            partial_degraded=partial_degraded,
        )

    async def _run_branch_with_timeout(
        self,
        hyp: SubTaskHypothesis,
        parent_ctx: ToolExecutionContext,
        on_progress: Callable[[SseEvent], None] | None,
    ) -> SubagentBranchBrief:
        if on_progress is not None:
            on_progress(
                SseEvent(
                    event=SseEventType.SUBAGENT_PROGRESS,
                    run_id=parent_ctx.run_id,
                    step_index=parent_ctx.step_index,
                    payload={
                        "branch_id": hyp.branch_id,
                        "status": "STARTED",
                        "hypothesis": hyp.hypothesis,
                    },
                )
            )

        # 每个分支独占隔离上下文，不继承主控冗长历史
        child_ctx = ToolExecutionContext(
            run_id=parent_ctx.run_id,
            session_id=parent_ctx.session_id,
            user_id=parent_ctx.user_id,
            user_role=parent_ctx.user_role,
            intent=parent_ctx.intent,
            step_index=parent_ctx.step_index,
            is_subagent=True,
        )
        executed_sqls: list[str] = []
        lineage_tables: list[str] = []
        collected_summaries: list[str] = []

        async def _branch_coro() -> SubagentBranchBrief:
            tools = get_openai_tool_schemas(
                intent=parent_ctx.intent, is_subagent=True
            )
            messages: list[dict[str, Any]] = [
                {
                    "role": "system",
                    "content": (
                        "你是微信支付数据中台的只读并行排障 Sub-Agent（深度=1）。"
                        "你只负责围绕当前单一假设做快速查数取证：先 inspect 表字段或直接执行合规 SQL，"
                        "不得派生子代理或直接下全局定论；最多 3 步内返回简练事实与 SQL 证据。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"分支编号: {hyp.branch_id}\n"
                        f"排查假设: {hyp.hypothesis}\n"
                        f"建议检查表: {hyp.target_tables or '自主检索'}\n"
                        f"建议下钻维度: {hyp.suggested_dimensions or '按业务判断'}\n"
                        f"用户角色: {parent_ctx.user_role.value}"
                    ),
                },
            ]

            for sub_step in range(self.settings.max_steps_subagent):
                child_ctx.step_index = sub_step + 1
                resp = await self.llm_gateway.chat(
                    messages=messages,
                    tier="fast",
                    tools=tools,
                    temperature=0.0,
                    timeout_seconds=min(6.0, self.settings.timeout_subagent_seconds),
                    run_id=parent_ctx.run_id,
                    step_index=parent_ctx.step_index,
                )
                if not resp.tool_calls:
                    summary = (resp.content or "").strip() or (
                        "; ".join(collected_summaries)
                        if collected_summaries
                        else "已完成假设核查。"
                    )
                    return SubagentBranchBrief(
                        branch_id=hyp.branch_id,
                        status="OK",
                        summary=summary[:400],
                        handle_ids=list(child_ctx.active_handles),
                        executed_sqls=list(dict.fromkeys(executed_sqls)),
                        lineage_tables=list(dict.fromkeys(lineage_tables)),
                    )

                messages.append(_to_assistant_msg(resp.content, resp.tool_calls))
                for tc in resp.tool_calls:
                    try:
                        out_dict = await self.executor.dispatch(
                            tc.name, tc.arguments, child_ctx
                        )
                    except Exception as exc:
                        out_dict = {"status": "ERROR", "error_message": str(exc)}

                    if tc.name == "run_controlled_sql":
                        if out_dict.get("rewritten_sql") and out_dict.get("status") == "OK":
                            executed_sqls.append(str(out_dict["rewritten_sql"]))
                        for tbl in out_dict.get("lineage_tables", []):
                            lineage_tables.append(str(tbl))
                        if out_dict.get("status") == "OK":
                            collected_summaries.append(
                                f"SQL 命中 {out_dict.get('row_count', 0)} 行，句柄={out_dict.get('handle_id')}"
                            )
                        elif out_dict.get("status") in ("BLOCKED", "ERROR", "NEED_APPROVAL"):
                            collected_summaries.append(
                                f"SQL {out_dict.get('status')}: {out_dict.get('error_message', '')[:100]}"
                            )

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": json.dumps(out_dict, ensure_ascii=False),
                        }
                    )

            # 子代理耗尽 3 步预算：收敛现有证据简报
            fallback_summary = (
                "; ".join(collected_summaries)
                if collected_summaries
                else f"分支 {hyp.branch_id} 达到最大子步数限制，已收敛现有证据。"
            )
            return SubagentBranchBrief(
                branch_id=hyp.branch_id,
                status="OK" if child_ctx.active_handles else "ERROR",
                summary=fallback_summary[:400],
                handle_ids=list(child_ctx.active_handles),
                executed_sqls=list(dict.fromkeys(executed_sqls)),
                lineage_tables=list(dict.fromkeys(lineage_tables)),
            )

        try:
            brief = await asyncio.wait_for(
                _branch_coro(),
                timeout=self.settings.timeout_subagent_seconds,
            )
        except asyncio.TimeoutError:
            brief = SubagentBranchBrief(
                branch_id=hyp.branch_id,
                status="TIMEOUT_DEGRADED",
                summary=(
                    f"分支 {hyp.branch_id} 超时（>{self.settings.timeout_subagent_seconds}s）已降级；"
                    + (
                        f"已回收局部证据: {'; '.join(collected_summaries)}"
                        if collected_summaries
                        else "暂无完整句柄产出。"
                    )
                )[:400],
                handle_ids=list(child_ctx.active_handles),
                executed_sqls=list(dict.fromkeys(executed_sqls)),
                lineage_tables=list(dict.fromkeys(lineage_tables)),
            )
        except Exception as exc:
            brief = SubagentBranchBrief(
                branch_id=hyp.branch_id,
                status="ERROR",
                summary=f"分支 {hyp.branch_id} 执行异常：{exc}"[:400],
                handle_ids=list(child_ctx.active_handles),
                executed_sqls=list(dict.fromkeys(executed_sqls)),
                lineage_tables=list(dict.fromkeys(lineage_tables)),
            )

        if on_progress is not None:
            on_progress(
                SseEvent(
                    event=SseEventType.SUBAGENT_PROGRESS,
                    run_id=parent_ctx.run_id,
                    step_index=parent_ctx.step_index,
                    payload=brief.model_dump(mode="json"),
                )
            )
        return brief
