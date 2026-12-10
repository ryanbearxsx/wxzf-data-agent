"""标准 MCP Server（JSON-RPC 2.0 over stdio），同源复用 ToolExecutor 全部安全护栏。

严禁暴露裸 DuckDB 查数入口或派生子代理工具，仅开放 6 个受控外部原子工具。
运行方式：
    python -m wxpay_data_agent.mcp_server --role analyst --user-id mcp_demo
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from typing import Any

from wxpay_data_agent.config import Settings, get_settings
from wxpay_data_agent.schemas.common import UserRole
from wxpay_data_agent.tools.registry import (
    ToolExecutionContext,
    ToolExecutor,
    get_openai_tool_schemas,
)

MCP_ALLOWED_TOOLS: tuple[str, ...] = (
    "search_catalog",
    "inspect_table_and_lineage",
    "load_skill",
    "recall_memory",
    "query_semantic_metric",
    "run_controlled_sql",
    "run_attribution_sandbox",
)


def _jsonrpc_ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_err(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "message": message},
    }


class WxPayMcpServer:
    """同源复用 ToolExecutor 的标准 MCP JSON-RPC 2.0 服务端。"""

    def __init__(
        self,
        executor: ToolExecutor | None = None,
        settings: Settings | None = None,
        default_user_id: str = "mcp_client",
        default_role: UserRole = UserRole.ANALYST,
    ) -> None:
        self.settings = settings or get_settings()
        self.executor = executor or ToolExecutor(settings=self.settings)
        self.default_user_id = default_user_id
        self.default_role = default_role

    def list_tools(self) -> list[dict[str, Any]]:
        """生成标准 MCP tools/list 结构，仅包含 6 个白名单外部受控工具。"""
        raw_schemas = get_openai_tool_schemas(intent=None, is_subagent=False)
        tools: list[dict[str, Any]] = []
        for entry in raw_schemas:
            fn = entry["function"]
            name = str(fn["name"])
            if name not in MCP_ALLOWED_TOOLS:
                continue
            tools.append(
                {
                    "name": name,
                    "description": fn["description"],
                    "inputSchema": fn["parameters"],
                }
            )
        return tools

    async def handle_message(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """处理单条 MCP JSON-RPC 2.0 请求消息（notification 返回 None）。"""
        req_id = payload.get("id")
        method = str(payload.get("method") or "")
        params = payload.get("params") or {}

        if method == "notifications/initialized" or req_id is None:
            return None

        if method == "initialize":
            return _jsonrpc_ok(
                req_id,
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "wxpay-data-agent-mcp",
                        "version": "0.1.0",
                    },
                },
            )

        if method == "ping":
            return _jsonrpc_ok(req_id, {})

        if method == "tools/list":
            return _jsonrpc_ok(req_id, {"tools": self.list_tools()})

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            arguments = dict(params.get("arguments") or {})
            if tool_name not in MCP_ALLOWED_TOOLS:
                return _jsonrpc_err(
                    req_id,
                    -32601,
                    f"Tool '{tool_name}' is not exposed via MCP (allowed: {list(MCP_ALLOWED_TOOLS)}).",
                )

            ctx = ToolExecutionContext(
                run_id=f"run_mcp_{uuid.uuid4().hex[:10]}",
                session_id="mcp_stdio_session",
                user_id=self.default_user_id,
                user_role=self.default_role,
                step_index=1,
            )
            try:
                out = await self.executor.dispatch(tool_name, arguments, ctx)
                is_err = out.get("status") in ("BLOCKED", "ERROR")
                return _jsonrpc_ok(
                    req_id,
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(out, ensure_ascii=False),
                            }
                        ],
                        "structuredContent": out,
                        "isError": is_err,
                    },
                )
            except Exception as exc:
                return _jsonrpc_ok(
                    req_id,
                    {
                        "content": [{"type": "text", "text": str(exc)}],
                        "isError": True,
                    },
                )

        return _jsonrpc_err(req_id, -32601, f"Unsupported MCP method: '{method}'")

    async def serve_stdio(self) -> None:
        """循环读取 stdin 的每行 JSON-RPC 消息并写出到 stdout。"""
        loop = asyncio.get_running_loop()
        while True:
            raw_line = await loop.run_in_executor(None, sys.stdin.readline)
            if not raw_line:
                break
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
                resp = await self.handle_message(msg)
            except json.JSONDecodeError as exc:
                resp = _jsonrpc_err(None, -32700, f"Parse error: {exc}")
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="wxpay-data-agent MCP Server (stdio)")
    parser.add_argument(
        "--role",
        type=str,
        default="analyst",
        choices=[r.value for r in UserRole],
        help="Bound RBAC role for this MCP session",
    )
    parser.add_argument("--user-id", type=str, default="mcp_operator")
    args = parser.parse_args()

    srv = WxPayMcpServer(
        default_user_id=args.user_id,
        default_role=UserRole(args.role),
    )
    asyncio.run(srv.serve_stdio())


if __name__ == "__main__":
    main()
