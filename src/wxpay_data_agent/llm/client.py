"""OpenAI-compatible Fast/Strong Dual-Model Async Gateway with Retry & Record/Replay."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, Literal

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI
from pydantic import BaseModel, Field

from wxpay_data_agent.config import Settings, get_settings
from wxpay_data_agent.llm.recorder import ReplayRecorder
from wxpay_data_agent.schemas.runtime import TraceSpan
from wxpay_data_agent.storage.sqlite_store import SqliteStateStore


class ToolCallRequest(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    model: str
    tier: Literal["fast", "strong"]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    from_replay: bool = False
    fallback_used: bool = False


def _is_retryable_exc(exc: Exception) -> bool:
    if isinstance(exc, (asyncio.TimeoutError, APITimeoutError, APIConnectionError)):
        return True
    if isinstance(exc, APIStatusError):
        status = getattr(exc, "status_code", None)
        return status is not None and (status == 429 or status >= 500)
    return False


class LLMGateway:
    """Unified async LLM gateway supporting fast/strong routing, retries, & zero-token replay."""

    def __init__(
        self,
        settings: Settings | None = None,
        recorder: ReplayRecorder | None = None,
        store: SqliteStateStore | None = None,
        client: Any | None = None,
        max_retries: int = 2,
    ) -> None:
        self.settings = settings or get_settings()
        self.recorder = recorder or ReplayRecorder(self.settings.resolved_replay_dir)
        self.store = store
        self._client = client
        self.max_retries = max_retries

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            api_key = self.settings.openai_api_key or "EMPTY_LOCAL_KEY"
            self._client = AsyncOpenAI(
                base_url=self.settings.openai_base_url,
                api_key=api_key,
            )
        return self._client

    def resolve_model(self, tier: Literal["fast", "strong"]) -> str:
        return self.settings.fast_model if tier == "fast" else self.settings.strong_model

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tier: Literal["fast", "strong"] = "strong",
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
        timeout_seconds: float = 15.0,
        run_id: str | None = None,
        step_index: int = 0,
    ) -> LLMResponse:
        model = self.resolve_model(tier)
        mode = self.settings.llm_mode.strip().lower()
        req_hash = self.recorder.compute_request_hash(
            model=model,
            messages=messages,
            tools=tools,
            temperature=temperature,
            response_format=response_format,
        )

        t0 = time.perf_counter()
        if mode == "replay":
            raw_resp = self.recorder.load_fixture(req_hash)
            resp = self._build_response(
                raw_resp,
                model=model,
                tier=tier,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                from_replay=True,
            )
            self._record_trace(run_id, step_index, resp)
            return resp

        if mode not in ("live", "record"):
            raise ValueError(f"Unsupported LLM_MODE '{mode}'; expected live|record|replay")

        used_model = model
        fallback_used = False
        try:
            raw_resp = await self._call_with_retry(
                model=model,
                messages=messages,
                tools=tools,
                temperature=temperature,
                response_format=response_format,
                timeout_seconds=timeout_seconds,
            )
        except Exception as exc:
            fallback_model = self.resolve_model("strong")
            if (
                _is_retryable_exc(exc)
                and tier == "fast"
                and fallback_model != model
            ):
                raw_resp = await self._call_with_retry(
                    model=fallback_model,
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    response_format=response_format,
                    timeout_seconds=timeout_seconds,
                )
                used_model = fallback_model
                fallback_used = True
            else:
                raise

        if mode == "record":
            self.recorder.save_fixture(
                req_hash=req_hash,
                request_preview={"model": used_model, "messages": messages, "tools": tools},
                response_data=raw_resp,
            )

        resp = self._build_response(
            raw_resp,
            model=used_model,
            tier=tier,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            from_replay=False,
            fallback_used=fallback_used,
        )
        self._record_trace(run_id, step_index, resp, primary_model=model)
        return resp

    async def _call_with_retry(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        temperature: float,
        response_format: dict[str, Any] | None,
        timeout_seconds: float,
    ) -> dict[str, Any]:
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "timeout": timeout_seconds,
        }
        if tools:
            kwargs["tools"] = tools
        if response_format:
            kwargs["response_format"] = response_format

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                completion = await asyncio.wait_for(
                    client.chat.completions.create(**kwargs),
                    timeout=timeout_seconds + 2.0,
                )
                return self._serialize_openai_completion(completion)
            except (asyncio.TimeoutError, APITimeoutError, APIConnectionError, APIStatusError) as exc:
                status = getattr(exc, "status_code", None)
                is_retryable = isinstance(
                    exc, (asyncio.TimeoutError, APITimeoutError, APIConnectionError)
                ) or (status is not None and (status == 429 or status >= 500))
                last_exc = exc
                if not is_retryable or attempt >= self.max_retries:
                    raise
                await asyncio.sleep(0.25 * (2**attempt))
        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _serialize_openai_completion(completion: Any) -> dict[str, Any]:
        choice = completion.choices[0]
        msg = choice.message
        tcalls: list[dict[str, Any]] = []
        for tc in getattr(msg, "tool_calls", None) or []:
            raw_args = tc.function.arguments
            try:
                parsed_args = (
                    json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                )
            except json.JSONDecodeError:
                parsed_args = {"_raw_arguments": str(raw_args)}
            tcalls.append(
                {
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": parsed_args,
                }
            )
        usage = getattr(completion, "usage", None)
        return {
            "content": getattr(msg, "content", None),
            "tool_calls": tcalls,
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        }

    @staticmethod
    def _build_response(
        raw: dict[str, Any],
        model: str,
        tier: Literal["fast", "strong"],
        latency_ms: float,
        from_replay: bool,
        fallback_used: bool = False,
    ) -> LLMResponse:
        calls = [ToolCallRequest(**tc) for tc in raw.get("tool_calls", [])]
        return LLMResponse(
            content=raw.get("content"),
            tool_calls=calls,
            model=model,
            tier=tier,
            prompt_tokens=int(raw.get("prompt_tokens", 0)),
            completion_tokens=int(raw.get("completion_tokens", 0)),
            latency_ms=latency_ms,
            from_replay=from_replay,
            fallback_used=fallback_used,
        )

    def _record_trace(
        self,
        run_id: str | None,
        step_index: int,
        resp: LLMResponse,
        primary_model: str | None = None,
    ) -> None:
        if self.store is None or not run_id:
            return
        self.store.append_trace(
            TraceSpan(
                span_id=f"sp_{uuid.uuid4().hex[:12]}",
                run_id=run_id,
                step_index=step_index,
                component="llm",
                latency_ms=resp.latency_ms,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                metadata={
                    "model": resp.model,
                    "primary_model": primary_model or resp.model,
                    "tier": resp.tier,
                    "from_replay": resp.from_replay,
                    "fallback_used": resp.fallback_used,
                    "tool_call_count": len(resp.tool_calls),
                },
            )
        )
