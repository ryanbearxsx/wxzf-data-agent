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
    cached_prompt_tokens: int = 0
    logprobs_content: list[dict[str, Any]] = Field(default_factory=list)
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    latency_ms: float = 0.0
    from_replay: bool = False
    fallback_used: bool = False


def _extract_choice_logprobs(choice: Any) -> list[dict[str, Any]]:
    """Extract token/logprob pairs from an OpenAI-compatible choice or stream choice."""
    lp_obj = choice.get("logprobs") if isinstance(choice, dict) else getattr(choice, "logprobs", None)
    if lp_obj is None:
        return []
    content = lp_obj.get("content") if isinstance(lp_obj, dict) else getattr(lp_obj, "content", None)
    if not content:
        return []
    out: list[dict[str, Any]] = []
    for item in content:
        tok = item.get("token") if isinstance(item, dict) else getattr(item, "token", None)
        lp = item.get("logprob") if isinstance(item, dict) else getattr(item, "logprob", None)
        if tok is not None and lp is not None:
            try:
                out.append({"token": str(tok), "logprob": float(lp)})
            except (TypeError, ValueError):
                continue
    return out


def _extract_cached_prompt_tokens(usage: Any) -> int:
    """Extract cached prefix token count from OpenAI/Qwen or DeepSeek usage payloads."""
    if usage is None:
        return 0
    raw_hit = (
        usage.get("prompt_cache_hit_tokens")
        if isinstance(usage, dict)
        else getattr(usage, "prompt_cache_hit_tokens", None)
    )
    if raw_hit is not None:
        try:
            return max(0, int(raw_hit))
        except (TypeError, ValueError):
            pass
    details = (
        usage.get("prompt_tokens_details")
        if isinstance(usage, dict)
        else getattr(usage, "prompt_tokens_details", None)
    )
    if details is not None:
        cached = (
            details.get("cached_tokens")
            if isinstance(details, dict)
            else getattr(details, "cached_tokens", None)
        )
        if cached is not None:
            try:
                return max(0, int(cached))
            except (TypeError, ValueError):
                pass
    return 0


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
        logprobs: bool = False,
        top_logprobs: int | None = None,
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
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            resp = self._build_response(
                raw_resp,
                model=model,
                tier=tier,
                latency_ms=elapsed_ms,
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
                logprobs=logprobs,
                top_logprobs=top_logprobs,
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
                    logprobs=logprobs,
                    top_logprobs=top_logprobs,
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
        logprobs: bool = False,
        top_logprobs: int | None = None,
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
        if logprobs:
            kwargs["logprobs"] = True
            if top_logprobs is not None:
                kwargs["top_logprobs"] = top_logprobs

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return await asyncio.wait_for(
                    self._invoke_once(client, kwargs),
                    timeout=timeout_seconds + 2.0,
                )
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

    async def _invoke_once(self, client: Any, base_kwargs: dict[str, Any]) -> dict[str, Any]:
        use_stream = bool(self.settings.llm_stream_telemetry)
        req_base = dict(base_kwargs)
        for _ in range(2):
            if use_stream:
                stream_kwargs = {
                    **req_base,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                t_req = time.perf_counter()
                try:
                    res = await client.chat.completions.create(**stream_kwargs)
                except APIStatusError as exc:
                    status = getattr(exc, "status_code", None)
                    err_low = str(exc).lower()
                    if (
                        status in (400, 422)
                        and "logprob" in err_low
                        and ("logprobs" in req_base or "top_logprobs" in req_base)
                    ):
                        req_base.pop("logprobs", None)
                        req_base.pop("top_logprobs", None)
                        continue
                    # Fallback once cleanly if a third-party gateway rejects stream_options/stream
                    if status == 400 and "stream" in err_low:
                        t_req = time.perf_counter()
                        try:
                            plain_res = await client.chat.completions.create(**req_base)
                        except APIStatusError as exc2:
                            if (
                                getattr(exc2, "status_code", None) in (400, 422)
                                and "logprob" in str(exc2).lower()
                                and ("logprobs" in req_base or "top_logprobs" in req_base)
                            ):
                                req_base.pop("logprobs", None)
                                req_base.pop("top_logprobs", None)
                                plain_res = await client.chat.completions.create(**req_base)
                            else:
                                raise
                        elapsed_ms = round((time.perf_counter() - t_req) * 1000.0, 2)
                        data = self._serialize_openai_completion(plain_res)
                        data.setdefault("ttft_ms", elapsed_ms)
                        return data
                    raise

                if hasattr(res, "__aiter__"):
                    return await self._consume_stream_completion(res, t_req=t_req)
                elapsed_ms = round((time.perf_counter() - t_req) * 1000.0, 2)
                data = self._serialize_openai_completion(res)
                data.setdefault("ttft_ms", elapsed_ms)
                return data

            t_req = time.perf_counter()
            try:
                completion = await client.chat.completions.create(**req_base)
            except APIStatusError as exc:
                status = getattr(exc, "status_code", None)
                if (
                    status in (400, 422)
                    and "logprob" in str(exc).lower()
                    and ("logprobs" in req_base or "top_logprobs" in req_base)
                ):
                    req_base.pop("logprobs", None)
                    req_base.pop("top_logprobs", None)
                    continue
                raise
            elapsed_ms = round((time.perf_counter() - t_req) * 1000.0, 2)
            if hasattr(completion, "__aiter__"):
                return await self._consume_stream_completion(completion, t_req=t_req)
            data = self._serialize_openai_completion(completion)
            data.setdefault("ttft_ms", elapsed_ms)
            return data
        raise RuntimeError("Unexpected retry exit in _invoke_once")

    @staticmethod
    async def _consume_stream_completion(
        stream_obj: Any, *, t_req: float
    ) -> dict[str, Any]:
        content_parts: list[str] = []
        tc_acc: dict[int, dict[str, Any]] = {}
        logprobs_acc: list[dict[str, Any]] = []
        first_token_at: float | None = None
        prompt_tokens = 0
        completion_tokens = 0
        cached_prompt_tokens = 0

        async for chunk in stream_obj:
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                p_tok = getattr(usage, "prompt_tokens", None)
                c_tok = getattr(usage, "completion_tokens", None)
                if p_tok is not None:
                    prompt_tokens = int(p_tok or 0)
                if c_tok is not None:
                    completion_tokens = int(c_tok or 0)
                c_hit = _extract_cached_prompt_tokens(usage)
                if c_hit > 0:
                    cached_prompt_tokens = c_hit

            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            logprobs_acc.extend(_extract_choice_logprobs(choices[0]))
            delta = getattr(choices[0], "delta", None)
            if delta is None:
                continue

            d_content = getattr(delta, "content", None)
            d_reasoning = getattr(delta, "reasoning_content", None)
            d_tcalls = getattr(delta, "tool_calls", None) or []

            if first_token_at is None and (
                (isinstance(d_content, str) and d_content != "")
                or (isinstance(d_reasoning, str) and d_reasoning != "")
                or len(d_tcalls) > 0
            ):
                first_token_at = time.perf_counter()

            if isinstance(d_content, str) and d_content:
                content_parts.append(d_content)

            for tc_delta in d_tcalls:
                idx = int(getattr(tc_delta, "index", 0) or 0)
                slot = tc_acc.setdefault(
                    idx, {"id": None, "name_parts": [], "arg_parts": []}
                )
                tc_id = getattr(tc_delta, "id", None)
                if tc_id:
                    slot["id"] = str(tc_id)
                fn = getattr(tc_delta, "function", None)
                if fn is not None:
                    fn_name = getattr(fn, "name", None)
                    if fn_name:
                        slot["name_parts"].append(str(fn_name))
                    fn_args = getattr(fn, "arguments", None)
                    if fn_args:
                        slot["arg_parts"].append(str(fn_args))

        total_ms = max(0.01, (time.perf_counter() - t_req) * 1000.0)
        ttft_ms = (
            round(max(0.0, (first_token_at - t_req) * 1000.0), 2)
            if first_token_at is not None
            else round(total_ms, 2)
        )
        tpot_ms = (
            round(max(0.0, (total_ms - ttft_ms) / max(1, completion_tokens - 1)), 2)
            if completion_tokens > 1
            else 0.0
        )

        tcalls: list[dict[str, Any]] = []
        for idx in sorted(tc_acc):
            slot = tc_acc[idx]
            name = "".join(slot["name_parts"]).strip()
            raw_args = "".join(slot["arg_parts"])
            try:
                parsed_args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                parsed_args = {"_raw_arguments": raw_args}
            tcalls.append(
                {
                    "id": slot["id"] or f"call_stream_{idx}_{uuid.uuid4().hex[:6]}",
                    "name": name,
                    "arguments": parsed_args,
                }
            )

        content_joined = "".join(content_parts) if content_parts else None
        return {
            "content": content_joined,
            "tool_calls": tcalls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_prompt_tokens": cached_prompt_tokens,
            "logprobs_content": logprobs_acc,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
        }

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
            "cached_prompt_tokens": _extract_cached_prompt_tokens(usage),
            "logprobs_content": _extract_choice_logprobs(choice),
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
        ttft_val = float(raw.get("ttft_ms") or latency_ms)
        tpot_val = float(raw.get("tpot_ms") or 0.0)
        return LLMResponse(
            content=raw.get("content"),
            tool_calls=calls,
            model=model,
            tier=tier,
            prompt_tokens=int(raw.get("prompt_tokens", 0)),
            completion_tokens=int(raw.get("completion_tokens", 0)),
            cached_prompt_tokens=int(raw.get("cached_prompt_tokens", 0)),
            logprobs_content=list(raw.get("logprobs_content") or []),
            ttft_ms=round(ttft_val, 2),
            tpot_ms=round(tpot_val, 2),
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
        cache_hit_rate = (
            round(resp.cached_prompt_tokens / resp.prompt_tokens, 4)
            if resp.prompt_tokens > 0
            else 0.0
        )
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
                    "ttft_ms": resp.ttft_ms,
                    "tpot_ms": resp.tpot_ms,
                    "cached_prompt_tokens": resp.cached_prompt_tokens,
                    "cache_hit_rate": cache_hit_rate,
                },
            )
        )
