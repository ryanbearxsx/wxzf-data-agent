"""FastAPI 身份鉴权、角色防越权校验与并发限流器。"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncIterator

from fastapi import HTTPException, Request, status

from wxpay_data_agent.config import Settings
from wxpay_data_agent.schemas.common import UserRole


def compute_role_token(user_id: str, role: UserRole, secret: str) -> str:
    """计算基于 HMAC-SHA256 的用户角色签名令牌。"""
    payload = f"{user_id}:{role.value}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class AuthenticatedIdentity:
    user_id: str
    user_role: UserRole
    auth_mode: str


def resolve_request_identity(
    request: Request,
    settings: Settings,
    *,
    body_user_id: str | None = None,
    body_user_role: UserRole | None = None,
) -> AuthenticatedIdentity:
    """解析并校验请求身份与角色声明，严禁开启鉴权时客户端任意伪造高权限角色。"""
    hdr_uid = (request.headers.get("X-User-Id") or "").strip()
    hdr_role_raw = (request.headers.get("X-User-Role") or "").strip()
    hdr_token = (request.headers.get("X-Auth-Token") or "").strip()

    user_id = hdr_uid or (body_user_id or "u_demo_analyst").strip()
    if hdr_role_raw:
        try:
            resolved_role = UserRole(hdr_role_raw)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid X-User-Role header: '{hdr_role_raw}'",
            ) from exc
        if body_user_role is not None and body_user_role != resolved_role:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Role mismatch between X-User-Role header and request body.",
            )
    else:
        resolved_role = body_user_role or UserRole.ANALYST

    if settings.api_auth_required:
        if not hdr_token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing X-Auth-Token header while API_AUTH_REQUIRED is enabled.",
            )
        expected = compute_role_token(user_id, resolved_role, settings.api_shared_secret)
        if not hmac.compare_digest(hdr_token, expected):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Invalid auth token for user '{user_id}' role '{resolved_role.value}'.",
            )
        return AuthenticatedIdentity(
            user_id=user_id, user_role=resolved_role, auth_mode="hmac_verified"
        )

    return AuthenticatedIdentity(
        user_id=user_id, user_role=resolved_role, auth_mode="local_demo"
    )


class RunConcurrencyLimiter:
    """进程内并发限流与同一 run_id 重复提交防护。"""

    def __init__(self, max_concurrent: int = 8) -> None:
        self._semaphore = asyncio.Semaphore(max(1, max_concurrent))
        self._inflight_runs: set[str] = set()
        self._lock = asyncio.Lock()

    @asynccontextmanager
    async def guard(self, run_id: str) -> AsyncIterator[None]:
        async with self._lock:
            if run_id in self._inflight_runs:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Run '{run_id}' is already executing concurrently.",
                )
            self._inflight_runs.add(run_id)

        try:
            await self._semaphore.acquire()
            try:
                yield
            finally:
                self._semaphore.release()
        finally:
            async with self._lock:
                self._inflight_runs.discard(run_id)
