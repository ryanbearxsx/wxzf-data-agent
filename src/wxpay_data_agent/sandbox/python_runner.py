"""Isolated Python Sandbox Runners for attribution computation.

- DockerSandboxRunner (default in prod: SANDBOX_MODE=docker): fails closed if Docker
  daemon/CLI is unavailable; NEVER falls back silently to host execution.
- SubprocessSandboxRunner (explicit dev/CI mode: SANDBOX_MODE=subprocess): enforces
  AST module/call whitelist + scrubbed env + empty isolated cwd + hard timeout kill.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from wxpay_data_agent.config import get_settings
from wxpay_data_agent.schemas.common import MetricType
from wxpay_data_agent.schemas.tools import (
    DimensionDriver,
    RunAttributionSandboxInput,
    RunAttributionSandboxOutput,
)

_FORBIDDEN_IMPORTS = {
    "socket",
    "urllib",
    "requests",
    "httpx",
    "http",
    "subprocess",
    "shutil",
    "ctypes",
    "multiprocessing",
    "pty",
    "webbrowser",
    "ftplib",
    "smtplib",
}

_FORBIDDEN_CALLS = {"eval", "exec", "__import__", "compile", "system", "popen"}


class SandboxUnavailableError(RuntimeError):
    """Raised when production Docker sandbox is required but unavailable (fail-closed)."""


class UnsafeScriptError(ValueError):
    """Raised when AST static scan detects forbidden operations in sandbox script."""


def validate_python_ast_safe(source: str) -> None:
    """Static AST security scan blocking network, shell, dynamic eval, and file writes."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg in _FORBIDDEN_IMPORTS:
                    raise UnsafeScriptError(f"Forbidden import blocked: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root_pkg = (node.module or "").split(".")[0]
            if root_pkg in _FORBIDDEN_IMPORTS:
                raise UnsafeScriptError(f"Forbidden import-from blocked: {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in _FORBIDDEN_CALLS:
                    raise UnsafeScriptError(f"Forbidden builtin call: {node.func.id}")
                if node.func.id == "open":
                    # Block open(..., 'w'/'a'/'x'/'+') file writes in subprocess mode
                    mode = ""
                    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                        mode = str(node.args[1].value)
                    for kw in node.keywords:
                        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                            mode = str(kw.value.value)
                    if any(ch in mode for ch in ("w", "a", "x", "+")):
                        raise UnsafeScriptError(
                            f"Forbidden file write open(..., mode='{mode}')"
                        )
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in _FORBIDDEN_CALLS:
                    raise UnsafeScriptError(
                        f"Forbidden method call: {node.func.attr}"
                    )


class AttributionSandboxRunner(ABC):
    """Common interface for Docker and restricted-subprocess attribution runners."""

    @abstractmethod
    def run(
        self,
        req: RunAttributionSandboxInput,
        parquet_path: Path,
        timeout_seconds: float = 12.0,
    ) -> RunAttributionSandboxOutput:
        """Execute deterministic attribution over parquet_path and return structured output."""


def _build_payload(req: RunAttributionSandboxInput, parquet_path: Path) -> dict[str, Any]:
    if req.metric_type == MetricType.ADDITIVE and not req.value_col:
        raise ValueError("value_col is required when metric_type='additive'")
    if req.metric_type == MetricType.RATIO and (
        not req.numerator_col or not req.denominator_col
    ):
        raise ValueError(
            "numerator_col and denominator_col are required when metric_type='ratio'"
        )
    return {
        "parquet_path": str(parquet_path),
        "metric_type": req.metric_type.value,
        "dim_cols": req.dim_cols,
        "base_period": req.base_period,
        "target_period": req.target_period,
        "value_col": req.value_col,
        "numerator_col": req.numerator_col,
        "denominator_col": req.denominator_col,
    }


def _parse_worker_output(
    stdout_text: str, metric_type: MetricType, sandbox_mode: str
) -> RunAttributionSandboxOutput:
    data = json.loads(stdout_text.strip())
    drivers = [DimensionDriver(**d) for d in data.get("top_drivers", [])]
    return RunAttributionSandboxOutput(
        status=data.get("status", "OK"),
        metric_type=MetricType(data.get("metric_type", metric_type.value)),
        total_delta=float(data.get("total_delta", 0.0)),
        top_drivers=drivers,
        mix_shift_delta=data.get("mix_shift_delta"),
        sandbox_mode_used=sandbox_mode,
        error_message=data.get("error_message"),
    )


class DockerSandboxRunner(AttributionSandboxRunner):
    """Hardened Docker ephemeral container runner (fail-closed, zero host fallback)."""

    def __init__(self, image: str | None = None) -> None:
        self.image = image or get_settings().docker_sandbox_image

    def build_docker_command(self, host_parquet: Path) -> list[str]:
        abs_parquet = str(host_parquet.resolve())
        return [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network=none",
            "--read-only",
            "--memory=256m",
            "--cpus=0.5",
            "--pids-limit=64",
            "--user=nobody",
            "-v",
            f"{abs_parquet}:/data/input.parquet:ro",
            self.image,
        ]

    def run(
        self,
        req: RunAttributionSandboxInput,
        parquet_path: Path,
        timeout_seconds: float = 12.0,
    ) -> RunAttributionSandboxOutput:
        docker_bin = shutil.which("docker")
        if not docker_bin:
            raise SandboxUnavailableError(
                "SANDBOX_MODE=docker is active, but 'docker' CLI is not installed. "
                "Fail-closed: refusing to execute Python code directly on host."
            )

        payload = _build_payload(req, Path("/data/input.parquet"))
        cmd = self.build_docker_command(parquet_path)
        cmd[0] = docker_bin
        try:
            proc = subprocess.run(
                cmd,
                input=json.dumps(payload, ensure_ascii=False),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            return RunAttributionSandboxOutput(
                status="ERROR",
                metric_type=req.metric_type,
                total_delta=0.0,
                sandbox_mode_used="docker",
                error_message=f"Docker attribution container timed out after {timeout_seconds}s",
            )

        if proc.returncode != 0:
            # Fail closed on daemon/container infrastructure errors vs worker JSON errors
            if proc.stdout.strip().startswith("{"):
                return _parse_worker_output(proc.stdout, req.metric_type, "docker")
            raise SandboxUnavailableError(
                f"Docker sandbox execution failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        return _parse_worker_output(proc.stdout, req.metric_type, "docker")


class SubprocessSandboxRunner(AttributionSandboxRunner):
    """Explicit dev/CI restricted subprocess sandbox (AST-verified + scrubbed env)."""

    def __init__(self, worker_path: Path | None = None) -> None:
        self.worker_path = (
            worker_path
            if worker_path
            else Path(__file__).resolve().with_name("attribution_worker.py")
        )

    def _minimal_env(self) -> dict[str, str]:
        env: dict[str, str] = {"PYTHONIOENCODING": "utf-8"}
        for key in ("PATH", "SYSTEMROOT", "WINDIR", "TMP", "TEMP"):
            if key in os.environ:
                env[key] = os.environ[key]
        return env

    def run(
        self,
        req: RunAttributionSandboxInput,
        parquet_path: Path,
        timeout_seconds: float = 12.0,
    ) -> RunAttributionSandboxOutput:
        worker_src = self.worker_path.read_text(encoding="utf-8")
        validate_python_ast_safe(worker_src)

        payload = _build_payload(req, parquet_path.resolve())
        with tempfile.TemporaryDirectory(prefix="wxpay_sandbox_") as empty_cwd:
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-X", "utf8", str(self.worker_path)],
                    input=json.dumps(payload, ensure_ascii=True),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=empty_cwd,
                    env=self._minimal_env(),
                    timeout=timeout_seconds,
                )
            except subprocess.TimeoutExpired:
                return RunAttributionSandboxOutput(
                    status="ERROR",
                    metric_type=req.metric_type,
                    total_delta=0.0,
                    sandbox_mode_used="subprocess",
                    error_message=f"Subprocess sandbox timed out after {timeout_seconds}s",
                )

        stdout_txt = (proc.stdout or "").strip()
        stderr_txt = (proc.stderr or "").strip()
        if stdout_txt.startswith("{"):
            return _parse_worker_output(stdout_txt, req.metric_type, "subprocess")

        return RunAttributionSandboxOutput(
            status="ERROR",
            metric_type=req.metric_type,
            total_delta=0.0,
            sandbox_mode_used="subprocess",
            error_message=f"Sandbox worker failed (rc={proc.returncode}): {stderr_txt}",
        )


def get_sandbox_runner(mode: str | None = None) -> AttributionSandboxRunner:
    """Factory strictly respecting SANDBOX_MODE without silent host downgrade."""
    effective_mode = (mode or get_settings().sandbox_mode).strip().lower()
    if effective_mode == "docker":
        return DockerSandboxRunner()
    if effective_mode == "subprocess":
        return SubprocessSandboxRunner()
    raise ValueError(
        f"Unsupported SANDBOX_MODE '{effective_mode}'; expected 'docker' or 'subprocess'"
    )
