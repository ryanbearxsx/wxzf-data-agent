"""集中式运行时配置中心：从环境变量加载所有系统开关、路径与预算参数。"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field

_ENV_LOADED = False


def load_project_dotenv(env_path: Path | None = None) -> None:
    """零依赖幂等读取根目录 .env（不覆盖已显式设置的系统环境变量）。"""
    global _ENV_LOADED
    if _ENV_LOADED and env_path is None:
        return
    target = env_path or (Path(__file__).resolve().parents[2] / ".env")
    if target.is_file():
        for raw_line in target.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.split("#", 1)[0].strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, val)
    if env_path is None:
        _ENV_LOADED = True


load_project_dotenv()


def _env_str(key: str, default: str) -> str:
    return os.getenv(key, default)


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    return int(raw) if raw is not None else default


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    return float(raw) if raw is not None else default


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


class Settings(BaseModel):
    """在 Runtime、Sandbox、API 与 MCP 之间共用的强类型应用配置。"""

    project_root: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2]
    )

    # 大模型网关配置（OpenAI 兼容接口）
    openai_base_url: str = Field(
        default_factory=lambda: _env_str(
            "OPENAI_BASE_URL", "https://api.deepseek.com/v1"
        )
    )
    openai_api_key: str = Field(
        default_factory=lambda: _env_str("OPENAI_API_KEY", "")
    )
    fast_model: str = Field(
        default_factory=lambda: _env_str("FAST_MODEL", "deepseek-chat")
    )
    strong_model: str = Field(
        default_factory=lambda: _env_str("STRONG_MODEL", "deepseek-chat")
    )
    llm_mode: str = Field(default_factory=lambda: _env_str("LLM_MODE", "live"))
    llm_stream_telemetry: bool = Field(
        default_factory=lambda: _env_bool("LLM_STREAM_TELEMETRY", True)
    )

    # 混合语义检索与在线 Query Rewrite 配置（默认关闭以保证离线零依赖 CI）
    embedding_enabled: bool = Field(
        default_factory=lambda: _env_bool("EMBEDDING_ENABLED", False)
    )
    embedding_base_url: str = Field(
        default_factory=lambda: _env_str(
            "EMBEDDING_BASE_URL",
            _env_str("OPENAI_BASE_URL", "https://api.deepseek.com/v1"),
        )
    )
    embedding_api_key: str = Field(
        default_factory=lambda: _env_str(
            "EMBEDDING_API_KEY", _env_str("OPENAI_API_KEY", "")
        )
    )
    embedding_model: str = Field(
        default_factory=lambda: _env_str("EMBEDDING_MODEL", "BAAI/bge-m3")
    )
    embedding_timeout_seconds: float = Field(
        default_factory=lambda: _env_float("EMBEDDING_TIMEOUT_SECONDS", 3.0)
    )
    embedding_cache_dir: Path = Field(
        default_factory=lambda: Path(_env_str("EMBEDDING_CACHE_DIR", "data"))
    )
    query_rewrite_enabled: bool = Field(
        default_factory=lambda: _env_bool("QUERY_REWRITE_ENABLED", False)
    )
    query_rewrite_timeout_seconds: float = Field(
        default_factory=lambda: _env_float("QUERY_REWRITE_TIMEOUT_SECONDS", 3.0)
    )

    # 选表检索与入口路由双置信度门控阈值（可由配置中心灰度下发）
    retrieval_rewrite_bm25_threshold: float = Field(
        default_factory=lambda: _env_float("RETRIEVAL_REWRITE_BM25_THRESHOLD", 12.0)
    )
    retrieval_vec_confident_threshold: float = Field(
        default_factory=lambda: _env_float("RETRIEVAL_VEC_CONFIDENT_THRESHOLD", 0.65)
    )
    retrieval_top2_margin_threshold: float = Field(
        default_factory=lambda: _env_float("RETRIEVAL_TOP2_MARGIN_THRESHOLD", 0.08)
    )
    route_high_confidence_threshold: float = Field(
        default_factory=lambda: _env_float("ROUTE_HIGH_CONFIDENCE_THRESHOLD", 0.85)
    )
    route_low_confidence_threshold: float = Field(
        default_factory=lambda: _env_float("ROUTE_LOW_CONFIDENCE_THRESHOLD", 0.55)
    )
    route_use_logprobs: bool = Field(
        default_factory=lambda: _env_bool("ROUTE_USE_LOGPROBS", True)
    )

    # 存储路径配置（默认相对于项目根目录，支持传绝对路径）
    warehouse_db_path: Path = Field(
        default_factory=lambda: Path(
            _env_str("WAREHOUSE_DB_PATH", "data/wxpay_warehouse.duckdb")
        )
    )
    state_db_path: Path = Field(
        default_factory=lambda: Path(
            _env_str("STATE_DB_PATH", "data/agent_state.sqlite")
        )
    )
    result_handle_dir: Path = Field(
        default_factory=lambda: Path(_env_str("RESULT_HANDLE_DIR", "data/handles"))
    )
    trace_log_dir: Path = Field(
        default_factory=lambda: Path(_env_str("TRACE_LOG_DIR", "data/traces"))
    )
    semantic_layer_dir: Path = Field(
        default_factory=lambda: Path(_env_str("SEMANTIC_LAYER_DIR", "semantic_layer"))
    )
    skills_dir: Path = Field(
        default_factory=lambda: Path(_env_str("SKILLS_DIR", "skills"))
    )
    replay_dir: Path = Field(
        default_factory=lambda: Path(_env_str("REPLAY_DIR", "data/replays"))
    )

    # 沙箱与安全护栏阈值配置
    sandbox_mode: str = Field(
        default_factory=lambda: _env_str("SANDBOX_MODE", "docker")
    )
    docker_sandbox_image: str = Field(
        default_factory=lambda: _env_str(
            "DOCKER_SANDBOX_IMAGE", "wxpay-attribution-sandbox:latest"
        )
    )
    sql_default_limit: int = Field(
        default_factory=lambda: _env_int("SQL_DEFAULT_LIMIT", 1000)
    )
    explain_approval_row_threshold: int = Field(
        default_factory=lambda: _env_int("EXPLAIN_APPROVAL_ROW_THRESHOLD", 50000)
    )
    approval_ttl_seconds: int = Field(
        default_factory=lambda: _env_int("APPROVAL_TTL_SECONDS", 600)
    )

    # Runtime 看门狗预算与超时配置
    max_steps_fast: int = Field(
        default_factory=lambda: _env_int("MAX_STEPS_FAST", 6)
    )
    max_steps_rca: int = Field(default_factory=lambda: _env_int("MAX_STEPS_RCA", 10))
    max_steps_subagent: int = Field(
        default_factory=lambda: _env_int("MAX_STEPS_SUBAGENT", 3)
    )
    max_retries_per_step: int = Field(
        default_factory=lambda: _env_int("MAX_RETRIES_PER_STEP", 2)
    )
    max_context_tokens: int = Field(
        default_factory=lambda: _env_int("MAX_CONTEXT_TOKENS", 6000)
    )
    max_tokens_per_run: int = Field(
        default_factory=lambda: _env_int("MAX_TOKENS_PER_RUN", 60000)
    )
    max_concurrent_runs: int = Field(
        default_factory=lambda: _env_int("MAX_CONCURRENT_RUNS", 8)
    )
    api_auth_required: bool = Field(
        default_factory=lambda: _env_str("API_AUTH_REQUIRED", "false").lower() == "true"
    )
    api_shared_secret: str = Field(
        default_factory=lambda: _env_str("API_SHARED_SECRET", "wxpay-dev-secret")
    )
    timeout_fast_seconds: float = Field(
        default_factory=lambda: _env_float("TIMEOUT_FAST_SECONDS", 30.0)
    )
    timeout_rca_seconds: float = Field(
        default_factory=lambda: _env_float("TIMEOUT_RCA_SECONDS", 60.0)
    )
    timeout_subagent_seconds: float = Field(
        default_factory=lambda: _env_float("TIMEOUT_SUBAGENT_SECONDS", 8.0)
    )

    def resolve_path(self, path: Path) -> Path:
        if path.is_absolute():
            return path
        return self.project_root / path

    @property
    def resolved_warehouse_path(self) -> Path:
        return self.resolve_path(self.warehouse_db_path)

    @property
    def resolved_state_db_path(self) -> Path:
        return self.resolve_path(self.state_db_path)

    @property
    def resolved_handle_dir(self) -> Path:
        return self.resolve_path(self.result_handle_dir)

    @property
    def resolved_trace_dir(self) -> Path:
        return self.resolve_path(self.trace_log_dir)

    @property
    def resolved_semantic_dir(self) -> Path:
        return self.resolve_path(self.semantic_layer_dir)

    @property
    def resolved_skills_dir(self) -> Path:
        return self.resolve_path(self.skills_dir)

    @property
    def resolved_replay_dir(self) -> Path:
        return self.resolve_path(self.replay_dir)

    @property
    def resolved_embedding_cache_dir(self) -> Path:
        return self.resolve_path(self.embedding_cache_dir)


def get_settings() -> Settings:
    """基于当前环境变量构造一份 Settings 配置快照。"""
    return Settings()
