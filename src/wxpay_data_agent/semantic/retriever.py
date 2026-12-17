"""Hybrid Okapi BM25 + Embedding RRF + Dimension-Aware Funnel Catalog Retriever & Inspector.

Ranks purely on semantic signals (BM25 + optional dense Embedding RRF), TableStatus,
TableGrain, Layer Prior, and Metric-Dimension binding coverage — with ZERO is_physical bias.
Low-confidence colloquial queries optionally trigger a fast-model Query Rewrite.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import httpx
import jieba
import numpy as np

from wxpay_data_agent.config import Settings, get_settings
from wxpay_data_agent.schemas.common import (
    TableGrain,
    TableLayer,
    TableStatus,
    UserRole,
)
from wxpay_data_agent.schemas.semantic import TableModel
from wxpay_data_agent.schemas.tools import (
    CatalogHit,
    InspectTableOutput,
    SearchCatalogOutput,
)
from wxpay_data_agent.semantic.loader import SemanticManager

jieba.setLogLevel(jieba.logging.WARNING)

_RRF_K = 10.0
_MIN_VEC_COSINE = 0.20

_LAYER_PRIOR: dict[TableLayer, float] = {
    TableLayer.DWS: 0.35,
    TableLayer.ADS: 0.30,
    TableLayer.DIM: 0.10,
    TableLayer.DWD: 0.00,
}

_STATUS_ADJUSTMENT: dict[TableStatus, float] = {
    TableStatus.ACTIVE: 0.00,
    TableStatus.DRAFT: -0.45,
    TableStatus.DEPRECATED: -0.85,
}

_GRAIN_ADJUSTMENT: dict[TableGrain, float] = {
    TableGrain.DAILY: 0.15,
    TableGrain.DIM: 0.10,
    TableGrain.DETAIL: 0.00,
    TableGrain.HOURLY: -0.25,
    TableGrain.MONTHLY: -0.25,
}

_DIM_KEYWORDS: dict[str, tuple[str, ...]] = {
    "industry": ("行业", "类目", "餐饮", "零售", "交通出行", "医疗健康", "生活服务", "电商", "industry"),
    "merchant_mode": ("服务商", "直连", "间连", "isv", "direct", "merchant_mode"),
    "merchant_id": ("商户号", "头部商户", "商户排名", "merchant_id"),
    "channel_id": ("通道", "渠道", "银行", "工行", "建行", "招行", "网联", "channel"),
    "pay_method": ("支付方式", "支付产品", "付款码", "扫码", "小程序", "micropay", "jsapi", "native", "pay_method"),
    "error_code": ("错误码", "失败原因", "网关超时", "error_code"),
    "risk_rule_id": ("风控规则", "误杀", "risk_rule", "risk_rule_id", "策略", "防欺诈", "拦截日志"),
    "pay_dt": ("隔日退款", "支付日", "归属日", "pay_dt"),
    "fee_rate": ("费率", "手续费", "抽佣", "扣点", "fee_rate"),
    "refund_reason": ("退款原因", "退钱原因", "申退理由", "refund_reason"),
}

_DISCRIMINATIVE_NON_DWS_DIMS: frozenset[str] = frozenset(
    {"industry", "merchant_mode", "fee_rate", "error_code", "risk_rule_id", "refund_reason"}
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]+")


def tokenize_mixed(text: str) -> list[str]:
    """Tokenize mixed Chinese prose and underscore-separated SQL identifiers."""
    tokens: list[str] = []
    for seg in _TOKEN_RE.findall(text.lower()):
        if seg.isascii():
            tokens.append(seg)
        else:
            tokens.extend(t for t in jieba.cut_for_search(seg) if t.strip())
    return tokens


def detect_requested_dimensions(query: str) -> list[str]:
    """Infer structured physical dimension names implied by user's Chinese/English query."""
    q_low = query.lower()
    detected: list[str] = []
    for dim, keywords in _DIM_KEYWORDS.items():
        if any(kw in q_low for kw in keywords):
            detected.append(dim)
    return detected


class OkapiBM25:
    """Pure Python white-box Okapi BM25 retriever."""

    def __init__(
        self,
        corpus_tokens: list[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.doc_count = len(corpus_tokens)
        self.doc_freqs: list[Counter[str]] = [Counter(doc) for doc in corpus_tokens]
        self.doc_lens = [len(doc) for doc in corpus_tokens]
        self.avg_dl = (
            sum(self.doc_lens) / self.doc_count if self.doc_count > 0 else 1.0
        )

        df: Counter[str] = Counter()
        for freq in self.doc_freqs:
            for term in freq:
                df[term] += 1

        self.idf: dict[str, float] = {
            term: math.log((self.doc_count - n_q + 0.5) / (n_q + 0.5) + 1.0)
            for term, n_q in df.items()
        }

    def score_all(self, query_tokens: Iterable[str]) -> list[float]:
        q_terms = list(query_tokens)
        if not q_terms or self.doc_count == 0:
            return [0.0] * self.doc_count

        scores: list[float] = []
        for idx, tf_map in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx]
            norm = 1.0 - self.b + self.b * (dl / self.avg_dl)
            score = 0.0
            for term in q_terms:
                if term not in tf_map:
                    continue
                tf = tf_map[term]
                idf = self.idf.get(term, 0.0)
                score += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
            scores.append(score)
        return scores


class OpenAICompatibleEmbedder:
    """Zero-heavy-dependency OpenAI-compatible HTTP embedder returning L2-normalized vectors."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "BAAI/bge-m3",
        timeout_seconds: float = 3.0,
        batch_size: int = 32,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.batch_size = max(1, batch_size)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        all_vecs: list[list[float]] = []
        with httpx.Client(timeout=self.timeout_seconds) as client:
            for start in range(0, len(texts), self.batch_size):
                chunk = texts[start : start + self.batch_size]
                resp = client.post(
                    f"{self.base_url}/embeddings",
                    headers=headers,
                    json={"model": self.model, "input": chunk},
                )
                resp.raise_for_status()
                payload = resp.json()
                items = sorted(
                    payload.get("data") or [],
                    key=lambda item: int(item.get("index", 0)),
                )
                if len(items) != len(chunk):
                    raise ValueError(
                        f"Embedding count mismatch: sent {len(chunk)}, got {len(items)}"
                    )
                all_vecs.extend(item["embedding"] for item in items)

        mat = np.asarray(all_vecs, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[0] != len(texts):
            raise ValueError(f"Unexpected embedding matrix shape: {mat.shape}")
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.clip(norms, 1e-12, None)


class FastQueryRewriter:
    """Lightweight fast-model Query Rewriter triggered only on low-confidence retrieval."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 3.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds

    def rewrite(self, query: str, catalog_hint: str = "") -> str | None:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        sys_prompt = (
            "你是微信支付数据中台检索词改写器。请把用户的口语或业务黑话改写为 2~5 个高信噪比的数仓检索关键词，"
            "严格贴合原问题，只补全原句明确隐含的官方指标编码、支付方式(MICROPAY/JSAPI/NATIVE/APP)、"
            "地区(华南/华东/华北/西南/华中)与维度列名(industry/merchant_mode/channel_id/pay_method/error_code/risk_rule_id/pay_dt/fee_rate/refund_reason)。\n"
            "严禁无中生有填充原句未提及的无关列（如未问风控不要加 risk_blocked_orders，未问支付产品不要加 pay_method，未问行业不要加 industry）。\n"
            "可用官方指标编码：valid_pay_success_rate(有效支付成功率), net_gmv(净交易额), "
            "tx_cohort_net_gmv(交易归属日净交易额), gross_gmv(毛交易额), actual_pay_amount(用户实付), "
            "coupon_discount_amount(立减金), refund_amount(退款金额), refund_rate(退款率), "
            "valid_orders(有效单量), risk_blocked_orders(风控拦截笔数)。\n"
            "输出严格 JSON：{\"rewritten_query\": \"改写后的空格分隔标准检索词\"}。"
        )
        user_content = f"用户原始提问：{query}"
        if catalog_hint:
            user_content += f"\n部分数仓参考信号：{catalog_hint[:400]}"

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": user_content},
                        ],
                        "temperature": 0.0,
                        "max_tokens": 120,
                        "response_format": {"type": "json_object"},
                    },
                )
                resp.raise_for_status()
                content = (
                    resp.json()["choices"][0]["message"]["content"] or ""
                ).strip()
        except Exception:
            return None

        if not content:
            return None
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.DOTALL).strip()
        try:
            parsed = json.loads(content)
            rewritten = str(parsed.get("rewritten_query") or "").strip()
            return rewritten or None
        except Exception:
            return content[:160].strip() or None


class CatalogRetriever:
    """Thread-safe progressive disclosure & hybrid dimension-aware catalog retriever."""

    def __init__(
        self,
        manager: SemanticManager | None = None,
        settings: Settings | None = None,
        embedder: Any | None = None,
        query_rewriter: Any | None = None,
        cache_dir: Path | str | None = None,
        rewrite_bm25_threshold: float | None = None,
        vec_confident_threshold: float | None = None,
        top2_margin_threshold: float | None = None,
    ) -> None:
        self.manager = manager or SemanticManager()
        self.settings = settings or get_settings()
        self.cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else self.settings.resolved_embedding_cache_dir
        )
        self.rewrite_bm25_threshold = (
            float(rewrite_bm25_threshold)
            if rewrite_bm25_threshold is not None
            else self.settings.retrieval_rewrite_bm25_threshold
        )
        self.vec_confident_threshold = (
            float(vec_confident_threshold)
            if vec_confident_threshold is not None
            else self.settings.retrieval_vec_confident_threshold
        )
        self.top2_margin_threshold = (
            float(top2_margin_threshold)
            if top2_margin_threshold is not None
            else self.settings.retrieval_top2_margin_threshold
        )

        if embedder is not None:
            self.embedder = embedder
        elif self.settings.embedding_enabled and self.settings.embedding_api_key:
            self.embedder = OpenAICompatibleEmbedder(
                base_url=self.settings.embedding_base_url,
                api_key=self.settings.embedding_api_key,
                model=self.settings.embedding_model,
                timeout_seconds=self.settings.embedding_timeout_seconds,
            )
        else:
            self.embedder = None

        if query_rewriter is not None:
            self.query_rewriter = query_rewriter
        elif (
            self.settings.query_rewrite_enabled
            and self.settings.openai_api_key
            and self.settings.llm_mode.strip().lower() != "replay"
        ):
            self.query_rewriter = FastQueryRewriter(
                base_url=self.settings.openai_base_url,
                api_key=self.settings.openai_api_key,
                model=self.settings.fast_model,
                timeout_seconds=self.settings.query_rewrite_timeout_seconds,
            )
        else:
            self.query_rewriter = None

        self._lock = threading.RLock()
        self._indexed_version: str | None = None
        self._tables: list[TableModel] = []
        self._doc_texts: list[str] = []
        self._catalog_hint: str = ""
        self._bm25: OkapiBM25 | None = None
        self._embedded_hash: str | None = None
        self._doc_embeddings: np.ndarray | None = None

    def _ensure_index(self) -> None:
        with self._lock:
            catalog = self.manager.get_catalog()
            if self._bm25 is not None and self._indexed_version == catalog.version:
                return

            self._tables = catalog.tables
            metric_by_table: dict[str, list[str]] = {}
            for m in catalog.metrics:
                bound_names = (
                    {b.table_name for b in m.candidate_tables}
                    if m.candidate_tables
                    else set(m.source_tables)
                )
                for tbl in bound_names:
                    metric_by_table.setdefault(tbl, []).append(
                        f"{m.name} {m.display_name} {' '.join(m.aliases)}"
                    )

            doc_texts: list[str] = []
            corpus_tokens: list[list[str]] = []
            for t in self._tables:
                # 仅索引列名（不拼冗长列注释），避免宽表因字段文档详尽而被 BM25 文档长度惩罚稀释权重
                col_names = " ".join(c.name for c in t.columns)
                doc_text = " ".join(
                    [
                        t.name,
                        t.name,
                        t.layer.value,
                        t.grain.value,
                        " ".join(t.aliases),
                        t.description,
                        col_names,
                        " ".join(metric_by_table.get(t.name, [])),
                    ]
                )
                doc_texts.append(doc_text)
                corpus_tokens.append(tokenize_mixed(doc_text))

            self._doc_texts = doc_texts
            self._catalog_hint = "；".join(
                f"{t.name}: {t.description[:40]}"
                for t in self._tables
                if t.status == TableStatus.ACTIVE
            )[:400]
            self._bm25 = OkapiBM25(corpus_tokens)
            self._indexed_version = catalog.version
            self._embedded_hash = None
            self._doc_embeddings = None

    def _ensure_embeddings(
        self, doc_texts: list[str], tables: list[TableModel], version: str
    ) -> np.ndarray | None:
        if self.embedder is None or not doc_texts:
            return None

        model_id = str(getattr(self.embedder, "model", "custom"))
        hash_payload = json.dumps(
            {"version": version, "model": model_id, "docs": doc_texts},
            ensure_ascii=False,
            sort_keys=True,
        )
        corpus_hash = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()[:24]

        with self._lock:
            if (
                self._doc_embeddings is not None
                and self._embedded_hash == corpus_hash
                and self._doc_embeddings.shape[0] == len(doc_texts)
            ):
                return self._doc_embeddings

        cache_path = self.cache_dir / f"catalog_embeddings_{version}.npz"
        if cache_path.is_file():
            try:
                with np.load(cache_path, allow_pickle=False) as npz:
                    cached_hash = str(npz["meta_hash"].item())
                    embs = np.asarray(npz["embeddings"], dtype=np.float32)
                if (
                    cached_hash == corpus_hash
                    and embs.ndim == 2
                    and embs.shape[0] == len(doc_texts)
                    and embs.shape[1] > 0
                ):
                    with self._lock:
                        self._doc_embeddings = embs
                        self._embedded_hash = corpus_hash
                    return embs
            except Exception:
                pass

        try:
            embs = np.asarray(self.embedder.embed(doc_texts), dtype=np.float32)
            if embs.ndim != 2 or embs.shape[0] != len(doc_texts) or embs.shape[1] == 0:
                return None
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            embs = embs / np.clip(norms, 1e-12, None)

            # Atomic cache persistence (.npz written via file handle to avoid numpy suffix append)
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                tmp_path = self.cache_dir / f".emb_{uuid.uuid4().hex[:8]}.tmp"
                with open(tmp_path, "wb") as fh:
                    np.savez(
                        fh,
                        embeddings=embs,
                        meta_hash=np.array(corpus_hash),
                        table_names=np.array([t.name for t in tables]),
                    )
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, cache_path)
            except Exception:
                pass

            with self._lock:
                self._doc_embeddings = embs
                self._embedded_hash = corpus_hash
            return embs
        except Exception:
            return None

    def _expand_query_tokens(self, query: str) -> tuple[list[str], list[str], list[str]]:
        catalog = self.manager.get_catalog()
        normalized_query, applied = self.manager.normalize_query(query)
        tokens = tokenize_mixed(normalized_query)
        req_dims = detect_requested_dimensions(query)

        matched_metrics: list[str] = []
        target_values = set(applied.values())
        for m in catalog.metrics:
            candidates = [m.name, m.display_name, *m.aliases]
            if m.name in target_values or any(c in query for c in candidates):
                matched_metrics.append(m.name)
                tokens.extend(tokenize_mixed(f"{m.name} {m.display_name}"))
        return tokens, matched_metrics, req_dims

    def _score_pass(
        self, query: str, top_k: int
    ) -> tuple[list[CatalogHit], list[str], float, float, bool]:
        with self._lock:
            self._ensure_index()
            assert self._bm25 is not None
            tables_snapshot = list(self._tables)
            doc_texts_snapshot = list(self._doc_texts)
            version_snapshot = self._indexed_version or self.manager.get_active_version()

        normalized_query, _ = self.manager.normalize_query(query)
        q_tokens, matched_metrics, req_dims = self._expand_query_tokens(query)
        raw_scores = self._bm25.score_all(q_tokens)
        max_bm25 = max(raw_scores) if raw_scores else 0.0
        catalog = self.manager.get_catalog()

        # Optional dense semantic channel (Fail-Open fallback to pure BM25 on any error)
        vec_sims: list[float] | None = None
        doc_embs = self._ensure_embeddings(
            doc_texts_snapshot, tables_snapshot, version_snapshot
        )
        if doc_embs is not None and self.embedder is not None:
            try:
                q_mat = np.asarray(
                    self.embedder.embed([normalized_query]), dtype=np.float32
                )
                if q_mat.ndim == 2 and q_mat.shape[0] == 1 and q_mat.shape[1] == doc_embs.shape[1]:
                    q_vec = q_mat[0]
                    q_norm = float(np.linalg.norm(q_vec))
                    if q_norm > 1e-12:
                        q_vec = q_vec / q_norm
                    vec_sims = [float(x) for x in (doc_embs @ q_vec)]
            except Exception:
                vec_sims = None

        rrf_scores: list[float] | None = None
        max_rrf = 0.0
        if vec_sims is not None:
            bm25_order = sorted(
                (i for i, s in enumerate(raw_scores) if s > 0.0),
                key=lambda i: raw_scores[i],
                reverse=True,
            )
            vec_order = sorted(
                (i for i, s in enumerate(vec_sims) if s >= _MIN_VEC_COSINE),
                key=lambda i: vec_sims[i],
                reverse=True,
            )
            bm25_rank = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}
            vec_rank = {idx: rank for rank, idx in enumerate(vec_order, start=1)}
            rrf_scores = []
            for idx in range(len(tables_snapshot)):
                val = 0.0
                if idx in bm25_rank:
                    val += 1.0 / (_RRF_K + bm25_rank[idx])
                if idx in vec_rank:
                    val += 1.0 / (_RRF_K + vec_rank[idx])
                rrf_scores.append(val)
            max_rrf = max(rrf_scores) if rrf_scores else 0.0

        # Compute dimension-aware metric binding boost on normalized scale (no is_physical cheating!)
        binding_boost: dict[str, float] = {}
        for m in catalog.metrics:
            if m.name not in matched_metrics:
                continue
            if m.candidate_tables:
                for b in m.candidate_tables:
                    dims_set = set(b.supported_dimensions)
                    if req_dims:
                        hit_count = sum(1 for d in req_dims if d in dims_set)
                        cov_ratio = hit_count / len(req_dims)
                        if cov_ratio == 1.0:
                            boost = max(0.25, 0.85 - 0.15 * b.priority)
                        elif cov_ratio > 0.0:
                            boost = round(
                                cov_ratio * max(0.20, 0.70 - 0.15 * b.priority), 4
                            )
                        else:
                            boost = 0.02
                    else:
                        boost = max(0.25, 0.70 - 0.15 * b.priority)
                    binding_boost[b.table_name] = max(
                        binding_boost.get(b.table_name, 0.0), boost
                    )
            else:
                binding_boost[m.preferred_table] = max(
                    binding_boost.get(m.preferred_table, 0.0), 0.55
                )

        q_low = query.lower()
        wants_hourly = "小时" in query or "hourly" in q_low
        wants_monthly = "月度" in query or "月报" in query or "monthly" in q_low
        wants_legacy = any(
            w in q_low for w in ("历史", "旧版", "legacy", "备份", "废弃", "v1")
        )
        wants_detail = any(
            w in q_low
            for w in (
                "明细",
                "单笔",
                "逐单",
                "流水",
                "错误码",
                "故障码",
                "报错码",
                "error_code",
                "日志",
                "risk_rule",
                "策略编号",
                "原单",
                "隔日退款",
                "隔天",
                "部分退",
                "分好几次",
                "dwd_",
            )
        )
        wants_dim = any(
            w in q_low
            for w in (
                "维表",
                "维度表",
                "档案",
                "配置表",
                "签约费率",
                "手续费率",
                "费率",
                "结算账号",
                "对公",
                "fee_rate",
                "settlement_account",
                "dim_",
            )
        )

        max_vec = max(vec_sims) if vec_sims else 0.0
        strong_lexical = max_bm25 >= self.rewrite_bm25_threshold

        scored_hits: list[CatalogHit] = []
        for idx, (table, bm25_raw) in enumerate(zip(tables_snapshot, raw_scores)):
            b_boost = binding_boost.get(table.name, 0.0)
            vec_hit = vec_sims is not None and vec_sims[idx] >= _MIN_VEC_COSINE
            if bm25_raw <= 0.0 and b_boost <= 0.0 and not vec_hit:
                continue

            bm25_norm = (bm25_raw / max_bm25) if max_bm25 > 0.0 else 0.0
            if rrf_scores is not None and vec_sims is not None:
                vec_norm = (
                    max(
                        0.0,
                        (vec_sims[idx] - _MIN_VEC_COSINE)
                        / max(max_vec - _MIN_VEC_COSINE, 1e-6),
                    )
                    if vec_sims[idx] >= _MIN_VEC_COSINE
                    else 0.0
                )
                rrf_norm = (rrf_scores[idx] / max_rrf) if max_rrf > 0.0 else 0.0
                dense_fused = 0.55 * vec_norm + 0.45 * rrf_norm
                if strong_lexical:
                    base_score = 0.65 * bm25_norm + 0.35 * dense_fused
                else:
                    base_score = 0.25 * bm25_norm + 0.75 * dense_fused
            else:
                base_score = bm25_norm

            layer_adj = _LAYER_PRIOR.get(table.layer, 0.0)
            if wants_detail and table.layer == TableLayer.DWD:
                layer_adj += 0.35
            elif wants_dim and table.layer == TableLayer.DIM:
                layer_adj += 0.30

            total_score = base_score + layer_adj + b_boost
            status_adj = _STATUS_ADJUSTMENT.get(table.status, 0.0)
            if table.status == TableStatus.DEPRECATED and wants_legacy:
                status_adj = 0.25
            total_score += status_adj

            grain_adj = _GRAIN_ADJUSTMENT.get(table.grain, 0.0)
            if table.grain == TableGrain.HOURLY and wants_hourly:
                grain_adj = 0.25
            elif table.grain == TableGrain.MONTHLY and wants_monthly:
                grain_adj = 0.25
            elif table.grain == TableGrain.DETAIL and wants_detail:
                grain_adj = 0.15
            elif table.grain == TableGrain.DIM and wants_dim:
                grain_adj = 0.10
            total_score += grain_adj

            # Proportional dimension coverage + extra lift for discriminative non-DWS columns
            if req_dims and table.columns:
                tbl_col_names = {c.name for c in table.columns}
                col_cov = sum(1 for d in req_dims if d in tbl_col_names) / len(req_dims)
                total_score += 0.25 * col_cov
                if any(
                    d in _DISCRIMINATIVE_NON_DWS_DIMS and d in tbl_col_names
                    for d in req_dims
                ):
                    total_score += 0.15

            scored_hits.append(
                CatalogHit(
                    table_name=table.name,
                    layer=table.layer,
                    description=table.description,
                    score=round(max(total_score, 0.01), 4),
                    is_physical=table.is_physical,
                    upstream_parents=self.manager.get_upstream_parents(table.name),
                    downstream_children=self.manager.get_downstream_children(
                        table.name
                    ),
                )
            )

        scored_hits.sort(key=lambda h: h.score, reverse=True)
        max_vec_sim = max(vec_sims) if vec_sims else 0.0
        return scored_hits[:top_k], matched_metrics, max_bm25, max_vec_sim, (vec_sims is not None)

    def _evaluate_confidence(
        self,
        hits: list[CatalogHit],
        matched_metrics: list[str],
        max_bm25: float,
        max_vec_sim: float,
        used_emb: bool,
    ) -> tuple[bool, float, str | None, dict[str, Any]]:
        """联合评估 BM25 + 向量余弦分 + Top-1/Top-2 Margin 置信度与歧义状态。"""
        if not hits:
            signals = {
                "max_bm25": round(max_bm25, 4),
                "max_vec_sim": round(max_vec_sim, 4) if used_emb else None,
                "top2_margin": 0.0,
                "matched_metric_count": len(matched_metrics),
                "ambiguous_pair": [],
            }
            return True, 0.0, "empty_hits", signals

        top2_margin = (
            round(hits[0].score - hits[1].score, 4)
            if len(hits) >= 2
            else round(hits[0].score, 4)
        )
        is_ambiguous = len(hits) >= 2 and top2_margin < self.top2_margin_threshold
        ambiguous_pair = [hits[0].table_name, hits[1].table_name] if is_ambiguous else []

        bm25_norm = min(1.0, max_bm25 / max(self.rewrite_bm25_threshold * 1.5, 1.0))
        vec_norm = min(1.0, max(0.0, max_vec_sim)) if used_emb else 0.0
        metric_bonus = 0.25 if matched_metrics else 0.0
        margin_bonus = min(
            0.25,
            (max(0.0, top2_margin) / max(self.top2_margin_threshold * 3.0, 0.01)) * 0.25,
        )
        if used_emb:
            lexical_semantic = 0.25 * bm25_norm + 0.35 * vec_norm
        else:
            lexical_semantic = 0.55 * bm25_norm
        confidence_score = round(
            min(1.0, max(0.0, lexical_semantic + metric_bonus + margin_bonus)), 4
        )

        weak_lex_sem = (
            not matched_metrics
            and max_bm25 < self.rewrite_bm25_threshold
            and (not used_emb or max_vec_sim < self.vec_confident_threshold)
        )
        if weak_lex_sem:
            low_confidence, reason = True, "weak_lexical_and_semantic"
        elif is_ambiguous:
            low_confidence, reason = True, "top2_ambiguous"
        else:
            low_confidence, reason = False, None

        signals = {
            "max_bm25": round(max_bm25, 4),
            "max_vec_sim": round(max_vec_sim, 4) if used_emb else None,
            "top2_margin": top2_margin,
            "matched_metric_count": len(matched_metrics),
            "ambiguous_pair": ambiguous_pair,
        }
        return low_confidence, confidence_score, reason, signals

    def search_catalog(self, query: str, top_k: int = 6) -> SearchCatalogOutput:
        """Funnel coarse retrieval using BM25 + optional Embedding RRF + joint-confidence Rewrite."""
        hits, matched_metrics, max_bm25, max_vec_sim, used_emb = self._score_pass(
            query, top_k
        )
        init_low, init_conf, init_reason, init_signals = self._evaluate_confidence(
            hits, matched_metrics, max_bm25, max_vec_sim, used_emb
        )
        final_low, final_conf, final_reason = init_low, init_conf, init_reason
        final_signals = dict(init_signals)
        rewritten_used: str | None = None

        if init_low and self.query_rewriter is not None:
            try:
                rewritten = self.query_rewriter.rewrite(query, self._catalog_hint)
            except Exception:
                rewritten = None
            if rewritten and rewritten.strip() and rewritten.strip() != query.strip():
                rewritten_used = rewritten.strip()
                expanded_query = f"{query} {rewritten_used}"
                hits2, matched2, max_bm25_2, max_vec_2, used_emb2 = self._score_pass(
                    expanded_query, top_k
                )
                if hits2:
                    hits = hits2
                matched_metrics = list(dict.fromkeys([*matched_metrics, *matched2]))
                used_emb = used_emb or used_emb2
                final_low, final_conf, final_reason, final_signals = (
                    self._evaluate_confidence(
                        hits, matched_metrics, max_bm25_2, max_vec_2, used_emb
                    )
                )

        final_signals["initial_low_confidence"] = init_low
        final_signals["initial_reason"] = init_reason
        base_mode = "hybrid_rrf" if used_emb else "bm25"
        retrieval_mode = f"{base_mode}+rewrite" if rewritten_used else base_mode
        return SearchCatalogOutput(
            hits=hits,
            matched_metrics=matched_metrics,
            rewritten_query=rewritten_used,
            retrieval_mode=retrieval_mode,
            confidence_score=final_conf,
            low_confidence=final_low,
            low_confidence_reason=final_reason,
            confidence_signals=final_signals,
        )

    def inspect_table(
        self, table_name: str, role: UserRole
    ) -> InspectTableOutput:
        """Progressive disclosure step 2: inspect columns, formulas, RLS, and lineage."""
        table = self.manager.get_table(table_name)
        if table is None:
            raise KeyError(f"Unknown table in SemanticCatalog: {table_name}")

        policy = self.manager.get_policy(role)
        upstream = self.manager.get_upstream_parents(table_name)
        downstream = self.manager.get_downstream_children(table_name)

        if table.layer not in policy.allowed_layers:
            alt_msg = (
                f"可改查下游汇总表: {', '.join(downstream)}"
                if downstream
                else "请转数据研发角色排查"
            )
            return InspectTableOutput(
                table_name=table.name,
                layer=table.layer,
                description=table.description,
                partition_column=table.partition_column,
                accessible=False,
                columns=[],
                related_metrics=[],
                upstream_parents=upstream,
                downstream_children=downstream,
                warnings=[
                    f"RBAC 权限拦截：当前角色 {role.value} 无权访问 {table.layer.value} 层表 {table.name}。{alt_msg}"
                ],
            )

        col_dicts = [
            {
                "name": c.name,
                "data_type": c.data_type,
                "description": c.description,
                "is_pk": c.is_pk,
                "is_fk": c.is_fk,
                "is_partition": c.is_partition,
                "is_pii": c.is_pii,
                "mask_strategy": c.mask_strategy,
                "allowed_values": c.allowed_values,
            }
            for c in table.columns
        ]

        related_metrics = []
        for m in self.manager.get_catalog().metrics:
            matching_binding = next(
                (b for b in m.candidate_tables if b.table_name == table_name), None
            )
            if (
                matching_binding is not None
                or table_name in m.source_tables
                or m.preferred_table == table_name
            ):
                related_metrics.append(
                    {
                        "name": m.name,
                        "display_name": m.display_name,
                        "metric_type": m.metric_type.value,
                        "formula_sql": matching_binding.formula_sql
                        if matching_binding
                        else m.formula_sql,
                        "supported_dimensions": matching_binding.supported_dimensions
                        if matching_binding
                        else [],
                        "accounting_basis": m.accounting_basis,
                        "preferred_table": m.preferred_table,
                        "pitfalls": m.pitfalls,
                    }
                )

        warnings: list[str] = []
        if not table.is_physical:
            warnings.append(
                f"注意：{table.name} 为目录模拟表，当前 DuckDB 物理数仓尚未接入该域实表。"
            )
        if policy.row_filter:
            warnings.append(
                f"RLS 行级过滤生效：当前角色查询时系统将自动注入过滤条件 ({policy.row_filter})。"
            )
        if table.partition_column:
            warnings.append(
                f"查询 {table.name} 建议显式过滤分区列 {table.partition_column}（dwd_ 层强制必带）。"
            )
        for rel in self.manager.get_relationships_for_table(table_name):
            if rel.warning:
                warnings.append(
                    f"[{rel.left_table} <-> {rel.right_table} ({rel.cardinality})] {rel.warning}"
                )

        return InspectTableOutput(
            table_name=table.name,
            layer=table.layer,
            description=table.description,
            partition_column=table.partition_column,
            accessible=True,
            columns=col_dicts,
            related_metrics=related_metrics,
            upstream_parents=upstream,
            downstream_children=downstream,
            warnings=warnings,
        )
