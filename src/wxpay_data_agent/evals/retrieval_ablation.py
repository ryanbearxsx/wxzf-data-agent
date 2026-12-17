"""真实三组选表检索消融评测：R1(纯BM25) vs R2(BM25+BGE-M3 RRF) vs R3(混合RRF+低置信度改写)。"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from wxpay_data_agent.config import Settings, get_settings
from wxpay_data_agent.semantic.loader import SemanticManager
from wxpay_data_agent.semantic.retriever import (
    CatalogRetriever,
    FastQueryRewriter,
    OpenAICompatibleEmbedder,
)


class RetrievalCaseDetail(BaseModel):
    case_id: str
    split: str
    group: str
    query: str
    expected_tables: list[str]
    top1_table: str | None = None
    top3_tables: list[str] = Field(default_factory=list)
    table_rank: int | None = None
    retrieval_mode: str = "bm25"
    rewritten_query: str | None = None
    low_confidence: bool = False
    initial_low_confidence: bool = False
    initial_reason: str | None = None
    confidence_score: float = 1.0
    max_bm25: float = 0.0
    max_vec_sim: float | None = None
    top2_margin: float = 0.0
    latency_ms: float = 0.0


class RetrievalGroupSummary(BaseModel):
    group: str
    split: str
    total_cases: int
    recall_at_1: float
    recall_at_3: float
    mrr: float
    delta_recall_at_1_vs_r1: float = 0.0
    delta_mrr_vs_r1: float = 0.0
    rescues_vs_r1: int = 0
    regressions_vs_r1: int = 0
    rewrite_trigger_count: int = 0
    rewrite_trigger_rate: float = 0.0
    low_conf_reasons: dict[str, int] = Field(default_factory=dict)
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0


class RetrievalAblationReport(BaseModel):
    generated_at: str
    semantic_version: str
    catalog_table_count: int
    embedding_model: str
    rewrite_model: str
    catalog_embed_cold_ms: float
    summaries: list[RetrievalGroupSummary] = Field(default_factory=list)
    case_details: list[RetrievalCaseDetail] = Field(default_factory=list)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * pct) - 1))
    return round(ordered[idx], 2)


class RetrievalAblationRunner:
    """面向 56 表目录的三组实测选表检索消融引擎（支持注入 Mock 或真调硅基流动）。"""

    def __init__(
        self,
        settings: Settings | None = None,
        standard_dataset_path: Path | str | None = None,
        longtail_dataset_path: Path | str | None = None,
        semantic_dir: Path | str | None = None,
        embedder: Any | None = None,
        query_rewriter: Any | None = None,
        cache_dir: Path | str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.standard_dataset_path = (
            Path(standard_dataset_path)
            if standard_dataset_path
            else self.settings.project_root / "evals" / "eval_dataset_50.json"
        )
        self.longtail_dataset_path = (
            Path(longtail_dataset_path)
            if longtail_dataset_path
            else self.settings.project_root / "evals" / "retrieval_longtail_20.json"
        )
        self.manager = SemanticManager(
            semantic_dir or self.settings.resolved_semantic_dir
        )
        self._tmp_cache_ctx: tempfile.TemporaryDirectory[str] | None = None
        if cache_dir is not None:
            self.cache_dir = Path(cache_dir)
        else:
            self._tmp_cache_ctx = tempfile.TemporaryDirectory(prefix="wxpay_ret_ablation_")
            self.cache_dir = Path(self._tmp_cache_ctx.name)

        self.embedder = embedder
        if self.embedder is None and self.settings.embedding_api_key:
            self.embedder = OpenAICompatibleEmbedder(
                base_url=self.settings.embedding_base_url,
                api_key=self.settings.embedding_api_key,
                model=self.settings.embedding_model,
                timeout_seconds=max(self.settings.embedding_timeout_seconds, 10.0),
            )

        self.query_rewriter = query_rewriter
        if self.query_rewriter is None and self.settings.openai_api_key:
            self.query_rewriter = FastQueryRewriter(
                base_url=self.settings.openai_base_url,
                api_key=self.settings.openai_api_key,
                model=self.settings.fast_model,
                timeout_seconds=max(self.settings.query_rewrite_timeout_seconds, 10.0),
            )

    def load_splits(self) -> dict[str, list[dict[str, Any]]]:
        raw_50 = json.loads(self.standard_dataset_path.read_text(encoding="utf-8"))
        standard_30 = [
            c for c in raw_50 if str(c.get("intent")) in ("I1", "I2", "I3")
        ]
        longtail_20 = json.loads(
            self.longtail_dataset_path.read_text(encoding="utf-8")
        )
        return {
            "standard_30": standard_30,
            "longtail_20": longtail_20,
        }

    def run(
        self,
        *,
        max_standard: int | None = None,
        max_longtail: int | None = None,
        top_k: int = 6,
    ) -> RetrievalAblationReport:
        splits = self.load_splits()
        if max_standard is not None:
            splits["standard_30"] = splits["standard_30"][:max_standard]
        if max_longtail is not None:
            splits["longtail_20"] = splits["longtail_20"][:max_longtail]

        catalog = self.manager.get_catalog()
        r1 = CatalogRetriever(
            self.manager,
            settings=self.settings,
            embedder=None,
            query_rewriter=None,
            cache_dir=self.cache_dir,
        )
        r2 = CatalogRetriever(
            self.manager,
            settings=self.settings,
            embedder=self.embedder,
            query_rewriter=None,
            cache_dir=self.cache_dir,
        )
        r3 = CatalogRetriever(
            self.manager,
            settings=self.settings,
            embedder=self.embedder,
            query_rewriter=self.query_rewriter,
            cache_dir=self.cache_dir,
        )

        # 预热 R2 的 56 表向量缓存（单独记录冷启动耗时，稳态复用 .npz）
        t_cold = time.perf_counter()
        if self.embedder is not None:
            r2._ensure_index()
            r2._ensure_embeddings(r2._doc_texts, r2._tables, catalog.version)
        cold_ms = round((time.perf_counter() - t_cold) * 1000.0, 2)

        retrievers = [
            ("R1_BM25_ONLY", r1),
            ("R2_BM25_BGE_M3_RRF", r2),
            ("R3_HYBRID_RRF_REWRITE", r3),
        ]

        all_details: list[RetrievalCaseDetail] = []
        summaries: list[RetrievalGroupSummary] = []

        for split_name, cases in splits.items():
            r1_ranks: dict[str, int | None] = {}
            r1_summary: RetrievalGroupSummary | None = None

            for group_name, retriever in retrievers:
                group_details: list[RetrievalCaseDetail] = []
                for case in cases:
                    cid = str(case["case_id"])
                    query = str(case["query"])
                    expected = [str(t) for t in case.get("expected_tables", [])]
                    expected_set = set(expected)

                    t0 = time.perf_counter()
                    out = retriever.search_catalog(query, top_k=top_k)
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                    rank: int | None = None
                    for idx, hit in enumerate(out.hits, start=1):
                        if hit.table_name in expected_set:
                            rank = idx
                            break

                    sigs = dict(out.confidence_signals or {})
                    detail = RetrievalCaseDetail(
                        case_id=cid,
                        split=split_name,
                        group=group_name,
                        query=query,
                        expected_tables=expected,
                        top1_table=out.hits[0].table_name if out.hits else None,
                        top3_tables=[h.table_name for h in out.hits[:3]],
                        table_rank=rank,
                        retrieval_mode=out.retrieval_mode,
                        rewritten_query=out.rewritten_query,
                        low_confidence=out.low_confidence,
                        initial_low_confidence=bool(
                            sigs.get("initial_low_confidence", out.low_confidence)
                        ),
                        initial_reason=sigs.get("initial_reason"),
                        confidence_score=out.confidence_score,
                        max_bm25=float(sigs.get("max_bm25") or 0.0),
                        max_vec_sim=sigs.get("max_vec_sim"),
                        top2_margin=float(sigs.get("top2_margin") or 0.0),
                        latency_ms=elapsed_ms,
                    )
                    group_details.append(detail)
                    all_details.append(detail)
                    if group_name == "R1_BM25_ONLY":
                        r1_ranks[cid] = rank

                total = len(group_details)
                r_at_1 = (
                    sum(1 for d in group_details if d.table_rank == 1) / total
                    if total
                    else 0.0
                )
                r_at_3 = (
                    sum(
                        1
                        for d in group_details
                        if d.table_rank is not None and d.table_rank <= 3
                    )
                    / total
                    if total
                    else 0.0
                )
                mrr = (
                    sum(
                        (1.0 / d.table_rank) if d.table_rank else 0.0
                        for d in group_details
                    )
                    / total
                    if total
                    else 0.0
                )
                rescues = sum(
                    1
                    for d in group_details
                    if r1_ranks.get(d.case_id) != 1 and d.table_rank == 1
                )
                regressions = sum(
                    1
                    for d in group_details
                    if r1_ranks.get(d.case_id) == 1 and d.table_rank != 1
                )
                rw_cnt = sum(1 for d in group_details if d.rewritten_query)
                reason_counts: dict[str, int] = {}
                for d in group_details:
                    if d.initial_reason:
                        reason_counts[d.initial_reason] = (
                            reason_counts.get(d.initial_reason, 0) + 1
                        )
                latencies = [d.latency_ms for d in group_details]

                summary = RetrievalGroupSummary(
                    group=group_name,
                    split=split_name,
                    total_cases=total,
                    recall_at_1=round(r_at_1, 4),
                    recall_at_3=round(r_at_3, 4),
                    mrr=round(mrr, 4),
                    delta_recall_at_1_vs_r1=round(
                        r_at_1 - (r1_summary.recall_at_1 if r1_summary else r_at_1), 4
                    ),
                    delta_mrr_vs_r1=round(
                        mrr - (r1_summary.mrr if r1_summary else mrr), 4
                    ),
                    rescues_vs_r1=rescues if group_name != "R1_BM25_ONLY" else 0,
                    regressions_vs_r1=regressions if group_name != "R1_BM25_ONLY" else 0,
                    rewrite_trigger_count=rw_cnt,
                    rewrite_trigger_rate=round(rw_cnt / total, 4) if total else 0.0,
                    low_conf_reasons=reason_counts,
                    p50_latency_ms=_percentile(latencies, 0.50),
                    p95_latency_ms=_percentile(latencies, 0.95),
                )
                if group_name == "R1_BM25_ONLY":
                    r1_summary = summary
                summaries.append(summary)

        emb_name = str(
            getattr(self.embedder, "model", self.settings.embedding_model)
            if self.embedder is not None
            else "disabled"
        )
        rw_name = str(
            getattr(self.query_rewriter, "model", self.settings.fast_model)
            if self.query_rewriter is not None
            else "disabled"
        )
        return RetrievalAblationReport(
            generated_at=datetime.now(timezone.utc).isoformat(),
            semantic_version=catalog.version,
            catalog_table_count=len(catalog.tables),
            embedding_model=emb_name,
            rewrite_model=rw_name,
            catalog_embed_cold_ms=cold_ms,
            summaries=summaries,
            case_details=all_details,
        )

    @staticmethod
    def render_markdown(report: RetrievalAblationReport) -> str:
        lines: list[str] = [
            "# wxpay-data-agent 三组选表检索实测消融报告",
            "",
            (
                f"> 生成时间：`{report.generated_at}` | 语义层版本：`{report.semantic_version}`（{report.catalog_table_count} 张混杂表）"
                f" | 向量模型：`{report.embedding_model}`（56 表目录冷编码耗时：`{report.catalog_embed_cold_ms}ms`，后续稳态复用 `.npz` 缓存）"
                f" | 改写模型：`{report.rewrite_model}`"
            ),
            "",
        ]

        def _fmt_summary_table(title: str, split: str) -> None:
            sub = [s for s in report.summaries if s.split == split]
            if not sub:
                return
            lines.extend(
                [
                    f"## {title}",
                    "",
                    "| 实验组 | 样本数 | `Recall@1` | `Recall@3` | `MRR` | `ΔRecall@1 (vs R1)` | `ΔMRR (vs R1)` | 挽回 / 退化 | 改写触发率 | `P50 / P95` 延迟 (ms) |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for s in sub:
                dr1 = f"{s.delta_recall_at_1_vs_r1:+.1%}" if s.group != "R1_BM25_ONLY" else "-"
                dmrr = f"{s.delta_mrr_vs_r1:+.4f}" if s.group != "R1_BM25_ONLY" else "-"
                rr = f"+{s.rescues_vs_r1} / -{s.regressions_vs_r1}" if s.group != "R1_BM25_ONLY" else "-"
                lines.append(
                    f"| `{s.group}` | {s.total_cases} | **{s.recall_at_1:.1%}** | {s.recall_at_3:.1%} | **{s.mrr:.4f}** | {dr1} | {dmrr} | {rr} | {s.rewrite_trigger_rate:.1%} ({s.rewrite_trigger_count}/{s.total_cases}) | {s.p50_latency_ms} / {s.p95_latency_ms} |"
                )
            lines.append("")

        _fmt_summary_table("1. 规范基准集（30 道业务题 `standard_30`，含 56 张混杂表）", "standard_30")
        _fmt_summary_table("2. 长尾口语集（20 道低词面重合口语 `longtail_20`，覆盖全 6 张物理真表）", "longtail_20")

        # 规范集差异样本（若 R2/R3 相对 R1 有挽回或退化）
        std_by_case: dict[str, dict[str, RetrievalCaseDetail]] = {}
        for d in report.case_details:
            if d.split == "standard_30":
                std_by_case.setdefault(d.case_id, {})[d.group] = d
        std_diffs = []
        for cid, gmap in std_by_case.items():
            d1 = gmap.get("R1_BM25_ONLY")
            d2 = gmap.get("R2_BM25_BGE_M3_RRF")
            d3 = gmap.get("R3_HYBRID_RRF_REWRITE")
            if d1 and ((d2 and d2.table_rank != d1.table_rank) or (d3 and d3.table_rank != d1.table_rank)):
                std_diffs.append((cid, d1, d2, d3))

        lines.append("## 3. 规范集 Rank 变化明细（验证混合召回与改写是否误伤规范查询）")
        lines.append("")
        if not std_diffs:
            lines.append("- 三组在 `standard_30` 上每道题的命中排名完全一致，**0 例退化**。")
        else:
            lines.extend(
                [
                    "| 题号 | 期望表 | R1 Top1(rank) | R2 Top1(rank) | R3 Top1(rank) | 改写触发词 |",
                    "| --- | --- | --- | --- | --- | --- |",
                ]
            )
            for cid, d1, d2, d3 in std_diffs:
                r1_s = f"{d1.top1_table} (#{d1.table_rank})"
                r2_s = f"{d2.top1_table} (#{d2.table_rank})" if d2 else "-"
                r3_s = f"{d3.top1_table} (#{d3.table_rank})" if d3 else "-"
                rw_s = d3.rewritten_query or "-" if d3 else "-"
                lines.append(
                    f"| `{cid}` | `{', '.join(d1.expected_tables)}` | `{r1_s}` | `{r2_s}` | `{r3_s}` | {rw_s} |"
                )
        lines.append("")

        # 长尾 20 题逐题明细
        lt_by_case: dict[str, dict[str, RetrievalCaseDetail]] = {}
        for d in report.case_details:
            if d.split == "longtail_20":
                lt_by_case.setdefault(d.case_id, {})[d.group] = d
        if lt_by_case:
            lines.extend(
                [
                    "## 4. 长尾口语 20 题逐题对照（`R1` vs `R2` vs `R3`）",
                    "",
                    "| 题号 | 目标真表 | R1 纯BM25 (Top1/rank) | R2 +BGE-M3 RRF (Top1/rank) | R3 +低置信改写 (Top1/rank) | 触发原因 / 改写关键词 |",
                    "| --- | --- | --- | --- | --- | --- |",
                ]
            )
            for cid, gmap in lt_by_case.items():
                d1 = gmap["R1_BM25_ONLY"]
                d2 = gmap["R2_BM25_BGE_M3_RRF"]
                d3 = gmap["R3_HYBRID_RRF_REWRITE"]
                r1_s = f"{d1.top1_table or 'None'} (#{d1.table_rank})"
                r2_s = f"{d2.top1_table or 'None'} (#{d2.table_rank})"
                r3_s = f"{d3.top1_table or 'None'} (#{d3.table_rank})"
                rw = d3.rewritten_query or "-"
                reason = d3.initial_reason or "confident"
                lines.append(
                    f"| `{cid}` | `{d1.expected_tables[0]}` | `{r1_s}` | `{r2_s}` | `{r3_s}` | `{reason}` / {rw} |"
                )
            lines.append("")

        return "\n".join(lines)

    def close(self) -> None:
        if self._tmp_cache_ctx is not None:
            self._tmp_cache_ctx.cleanup()
            self._tmp_cache_ctx = None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 3-way retrieval ablation benchmark.")
    parser.add_argument(
        "--output",
        type=str,
        default="evals/retrieval_ablation_report.md",
        help="Markdown report output path",
    )
    parser.add_argument("--max-standard", type=int, default=None)
    parser.add_argument("--max-longtail", type=int, default=None)
    args = parser.parse_args(argv)

    runner = RetrievalAblationRunner()
    try:
        report = runner.run(
            max_standard=args.max_standard,
            max_longtail=args.max_longtail,
        )
        md = runner.render_markdown(report)
        out_path = Path(args.output)
        if not out_path.is_absolute():
            out_path = runner.settings.project_root / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(md)
    finally:
        runner.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
