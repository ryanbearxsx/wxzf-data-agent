"""Phase 2 tests: Headless BI Semantic Layer v1.1.0, BM25 Dimension Routing, Compiler, CI & Rollback."""

import shutil
from pathlib import Path

import pytest
import yaml

from wxpay_data_agent.config import get_settings
from wxpay_data_agent.data_gen.build_warehouse import build_warehouse
from wxpay_data_agent.schemas import TableStatus, UserRole
from wxpay_data_agent.semantic import (
    CatalogRetriever,
    SemanticCompiler,
    SemanticManager,
    validate_semantic_release,
)


@pytest.fixture(scope="module")
def warehouse_db(tmp_path_factory) -> Path:
    db_path = tmp_path_factory.mktemp("wh") / "test_wh.duckdb"
    build_warehouse(db_path=db_path, seed=42, scale="small")
    return db_path


def _copy_semantic_tree(tmp_path: Path) -> Path:
    src_dir = get_settings().resolved_semantic_dir
    dst_dir = tmp_path / "semantic_layer"
    shutil.copytree(src_dir, dst_dir)
    return dst_dir


def test_catalog_inventory_and_five_check_ci_pass(warehouse_db: Path):
    mgr = SemanticManager()
    assert mgr.get_active_version() == "v1.1.0"
    cat = mgr.get_catalog()
    assert cat.version == "v1.1.0"

    physical = [t for t in cat.tables if t.is_physical]
    virtual = [t for t in cat.tables if not t.is_physical]
    assert len(physical) == 6
    assert len(virtual) == 50
    assert len(cat.tables) == 56
    assert len(cat.metrics) == 10
    assert len(cat.column_lineage) >= 10

    # Both v1.0.0 and v1.1.0 pass the 5-check CI gate cleanly
    for ver in ("v1.0.0", "v1.1.0"):
        report = validate_semantic_release(version=ver, warehouse_db_path=warehouse_db)
        assert report.passed is True, report.model_dump_json(indent=2)
        assert len(report.checks) == 5
        assert all(c.passed for c in report.checks)


def test_dimension_aware_bm25_routing_without_is_physical_bias():
    mgr = SemanticManager()
    retriever = CatalogRetriever(mgr)

    # Synonym normalization with authentic WeChat Pay codes
    norm_q, applied = mgr.normalize_query("深分昨天付款码转化率怎么样？")
    assert applied.get("深分") == "华南"
    assert applied.get("付款码") == "MICROPAY"
    assert applied.get("转化率") == "valid_pay_success_rate"

    # Query asking about channel/payment-mode success rate hits dws_pay_channel_daily #1
    res_channel = retriever.search_catalog("深分昨天付款码在建行通道的有效支付成功率怎么算？", top_k=6)
    assert "valid_pay_success_rate" in res_channel.matched_metrics
    assert res_channel.hits[0].table_name == "dws_pay_channel_daily"
    assert not hasattr(res_channel.hits[0], "columns")

    # Query asking about INDUSTRY (餐饮行业) success rate MUST route ads_merchant_gmv_daily #1!
    res_industry = retriever.search_catalog("昨天华南区餐饮行业的有效支付成功率是多少？", top_k=6)
    assert "valid_pay_success_rate" in res_industry.matched_metrics
    assert res_industry.hits[0].table_name == "ads_merchant_gmv_daily"

    # Deprecated / draft distractors ranked below active daily tables
    hit_names = [h.table_name for h in res_channel.hits]
    assert "ads_pay_channel_summary_v1" not in hit_names[:2]
    assert "dws_pay_channel_hourly" not in hit_names[:2]


def test_headless_bi_compiler_lineage_and_join_path():
    mgr = SemanticManager()
    compiler = SemanticCompiler(mgr)

    # 1. Industry dimension routes to ads_merchant_gmv_daily automatically
    comp_ind = compiler.compile_query(
        metrics=["valid_pay_success_rate", "net_gmv"],
        dimensions=["industry"],
        where_clauses=["dt = '2026-11-28'", "region = '华南'"],
        role=UserRole.ANALYST,
    )
    assert comp_ind.target_table == "ads_merchant_gmv_daily"
    assert "SUM(CASE WHEN order_status" not in comp_ind.sql  # uses pre-aggregated formula

    # 2. Error code dimension routes to dwd_pay_order_detail for ENGINEER, blocked for ANALYST
    with pytest.raises(ValueError, match="No accessible semantic table"):
        compiler.compile_query(
            metrics=["valid_pay_success_rate"],
            dimensions=["error_code"],
            role=UserRole.ANALYST,
        )
    comp_eng = compiler.compile_query(
        metrics=["valid_pay_success_rate"],
        dimensions=["error_code"],
        where_clauses=["dt = '2026-11-28'", "region = '华南'"],
        role=UserRole.ENGINEER,
    )
    assert comp_eng.target_table == "dwd_pay_order_detail"
    assert "USER_CANCELLED" in comp_eng.sql

    # 3. Dimension needing dim_merchant_channel (isv_id) triggers BFS join path
    comp_isv = compiler.compile_query(
        metrics=["net_gmv"],
        dimensions=["isv_id"],
        where_clauses=["dt = '2026-11-28'"],
        role=UserRole.ANALYST,
    )
    assert "dim_merchant_channel" in comp_isv.joined_tables
    assert "JOIN dim_merchant_channel" in comp_isv.sql

    # 4. Column-level lineage trace reaches parent dwd_ tables
    edges = mgr.trace_column_lineage("dws_pay_channel_daily", "net_gmv")
    sources = {(e.source_table, e.source_column) for e in edges}
    assert ("dwd_pay_order_detail", "order_amount") in sources
    assert ("dwd_refund_detail", "refund_amount") in sources


def test_inspect_table_progressive_disclosure_and_rls_notice():
    retriever = CatalogRetriever()

    denied = retriever.inspect_table("dwd_pay_order_detail", UserRole.ANALYST)
    assert denied.accessible is False
    assert denied.columns == []
    assert "dws_pay_channel_daily" in denied.downstream_children

    huanan = retriever.inspect_table("dws_pay_channel_daily", UserRole.ANALYST_HUANAN)
    assert huanan.accessible is True
    assert any("RLS" in w for w in huanan.warnings)

    allowed = retriever.inspect_table("dwd_pay_order_detail", UserRole.ENGINEER)
    assert allowed.accessible is True
    assert {c["name"] for c in allowed.columns if c["is_pii"]} == {
        "user_phone",
        "bank_card_no",
    }
    assert any("1:N" in w for w in allowed.warnings)


def test_ci_gate_catches_column_drift_cycle_and_parity_failure(
    tmp_path: Path, warehouse_db: Path
):
    sem_dir = _copy_semantic_tree(tmp_path)
    rel_v2 = sem_dir / "releases" / "v1.2.0"
    shutil.copytree(sem_dir / "releases" / "v1.1.0", rel_v2)

    # Break column sync, add lineage cycle, and corrupt dwd formula parity
    models_path = rel_v2 / "models.yaml"
    models_data = yaml.safe_load(models_path.read_text(encoding="utf-8"))
    models_data["version"] = "v1.2.0"
    models_data["tables"][0]["columns"].append(
        {"name": "ghost_nonexistent_col", "data_type": "VARCHAR", "description": "bad"}
    )
    models_path.write_text(
        yaml.safe_dump(models_data, allow_unicode=True), encoding="utf-8"
    )

    rels_path = rel_v2 / "relationships.yaml"
    rels_data = yaml.safe_load(rels_path.read_text(encoding="utf-8"))
    rels_data["lineage_edges"].append(
        {
            "parent_table": "dws_pay_channel_daily",
            "child_table": "dwd_pay_order_detail",
            "transform_summary": "illegal cycle",
        }
    )
    rels_path.write_text(
        yaml.safe_dump(rels_data, allow_unicode=True), encoding="utf-8"
    )

    metrics_path = rel_v2 / "metrics.yaml"
    metrics_data = yaml.safe_load(metrics_path.read_text(encoding="utf-8"))
    # Corrupt dwd formula parity by omitting USER_CANCELLED filter
    metrics_data["metrics"][0]["candidate_tables"][2]["formula_sql"] = (
        "ROUND(SUM(CASE WHEN order_status = 'SUCCESS' THEN 1 ELSE 0 END) * 1.0 / COUNT(*), 6)"
    )
    metrics_path.write_text(
        yaml.safe_dump(metrics_data, allow_unicode=True), encoding="utf-8"
    )

    report = validate_semantic_release(
        version="v1.2.0", semantic_dir=sem_dir, warehouse_db_path=warehouse_db
    )
    assert report.passed is False
    failed_checks = {c.check_name for c in report.checks if not c.passed}
    assert "2_physical_warehouse_sync" in failed_checks
    assert "3_lineage_dag_acyclic" in failed_checks
    assert "5_cross_layer_metric_parity" in failed_checks


def test_atomic_rollback_from_v1_1_0_to_v1_0_0(
    tmp_path: Path, warehouse_db: Path
):
    sem_dir = _copy_semantic_tree(tmp_path)
    mgr = SemanticManager(semantic_dir=sem_dir)
    gate = lambda v: validate_semantic_release(
        v, semantic_dir=sem_dir, warehouse_db_path=warehouse_db
    ).passed

    assert mgr.get_active_version() == "v1.1.0"
    assert len(mgr.get_catalog().metrics) == 10

    old_ver, new_ver = mgr.rollback(validator_fn=gate)
    assert old_ver == "v1.1.0"
    assert new_ver == "v1.0.0"
    assert mgr.get_active_version() == "v1.0.0"
    assert len(mgr.get_catalog().metrics) == 7

    mgr.switch_version("v1.1.0", validator_fn=gate)
    assert mgr.get_active_version() == "v1.1.0"


def test_hybrid_rrf_retrieves_zero_lexical_overlap_query_and_caches_npz(
    tmp_path: Path,
):
    import numpy as np

    class _MockEmbedder:
        model = "mock-bge-m3"

        def __init__(self) -> None:
            self.calls: list[int] = []

        def embed(self, texts: list[str]) -> np.ndarray:
            self.calls.append(len(texts))
            vecs: list[list[float]] = []
            for t in texts:
                if "dws_pay_channel_daily" in t or "墙上贴纸扫一扫" in t:
                    vecs.append([0.98, 0.15, 0.0, 0.0])
                elif "ads_merchant_gmv_daily" in t:
                    vecs.append([0.30, 0.90, 0.0, 0.0])
                else:
                    vecs.append([0.05, 0.05, 0.99, 0.0])
            mat = np.asarray(vecs, dtype=np.float32)
            return mat / np.linalg.norm(mat, axis=1, keepdims=True)

    mgr = SemanticManager()
    colloquial_q = "顾客拿手机对着墙上贴纸扫一扫付钱顺不顺畅"

    # Pure BM25 cannot accurately put dws_pay_channel_daily at Top-1 on zero-domain-term slang
    bm25_only = CatalogRetriever(mgr, cache_dir=tmp_path)
    bm25_out = bm25_only.search_catalog(colloquial_q, top_k=6)
    assert bm25_out.retrieval_mode == "bm25"
    assert not bm25_out.hits or bm25_out.hits[0].table_name != "dws_pay_channel_daily"

    # Hybrid RRF brings dws_pay_channel_daily to Top-1 and caches .npz on disk
    embedder = _MockEmbedder()
    hybrid = CatalogRetriever(mgr, embedder=embedder, cache_dir=tmp_path)
    out1 = hybrid.search_catalog(colloquial_q, top_k=6)
    assert out1.retrieval_mode == "hybrid_rrf"
    assert out1.hits[0].table_name == "dws_pay_channel_daily"
    assert embedder.calls == [56, 1]
    assert (tmp_path / "catalog_embeddings_v1.1.0.npz").is_file()

    # Fresh retriever instance reuses disk .npz cache (no repeated 56-doc embedding call)
    embedder2 = _MockEmbedder()
    hybrid2 = CatalogRetriever(mgr, embedder=embedder2, cache_dir=tmp_path)
    out2 = hybrid2.search_catalog(colloquial_q, top_k=6)
    assert out2.hits[0].table_name == "dws_pay_channel_daily"
    assert embedder2.calls == [1]


def test_low_confidence_query_rewrite_activates_dimension_routing(tmp_path: Path):
    class _MockRewriter:
        def __init__(self) -> None:
            self.calls = 0

        def rewrite(self, query: str, catalog_hint: str = "") -> str | None:
            self.calls += 1
            return "华南 行业 industry valid_pay_success_rate 有效支付成功率"

    mgr = SemanticManager()
    rewriter = _MockRewriter()
    retriever = CatalogRetriever(
        mgr, query_rewriter=rewriter, cache_dir=tmp_path, rewrite_bm25_threshold=12.0
    )

    # Low-confidence slang triggers 1 rewrite and routes to ads_merchant_gmv_daily via industry binding
    out_slang = retriever.search_catalog("昨天广深买菜卖饭小店收钱畅通度", top_k=6)
    assert rewriter.calls == 1
    assert out_slang.retrieval_mode == "bm25+rewrite"
    assert out_slang.rewritten_query is not None
    assert "valid_pay_success_rate" in out_slang.matched_metrics
    assert out_slang.hits[0].table_name == "ads_merchant_gmv_daily"

    # High-confidence query must NOT invoke extra LLM rewrite calls
    out_normal = retriever.search_catalog(
        "深分昨天付款码在建行通道的有效支付成功率怎么算？", top_k=6
    )
    assert rewriter.calls == 1
    assert out_normal.retrieval_mode == "bm25"
    assert out_normal.rewritten_query is None
    assert out_normal.hits[0].table_name == "dws_pay_channel_daily"


def test_hybrid_and_rewrite_fail_open_gracefully_on_network_error(tmp_path: Path):
    class _FailingEmbedder:
        model = "failing-bge-m3"

        def embed(self, texts: list[str]):
            raise TimeoutError("simulated embedding gateway timeout")

    class _FailingRewriter:
        def rewrite(self, query: str, catalog_hint: str = "") -> str | None:
            raise ConnectionError("simulated rewrite endpoint unreachable")

    retriever = CatalogRetriever(
        SemanticManager(),
        embedder=_FailingEmbedder(),
        query_rewriter=_FailingRewriter(),
        cache_dir=tmp_path,
    )
    out = retriever.search_catalog("深分昨天付款码的有效支付成功率是多少？", top_k=6)
    assert out.retrieval_mode == "bm25"
    assert out.rewritten_query is None
    assert out.hits[0].table_name == "dws_pay_channel_daily"

    # Even zero-hit query with failing embedder & rewriter does not raise
    out_empty = retriever.search_catalog("火星陨石坑拓扑结构", top_k=6)
    assert out_empty.retrieval_mode == "bm25"
    assert out_empty.hits == []
    assert out_empty.low_confidence is True
    assert out_empty.low_confidence_reason == "empty_hits"


def test_retrieval_joint_confidence_and_top2_margin_trigger(tmp_path: Path):
    import numpy as np

    class _MockRewriter:
        def __init__(self) -> None:
            self.calls = 0

        def rewrite(self, query: str, catalog_hint: str = "") -> str | None:
            self.calls += 1
            return "dws_pay_channel_daily valid_pay_success_rate 华南"

    class _StrongVecEmbedder:
        model = "mock-bge-m3-joint"

        def embed(self, texts: list[str]) -> np.ndarray:
            vecs: list[list[float]] = []
            for t in texts:
                if "dws_pay_channel_daily" in t or "强语义无词交集" in t:
                    vecs.append([0.99, 0.05, 0.0, 0.0])
                elif "ads_merchant_gmv_daily" in t:
                    vecs.append([0.10, 0.99, 0.0, 0.0])
                elif "买菜卖饭" in t:
                    vecs.append([0.0, 0.0, 0.45, 0.89])
                else:
                    vecs.append([0.05, 0.10, 0.99, 0.0])
            mat = np.asarray(vecs, dtype=np.float32)
            return mat / np.linalg.norm(mat, axis=1, keepdims=True)

    mgr = SemanticManager()
    rewriter = _MockRewriter()

    # 1. High BM25 + matched metric -> confident, skips rewriter
    ret1 = CatalogRetriever(
        mgr, query_rewriter=rewriter, cache_dir=tmp_path / "c1"
    )
    out_high = ret1.search_catalog("深分昨天付款码的有效支付成功率是多少？", top_k=6)
    assert out_high.low_confidence is False
    assert out_high.low_confidence_reason is None
    assert out_high.confidence_score >= 0.70
    assert rewriter.calls == 0

    # 2. Low BM25 + strong vector cosine (>=0.65) + clear margin -> confident, skips rewriter
    ret2 = CatalogRetriever(
        mgr,
        embedder=_StrongVecEmbedder(),
        query_rewriter=rewriter,
        cache_dir=tmp_path / "c2",
    )
    out_vec_ok = ret2.search_catalog("强语义无词交集问数", top_k=6)
    assert out_vec_ok.hits[0].table_name == "dws_pay_channel_daily"
    assert out_vec_ok.low_confidence is False
    assert out_vec_ok.confidence_signals["max_vec_sim"] >= 0.65
    assert rewriter.calls == 0

    # 3. Low BM25 + weak vector cosine (<0.65) -> weak_lexical_and_semantic triggers rewrite
    ret3 = CatalogRetriever(
        mgr,
        embedder=_StrongVecEmbedder(),
        query_rewriter=rewriter,
        cache_dir=tmp_path / "c3",
    )
    out_weak = ret3.search_catalog("昨天广深买菜卖饭小店收钱畅通度", top_k=6)
    assert rewriter.calls == 1
    assert out_weak.confidence_signals["initial_low_confidence"] is True
    assert out_weak.confidence_signals["initial_reason"] == "weak_lexical_and_semantic"
    assert out_weak.confidence_signals["max_vec_sim"] is not None

    # 4. Close Top-1/Top-2 margin (< threshold) -> top2_ambiguous triggers rewrite & records ambiguous_pair
    ret_amb = CatalogRetriever(
        mgr,
        query_rewriter=None,
        cache_dir=tmp_path / "c4",
        top2_margin_threshold=2.0,
    )
    out_amb_no_rw = ret_amb.search_catalog("净交易额", top_k=6)
    assert out_amb_no_rw.low_confidence is True
    assert out_amb_no_rw.low_confidence_reason == "top2_ambiguous"
    assert len(out_amb_no_rw.confidence_signals["ambiguous_pair"]) == 2

    ret_amb_rw = CatalogRetriever(
        mgr,
        query_rewriter=rewriter,
        cache_dir=tmp_path / "c5",
        top2_margin_threshold=2.0,
    )
    out_amb_rw = ret_amb_rw.search_catalog("净交易额", top_k=6)
    assert rewriter.calls == 2
    assert out_amb_rw.confidence_signals["initial_reason"] == "top2_ambiguous"


def test_retrieval_ablation_runner_three_way_report(tmp_path: Path):
    import numpy as np
    from wxpay_data_agent.evals.retrieval_ablation import RetrievalAblationRunner

    class _MockEmb:
        model = "mock-bge-m3-ablation"

        def embed(self, texts: list[str]) -> np.ndarray:
            vecs: list[list[float]] = []
            for t in texts:
                if "dws_pay_channel_daily" in t or "收钱二维码" in t:
                    vecs.append([0.99, 0.05, 0.0])
                elif "ads_merchant_gmv_daily" in t or "餐馆饭店" in t:
                    vecs.append([0.10, 0.99, 0.0])
                else:
                    vecs.append([0.05, 0.05, 0.99])
            mat = np.asarray(vecs, dtype=np.float32)
            return mat / np.linalg.norm(mat, axis=1, keepdims=True)

    class _MockRw:
        model = "mock-qwen-fast"

        def rewrite(self, query: str, catalog_hint: str = "") -> str | None:
            return "dws_pay_channel_daily ads_merchant_gmv_daily valid_pay_success_rate 行业"

    runner = RetrievalAblationRunner(
        embedder=_MockEmb(),
        query_rewriter=_MockRw(),
        cache_dir=tmp_path / "ab_cache",
    )
    try:
        report = runner.run(max_standard=4, max_longtail=4)
        md = runner.render_markdown(report)
    finally:
        runner.close()

    assert len(report.summaries) == 6
    assert "R1_BM25_ONLY" in md
    assert "R2_BM25_BGE_M3_RRF" in md
    assert "R3_HYBRID_RRF_REWRITE" in md
    assert (tmp_path / "ab_cache" / "catalog_embeddings_v1.1.0.npz").is_file()
