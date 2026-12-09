"""Unit tests for Phase 2: Versioned Semantic Layer, BM25 Funnel Retriever, CI Gate, and Rollback."""

import shutil
from pathlib import Path

import pytest
import yaml

from wxpay_data_agent.config import get_settings
from wxpay_data_agent.data_gen.build_warehouse import build_warehouse
from wxpay_data_agent.schemas import UserRole
from wxpay_data_agent.semantic import (
    CatalogRetriever,
    SemanticManager,
    validate_semantic_release,
)


@pytest.fixture(scope="module")
def warehouse_db(tmp_path_factory) -> Path:
    db_path = tmp_path_factory.mktemp("wh") / "test_wh.duckdb"
    build_warehouse(db_path=db_path, seed=42)
    return db_path


def _copy_semantic_tree(tmp_path: Path) -> Path:
    src_dir = get_settings().resolved_semantic_dir
    dst_dir = tmp_path / "semantic_layer"
    shutil.copytree(src_dir, dst_dir)
    return dst_dir


def test_catalog_inventory_and_ci_pass(warehouse_db: Path):
    mgr = SemanticManager()
    cat = mgr.get_catalog()
    assert cat.version == "v1.0.0"

    physical = [t for t in cat.tables if t.is_physical]
    virtual = [t for t in cat.tables if not t.is_physical]
    assert len(physical) == 6
    assert len(virtual) == 50
    assert len(cat.tables) == 56
    assert len(cat.metrics) == 7

    report = validate_semantic_release(
        version="v1.0.0", warehouse_db_path=warehouse_db
    )
    assert report.passed is True, report.model_dump_json(indent=2)
    assert len(report.checks) == 4
    assert all(c.passed for c in report.checks)


def test_bm25_funnel_wide_table_first_and_synonyms():
    mgr = SemanticManager()
    retriever = CatalogRetriever(mgr)

    # Synonym normalization: 深分 -> 华南, 扫码 -> SCAN_QR, 转化率 -> valid_pay_success_rate
    norm_q, applied = mgr.normalize_query("深分昨天扫码转化率怎么样？")
    assert applied.get("深分") == "华南"
    assert applied.get("扫码") == "SCAN_QR"
    assert applied.get("转化率") == "有效支付成功率" or applied.get("转化率") == "valid_pay_success_rate"

    # Wide table must outrank detail parent table & backup/legacy distractors
    res = retriever.search_catalog("深分昨天扫码有效支付成功率怎么算，跌了多少？", top_k=6)
    assert "valid_pay_success_rate" in res.matched_metrics
    assert len(res.hits) >= 3
    assert res.hits[0].table_name == "dws_pay_channel_daily"
    assert res.hits[0].is_physical is True
    assert "dwd_pay_order_detail" in res.hits[0].upstream_parents

    # Ensure progressive disclosure omits full column dict from SearchCatalogOutput
    assert not hasattr(res.hits[0], "columns")

    # Merchant GMV query hits ads_merchant_gmv_daily above raw detail tables
    res_m = retriever.search_catalog("按行业查一下头部商户净交易额排名", top_k=5)
    top_names = [h.table_name for h in res_m.hits[:2]]
    assert "ads_merchant_gmv_daily" in top_names

    # Virtual domain query still retrieves virtual tables cleanly
    res_coupon = retriever.search_catalog("营销代金券核销 ROI 怎么样", top_k=5)
    assert any("coupon" in h.table_name for h in res_coupon.hits)


def test_inspect_table_progressive_disclosure_and_rbac():
    retriever = CatalogRetriever()

    # Analyst cannot access dwd_ detail tables
    denied = retriever.inspect_table("dwd_pay_order_detail", UserRole.ANALYST)
    assert denied.accessible is False
    assert denied.columns == []
    assert "dws_pay_channel_daily" in denied.downstream_children
    assert any("RBAC" in w for w in denied.warnings)

    # Engineer can inspect dwd_pay_order_detail with PII/partition/1:N warnings
    allowed = retriever.inspect_table("dwd_pay_order_detail", UserRole.ENGINEER)
    assert allowed.accessible is True
    assert allowed.partition_column == "dt"
    pii_cols = {c["name"] for c in allowed.columns if c["is_pii"]}
    assert pii_cols == {"user_phone", "bank_card_no"}
    assert any("1:N" in w for w in allowed.warnings)


def test_ci_gate_catches_broken_column_cycle_and_golden_failure(
    tmp_path: Path, warehouse_db: Path
):
    sem_dir = _copy_semantic_tree(tmp_path)
    rel_v2 = sem_dir / "releases" / "v1.0.1"
    shutil.copytree(sem_dir / "releases" / "v1.0.0", rel_v2)

    # 1. Inject non-existent physical column + cyclic lineage + failing golden SQL
    models_path = rel_v2 / "models.yaml"
    models_data = yaml.safe_load(models_path.read_text(encoding="utf-8"))
    models_data["version"] = "v1.0.1"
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

    golden_path = rel_v2 / "golden_sqls.yaml"
    golden_data = yaml.safe_load(golden_path.read_text(encoding="utf-8"))
    golden_data["golden_sqls"][0]["min_value"] = 0.9999
    golden_path.write_text(
        yaml.safe_dump(golden_data, allow_unicode=True), encoding="utf-8"
    )

    report = validate_semantic_release(
        version="v1.0.1", semantic_dir=sem_dir, warehouse_db_path=warehouse_db
    )
    assert report.passed is False
    failed_checks = {c.check_name for c in report.checks if not c.passed}
    assert "2_physical_warehouse_sync" in failed_checks
    assert "3_lineage_dag_acyclic" in failed_checks
    assert "4_golden_sql_regression" in failed_checks

    # switch_version with validator gate must reject v1.0.1 and keep v1.0.0 active
    mgr = SemanticManager(semantic_dir=sem_dir)
    with pytest.raises(ValueError, match="Validation gate rejected"):
        mgr.switch_version(
            "v1.0.1",
            validator_fn=lambda v: validate_semantic_release(
                v, semantic_dir=sem_dir, warehouse_db_path=warehouse_db
            ).passed,
        )
    assert mgr.get_active_version() == "v1.0.0"


def test_atomic_version_switch_and_rollback(tmp_path: Path, warehouse_db: Path):
    sem_dir = _copy_semantic_tree(tmp_path)
    rel_v2 = sem_dir / "releases" / "v1.0.1"
    shutil.copytree(sem_dir / "releases" / "v1.0.0", rel_v2)

    # Modify v1.0.1 cleanly (add a benign alias)
    models_path = rel_v2 / "models.yaml"
    models_data = yaml.safe_load(models_path.read_text(encoding="utf-8"))
    models_data["version"] = "v1.0.1"
    models_data["entity_synonyms"]["扫码付"] = "SCAN_QR"
    models_path.write_text(
        yaml.safe_dump(models_data, allow_unicode=True), encoding="utf-8"
    )

    mgr = SemanticManager(semantic_dir=sem_dir)
    gate = lambda v: validate_semantic_release(
        v, semantic_dir=sem_dir, warehouse_db_path=warehouse_db
    ).passed

    mgr.switch_version("v1.0.1", validator_fn=gate)
    assert mgr.get_active_version() == "v1.0.1"
    assert mgr.get_catalog().entity_synonyms["扫码付"] == "SCAN_QR"

    # 5-minute atomic rollback back to v1.0.0
    old_ver, new_ver = mgr.rollback(validator_fn=gate)
    assert old_ver == "v1.0.1"
    assert new_ver == "v1.0.0"
    assert mgr.get_active_version() == "v1.0.0"
    assert "扫码付" not in mgr.get_catalog().entity_synonyms
