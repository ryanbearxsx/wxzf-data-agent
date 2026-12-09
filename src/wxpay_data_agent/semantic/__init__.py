"""Semantic Layer (MDL), Lineage DAG, BM25 Catalog Retriever, and CI Validator."""

from __future__ import annotations

from typing import Any

__all__ = [
    "CatalogRetriever",
    "GoldenSqlCase",
    "OkapiBM25",
    "SemanticManager",
    "SemanticValidationReport",
    "tokenize_mixed",
    "validate_semantic_release",
]


def __getattr__(name: str) -> Any:
    if name in ("GoldenSqlCase", "SemanticManager"):
        from wxpay_data_agent.semantic.loader import GoldenSqlCase, SemanticManager

        return {"GoldenSqlCase": GoldenSqlCase, "SemanticManager": SemanticManager}[name]
    if name in ("CatalogRetriever", "OkapiBM25", "tokenize_mixed"):
        from wxpay_data_agent.semantic.retriever import (
            CatalogRetriever,
            OkapiBM25,
            tokenize_mixed,
        )

        return {
            "CatalogRetriever": CatalogRetriever,
            "OkapiBM25": OkapiBM25,
            "tokenize_mixed": tokenize_mixed,
        }[name]
    if name in ("SemanticValidationReport", "validate_semantic_release"):
        from wxpay_data_agent.semantic.validator import (
            SemanticValidationReport,
            validate_semantic_release,
        )

        return {
            "SemanticValidationReport": SemanticValidationReport,
            "validate_semantic_release": validate_semantic_release,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
