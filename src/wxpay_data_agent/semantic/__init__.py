"""Semantic Layer (MDL), Lineage DAG, BM25 Catalog Retriever, Compiler, and CI Validator."""

from __future__ import annotations

from typing import Any

__all__ = [
    "CatalogRetriever",
    "CompiledQueryResult",
    "FastQueryRewriter",
    "GoldenSqlCase",
    "OkapiBM25",
    "OpenAICompatibleEmbedder",
    "SemanticCompiler",
    "SemanticManager",
    "SemanticValidationReport",
    "tokenize_mixed",
    "validate_semantic_release",
]


def __getattr__(name: str) -> Any:
    if name in ("GoldenSqlCase", "SemanticManager"):
        from wxpay_data_agent.semantic.loader import GoldenSqlCase, SemanticManager

        return {"GoldenSqlCase": GoldenSqlCase, "SemanticManager": SemanticManager}[name]
    if name in (
        "CatalogRetriever",
        "FastQueryRewriter",
        "OkapiBM25",
        "OpenAICompatibleEmbedder",
        "tokenize_mixed",
    ):
        from wxpay_data_agent.semantic.retriever import (
            CatalogRetriever,
            FastQueryRewriter,
            OkapiBM25,
            OpenAICompatibleEmbedder,
            tokenize_mixed,
        )

        return {
            "CatalogRetriever": CatalogRetriever,
            "FastQueryRewriter": FastQueryRewriter,
            "OkapiBM25": OkapiBM25,
            "OpenAICompatibleEmbedder": OpenAICompatibleEmbedder,
            "tokenize_mixed": tokenize_mixed,
        }[name]
    if name in ("CompiledQueryResult", "SemanticCompiler"):
        from wxpay_data_agent.semantic.compiler import (
            CompiledQueryResult,
            SemanticCompiler,
        )

        return {
            "CompiledQueryResult": CompiledQueryResult,
            "SemanticCompiler": SemanticCompiler,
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
