"""九档 RAG 的计划表（当前支持 r0–r4）。"""

from __future__ import annotations

RUNGS: dict[str, list[str]] = {
    "r0_dense": ["retrieve_dense", "generate"],
    "r1_hybrid": ["retrieve_hybrid", "fuse_rrf", "generate"],
    "r2_rerank": ["retrieve_hybrid", "fuse_rrf", "rerank", "generate"],
    "r3_hyde": ["hyde", "retrieve_hybrid", "fuse_rrf", "rerank", "generate"],
    "r4_multiquery": [
        "rewrite_multi_query", "retrieve_multi", "fuse_rrf", "rerank", "generate",
    ],
}

RUNG_LABELS: dict[str, str] = {
    "r0_dense": "Naive RAG (dense top-k)",
    "r1_hybrid": "Hybrid BM25 + dense + RRF",
    "r2_rerank": "Hybrid + RRF + bge-reranker",
    "r3_hyde": "HyDE hypothetical answer + hybrid + rerank",
    "r4_multiquery": "Multi-query + RRF + rerank",
}


def resolve_rungs(value: str) -> list[str]:
    """把 CLI 的 'all' 或逗号分隔 rung 名解析为列表并校验。"""
    if value.strip() == "all":
        return list(RUNGS)
    names = [x.strip() for x in value.split(",") if x.strip()]
    unknown = [x for x in names if x not in RUNGS]
    if unknown:
        raise ValueError(f"unknown rung(s): {', '.join(unknown)}")
    return names
