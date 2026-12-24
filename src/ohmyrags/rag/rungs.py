"""九档 RAG 的计划表与 adaptive 规则路由。"""

from __future__ import annotations

RUNGS: dict[str, list[str]] = {
    "r0_dense": ["retrieve_dense", "generate"],
    "r1_hybrid": ["retrieve_hybrid", "fuse_rrf", "generate"],
    "r2_rerank": ["retrieve_hybrid", "fuse_rrf", "rerank", "generate"],
    "r3_hyde": ["hyde", "retrieve_hybrid", "fuse_rrf", "rerank", "generate"],
    "r4_multiquery": [
        "rewrite_multi_query", "retrieve_multi", "fuse_rrf", "rerank", "generate",
    ],
    "r5_contextual": ["retrieve_contextual", "fuse_rrf", "rerank", "generate"],
    "r6_raptor": ["retrieve_raptor", "fuse_rrf", "rerank", "generate"],
    "r7_crag": ["retrieve_hybrid", "fuse_rrf", "rerank", "grade", "generate"],
    "r8_agentic": ["retrieve_agentic", "rerank", "verify", "generate"],
}

ADAPTIVE = "adaptive"
ALL_RUNGS = list(RUNGS) + [ADAPTIVE]

RUNG_LABELS: dict[str, str] = {
    "r0_dense": "Naive RAG (dense top-k)",
    "r1_hybrid": "Hybrid BM25 + dense + RRF",
    "r2_rerank": "Hybrid + RRF + bge-reranker",
    "r3_hyde": "HyDE hypothetical answer + hybrid + rerank",
    "r4_multiquery": "Multi-query + RRF + rerank",
    "r5_contextual": "Contextual Retrieval",
    "r6_raptor": "RAPTOR summary tree",
    "r7_crag": "CRAG grade + rewrite/abstain",
    "r8_agentic": "Agentic ReAct",
    "adaptive": "Adaptive router",
}


def adaptive_plan(question: str, qtype: str | None = None) -> tuple[str, str]:
    """按题型与问题长度选择 rung，返回 (rung, 路由原因)。"""
    if qtype == "multi":
        return "r8_agentic", "type=multi"
    if qtype in {"none", "no_answer", "abstain"}:
        return "r7_crag", "type=no_answer"
    if qtype == "global":
        return "r6_raptor", "type=global"
    if len(question) > 60:
        return "r4_multiquery", "long_question"
    return "r1_hybrid", "default"


def resolve_rungs(value: str) -> list[str]:
    """把 CLI 的 'all' 或逗号分隔 rung 名解析为列表并校验。"""
    if value.strip() == "all":
        return list(ALL_RUNGS)
    names = [x.strip() for x in value.split(",") if x.strip()]
    unknown = [x for x in names if x not in ALL_RUNGS]
    if unknown:
        raise ValueError(f"unknown rung(s): {', '.join(unknown)}")
    return names
