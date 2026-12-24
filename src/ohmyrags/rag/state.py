"""LangGraph 状态定义。"""

from __future__ import annotations

from typing import TypedDict


class RAGState(TypedDict, total=False):
    """单次问答的状态；字段由 plan/dispatch 与各节点逐步写入。"""

    question: str
    rung: str
    plan: list[str]
    cursor: int
    query_variants: list[str]
    dense_hits: list[dict]
    bm25_hits: list[dict]
    multi_hits: list[list[dict]]
    candidates: list[dict]
    hits: list[dict]
    context: str
    answer: str
    abstained: bool
    citations: list[str]
    usage: dict
    trajectory: list[dict]
