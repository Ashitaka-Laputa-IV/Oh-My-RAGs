"""检索 + 生成统一入口：调用 LangGraph 状态机跑指定 rung。"""

from __future__ import annotations

import time

from .context import count_tokens
from .graph import build_graph
from .rungs import RUNGS
from .services import RAGServices


class PipelineError(RuntimeError):
    """不支持的 rung 或检索/生成流程错误。"""


def run_rung(
    question: str,
    rung: str = "r0_dense",
    *,
    dense_index=None,
    bm25_index=None,
    model=None,
    rerank_fn=None,
    services=None,
) -> dict:
    """按指定 rung 回答单题（LangGraph 状态机，支持 r0–r4）。"""
    if not question or not question.strip():
        raise PipelineError("question is empty")
    if rung not in RUNGS:
        raise PipelineError(f"unsupported rung: {rung}")
    services = services or RAGServices(
        dense_index=dense_index,
        bm25_index=bm25_index,
        model=model,
        rerank_fn=rerank_fn,
    )
    started = time.perf_counter()
    graph = build_graph(services)
    state = graph.invoke({"question": question, "rung": rung})
    context = state.get("context", "")
    return {
        "rung": rung,
        "question": question,
        "answer": state.get("answer", "无法回答"),
        "abstained": bool(state.get("abstained", True)),
        "hits": state.get("hits", []),
        "candidates": state.get("candidates", []),
        "context": context,
        "citations": state.get("citations", []),
        "usage": state.get("usage", {"tokens_in": 0, "tokens_out": 0, "llm_calls": 0}),
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "context_tokens": count_tokens(context),
        "trajectory": state.get("trajectory", []),
    }
