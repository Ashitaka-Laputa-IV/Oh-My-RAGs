"""检索 + 生成流水线：计划表 + 普通 Python 节点，支持 r0–r4。"""

from __future__ import annotations

import re
import time

from ..config import (
    MULTI_QUERY_COUNT,
    MULTI_QUERY_RRF_TOP_N,
    RERANK_TOP_N,
    RETRIEVE_TOP_K,
    RRF_TOP_N,
)
from .context import count_tokens
from .fusion import fuse_rrf as rrf_fuse
from .generate import generate_answer, invoke_text, message_usage
from .rungs import RUNGS
from .services import RAGServices

HYDE_PROMPT = """请写一段 150–250 字、维基百科风格的中文段落，内容要像是在回答下面这个问题。
不要解释，不要加标题，直接写段落。

问题：{question}
"""

MULTI_QUERY_PROMPT = f"""把下面的问题改写成 {MULTI_QUERY_COUNT} 个语义相同但措辞不同的中文检索查询。
每行一个，不要编号，不要解释。

问题：{{question}}
"""


class PipelineError(RuntimeError):
    """不支持的 rung 或检索/生成流程错误。"""


def parse_queries(text: str, limit: int = 3) -> list[str]:
    """从 multi-query LLM 回复中按行提取查询，去掉编号/项目符号。"""
    queries: list[str] = []
    for line in (text or "").splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.、)])\s*", "", line).strip()
        if line:
            queries.append(line)
    return queries[:limit]


def _query(state: dict) -> str:
    """取当前检索用查询：HyDE/改写优先 query_variants[0]，否则原问题。"""
    variants = state.get("query_variants") or []
    return variants[0] if variants else state["question"]


def _trace(state: dict, node: str, detail: str) -> None:
    """向 state['trajectory'] 追加一条执行记录。"""
    state.setdefault("trajectory", []).append({"node": node, "detail": detail})


def _merge_usage(a: dict | None, b: dict | None) -> dict:
    """累加两段 usage（tokens_in / tokens_out / llm_calls）。"""
    a = a or {}
    b = b or {}
    return {
        "tokens_in": int(a.get("tokens_in", 0)) + int(b.get("tokens_in", 0)),
        "tokens_out": int(a.get("tokens_out", 0)) + int(b.get("tokens_out", 0)),
        "llm_calls": int(a.get("llm_calls", 0)) + int(b.get("llm_calls", 0)),
    }


# ---------------------------------------------------------------- 节点函数


def retrieve_dense(state: dict, services: RAGServices) -> None:
    """dense 检索 k=RETRIEVE_TOP_K，写入 candidates。"""
    hits = services.dense.search(_query(state), k=RETRIEVE_TOP_K)
    state["candidates"] = hits
    _trace(state, "retrieve_dense", f"{len(hits)} hits")


def retrieve_hybrid(state: dict, services: RAGServices) -> None:
    """BM25 + dense 各取 k=RETRIEVE_TOP_K，分别写入 dense_hits / bm25_hits。"""
    query = _query(state)
    dense = services.dense.search(query, k=RETRIEVE_TOP_K)
    bm25 = services.bm25.search(query, k=RETRIEVE_TOP_K)
    state["dense_hits"] = dense
    state["bm25_hits"] = bm25
    _trace(state, "retrieve_hybrid", f"dense={len(dense)} bm25={len(bm25)}")


def retrieve_multi(state: dict, services: RAGServices) -> None:
    """对每个查询做 hybrid 检索并各自 RRF top-k，结果存 multi_hits。"""
    variants = state.get("query_variants") or [state["question"]]
    multi: list[list[dict]] = []
    for query in variants:
        dense = services.dense.search(query, k=RETRIEVE_TOP_K)
        bm25 = services.bm25.search(query, k=RETRIEVE_TOP_K)
        multi.append(rrf_fuse(dense, bm25, top_n=MULTI_QUERY_RRF_TOP_N))
    state["multi_hits"] = multi
    _trace(state, "retrieve_multi", f"{len(multi)} queries")


def fuse_rrf(state: dict, services: RAGServices) -> None:
    """融合多路结果：优先 multi_hits，否则 dense_hits + bm25_hits。"""
    multi = state.get("multi_hits") or []
    if multi:
        hits = rrf_fuse(*multi, top_n=RRF_TOP_N)
    else:
        hits = rrf_fuse(state.get("dense_hits") or [], state.get("bm25_hits") or [], top_n=RRF_TOP_N)
    state["candidates"] = hits
    _trace(state, "fuse_rrf", f"{len(hits)} fused")


def rerank(state: dict, services: RAGServices) -> None:
    """用原始问题对 candidates 精排 top-k（空候选不调 API）。"""
    candidates = state.get("candidates") or []
    if not candidates:
        state["candidates"] = []
        _trace(state, "rerank", "0 candidates")
        return
    hits = services.rerank(state["question"], candidates, top_n=RERANK_TOP_N)
    state["candidates"] = hits
    _trace(state, "rerank", f"top {len(hits)}")


def hyde(state: dict, services: RAGServices) -> None:
    """生成假设答案作为检索查询。"""
    prompt = HYDE_PROMPT.format(question=state["question"])
    message = invoke_text(prompt, model=services.model)
    text = str(getattr(message, "content", "") or "").strip() or state["question"]
    state["query_variants"] = [text]
    state["usage"] = _merge_usage(state.get("usage"), message_usage(message, prompt, text))
    _trace(state, "hyde", f"{len(text)} chars")


def rewrite_multi_query(state: dict, services: RAGServices) -> None:
    """改写为 MULTI_QUERY_COUNT 个查询，并把原始问题放首位。"""
    prompt = MULTI_QUERY_PROMPT.format(question=state["question"])
    message = invoke_text(prompt, model=services.model)
    text = str(getattr(message, "content", "") or "")
    state["query_variants"] = [state["question"]] + parse_queries(text, MULTI_QUERY_COUNT)
    state["usage"] = _merge_usage(state.get("usage"), message_usage(message, prompt, text))
    _trace(state, "rewrite_multi_query", f"{len(state['query_variants'])} variants")


def generate(state: dict, services: RAGServices) -> None:
    """拼上下文并生成最终回答；hits 保存实际进入上下文的 top-k。"""
    result = generate_answer(state["question"], state.get("candidates") or [], model=services.model)
    state["answer"] = result["answer"]
    state["abstained"] = result["abstained"]
    state["hits"] = result["hits"]
    state["context"] = result["context"]
    state["citations"] = result["citations"]
    state["usage"] = _merge_usage(state.get("usage"), result.get("usage"))
    _trace(state, "generate", f"{len(result['hits'])} kept")


NODES = {
    "retrieve_dense": retrieve_dense,
    "retrieve_hybrid": retrieve_hybrid,
    "retrieve_multi": retrieve_multi,
    "fuse_rrf": fuse_rrf,
    "rerank": rerank,
    "hyde": hyde,
    "rewrite_multi_query": rewrite_multi_query,
    "generate": generate,
}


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
    """按 rung 的计划依次执行节点，返回统一结果 dict。"""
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
    state: dict = {
        "question": question,
        "rung": rung,
        "usage": {"tokens_in": 0, "tokens_out": 0, "llm_calls": 0},
        "trajectory": [],
    }
    for step in RUNGS[rung]:
        node = NODES.get(step)
        if node is None:
            raise PipelineError(f"unknown step: {step}")
        node(state, services)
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
