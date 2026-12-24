"""LangGraph 状态机：一张图 + 计划表实现 r0–r4。"""

from __future__ import annotations

import re

from langgraph.graph import END, START, StateGraph

from .context import count_tokens
from .fusion import fuse_rrf as fuse_rrf_hits
from .generate import generate_answer, invoke_text, message_usage
from .rungs import RUNGS
from .state import RAGState

HYDE_PROMPT = """请写一段 150–250 字、维基百科风格的中文段落，内容要像是在回答下面这个问题。
不要解释，不要加标题，直接写段落。

问题：{question}
"""

MULTI_QUERY_PROMPT = """把下面的问题改写成 3 个语义相同但措辞不同的中文检索查询。
每行一个，不要编号，不要解释。

问题：{question}
"""


def _merge_usage(a: dict | None, b: dict | None) -> dict:
    """累加两段 usage（tokens_in/tokens_out/llm_calls）。"""
    a = a or {}
    b = b or {}
    return {
        "tokens_in": int(a.get("tokens_in", 0)) + int(b.get("tokens_in", 0)),
        "tokens_out": int(a.get("tokens_out", 0)) + int(b.get("tokens_out", 0)),
        "llm_calls": int(a.get("llm_calls", 0)) + int(b.get("llm_calls", 0)),
    }


def _trace(state: dict, node: str, detail: str) -> list[dict]:
    """追加 trajectory 条目并返回完整列表（LangGraph 无 reducer 时整体覆盖）。"""
    return list(state.get("trajectory") or []) + [{"node": node, "detail": detail}]


def parse_queries(text: str, limit: int = 3) -> list[str]:
    """从 multi-query LLM 回复中按行提取查询，去掉编号/项目符号。"""
    queries: list[str] = []
    for line in (text or "").splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.、)])\s*", "", line).strip()
        if line:
            queries.append(line)
    return queries[:limit]


class _Nodes:
    """图节点实现；通过 services 复用检索/生成依赖。"""

    def __init__(self, services) -> None:
        self.services = services

    def _query(self, state: RAGState) -> str:
        variants = state.get("query_variants") or []
        return variants[0] if variants else state["question"]

    def plan(self, state: RAGState) -> dict:
        """读取 rung 对应计划表，初始化 cursor 与 trajectory。"""
        rung = state.get("rung", "r0_dense")
        if rung not in RUNGS:
            raise ValueError(f"unsupported rung: {rung}")
        return {
            "plan": list(RUNGS[rung]),
            "cursor": 0,
            "trajectory": [{"node": "plan", "detail": rung}],
        }

    def dispatch(self, state: RAGState) -> dict:
        """条件路由节点占位（实际路由在 route() 中）。"""
        return {}

    def retrieve_dense(self, state: RAGState) -> dict:
        """dense 检索 k=10，写入 candidates。"""
        query = self._query(state)
        hits = self.services.dense.search(query, k=10)
        return {
            "candidates": hits,
            "cursor": state["cursor"] + 1,
            "trajectory": _trace(state, "retrieve_dense", f"{len(hits)} hits"),
        }

    def retrieve_hybrid(self, state: RAGState) -> dict:
        """BM25 + dense 各取 k=10，分别写入 dense_hits / bm25_hits。"""
        query = self._query(state)
        dense = self.services.dense.search(query, k=10)
        bm25 = self.services.bm25.search(query, k=10)
        return {
            "dense_hits": dense,
            "bm25_hits": bm25,
            "cursor": state["cursor"] + 1,
            "trajectory": _trace(state, "retrieve_hybrid", f"dense={len(dense)} bm25={len(bm25)}"),
        }

    def retrieve_multi(self, state: RAGState) -> dict:
        """对每个查询做 hybrid 检索并各自 RRF top10，结果存 multi_hits。"""
        variants = state.get("query_variants") or [state["question"]]
        multi: list[list[dict]] = []
        for query in variants:
            dense = self.services.dense.search(query, k=10)
            bm25 = self.services.bm25.search(query, k=10)
            multi.append(fuse_rrf_hits(dense, bm25, top_n=10))
        return {
            "multi_hits": multi,
            "cursor": state["cursor"] + 1,
            "trajectory": _trace(state, "retrieve_multi", f"{len(multi)} queries"),
        }

    def fuse_rrf(self, state: RAGState) -> dict:
        """融合多路结果：优先 multi_hits，否则 dense_hits + bm25_hits。"""
        multi = state.get("multi_hits") or []
        if multi:
            hits = fuse_rrf_hits(*multi, top_n=20)
        else:
            hits = fuse_rrf_hits(
                state.get("dense_hits") or [], state.get("bm25_hits") or [], top_n=20,
            )
        return {
            "candidates": hits,
            "cursor": state["cursor"] + 1,
            "trajectory": _trace(state, "fuse_rrf", f"{len(hits)} fused"),
        }

    def rerank(self, state: RAGState) -> dict:
        """用原始问题对 candidates 精排 top5（空候选不调 API）。"""
        candidates = state.get("candidates") or []
        if not candidates:
            return {
                "candidates": [],
                "cursor": state["cursor"] + 1,
                "trajectory": _trace(state, "rerank", "0 candidates"),
            }
        hits = self.services.rerank(state["question"], candidates, top_n=5)
        return {
            "candidates": hits,
            "cursor": state["cursor"] + 1,
            "trajectory": _trace(state, "rerank", f"top {len(hits)}"),
        }

    def hyde(self, state: RAGState) -> dict:
        """生成假设答案作为检索查询。"""
        prompt = HYDE_PROMPT.format(question=state["question"])
        message = invoke_text(prompt, model=self.services.model)
        text = str(getattr(message, "content", "") or "").strip() or state["question"]
        usage = message_usage(message, prompt, text)
        return {
            "query_variants": [text],
            "usage": _merge_usage(state.get("usage"), usage),
            "cursor": state["cursor"] + 1,
            "trajectory": _trace(state, "hyde", f"{len(text)} chars"),
        }

    def rewrite_multi_query(self, state: RAGState) -> dict:
        """改写为 3 个查询，并把原始问题放首位（最多 4 个查询）。"""
        prompt = MULTI_QUERY_PROMPT.format(question=state["question"])
        message = invoke_text(prompt, model=self.services.model)
        text = str(getattr(message, "content", "") or "")
        variants = [state["question"]] + parse_queries(text, 3)
        usage = message_usage(message, prompt, text)
        return {
            "query_variants": variants,
            "usage": _merge_usage(state.get("usage"), usage),
            "cursor": state["cursor"] + 1,
            "trajectory": _trace(state, "rewrite_multi_query", f"{len(variants)} variants"),
        }

    def generate(self, state: RAGState) -> dict:
        """拼上下文并生成最终回答；hits 保存实际进入上下文的 top-k。"""
        result = generate_answer(
            state["question"], state.get("candidates") or [], model=self.services.model,
        )
        usage = _merge_usage(state.get("usage"), result.get("usage"))
        return {
            "answer": result["answer"],
            "abstained": result["abstained"],
            "hits": result["hits"],
            "context": result["context"],
            "citations": result["citations"],
            "usage": usage,
            "cursor": state["cursor"] + 1,
            "trajectory": _trace(state, "generate", f"{len(result['hits'])} kept"),
        }

    def finalize(self, state: RAGState) -> dict:
        """收尾节点，仅追加 trajectory。"""
        return {"trajectory": _trace(state, "finalize", "done")}


def build_graph(services):
    """编译 LangGraph 状态机：plan → dispatch → 节点循环 → finalize。"""
    nodes = _Nodes(services)
    builder = StateGraph(RAGState)
    builder.add_node("plan", nodes.plan)
    builder.add_node("dispatch", nodes.dispatch)
    node_names = [
        "retrieve_dense", "retrieve_hybrid", "retrieve_multi",
        "fuse_rrf", "rerank", "hyde", "rewrite_multi_query", "generate",
    ]
    for name in node_names:
        builder.add_node(name, getattr(nodes, name))
    builder.add_node("finalize", nodes.finalize)
    builder.add_edge(START, "plan")
    builder.add_edge("plan", "dispatch")

    def route(state: RAGState) -> str:
        plan = state.get("plan") or []
        cursor = int(state.get("cursor", 0))
        return plan[cursor] if cursor < len(plan) else "finalize"

    mapping = {name: name for name in node_names}
    mapping["finalize"] = "finalize"
    builder.add_conditional_edges("dispatch", route, mapping)
    for name in node_names:
        builder.add_edge(name, "dispatch")
    builder.add_edge("finalize", END)
    return builder.compile()
