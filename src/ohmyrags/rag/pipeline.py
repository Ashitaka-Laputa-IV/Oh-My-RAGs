"""检索 + 生成流水线：计划表 + 普通 Python 节点，支持 r0–r8 与 adaptive。"""

from __future__ import annotations

import json
import re
import time

from ..config import (
    AGENTIC_MAX_STEPS,
    CRAG_GRADE_CHUNK_CHARS,
    CRAG_GRADE_TOP_N,
    CRAG_MAX_RETRIES,
    MULTI_QUERY_COUNT,
    MULTI_QUERY_RRF_TOP_N,
    RERANK_TOP_N,
    RETRIEVE_TOP_K,
    RRF_TOP_N,
    TOP_K,
)
from .context import count_tokens
from .fusion import fuse_rrf as rrf_fuse
from .generate import generate_answer, invoke_text, message_usage
from .rungs import ADAPTIVE, ALL_RUNGS, RUNGS, adaptive_plan
from .services import RAGServices

HYDE_PROMPT = """请写一段 150–250 字、维基百科风格的中文段落，内容要像是在回答下面这个问题。
不要解释，不要加标题，直接写段落。

问题：{question}
"""

MULTI_QUERY_PROMPT = f"""把下面的问题改写成 {MULTI_QUERY_COUNT} 个语义相同但措辞不同的中文检索查询。
每行一个，不要编号，不要解释。

问题：{{question}}
"""

GRADE_PROMPT = """判断下面每个片段是否包含回答问题的信息。
问题：{question}

片段：
{chunks}

只输出 JSON：{{"relevant": [相关片段的序号], "verdict": "correct|ambiguous|incorrect"}}
relevant 用 1-based 序号。全部不相关时 relevant 为空数组，verdict 为 incorrect。
"""

REWRITE_PROMPT = """把这个问题改写成更适合检索的中文查询，只输出一行：
{question}"""

AGENTIC_PROMPT = """你要回答一个中文问题。你可以先搜索维基语料。

问题：{question}

历史：
{history}

只输出一行：
- 需要搜索时：SEARCH: <检索词>
- 信息足够时：FINAL: <最终答案>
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


def parse_grade(text: str, n: int) -> tuple[list[int], str]:
    """解析 CRAG grader 的 JSON 回复，返回 (相关片段序号, verdict)。"""
    match = re.search(r"\{.*?\}", text or "", re.S)
    if not match:
        return list(range(1, n + 1)), "ambiguous"
    try:
        body = json.loads(match.group(0))
        relevant: list[int] = []
        for value in body.get("relevant", []):
            index = int(value)
            if 1 <= index <= n and index not in relevant:
                relevant.append(index)
        verdict = str(body.get("verdict", "ambiguous"))
        if verdict not in {"correct", "ambiguous", "incorrect"}:
            verdict = "ambiguous"
        return relevant, verdict
    except (ValueError, TypeError):
        return list(range(1, n + 1)), "ambiguous"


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


def _hybrid_hits(services: RAGServices, query: str) -> tuple[list[dict], list[dict]]:
    """对单个查询做 dense + BM25 检索，各取 RETRIEVE_TOP_K。"""
    dense = services.dense.search(query, k=RETRIEVE_TOP_K)
    bm25 = services.bm25.search(query, k=RETRIEVE_TOP_K)
    return dense, bm25


# ---------------------------------------------------------------- 节点函数


def retrieve_dense(state: dict, services: RAGServices) -> None:
    """dense 检索 k=RETRIEVE_TOP_K，写入 candidates。"""
    hits = services.dense.search(_query(state), k=RETRIEVE_TOP_K)
    state["candidates"] = hits
    _trace(state, "retrieve_dense", f"{len(hits)} hits")


def retrieve_hybrid(state: dict, services: RAGServices) -> None:
    """BM25 + dense 各取 k=RETRIEVE_TOP_K，分别写入 dense_hits / bm25_hits。"""
    dense, bm25 = _hybrid_hits(services, _query(state))
    state["dense_hits"] = dense
    state["bm25_hits"] = bm25
    _trace(state, "retrieve_hybrid", f"dense={len(dense)} bm25={len(bm25)}")


def retrieve_contextual(state: dict, services: RAGServices) -> None:
    """在 contextual 索引上做 BM25 + dense 检索，写入 dense_hits / bm25_hits。"""
    query = _query(state)
    dense = services.contextual_dense.search(query, k=RETRIEVE_TOP_K, source="dense_contextual")
    bm25 = services.contextual_bm25.search(query, k=RETRIEVE_TOP_K)
    state["dense_hits"] = dense
    state["bm25_hits"] = bm25
    _trace(state, "retrieve_contextual", f"dense={len(dense)} bm25={len(bm25)}")


def retrieve_multi(state: dict, services: RAGServices) -> None:
    """对每个查询做 hybrid 检索并各自 RRF top-k，结果存 multi_hits。"""
    variants = state.get("query_variants") or [state["question"]]
    multi: list[list[dict]] = []
    for query in variants:
        dense, bm25 = _hybrid_hits(services, query)
        multi.append(rrf_fuse(dense, bm25, top_n=MULTI_QUERY_RRF_TOP_N))
    state["multi_hits"] = multi
    _trace(state, "retrieve_multi", f"{len(multi)} queries")


def retrieve_raptor(state: dict, services: RAGServices) -> None:
    """RAPTOR 折叠树检索：叶子 dense + 摘要节点 dense 融合，写入 candidates。"""
    query = _query(state)
    leaves = services.dense.search(query, k=RETRIEVE_TOP_K, source="raptor_leaf")
    summaries = services.raptor.search(query, k=RETRIEVE_TOP_K, source="raptor")
    hits = rrf_fuse(leaves, summaries, top_n=RRF_TOP_N) if summaries else leaves
    state["candidates"] = hits
    _trace(state, "retrieve_raptor", f"{len(leaves)} leaves + {len(summaries)} summaries")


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


def grade(state: dict, services: RAGServices) -> None:
    """CRAG grader：过滤不相关候选；判定 incorrect 时改写重查一次。"""
    hits = (state.get("candidates") or [])[:CRAG_GRADE_TOP_N]
    if not hits:
        state["candidates"] = []
        state["grade"] = "incorrect"
        _trace(state, "grade", "incorrect (no hits)")
        return

    chunks = "\n\n".join(
        f"[{index}] {str(hit.get('text', ''))[:CRAG_GRADE_CHUNK_CHARS]}"
        for index, hit in enumerate(hits, start=1)
    )
    prompt = GRADE_PROMPT.format(question=state["question"], chunks=chunks)
    message = invoke_text(prompt, model=services.model)
    text = str(getattr(message, "content", "") or "")
    state["usage"] = _merge_usage(state.get("usage"), message_usage(message, prompt, text))
    relevant, verdict = parse_grade(text, len(hits))
    state["grade"] = verdict

    retries = int(state.get("retries", 0))
    if verdict == "incorrect" and retries < CRAG_MAX_RETRIES:
        rewrite_prompt = REWRITE_PROMPT.format(question=state["question"])
        rewrite_message = invoke_text(rewrite_prompt, model=services.model)
        rewrite_text = str(getattr(rewrite_message, "content", "") or "").strip()
        state["usage"] = _merge_usage(
            state.get("usage"), message_usage(rewrite_message, rewrite_prompt, rewrite_text))
        query = rewrite_text or state["question"]
        dense, bm25 = _hybrid_hits(services, query)
        new_hits = services.rerank(query, rrf_fuse(dense, bm25, top_n=RRF_TOP_N), top_n=RERANK_TOP_N)
        state["candidates"] = new_hits or hits
        state["retries"] = retries + 1
        _trace(state, "grade", f"{verdict} -> rewrite")
        return

    state["candidates"] = [hits[i - 1] for i in relevant if 1 <= i <= len(hits)] if relevant else hits
    _trace(state, "grade", verdict)


def agentic(state: dict, services: RAGServices) -> None:
    """Agentic ReAct：基线检索后最多 AGENTIC_MAX_STEPS 步 SEARCH → OBSERVATION。"""
    question = state["question"]
    collected: dict[str, dict] = {}
    dense, bm25 = _hybrid_hits(services, question)
    for hit in rrf_fuse(dense, bm25, top_n=TOP_K):
        collected.setdefault(hit["chunk_id"], hit)

    history: list[str] = []
    steps = 0
    for _ in range(AGENTIC_MAX_STEPS):
        prompt = AGENTIC_PROMPT.format(question=question, history="\n".join(history) or "(无)")
        message = invoke_text(prompt, model=services.model)
        text = str(getattr(message, "content", "") or "").strip()
        state["usage"] = _merge_usage(state.get("usage"), message_usage(message, prompt, text))
        if "FINAL:" in text:
            break
        if "SEARCH:" in text:
            query = text.split("SEARCH:", 1)[1].strip().splitlines()[0].strip()
        else:
            query = text.splitlines()[0].strip() if text else ""
        if not query:
            break
        steps += 1
        dense, bm25 = _hybrid_hits(services, query)
        hits = rrf_fuse(dense, bm25, top_n=TOP_K)
        for hit in hits:
            collected.setdefault(hit["chunk_id"], hit)
        history.append(
            f"SEARCH: {query}\nOBSERVATION: " + " ".join(h["text"][:120] for h in hits[:3]))

    candidates = list(collected.values())
    if candidates:
        candidates = services.rerank(question, candidates, top_n=RERANK_TOP_N)
    state["candidates"] = candidates
    _trace(state, "agentic", f"{len(candidates)} collected, {steps} steps")


def verify(state: dict, services: RAGServices) -> None:
    """过滤空文本候选，确认生成前仍有可依据的检索结果。"""
    candidates = state.get("candidates") or []
    kept = [hit for hit in candidates if str(hit.get("text", "")).strip()]
    state["candidates"] = kept
    _trace(state, "verify", f"{len(kept)}/{len(candidates)} valid")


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
    "retrieve_contextual": retrieve_contextual,
    "retrieve_multi": retrieve_multi,
    "retrieve_raptor": retrieve_raptor,
    "fuse_rrf": fuse_rrf,
    "rerank": rerank,
    "hyde": hyde,
    "rewrite_multi_query": rewrite_multi_query,
    "grade": grade,
    "agentic": agentic,
    "verify": verify,
    "generate": generate,
}


def run_rung(
    question: str,
    rung: str = "r0_dense",
    *,
    qtype: str | None = None,
    dense_index=None,
    bm25_index=None,
    model=None,
    rerank_fn=None,
    services=None,
) -> dict:
    """按 rung 的计划依次执行节点，返回统一结果 dict；adaptive 先规则路由。"""
    if not question or not question.strip():
        raise PipelineError("question is empty")
    if rung not in ALL_RUNGS:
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
        "qtype": qtype or "",
        "usage": {"tokens_in": 0, "tokens_out": 0, "llm_calls": 0},
        "trajectory": [],
        "route_reason": "",
    }
    if rung == ADAPTIVE:
        routed, reason = adaptive_plan(question, qtype)
        plan = RUNGS[routed]
        state["routed_rung"] = routed
        state["route_reason"] = reason
        _trace(state, "route", f"{routed}: {reason}")
    else:
        routed = rung
        plan = RUNGS[rung]
        state["routed_rung"] = rung

    for step in plan:
        node = NODES.get(step)
        if node is None:
            raise PipelineError(f"unknown step: {step}")
        node(state, services)
    context = state.get("context", "")
    return {
        "rung": rung,
        "routed_rung": state.get("routed_rung", routed),
        "route_reason": state.get("route_reason", ""),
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
