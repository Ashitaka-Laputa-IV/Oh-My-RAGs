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


def _ask(state: dict, services: RAGServices, prompt: str) -> str:
    """调用节点提示词，并把用量计入本题。"""
    message = invoke_text(prompt, model=services.model)
    text = str(getattr(message, "content", "") or "")
    state["usage"] = _merge_usage(state["usage"], message_usage(message, prompt, text))
    return text


def _hybrid_hits(services: RAGServices, query: str) -> tuple[list[dict], list[dict]]:
    """对单个查询做 dense + BM25 检索，各取 RETRIEVE_TOP_K。"""
    dense = services.dense.search(query, k=RETRIEVE_TOP_K)
    bm25 = services.bm25.search(query, k=RETRIEVE_TOP_K)
    return dense, bm25


def _search_hybrid(services: RAGServices, query: str, *, top_n: int) -> list[dict]:
    """检索并融合单个查询，供需要在节点内部多次检索的策略复用。"""
    return rrf_fuse(*_hybrid_hits(services, query), top_n=top_n)


# ---------------------------------------------------------------- 节点函数


def retrieve_dense(state: dict, services: RAGServices) -> None:
    """dense 检索 k=RETRIEVE_TOP_K，写入 candidates。"""
    hits = services.dense.search(_query(state), k=RETRIEVE_TOP_K)
    state["candidates"] = hits
    _trace(state, "retrieve_dense", f"{len(hits)} hits")


def retrieve_hybrid(state: dict, services: RAGServices) -> None:
    """把基础 dense 和 BM25 排名交给融合节点。"""
    dense, bm25 = _hybrid_hits(services, _query(state))
    state["ranked_lists"] = [dense, bm25]
    _trace(state, "retrieve_hybrid", f"dense={len(dense)} bm25={len(bm25)}")


def retrieve_contextual(state: dict, services: RAGServices) -> None:
    """把 contextual dense 和 BM25 排名交给融合节点。"""
    query = _query(state)
    dense = services.contextual_dense.search(query, k=RETRIEVE_TOP_K, source="dense_contextual")
    bm25 = services.contextual_bm25.search(query, k=RETRIEVE_TOP_K)
    state["ranked_lists"] = [dense, bm25]
    _trace(state, "retrieve_contextual", f"dense={len(dense)} bm25={len(bm25)}")


def retrieve_multi(state: dict, services: RAGServices) -> None:
    """对每个查询做 hybrid 检索和路内融合，再交给融合节点汇总。"""
    variants = state.get("query_variants") or [state["question"]]
    multi = [_search_hybrid(services, query, top_n=MULTI_QUERY_RRF_TOP_N) for query in variants]
    state["ranked_lists"] = multi
    _trace(state, "retrieve_multi", f"{len(multi)} queries")


def retrieve_raptor(state: dict, services: RAGServices) -> None:
    """查找叶子和摘要，有摘要时交给融合节点，否则保留原叶子排名。"""
    query = _query(state)
    leaves = services.dense.search(query, k=RETRIEVE_TOP_K, source="raptor_leaf")
    summaries = services.raptor.search(query, k=RETRIEVE_TOP_K, source="raptor")
    if summaries:
        state["ranked_lists"] = [leaves, summaries]
    else:
        state["candidates"] = leaves
    _trace(state, "retrieve_raptor", f"{len(leaves)} leaves + {len(summaries)} summaries")


def fuse_rrf(state: dict, services: RAGServices) -> None:
    """融合检索节点提交的排名；无待融合列表时保留现有候选。"""
    ranked_lists = state.pop("ranked_lists", [])
    if not ranked_lists:
        _trace(state, "fuse_rrf", "no lists to fuse")
        return
    hits = rrf_fuse(*ranked_lists, top_n=RRF_TOP_N)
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
    text = _ask(state, services, prompt).strip() or state["question"]
    state["query_variants"] = [text]
    _trace(state, "hyde", f"{len(text)} chars")


def rewrite_multi_query(state: dict, services: RAGServices) -> None:
    """改写为 MULTI_QUERY_COUNT 个查询，并把原始问题放首位。"""
    prompt = MULTI_QUERY_PROMPT.format(question=state["question"])
    text = _ask(state, services, prompt)
    state["query_variants"] = [state["question"]] + parse_queries(text, MULTI_QUERY_COUNT)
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
    text = _ask(state, services, prompt)
    relevant, verdict = parse_grade(text, len(hits))
    state["grade"] = verdict

    retries = int(state.get("retries", 0))
    if verdict == "incorrect" and retries < CRAG_MAX_RETRIES:
        rewrite_prompt = REWRITE_PROMPT.format(question=state["question"])
        rewrite_text = _ask(state, services, rewrite_prompt).strip()
        query = rewrite_text or state["question"]
        retry_hits = _search_hybrid(services, query, top_n=RRF_TOP_N)
        new_hits = services.rerank(query, retry_hits, top_n=RERANK_TOP_N) if retry_hits else []
        state["candidates"] = new_hits or hits
        state["retries"] = retries + 1
        _trace(state, "grade", f"{verdict} -> rewrite")
        return

    state["candidates"] = [hits[i - 1] for i in relevant if 1 <= i <= len(hits)] if relevant else hits
    _trace(state, "grade", verdict)


def retrieve_agentic(state: dict, services: RAGServices) -> None:
    """基线检索后最多执行 AGENTIC_MAX_STEPS 轮搜索，收集去重候选。"""
    question = state["question"]
    collected: dict[str, dict] = {}
    for hit in _search_hybrid(services, question, top_n=TOP_K):
        collected.setdefault(hit["chunk_id"], hit)

    history: list[str] = []
    steps = 0
    for _ in range(AGENTIC_MAX_STEPS):
        prompt = AGENTIC_PROMPT.format(question=question, history="\n".join(history) or "(无)")
        text = _ask(state, services, prompt).strip()
        if "FINAL:" in text:
            break
        query = text.split("SEARCH:", 1)[-1].strip().partition("\n")[0].strip()
        if not query:
            break
        steps += 1
        hits = _search_hybrid(services, query, top_n=TOP_K)
        for hit in hits:
            collected.setdefault(hit["chunk_id"], hit)
        history.append(
            f"SEARCH: {query}\nOBSERVATION: " + " ".join(h["text"][:120] for h in hits[:3]))

    state["candidates"] = list(collected.values())
    _trace(state, "retrieve_agentic", f"{len(collected)} collected, {steps} steps")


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
    "retrieve_agentic": retrieve_agentic,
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
