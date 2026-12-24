"""检索 + 生成统一入口（P1 先支持 r0_dense，后续 P3 接入 LangGraph）。"""

from __future__ import annotations

import time

from .context import count_tokens
from .dense import DenseIndex
from .generate import generate_answer


class PipelineError(RuntimeError):
    """不支持的 rung 或检索/生成流程错误。"""


def run_rung(question: str, rung: str = "r0_dense", *, dense_index=None, model=None) -> dict:
    """按指定 rung 回答单题；目前只支持 r0_dense（dense top-k → generate）。"""
    if not question or not question.strip():
        raise PipelineError("question is empty")
    if rung != "r0_dense":
        raise PipelineError(f"unsupported rung: {rung} (P1 只支持 r0_dense)")

    started = time.perf_counter()
    index = dense_index or DenseIndex.load()
    candidates = index.search(question, k=10)
    result = generate_answer(question, candidates, model=model)
    result["rung"] = rung
    result["question"] = question
    result["candidates"] = candidates
    result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
    result["context_tokens"] = count_tokens(result["context"])
    return result
