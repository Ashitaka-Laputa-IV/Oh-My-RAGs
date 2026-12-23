"""重排组件：BGE-Reranker-v2-M3 + LiteLLM rerank。"""

from __future__ import annotations

import os
from typing import Any

import litellm

from ..config import RERANK_MODEL, RERANK_TOP_N, SILICONFLOW_BASE_URL


class RerankError(RuntimeError):
    """rerank 配置缺失或调用失败。"""


def expected_rerank_model() -> str:
    """返回 LiteLLM rerank 模型名：SiliconFlow 通过 jina_ai/ 适配器调用。"""
    return RERANK_MODEL if RERANK_MODEL.startswith("jina_ai/") else f"jina_ai/{RERANK_MODEL}"


def _field(item: Any, name: str) -> Any:
    """兼容 dict / pydantic 对象字段读取。"""
    if isinstance(item, dict):
        return item.get(name)
    return getattr(item, name, None)


def rerank_hits(query: str, hits: list[dict], *, top_n: int = RERANK_TOP_N) -> list[dict]:
    """用 BGE-Reranker 重排候选 hits，返回 source='rerank' 的新列表。

    入参 hits 结构需包含 text（BM25 / dense 的 hit dict 均可）；不修改原 dict。
    """
    if top_n <= 0 or not hits:
        return []
    api_key = os.environ.get("SILICONFLOW_API_KEY")
    if not api_key:
        raise RerankError("SILICONFLOW_API_KEY is not set")

    documents = [str(hit.get("text", "")) for hit in hits]
    try:
        response = litellm.rerank(
            model=expected_rerank_model(),
            query=query,
            documents=documents,
            top_n=min(top_n, len(hits)),
            api_base=os.environ.get("SILICONFLOW_BASE_URL", SILICONFLOW_BASE_URL),
            api_key=api_key,
            timeout=60,
        )
    except Exception as exc:  # noqa: BLE001
        message = str(exc).replace(api_key, "***")
        raise RerankError(f"rerank 调用失败：{type(exc).__name__}: {message}") from exc

    results = getattr(response, "results", None) or []
    out: list[dict] = []
    for item in results:
        index = _field(item, "index")
        score = _field(item, "relevance_score")
        if not isinstance(index, int) or not (0 <= index < len(hits)) or score is None:
            continue
        hit = dict(hits[index])
        hit["score"] = float(score)
        hit["rank"] = len(out) + 1
        hit["source"] = "rerank"
        out.append(hit)
        if len(out) >= top_n:
            break
    if not out:
        raise RerankError("rerank 未返回有效结果")
    return out
