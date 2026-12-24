"""上下文拼装：固定 top-k 与 token 预算，并解析回答引用。"""

from __future__ import annotations

import re
from functools import lru_cache

import tiktoken

from ..config import ENCODING, MAX_CONTEXT_TOKENS, TOP_K

CITATION_RE = re.compile(r"\[(\d{1,2})\]")


@lru_cache(maxsize=1)
def _encoder() -> tiktoken.Encoding:
    """复用同一个 cl100k_base 编码器，避免重复加载。"""
    return tiktoken.get_encoding(ENCODING)


def count_tokens(text: str) -> int:
    """用项目统一的 tiktoken 编码统计 token 数。"""
    return len(_encoder().encode(text))


def build_context(
    hits: list[dict],
    *,
    top_k: int = TOP_K,
    budget: int = MAX_CONTEXT_TOKENS,
) -> tuple[str, list[dict]]:
    """按顺序拼接最多 top_k 条且总 token 不超过 budget 的上下文。

    每条格式为 `[n] （标题）正文`（无标题时省略括号）；超出预算的条目跳过。
    返回 (context_text, kept_hits)，kept_hits 就是最终进入上下文的 hits。
    """
    pieces: list[str] = []
    kept: list[dict] = []
    used = 0
    for hit in hits:
        if len(kept) >= top_k:
            break
        title = str(hit.get("title", "") or "").strip()
        body = str(hit.get("text", "") or "")
        piece = f"[{len(kept) + 1}] （{title}）{body}" if title else f"[{len(kept) + 1}] {body}"
        cost = count_tokens(piece)
        if used + cost > budget:
            continue
        kept.append(hit)
        pieces.append(piece)
        used += cost
    return "\n\n".join(pieces), kept


def extract_citations(answer: str, kept_hits: list[dict]) -> list[str]:
    """从回答的 [n] 引用里提取 chunk_id，按首次出现顺序去重。"""
    cited: list[str] = []
    for match in CITATION_RE.finditer(answer or ""):
        index = int(match.group(1)) - 1
        if 0 <= index < len(kept_hits):
            chunk_id = kept_hits[index].get("chunk_id", "")
            if chunk_id and chunk_id not in cited:
                cited.append(chunk_id)
    return cited
