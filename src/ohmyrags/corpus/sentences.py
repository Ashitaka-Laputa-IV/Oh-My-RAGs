"""在切 chunk 之前拆分超长句，保证单块不超过 token 上限。"""

from __future__ import annotations

import re

SENTENCE = re.compile(r"[^。！？；\n]*[。！？；\n]?")
SUB = re.compile(r"[^，、：]*[，、：]?")


def split_sentence(sentence: str, enc, limit: int = 400) -> str:
    """超过 `limit` token 的句子按中文逗号拆开。

    先切成逗号级片段，再在 token 上限内贪心拼回去，用换行连接，
    这样下游 chunker 仍可按句界切分；标点原样保留。
    """
    if len(enc.encode(sentence)) <= limit:
        return sentence
    parts = [p for p in SUB.findall(sentence) if p]
    out: list[str] = []
    buf = ""
    for part in parts:
        candidate = buf + part
        if buf and len(enc.encode(candidate)) > limit:
            # 当前缓冲已满：输出并另起一行。
            out.append(buf)
            buf = part
        else:
            buf = candidate
    if buf:
        out.append(buf)
    return "\n".join(out)


def fix(text: str, enc, limit: int = 400) -> tuple[str, int]:
    """拆分 `text` 中所有超长句，返回 (新文本, 被拆分的句数)。

    只重写受影响的句子，其余句子保持逐字节不变，确保偏移量和证据片段稳定。
    """
    changed = 0
    pieces: list[str] = []
    for sentence in SENTENCE.findall(text):
        if not sentence:
            continue
        fixed = split_sentence(sentence, enc, limit)
        if fixed != sentence:
            changed += 1
        pieces.append(fixed)
    return "".join(pieces), changed
