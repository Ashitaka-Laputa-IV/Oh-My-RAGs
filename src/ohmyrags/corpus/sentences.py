"""Split over-long sentences so the chunker can respect the token cap."""

from __future__ import annotations

import re

SENTENCE = re.compile(r"[^。！？；\n]*[。！？；\n]?")
SUB = re.compile(r"[^，、：]*[，、：]?")


def split_sentence(sentence: str, enc, limit: int = 400) -> str:
    if len(enc.encode(sentence)) <= limit:
        return sentence
    parts = [p for p in SUB.findall(sentence) if p]
    out: list[str] = []
    buf = ""
    for part in parts:
        candidate = buf + part
        if buf and len(enc.encode(candidate)) > limit:
            out.append(buf)
            buf = part
        else:
            buf = candidate
    if buf:
        out.append(buf)
    return "\n".join(out)


def fix(text: str, enc, limit: int = 400) -> tuple[str, int]:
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
