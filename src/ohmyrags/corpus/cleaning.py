"""Text normalization, cleanup, and filtering for Chinese Wikipedia articles."""

from __future__ import annotations

import re

EXCLUDE_TITLE = ["列表", "消歧义", "索引", "年表", "图集", "车站", "分类", "模板", "小作品",
                 "机场", "铁路", "公路", "线路", "站"]

CJK = re.compile(r"[\u4e00-\u9fff]")
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
BRACKET_REF = re.compile(r"\[(?:\d{1,3}|注\s*\d+|编辑|來源請求|需要引用|原創研究|谁|何时)\]")
SPACES = re.compile(r"[ \t\u00a0\u3000]+")
BLANKLINES = re.compile(r"\n{3,}")
CONVERSION = re.compile(r"-\{(.*?)\}-")
EMPTY_PARENS = re.compile(r"[（(]\s*[，,、;；]?\s*[）)]")
ORPHAN_PARENS = re.compile(r"[（(]\s*[，,、;；]+\s*")
DOUBLE_PERIOD = re.compile(r"。{2,}")
SENTENCE_END = re.compile(r"[。！？!?]")
REFERENCE_HEADS = ("\n参考文献", "\n参考资料", "\n参考与注释", "\n外部链接", "\n延伸阅读", "\n注释")


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CTRL.sub("", text)
    text = BRACKET_REF.sub("", text)
    text = SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return BLANKLINES.sub("\n\n", text).strip()


def resolve_conversion_markup(text: str) -> str:
    def pick(match: re.Match) -> str:
        options: dict[str, str] = {}
        for part in match.group(1).split(";"):
            key, sep, value = part.partition(":")
            options[key.strip() if sep else ""] = value.strip() if sep else part.strip()
        for key in ("zh-cn", "zh-hans", "zh-sg", "zh"):
            if key in options:
                return options[key]
        return options.get("", "")

    return CONVERSION.sub(pick, text)


def cut_reference_sections(text: str) -> str:
    best = min((text.find(h) for h in REFERENCE_HEADS if h in text), default=-1)
    return text[:best].rstrip() if best > len(text) * 0.4 else text


def strip_category_tail(text: str) -> str:
    parts = text.split("\n\n")
    while len(parts) > 1:
        tail = parts[-1].strip()
        if not tail or (len(tail) < 400 and not SENTENCE_END.search(tail)):
            parts.pop()
            continue
        break
    return "\n\n".join(parts).strip()


def strip_trailing_short_lines(text: str, min_lines: int = 2, max_len: int = 30) -> str:
    lines = text.split("\n")
    cut = len(lines)
    while cut > 0:
        line = lines[cut - 1].strip()
        if line and (len(line) >= max_len or SENTENCE_END.search(line)):
            break
        cut -= 1
    return "\n".join(lines[:cut] if len(lines) - cut >= min_lines else lines).strip()


def clean_text(text: str) -> str:
    text = resolve_conversion_markup(text)
    text = cut_reference_sections(text)
    text = strip_category_tail(text)
    text = strip_trailing_short_lines(text)
    text = ORPHAN_PARENS.sub("（", text)
    text = EMPTY_PARENS.sub("", text)
    return DOUBLE_PERIOD.sub("。", BLANKLINES.sub("\n\n", text).strip())


def normalize_title(title: str) -> str:
    return "".join(ch for ch in title.strip().lower() if ch.isalnum())


def cjk_ratio(text: str) -> float:
    return len(CJK.findall(text)) / len(text) if text else 0.0


def reject_reason(title: str, text: str, min_chars: int, max_chars: int) -> str | None:
    if not title or not text:
        return "empty"
    if len(text) < min_chars:
        return "too_short"
    if len(text) > max_chars:
        return "too_long"
    if any(word in title for word in EXCLUDE_TITLE):
        return "title_blacklist"
    if text.startswith("可以指") or "消歧义" in text[:100]:
        return "disambiguation"
    if cjk_ratio(text) < 0.3:
        return "not_chinese"
    return None
