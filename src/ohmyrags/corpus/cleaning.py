"""中文维基条目文本的归一化、清洗与过滤。"""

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
    """对原始维基文本做基础清洗。

    统一换行、去掉控制字符和引用标记、合并连续空格、逐行去首尾空白，
    并把连续空行压到最多一行。
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CTRL.sub("", text)
    text = BRACKET_REF.sub("", text)
    text = SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return BLANKLINES.sub("\n\n", text).strip()


def resolve_conversion_markup(text: str) -> str:
    """解析 MediaWiki `-{...}-` 繁简转换标记，优先取简体中文。"""

    def pick(match: re.Match) -> str:
        """从一个 `-{zh-cn:...;zh-tw:...}-` 块中选出最合适的文本形式。"""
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
    """当参考文献/外部链接等段落出现在正文后半段（>40% 位置）时，截掉其后内容。"""
    best = min((text.find(h) for h in REFERENCE_HEADS if h in text), default=-1)
    return text[:best].rstrip() if best > len(text) * 0.4 else text


def strip_category_tail(text: str) -> str:
    """删掉结尾没有完整句子的模板段落（分类链接、小作品标记等）。"""
    parts = text.split("\n\n")
    while len(parts) > 1:
        tail = parts[-1].strip()
        if not tail or (len(tail) < 400 and not SENTENCE_END.search(tail)):
            parts.pop()
            continue
        break
    return "\n\n".join(parts).strip()


def strip_trailing_short_lines(text: str, min_lines: int = 2, max_len: int = 30) -> str:
    """末尾连续出现至少 `min_lines` 行短且无句末标点的行时，整段删掉。"""
    lines = text.split("\n")
    cut = len(lines)
    while cut > 0:
        line = lines[cut - 1].strip()
        if line and (len(line) >= max_len or SENTENCE_END.search(line)):
            break
        cut -= 1
    return "\n".join(lines[:cut] if len(lines) - cut >= min_lines else lines).strip()


def clean_text(text: str) -> str:
    """`zhconv` 转简体后的正文清洗主链。

    顺序有讲究：先处理转换标记和参考文献，再删空括号、合并重复句号，
    最后再压一次空行。
    """
    text = resolve_conversion_markup(text)
    text = cut_reference_sections(text)
    text = strip_category_tail(text)
    text = strip_trailing_short_lines(text)
    text = ORPHAN_PARENS.sub("（", text)
    text = EMPTY_PARENS.sub("", text)
    return DOUBLE_PERIOD.sub("。", BLANKLINES.sub("\n\n", text).strip())


def normalize_title(title: str) -> str:
    """标题转小写、只保留字母数字；用于去重和稳定哈希。"""
    return "".join(ch for ch in title.strip().lower() if ch.isalnum())


def cjk_ratio(text: str) -> float:
    """中文字符占全文的比例（空文本返回 0.0）。"""
    return len(CJK.findall(text)) / len(text) if text else 0.0


def reject_reason(title: str, text: str, min_chars: int, max_chars: int) -> str | None:
    """返回原文触发的第一个过滤原因；通过全部过滤则返回 None。

    原因标签会作为计数项写入语料 manifest。
    """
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
