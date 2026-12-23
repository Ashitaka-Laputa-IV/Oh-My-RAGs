"""五主题分类：规则分类兜底 + 可选 LLM 分类器。"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

THEME_KEYWORDS: dict[str, list[str]] = {
    "person": ["演员", "作家", "歌手", "导演", "政治家", "科学家", "哲学家", "画家",
               "作曲家", "诗人", "小说家", "运动员", "将军", "主教", "皇帝", "总统",
               "首相", "教授", "发明家", "建筑师", "主持人", "企业家", "音乐家",
               "少将", "上将", "中将", "大将", "元帅", "烈士", "学者"],
    "geo": ["市", "县", "省", "自治区", "河", "山脉", "山", "湖", "岛", "半岛",
            "海峡", "盆地", "高原", "平原", "沙漠", "国家", "共和国", "王国",
            "港口", "群岛", "瀑布", "运河", "地区", "州"],
    "tech": ["计算机", "软件", "算法", "物理", "化学", "数学", "生物", "医学",
             "工程", "互联网", "人工智能", "航天", "卫星", "核", "电子",
             "机械", "材料", "天文", "语言学", "心理学", "经济学", "技术"],
    "hist": ["朝代", "王朝", "战争", "战役", "条约", "革命", "起义", "帝国",
             "考古", "遗址", "文物", "年号", "古代", "近代", "历史", "事变",
             "运动", "世纪"],
    "art": ["电影", "小说", "音乐", "绘画", "诗", "戏剧", "歌剧", "博物馆",
            "建筑", "节日", "宗教", "神话", "传说", "文学", "艺术", "雕塑",
            "书法", "舞蹈", "戏曲", "摄影", "游戏", "动漫", "电视剧", "剧集",
            "综艺", "动画", "漫画", "专辑", "乐队", "乐团", "歌曲"],
}
THEMES = list(THEME_KEYWORDS)

PERSON_MARKERS = ["出生于", "卒于", "毕业于", "原名", "本名", "祖籍", "籍贯", "逝世", "生于"]
PERSON_PATTERN = re.compile(r"[，,]\s*(?:男|女)\s*[，,]|(?:汉|回|满|藏|苗|彝|壮|维吾尔|蒙古)族[，,]|人[，。]")

LLM_PROMPT = """Classify the Chinese Wikipedia article into exactly one theme.

person: biography of a human
geo: a place (country, province, city, county, river, mountain, island)
tech: science, engineering, medicine, computing, university or research institute
hist: historical event, dynasty, war, treaty, political movement, past state
art: film, TV, music, literature, game, museum, religion, festival, architecture
other: does not clearly fit

Reply with JSON only: {{"theme": "person|geo|tech|hist|art|other"}}

标题：{title}
正文：{body}"""


def classify_rule(title: str, text: str) -> str | None:
    """离线主题分类：依次看标题关键词、人物标记、正文关键词。

    返回 THEMES 之一；信号不足时返回 None。
    """
    head = text[:200]
    scores = {t: sum(1 for k in kws if k in title) for t, kws in THEME_KEYWORDS.items()}
    best = max(scores, key=lambda t: (scores[t], -THEMES.index(t)))
    if scores[best] > 0:
        return best
    if len(title) <= 14 and any(m in head for m in PERSON_MARKERS):
        return "person"
    if len(title) <= 14 and PERSON_PATTERN.search(head[:80]):
        return "person"
    body = {t: sum(1 for k in kws if k in head) for t, kws in THEME_KEYWORDS.items()}
    best_body = max(body, key=lambda t: (body[t], -THEMES.index(t)))
    return best_body if body[best_body] >= 4 else None


def build_llm(model: str, base_url: str, api_key: str, workers: int):
    """基于 LangChain LiteLLM 返回 (classify_one, classify_many, usage)。

    usage 累加服务商返回的真实 token 数，方便 manifest 直接报成本而不是估算。
    """
    import uuid

    from langchain_core.prompts import ChatPromptTemplate
    from langchain_litellm import ChatLiteLLM

    # LiteLLM 用 openai/<model> 前缀把请求路由到 OpenAI 兼容网关。
    model_id = model if "/" in model else f"openai/{model}"
    session_id = os.environ.get("OPENCODE_SESSION_ID") or f"ses_{uuid.uuid4().hex}"
    llm = ChatLiteLLM(
        model=model_id,
        api_base=base_url,
        api_key=api_key,
        temperature=0,
        max_tokens=400,
        timeout=60,
        max_retries=2,
        extra_headers={"x-opencode-session": session_id},
    )
    prompt = ChatPromptTemplate.from_template(LLM_PROMPT)
    chain = prompt | llm
    usage = {"calls": 0, "failed": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def parse(message) -> str | None:
        """从单条 LLM 回复里解析合法主题，并累计 token 用量。"""
        usage["calls"] += 1
        meta = getattr(message, "usage_metadata", None) or {}
        if meta:
            usage["prompt_tokens"] += int(meta.get("input_tokens", 0))
            usage["completion_tokens"] += int(meta.get("output_tokens", 0))
        else:
            token_usage = (getattr(message, "response_metadata", None) or {}).get("token_usage", {})
            usage["prompt_tokens"] += int(token_usage.get("prompt_tokens", 0))
            usage["completion_tokens"] += int(token_usage.get("completion_tokens", 0))
        raw = getattr(message, "content", "") or ""
        if not raw:
            raw = (getattr(message, "additional_kwargs", {}) or {}).get("reasoning_content", "")
        match = re.search(r"\{.*?\}", raw, re.S)
        if not match:
            usage["failed"] += 1
            return None
        try:
            theme = str(json.loads(match.group(0))["theme"]).lower()
        except (ValueError, KeyError):
            usage["failed"] += 1
            return None
        return theme if theme in THEME_KEYWORDS else None

    def classify(title: str, text: str) -> str | None:
        """同步分类单篇；API 异常记为一次失败调用并返回 None。"""
        try:
            message = chain.invoke({"title": title, "body": text[:220]})
        except Exception:  # noqa: BLE001
            usage["failed"] += 1
            return None
        return parse(message)

    def classify_many(rows: list[dict]) -> list[str | None]:
        """并发批量分类，返回结果顺序与 `rows` 一致。"""
        inputs = [{"title": r["title"], "body": r["text"][:220]} for r in rows]
        messages = chain.batch(inputs, config={"max_concurrency": workers},
                               return_exceptions=True)
        results: list[str | None] = []
        for message in messages:
            if isinstance(message, Exception):
                usage["failed"] += 1
                results.append(None)
            else:
                results.append(parse(message))
        return results

    return classify, classify_many, usage


def load_api_key() -> str:
    """先读环境变量里可用的 LLM API key，没有再读 `.env` 文件。"""
    names = ("OPENCODE_GO_API_KEY", "OPENCODE_API_KEY", "SILICONFLOW_API_KEY")
    for name in names:
        if os.environ.get(name):
            return os.environ[name]
    env_file = Path(".env")
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            for name in names:
                if line.startswith(f"{name}="):
                    return line.split("=", 1)[1].strip().strip("'\"")
    return ""
