"""LLM judge：判断回答与参考答案事实是否一致。"""

from __future__ import annotations

import os

from pydantic import BaseModel

from ..config import CHAT_JUDGE_MAX_OUTPUT_TOKENS
from ..rag.generate import build_chat_model

JUDGE_PROMPT = """你是严格的评测员。判断【回答】是否与【参考答案】一致，且没有编造。
只输出 JSON：{{"correct": true, "reason": "..."}}。
允许措辞不同；只比较事实。

问题：{question}
参考答案：{gold_answer}
回答：{answer}
"""


class JudgeVerdict(BaseModel):
    """judge 的结构化输出。"""

    correct: bool
    reason: str = ""


class JudgeError(RuntimeError):
    """judge 调用失败。"""


def judge_answer(question: str, gold_answer: str, answer: str, *, model=None) -> dict:
    """调用 LLM judge；拒答/空回答直接判错，不调用模型。"""
    text = str(answer or "").strip()
    if not text or text.startswith("无法回答"):
        return {"correct": False, "reason": "abstained/empty"}
    try:
        llm = model or build_chat_model(max_tokens=CHAT_JUDGE_MAX_OUTPUT_TOKENS)
        chain = llm.with_structured_output(JudgeVerdict)
        verdict = chain.invoke(JUDGE_PROMPT.format(
            question=question, gold_answer=gold_answer, answer=text))
    except Exception as exc:  # noqa: BLE001
        api_key = os.environ.get("OPENCODE_GO_API_KEY", "") or os.environ.get("OPENCODE_API_KEY", "")
        msg = str(exc).replace(api_key, "***") if api_key else str(exc)
        raise JudgeError(f"judge 失败：{type(exc).__name__}: {msg}") from exc
    return {"correct": bool(verdict.correct), "reason": verdict.reason}
