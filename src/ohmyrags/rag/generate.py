"""生成层：用 ChatLiteLLM 基于检索上下文回答，要求引用资料编号。"""

from __future__ import annotations

import os
import time
import uuid

from langchain_litellm import ChatLiteLLM

from ..config import (
    CHAT_MAX_OUTPUT_TOKENS,
    CHAT_MAX_RETRIES,
    CHAT_MODEL,
    CHAT_TIMEOUT_SECONDS,
    MAX_CONTEXT_TOKENS,
    TOP_K,
)
from .context import build_context, count_tokens, extract_citations

GENERATE_PROMPT = """你是严谨的中文问答助手，只能依据下面编号的资料回答问题。

规则：
1. 只使用资料中的事实，不要编造资料外的信息。
2. 如果资料不足以回答问题，只回答「无法回答」。
3. 回答中引用资料编号，如 [1]、[2]；不要输出不存在的编号。
4. 回答简洁、直接，使用中文。

资料：
{context}

问题：{question}
回答："""


class GenerationError(RuntimeError):
    """生成阶段调用失败。"""


def build_chat_model(*, max_tokens: int = CHAT_MAX_OUTPUT_TOKENS) -> ChatLiteLLM:
    """构造 OpenCode Go 的 ChatLiteLLM 客户端（需 x-opencode-session 路由头）。"""
    model = CHAT_MODEL if "/" in CHAT_MODEL else f"opencode_go/{CHAT_MODEL}"
    session = os.environ.get("OPENCODE_SESSION_ID") or f"ses_{uuid.uuid4().hex}"
    return ChatLiteLLM(
        model=model,
        temperature=0,
        max_tokens=max_tokens,
        timeout=CHAT_TIMEOUT_SECONDS,
        max_retries=CHAT_MAX_RETRIES,
        extra_headers={"x-opencode-session": session},
    )


def message_usage(message, prompt_text: str, answer: str) -> dict:
    """从回复读取 token 用量；缺失时用 tiktoken 估算。"""
    meta = getattr(message, "usage_metadata", None) or {}
    if meta:
        tokens_in = int(meta.get("input_tokens", 0) or 0)
        tokens_out = int(meta.get("output_tokens", 0) or 0)
        if tokens_in or tokens_out:
            return {"tokens_in": tokens_in, "tokens_out": tokens_out, "llm_calls": 1}
    raw = getattr(message, "response_metadata", None) or {}
    token_usage = raw.get("token_usage") or {}
    tokens_in = int(token_usage.get("prompt_tokens", 0) or 0) or count_tokens(prompt_text)
    tokens_out = int(token_usage.get("completion_tokens", 0) or 0) or count_tokens(answer)
    return {"tokens_in": tokens_in, "tokens_out": tokens_out, "llm_calls": 1}


def invoke_text(prompt: str, *, model=None):
    """调用 ChatLiteLLM 返回 AIMessage；异常包装为 GenerationError 并对 key 脱敏。"""
    llm = model or build_chat_model()
    try:
        return llm.invoke(prompt)
    except Exception as exc:  # noqa: BLE001
        api_key = os.environ.get("OPENCODE_GO_API_KEY", "") or os.environ.get("OPENCODE_API_KEY", "")
        text = str(exc).replace(api_key, "***") if api_key else str(exc)
        raise GenerationError(f"生成失败：{type(exc).__name__}: {text}") from exc


def generate_answer(
    question: str,
    hits: list[dict],
    *,
    model=None,
    top_k: int = TOP_K,
    budget: int = MAX_CONTEXT_TOKENS,
) -> dict:
    """拼上下文并生成答案；无可用上下文时直接返回「无法回答」。"""
    context, kept = build_context(hits, top_k=top_k, budget=budget)
    result = {
        "answer": "无法回答",
        "abstained": True,
        "hits": kept,
        "context": context,
        "citations": [],
        "usage": {"tokens_in": 0, "tokens_out": 0, "llm_calls": 0},
        "latency_ms": 0.0,
    }
    if not kept or not context.strip():
        return result

    prompt = GENERATE_PROMPT.format(context=context, question=question)
    started = time.perf_counter()
    message = invoke_text(prompt, model=model)
    content = getattr(message, "content", "")
    answer = content if isinstance(content, str) else str(content)
    answer = answer.strip()
    abstained = answer.startswith("无法回答") or not answer
    result.update({
        "answer": answer or "无法回答",
        "abstained": abstained,
        "citations": [] if abstained else extract_citations(answer, kept),
        "usage": message_usage(message, prompt, answer),
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
    })
    return result
