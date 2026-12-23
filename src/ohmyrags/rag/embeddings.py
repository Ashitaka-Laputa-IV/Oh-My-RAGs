"""嵌入模型工厂：LiteLLMEmbeddings + SiliconFlow / BGE-M3。"""

from __future__ import annotations

import os

from langchain_litellm import LiteLLMEmbeddings

from ..config import EMBED_MODEL, SILICONFLOW_BASE_URL


class EmbeddingConfigError(RuntimeError):
    """嵌入配置缺失或环境变量不完整。"""


def build_embeddings() -> LiteLLMEmbeddings:
    """构造 bge-m3 的 LiteLLMEmbeddings；OpenAI-compatible 方式指向 SiliconFlow。"""
    api_key = os.environ.get("SILICONFLOW_API_KEY")
    if not api_key:
        raise EmbeddingConfigError("SILICONFLOW_API_KEY is not set")

    model = EMBED_MODEL if EMBED_MODEL.startswith("openai/") else f"openai/{EMBED_MODEL}"
    return LiteLLMEmbeddings(
        model=model,
        api_key=api_key,
        api_base=os.environ.get("SILICONFLOW_BASE_URL", SILICONFLOW_BASE_URL),
        max_retries=2,
        request_timeout=60,
    )
