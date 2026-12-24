"""检索/生成服务容器：按 rung 共享懒加载索引与 LLM，测试可注入 fake。"""

from __future__ import annotations

from ..config import (
    CHROMA_DIR,
    CONTEXTUAL_BM25_MANIFEST_PATH,
    CONTEXTUAL_BM25_TOKENS_PATH,
    CONTEXTUAL_COLLECTION,
    CONTEXTUAL_MANIFEST_PATH,
    CONTEXTUAL_PATH,
    RAPTOR_COLLECTION,
    RAPTOR_MANIFEST_PATH,
    RAPTOR_PATH,
)
from .bm25 import load_index as load_bm25
from .dense import DenseIndex
from .generate import build_chat_model
from .rerank import rerank_hits


class RAGServices:
    """按需加载各类 BM25、dense、rerank 与 ChatLiteLLM，供流水线节点共享。"""

    def __init__(
        self,
        *,
        dense_index=None,
        bm25_index=None,
        contextual_dense_index=None,
        contextual_bm25_index=None,
        raptor_index=None,
        model=None,
        rerank_fn=None,
    ) -> None:
        self._dense = dense_index
        self._bm25 = bm25_index
        self._contextual_dense = contextual_dense_index
        self._contextual_bm25 = contextual_bm25_index
        self._raptor = raptor_index
        self._model = model
        self._rerank_fn = rerank_fn

    @property
    def dense(self):
        """懒加载基础 DenseIndex。"""
        if self._dense is None:
            self._dense = DenseIndex.load()
        return self._dense

    @property
    def bm25(self):
        """懒加载基础 BM25 索引。"""
        if self._bm25 is None:
            self._bm25 = load_bm25()
        return self._bm25

    @property
    def contextual_dense(self):
        """懒加载 contextual dense 索引。"""
        if self._contextual_dense is None:
            self._contextual_dense = DenseIndex.load(
                CONTEXTUAL_PATH,
                CHROMA_DIR,
                CONTEXTUAL_MANIFEST_PATH,
                collection=CONTEXTUAL_COLLECTION,
            )
        return self._contextual_dense

    @property
    def contextual_bm25(self):
        """懒加载 contextual BM25 索引（文本字段为 contextual_text）。"""
        if self._contextual_bm25 is None:
            self._contextual_bm25 = load_bm25(
                CONTEXTUAL_PATH,
                CONTEXTUAL_BM25_TOKENS_PATH,
                CONTEXTUAL_BM25_MANIFEST_PATH,
                text_field="contextual_text",
                source="bm25_contextual",
            )
        return self._contextual_bm25

    @property
    def raptor(self):
        """懒加载 RAPTOR 摘要节点 dense 索引。"""
        if self._raptor is None:
            self._raptor = DenseIndex.load(
                RAPTOR_PATH,
                CHROMA_DIR,
                RAPTOR_MANIFEST_PATH,
                collection=RAPTOR_COLLECTION,
            )
        return self._raptor

    @property
    def model(self):
        """懒加载 ChatLiteLLM。"""
        if self._model is None:
            self._model = build_chat_model()
        return self._model

    def rerank(self, query: str, hits: list[dict], *, top_n: int = 5) -> list[dict]:
        """调用可注入的 rerank 函数（默认 ohmyrags.rag.rerank.rerank_hits）。"""
        fn = self._rerank_fn or rerank_hits
        return fn(query, hits, top_n=top_n)
