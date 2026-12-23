"""切块核心：对 chonkie `SentenceChunker` 的薄封装。"""

from __future__ import annotations

import tiktoken
from chonkie import SentenceChunker


class DocumentChunker:
    """封装 SentenceChunker，把文档转成带稳定 id 和偏移量的 chunk 记录。"""

    def __init__(
        self,
        *,
        chunk_size: int,
        chunk_overlap: int,
        encoding: str,
        delim: list[str],
        include_delim: str | None = "prev",
    ) -> None:
        """保存切块参数并构建按 token 计数的 SentenceChunker。

        `encoding` 指定 tiktoken 编码，使 token 预算与目标模型家族一致。
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding = encoding
        self._encoder = tiktoken.get_encoding(encoding)
        self._chunker = SentenceChunker(
            tokenizer=self._encoder,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            delim=delim,
            include_delim=include_delim,
        )

    def chunk_document(self, doc: dict) -> list[dict]:
        """把单篇文档切成 chunk 记录，chunk_id 格式为 `doc_id:seq`。"""
        text = doc["text"]
        if not text:
            return []

        rows: list[dict] = []
        for seq, chunk in enumerate(self._chunker.chunk(text)):
            rows.append(
                {
                    "chunk_id": f"{doc['doc_id']}:{seq:03d}",
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "theme": doc["theme"],
                    "seq": seq,
                    "text": chunk.text,
                    "start": chunk.start_index,
                    "end": chunk.end_index,
                    "tokens": chunk.token_count,
                    "chars": chunk.end_index - chunk.start_index,
                }
            )
        return rows
