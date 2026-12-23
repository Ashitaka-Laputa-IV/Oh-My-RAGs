"""Dense Chroma 索引离线测试（fake embeddings，不访问网络）。"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from langchain_core.embeddings import Embeddings

from ohmyrags.rag.dense import DenseIndex, DenseIndexError, collection_count, open_chroma
from ohmyrags.rag.embeddings import EmbeddingConfigError, build_embeddings
from scripts.build_dense_index import build_index


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class FakeEmbeddings(Embeddings):
    """按关键词生成 1024 维向量，便于离线验证 Chroma cosine 检索。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * 1024
        if "火星" in text:
            v[0] = 1.0
        elif "月球" in text:
            v[1] = 1.0
        elif "苹果" in text or "香蕉" in text:
            v[2] = 1.0
        else:
            v[3] = 1.0
        return v

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(("documents", len(texts)))
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(("query", 1))
        return self._vec(text)


class DenseTest(unittest.TestCase):
    def setUp(self) -> None:
        # Windows 上 Chroma 的持久化客户端在进程退出前仍持有文件句柄，
        # 忽略临时目录清理失败，避免掩盖断言本身的错误。
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir = Path(self.tmp.name)
        self.chunks = self.dir / "chunks.jsonl"
        self.chroma = self.dir / "chroma"
        self.manifest = self.dir / "manifest-dense.json"
        write_jsonl(self.chunks, [
            {"chunk_id": "c1:000", "doc_id": "c1", "title": "火星", "theme": "tech", "text": "火星一号是荷兰火星殖民计划。"},
            {"chunk_id": "c2:000", "doc_id": "c2", "title": "月球", "theme": "tech", "text": "月球是地球的天然卫星。"},
            {"chunk_id": "c3:000", "doc_id": "c3", "title": "水果", "theme": "life", "text": "苹果和香蕉都是水果。"},
        ])

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_build_manifest_and_search(self) -> None:
        fake = FakeEmbeddings()
        result = build_index(self.chunks, self.chroma, self.manifest, fake, batch_size=2)
        self.assertEqual(result["chunks"], 3)
        self.assertEqual(result["dimension"], 1024)
        self.assertEqual(result["distance"], "cosine")
        self.assertTrue(self.manifest.exists())
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual(manifest["collection"], "chunks")
        self.assertEqual(manifest["model"], "openai/BAAI/bge-m3")

        index = DenseIndex.load(self.chunks, self.chroma, self.manifest, embeddings=fake)
        hits = index.search("火星探测", k=2)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["chunk_id"], "c1:000")
        self.assertEqual(hits[0]["source"], "dense")
        self.assertEqual(hits[0]["rank"], 1)
        self.assertGreater(hits[0]["score"], 0.9)
        self.assertLessEqual(hits[0]["score"], 1.0)

    def test_skip_up_to_date_does_not_call_embedding(self) -> None:
        fake = FakeEmbeddings()
        build_index(self.chunks, self.chroma, self.manifest, fake, batch_size=2)
        calls_before = len(fake.calls)
        result = build_index(self.chunks, self.chroma, self.manifest, fake, batch_size=2)
        self.assertEqual(result["status"], "up_to_date")
        self.assertEqual(len(fake.calls), calls_before)

    def test_stale_chunks_rejected_and_rebuild(self) -> None:
        fake = FakeEmbeddings()
        build_index(self.chunks, self.chroma, self.manifest, fake, batch_size=2)
        with self.chunks.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"chunk_id": "c4:000", "doc_id": "c4", "title": "新", "theme": "life", "text": "新内容"}, ensure_ascii=False) + "\n")
        with self.assertRaises(DenseIndexError):
            DenseIndex.load(self.chunks, self.chroma, self.manifest, embeddings=fake)
        with self.assertRaises(DenseIndexError):
            build_index(self.chunks, self.chroma, self.manifest, fake, batch_size=2)
        result = build_index(self.chunks, self.chroma, self.manifest, fake, batch_size=2, rebuild=True)
        self.assertEqual(result["chunks"], 4)
        self.assertEqual(collection_count(open_chroma(fake, self.chroma)), 4)
        index = DenseIndex.load(self.chunks, self.chroma, self.manifest, embeddings=fake)
        self.assertEqual(index.search("新内容", k=1)[0]["chunk_id"], "c4:000")

    def test_missing_manifest_rejected(self) -> None:
        with self.assertRaises(DenseIndexError):
            DenseIndex.load(self.chunks, self.chroma, self.manifest, embeddings=FakeEmbeddings())

    def test_missing_api_key_raises(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(EmbeddingConfigError):
                build_embeddings()


if __name__ == "__main__":
    unittest.main()
