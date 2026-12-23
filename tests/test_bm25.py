"""BM25 token 缓存与检索回归测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ohmyrags.rag import bm25


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class BM25Test(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.chunks = self.dir / "chunks.jsonl"
        write_jsonl(self.chunks, [
            {"chunk_id": "c1:000", "doc_id": "c1", "title": "火星", "text": "火星一号是荷兰的非营利火星殖民计划。"},
            {"chunk_id": "c2:000", "doc_id": "c2", "title": "月球", "text": "月球是地球的天然卫星。"},
            {"chunk_id": "c3:000", "doc_id": "c3", "title": "苏州", "text": "苏州是江苏省的地级市。"},
        ])

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_tokenize_drops_punctuation_and_keeps_cjk_alnum(self) -> None:
        tokens = bm25.tokenize("增禄，字学亭！ABC 123。")
        self.assertIn("增禄", tokens)
        self.assertIn("ABC", tokens)
        self.assertIn("123", tokens)
        self.assertTrue(all(bm25.TOKEN_RE.search(t) for t in tokens))
        self.assertNotIn("，", tokens)
        self.assertNotIn("！", tokens)

    def test_build_load_search(self) -> None:
        manifest = bm25.build_token_cache(self.chunks, self.dir / "out")
        self.assertEqual(manifest["chunks"], 3)
        self.assertGreater(manifest["total_tokens"], 0)
        index = bm25.load_index(
            self.chunks, self.dir / "out" / "tokens.jsonl", self.dir / "out" / "manifest.json")
        hits = index.search("火星殖民计划", k=2)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["chunk_id"], "c1:000")
        self.assertEqual(hits[0]["source"], "bm25")
        self.assertEqual(hits[0]["rank"], 1)
        self.assertGreater(hits[0]["score"], 0)

    def test_load_does_not_call_tokenize_on_chunks(self) -> None:
        bm25.build_token_cache(self.chunks, self.dir / "out")
        with mock.patch.object(bm25, "tokenize", side_effect=AssertionError("should not tokenize chunks")):
            index = bm25.load_index(
                self.chunks, self.dir / "out" / "tokens.jsonl", self.dir / "out" / "manifest.json")
        self.assertEqual(len(index.chunks), 3)

    def test_stale_chunks_rejected(self) -> None:
        bm25.build_token_cache(self.chunks, self.dir / "out")
        self.chunks.write_text(self.chunks.read_text(encoding="utf-8") + " ", encoding="utf-8")
        with self.assertRaises(bm25.BM25CacheError):
            bm25.load_index(
                self.chunks, self.dir / "out" / "tokens.jsonl", self.dir / "out" / "manifest.json")

    def test_missing_cache_rejected(self) -> None:
        with self.assertRaises(bm25.BM25CacheError):
            bm25.load_index(
                self.chunks, self.dir / "missing" / "tokens.jsonl", self.dir / "missing" / "manifest.json")


if __name__ == "__main__":
    unittest.main()
