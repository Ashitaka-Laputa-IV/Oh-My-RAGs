"""Rerank 组件离线测试（mock litellm.rerank，不访问网络）。"""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from ohmyrags.rag import rerank


def make_hits() -> list[dict]:
    return [
        {"chunk_id": "c1:000", "doc_id": "c1", "title": "A", "text": "苹果是水果", "score": 0.6, "rank": 1, "source": "dense"},
        {"chunk_id": "c2:000", "doc_id": "c2", "title": "B", "text": "香蕉是热带水果", "score": 0.5, "rank": 2, "source": "dense"},
        {"chunk_id": "c3:000", "doc_id": "c3", "title": "C", "text": "火星殖民计划", "score": 0.4, "rank": 3, "source": "dense"},
    ]


class RerankTest(unittest.TestCase):
    def setUp(self) -> None:
        self.env = mock.patch.dict(os.environ, {
            "SILICONFLOW_API_KEY": "test-key",
            "SILICONFLOW_BASE_URL": "https://example.test/v1",
        })
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_rerank_maps_results_and_keeps_original(self) -> None:
        hits = make_hits()
        original = [dict(h) for h in hits]
        fake = SimpleNamespace(results=[
            {"index": 2, "relevance_score": 0.9},
            {"index": 0, "relevance_score": 0.3},
        ])
        with mock.patch.object(rerank.litellm, "rerank", return_value=fake) as mocked:
            out = rerank.rerank_hits("火星", hits, top_n=2)

        kwargs = mocked.call_args.kwargs
        self.assertEqual(kwargs["model"], "jina_ai/BAAI/bge-reranker-v2-m3")
        self.assertEqual(kwargs["query"], "火星")
        self.assertEqual(kwargs["documents"], [h["text"] for h in hits])
        self.assertEqual(kwargs["top_n"], 2)
        self.assertEqual(kwargs["api_base"], "https://example.test/v1")
        self.assertEqual(kwargs["api_key"], "test-key")
        self.assertEqual(kwargs["timeout"], 60)

        self.assertEqual([h["chunk_id"] for h in out], ["c3:000", "c1:000"])
        self.assertEqual([h["rank"] for h in out], [1, 2])
        self.assertEqual([h["source"] for h in out], ["rerank", "rerank"])
        self.assertAlmostEqual(out[0]["score"], 0.9)
        self.assertEqual(out[0]["title"], "C")
        self.assertEqual(out[0]["text"], "火星殖民计划")
        self.assertEqual(hits, original)

    def test_build_reranker_binds_config_and_validates_key(self) -> None:
        with mock.patch.object(rerank.litellm, "rerank", return_value=SimpleNamespace(results=[])) as mocked:
            runner = rerank.build_reranker()
            runner(query="q", documents=["a"], top_n=1)
        kwargs = mocked.call_args.kwargs
        self.assertEqual(kwargs["model"], "jina_ai/BAAI/bge-reranker-v2-m3")
        self.assertEqual(kwargs["api_base"], "https://example.test/v1")
        self.assertEqual(kwargs["api_key"], "test-key")
        self.assertEqual(kwargs["timeout"], 60)
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(rerank.RerankError):
                rerank.build_reranker()

    def test_empty_hits_no_call(self) -> None:
        with mock.patch.object(rerank.litellm, "rerank") as mocked:
            self.assertEqual(rerank.rerank_hits("q", []), [])
        mocked.assert_not_called()

    def test_top_n_capped_to_hits_len(self) -> None:
        hits = make_hits()[:2]
        fake = SimpleNamespace(results=[{"index": 1, "relevance_score": 0.8}])
        with mock.patch.object(rerank.litellm, "rerank", return_value=fake) as mocked:
            out = rerank.rerank_hits("q", hits, top_n=10)
        self.assertEqual(mocked.call_args.kwargs["top_n"], 2)
        self.assertEqual(out[0]["chunk_id"], "c2:000")

    def test_missing_key_raises(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch.object(rerank.litellm, "rerank") as mocked:
                with self.assertRaises(rerank.RerankError):
                    rerank.rerank_hits("q", make_hits())
        mocked.assert_not_called()

    def test_api_error_wrapped_and_key_redacted(self) -> None:
        with mock.patch.object(rerank.litellm, "rerank", side_effect=RuntimeError("boom test-key")):
            with self.assertRaises(rerank.RerankError) as ctx:
                rerank.rerank_hits("q", make_hits())
        self.assertNotIn("test-key", str(ctx.exception))
        self.assertIn("***", str(ctx.exception))

    def test_invalid_indices_skipped_and_all_invalid_raises(self) -> None:
        hits = make_hits()
        fake = SimpleNamespace(results=[
            {"index": 99, "relevance_score": 0.9},
            {"index": 1, "relevance_score": 0.5},
        ])
        with mock.patch.object(rerank.litellm, "rerank", return_value=fake):
            out = rerank.rerank_hits("q", hits, top_n=5)
        self.assertEqual([h["chunk_id"] for h in out], ["c2:000"])

        bad = SimpleNamespace(results=[{"index": -1, "relevance_score": 0.9}])
        with mock.patch.object(rerank.litellm, "rerank", return_value=bad):
            with self.assertRaises(rerank.RerankError):
                rerank.rerank_hits("q", hits, top_n=5)


if __name__ == "__main__":
    unittest.main()
