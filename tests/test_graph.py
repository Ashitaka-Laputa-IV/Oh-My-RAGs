"""LangGraph 状态机离线测试（fake services / fake model）。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from ohmyrags.rag.graph import HYDE_PROMPT, MULTI_QUERY_PROMPT, build_graph, parse_queries
from ohmyrags.rag.pipeline import PipelineError, run_rung
from ohmyrags.rag.rungs import RUNGS, resolve_rungs
from ohmyrags.rag.services import RAGServices


def make_hit(chunk_id: str, text: str, title: str = "T") -> dict:
    return {"chunk_id": chunk_id, "doc_id": chunk_id.split(":")[0], "title": title,
            "text": text, "score": 0.5, "rank": 1, "source": "dense"}


def message(content: str) -> SimpleNamespace:
    return SimpleNamespace(content=content, usage_metadata={"input_tokens": 10, "output_tokens": 4})


class FakeDense:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: str, k: int = 10) -> list[dict]:
        self.queries.append(query)
        return [make_hit("d1:000", f"关于 {query} 的资料"), make_hit("d2:000", "其他资料")]


class FakeBM25:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: str, k: int = 10) -> list[dict]:
        self.queries.append(query)
        return [make_hit("b1:000", f"bm25 命中 {query}", "B")]


class FakeModel:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> SimpleNamespace:
        self.prompts.append(prompt)
        if "维基百科风格" in prompt:
            return message("假设的维基段落")
        if "改写成 3 个" in prompt:
            return message("改写一\n改写二\n改写三")
        return message("这是答案 [1]")


class GraphTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dense = FakeDense()
        self.bm25 = FakeBM25()
        self.model = FakeModel()
        self.rerank_calls: list[tuple[str, list[dict], int]] = []

        def fake_rerank(query, hits, *, top_n=5):
            self.rerank_calls.append((query, hits, top_n))
            return [{**hit, "score": 0.9, "rank": i, "source": "rerank"}
                    for i, hit in enumerate(hits[:top_n], start=1)]

        self.services = RAGServices(
            dense_index=self.dense,
            bm25_index=self.bm25,
            model=self.model,
            rerank_fn=fake_rerank,
        )

    def test_build_graph_and_rung_table(self) -> None:
        graph = build_graph(self.services)
        self.assertIsNotNone(graph)
        self.assertEqual(list(RUNGS)[:5], ["r0_dense", "r1_hybrid", "r2_rerank", "r3_hyde", "r4_multiquery"])
        self.assertEqual(resolve_rungs("all"), list(RUNGS))
        self.assertEqual(resolve_rungs("r0_dense,r1_hybrid"), ["r0_dense", "r1_hybrid"])
        with self.assertRaises(ValueError):
            resolve_rungs("nope")

    def test_r0_dense(self) -> None:
        result = run_rung("问题", "r0_dense", services=self.services)
        self.assertEqual([t["node"] for t in result["trajectory"]],
                         ["plan", "retrieve_dense", "generate", "finalize"])
        self.assertEqual(self.dense.queries, ["问题"])
        self.assertEqual(result["candidates"][0]["source"], "dense")
        self.assertEqual(result["citations"], ["d1:000"])
        self.assertEqual(result["usage"]["llm_calls"], 1)

    def test_r1_hybrid_uses_rrf(self) -> None:
        result = run_rung("问题", "r1_hybrid", services=self.services)
        nodes = [t["node"] for t in result["trajectory"]]
        self.assertEqual(nodes, ["plan", "retrieve_hybrid", "fuse_rrf", "generate", "finalize"])
        self.assertTrue(all(h["source"] == "rrf" for h in result["candidates"]))
        self.assertEqual(self.dense.queries, ["问题"])
        self.assertEqual(self.bm25.queries, ["问题"])

    def test_r2_rerank_uses_original_question(self) -> None:
        result = run_rung("问题", "r2_rerank", services=self.services)
        nodes = [t["node"] for t in result["trajectory"]]
        self.assertEqual(nodes, ["plan", "retrieve_hybrid", "fuse_rrf", "rerank", "generate", "finalize"])
        self.assertEqual(self.rerank_calls[0][0], "问题")
        self.assertEqual(self.rerank_calls[0][2], 5)
        self.assertTrue(all(h["source"] == "rerank" for h in result["candidates"]))

    def test_r3_hyde_retrieves_with_hypothetical_and_reranks_original(self) -> None:
        result = run_rung("问题", "r3_hyde", services=self.services)
        nodes = [t["node"] for t in result["trajectory"]]
        self.assertEqual(nodes, ["plan", "hyde", "retrieve_hybrid", "fuse_rrf", "rerank", "generate", "finalize"])
        self.assertEqual(self.dense.queries, ["假设的维基段落"])
        self.assertEqual(self.rerank_calls[0][0], "问题")
        self.assertEqual(result["usage"]["llm_calls"], 2)

    def test_r4_multiquery_rewrites_and_retrieves_all_variants(self) -> None:
        result = run_rung("问题", "r4_multiquery", services=self.services)
        nodes = [t["node"] for t in result["trajectory"]]
        self.assertEqual(nodes, ["plan", "rewrite_multi_query", "retrieve_multi", "fuse_rrf", "rerank", "generate", "finalize"])
        self.assertEqual(len(self.dense.queries), 4)
        self.assertEqual(self.dense.queries[0], "问题")
        self.assertIn("改写一", self.dense.queries)
        self.assertEqual(self.rerank_calls[0][0], "问题")
        self.assertEqual(result["usage"]["llm_calls"], 2)

    def test_parse_queries_and_reject_bad_rung(self) -> None:
        self.assertEqual(parse_queries("1. 甲\n- 乙\n\n丙"), ["甲", "乙", "丙"])
        with self.assertRaises(PipelineError):
            run_rung("", "r0_dense", services=self.services)
        with self.assertRaises(PipelineError):
            run_rung("问题", "r9_unknown", services=self.services)


if __name__ == "__main__":
    unittest.main()
