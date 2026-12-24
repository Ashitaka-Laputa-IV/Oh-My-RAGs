"""r0–r8 与 adaptive 计划表流水线离线测试（fake services / fake model）。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from ohmyrags.rag.pipeline import PipelineError, parse_grade, parse_queries, run_rung
from ohmyrags.rag.rungs import ALL_RUNGS, RUNGS, adaptive_plan, resolve_rungs
from ohmyrags.rag.services import RAGServices


def make_hit(chunk_id: str, text: str, title: str = "T", *,
             doc_id: str | None = None, doc_ids: list[str] | None = None,
             source: str = "dense") -> dict:
    doc = doc_id if doc_id is not None else chunk_id.split(":")[0]
    return {"chunk_id": chunk_id, "doc_id": doc, "doc_ids": doc_ids or ([doc] if doc else []),
            "title": title, "text": text, "score": 0.5, "rank": 1, "source": source}


def message(content: str) -> SimpleNamespace:
    return SimpleNamespace(content=content, usage_metadata={"input_tokens": 10, "output_tokens": 4})


class FakeDense:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: str, k: int = 10, *, source: str = "dense") -> list[dict]:
        self.queries.append(query)
        return [make_hit("d1:000", f"关于 {query} 的资料", source=source),
                make_hit("d2:000", "其他资料", source=source)]


class FakeBM25:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: str, k: int = 10) -> list[dict]:
        self.queries.append(query)
        return [make_hit("b1:000", f"bm25 命中 {query}", "B", source="bm25")]


class FakeRaptor:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: str, k: int = 10, *, source: str = "raptor") -> list[dict]:
        self.queries.append(query)
        return [make_hit("raptor:L1:0000", "摘要覆盖 d1", "RAPTOR L1",
                         doc_id="", doc_ids=["d1"], source=source)]


class FakeModel:
    def __init__(self, *, grade_response: str = '{"relevant": [1], "verdict": "correct"}',
                 agentic_responses: list[str] | None = None,
                 rewrite_response: str = "改写查询") -> None:
        self.prompts: list[str] = []
        self.grade_response = grade_response
        self.agentic_responses = list(agentic_responses or ["FINAL: 足够"])
        self.rewrite_response = rewrite_response

    def invoke(self, prompt: str) -> SimpleNamespace:
        self.prompts.append(prompt)
        if "维基百科风格" in prompt:
            return message("假设的维基段落")
        if "改写成 3 个" in prompt:
            return message("改写一\n改写二\n改写三")
        if "判断下面每个片段" in prompt:
            return message(self.grade_response)
        if "你要回答一个中文问题" in prompt:
            return message(self.agentic_responses.pop(0) if self.agentic_responses else "FINAL: 足够")
        if "改写成更适合检索" in prompt:
            return message(self.rewrite_response)
        return message("这是答案 [1]")


class PipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dense = FakeDense()
        self.bm25 = FakeBM25()
        self.raptor = FakeRaptor()
        self.model = FakeModel()
        self.rerank_calls: list[tuple[str, list[dict], int]] = []

        def fake_rerank(query, hits, *, top_n=5):
            self.rerank_calls.append((query, hits, top_n))
            return [{**hit, "score": 0.9, "rank": i, "source": "rerank"}
                    for i, hit in enumerate(hits[:top_n], start=1)]

        self.services = RAGServices(
            dense_index=self.dense,
            bm25_index=self.bm25,
            contextual_dense_index=self.dense,
            contextual_bm25_index=self.bm25,
            raptor_index=self.raptor,
            model=self.model,
            rerank_fn=fake_rerank,
        )

    def test_rung_table_and_resolve(self) -> None:
        self.assertEqual(list(RUNGS)[:5], ["r0_dense", "r1_hybrid", "r2_rerank", "r3_hyde", "r4_multiquery"])
        self.assertEqual(len(RUNGS), 9)
        self.assertEqual(resolve_rungs("all"), ALL_RUNGS)
        self.assertEqual(resolve_rungs("r0_dense,adaptive"), ["r0_dense", "adaptive"])
        with self.assertRaises(ValueError):
            resolve_rungs("nope")

    def test_adaptive_plan_rules(self) -> None:
        self.assertEqual(adaptive_plan("q", "multi"), ("r8_agentic", "type=multi"))
        self.assertEqual(adaptive_plan("q", "none"), ("r7_crag", "type=no_answer"))
        self.assertEqual(adaptive_plan("q", "global"), ("r6_raptor", "type=global"))
        self.assertEqual(adaptive_plan("长" * 61), ("r4_multiquery", "long_question"))
        self.assertEqual(adaptive_plan("短问题"), ("r1_hybrid", "default"))

    def test_r0_dense(self) -> None:
        result = run_rung("问题", "r0_dense", services=self.services)
        self.assertEqual([t["node"] for t in result["trajectory"]], ["retrieve_dense", "generate"])
        self.assertEqual(self.dense.queries, ["问题"])
        self.assertEqual(result["candidates"][0]["source"], "dense")
        self.assertEqual(result["citations"], ["d1:000"])
        self.assertEqual(result["usage"]["llm_calls"], 1)

    def test_r1_hybrid_uses_rrf(self) -> None:
        result = run_rung("问题", "r1_hybrid", services=self.services)
        nodes = [t["node"] for t in result["trajectory"]]
        self.assertEqual(nodes, ["retrieve_hybrid", "fuse_rrf", "generate"])
        self.assertTrue(all(h["source"] == "rrf" for h in result["candidates"]))
        self.assertEqual(self.dense.queries, ["问题"])
        self.assertEqual(self.bm25.queries, ["问题"])

    def test_r2_rerank_uses_original_question(self) -> None:
        result = run_rung("问题", "r2_rerank", services=self.services)
        nodes = [t["node"] for t in result["trajectory"]]
        self.assertEqual(nodes, ["retrieve_hybrid", "fuse_rrf", "rerank", "generate"])
        self.assertEqual(self.rerank_calls[0][0], "问题")
        self.assertEqual(self.rerank_calls[0][2], 5)
        self.assertTrue(all(h["source"] == "rerank" for h in result["candidates"]))

    def test_r3_hyde_retrieves_with_hypothetical_and_reranks_original(self) -> None:
        result = run_rung("问题", "r3_hyde", services=self.services)
        nodes = [t["node"] for t in result["trajectory"]]
        self.assertEqual(nodes, ["hyde", "retrieve_hybrid", "fuse_rrf", "rerank", "generate"])
        self.assertEqual(self.dense.queries, ["假设的维基段落"])
        self.assertEqual(self.rerank_calls[0][0], "问题")
        self.assertEqual(result["usage"]["llm_calls"], 2)

    def test_r4_multiquery_rewrites_and_retrieves_all_variants(self) -> None:
        result = run_rung("问题", "r4_multiquery", services=self.services)
        nodes = [t["node"] for t in result["trajectory"]]
        self.assertEqual(nodes, ["rewrite_multi_query", "retrieve_multi", "fuse_rrf", "rerank", "generate"])
        self.assertEqual(len(self.dense.queries), 4)
        self.assertEqual(self.dense.queries[0], "问题")
        self.assertIn("改写一", self.dense.queries)
        self.assertEqual(self.rerank_calls[0][0], "问题")
        self.assertEqual(result["usage"]["llm_calls"], 2)

    def test_r5_contextual_uses_contextual_indexes(self) -> None:
        result = run_rung("问题", "r5_contextual", services=self.services)
        nodes = [t["node"] for t in result["trajectory"]]
        self.assertEqual(nodes, ["retrieve_contextual", "fuse_rrf", "rerank", "generate"])
        self.assertEqual(self.dense.queries, ["问题"])
        self.assertEqual(self.bm25.queries, ["问题"])
        self.assertEqual(result["candidates"][0]["source"], "rerank")

    def test_r6_raptor_fuses_leaves_and_summaries(self) -> None:
        result = run_rung("问题", "r6_raptor", services=self.services)
        nodes = [t["node"] for t in result["trajectory"]]
        self.assertEqual(nodes, ["retrieve_raptor", "fuse_rrf", "rerank", "generate"])
        self.assertEqual(self.raptor.queries, ["问题"])
        self.assertIn("raptor:L1:0000", [h["chunk_id"] for h in result["candidates"]])
        self.assertEqual(self.rerank_calls[0][0], "问题")

    def test_r6_preserves_dense_order_without_summaries(self) -> None:
        """没有摘要命中时，融合节点保留叶子原有的排名和分数。"""
        self.raptor.search = lambda *args, **kwargs: []
        run_rung("问题", "r6_raptor", services=self.services)
        _, leaves, _ = self.rerank_calls[0]
        self.assertEqual([h["chunk_id"] for h in leaves], ["d1:000", "d2:000"])
        self.assertEqual([h["score"] for h in leaves], [0.5, 0.5])

    def test_r7_crag_filters_to_relevant_candidates(self) -> None:
        result = run_rung("问题", "r7_crag", services=self.services)
        nodes = [t["node"] for t in result["trajectory"]]
        self.assertEqual(nodes, ["retrieve_hybrid", "fuse_rrf", "rerank", "grade", "generate"])
        self.assertEqual(len(result["candidates"]), 1)
        self.assertEqual(result["candidates"][0]["chunk_id"], "d1:000")
        self.assertEqual(result["usage"]["llm_calls"], 2)

    def test_r7_crag_rewrites_once_when_incorrect(self) -> None:
        self.model.grade_response = '{"relevant": [], "verdict": "incorrect"}'
        result = run_rung("问题", "r7_crag", services=self.services)
        grade_trace = next(t for t in result["trajectory"] if t["node"] == "grade")
        self.assertEqual(grade_trace["detail"], "incorrect -> rewrite")
        self.assertEqual(self.rerank_calls[-1][0], "改写查询")
        self.assertEqual(result["usage"]["llm_calls"], 3)
        self.assertIn("改写查询", self.dense.queries)

    def test_r8_agentic_runs_search_steps_and_stops_on_final(self) -> None:
        self.model.agentic_responses = ["SEARCH: 第一轮", "FINAL: 足够"]
        result = run_rung("问题", "r8_agentic", services=self.services)
        nodes = [t["node"] for t in result["trajectory"]]
        self.assertEqual(nodes, ["retrieve_agentic", "rerank", "verify", "generate"])
        self.assertEqual(self.dense.queries, ["问题", "第一轮"])
        self.assertEqual(result["usage"]["llm_calls"], 3)
        self.assertEqual(self.rerank_calls[0][0], "问题")

    def test_r8_stops_on_empty_search(self) -> None:
        """空搜索指令结束循环，仍统一重排基线候选。"""
        self.model.agentic_responses = ["SEARCH:"]
        result = run_rung("问题", "r8_agentic", services=self.services)
        self.assertEqual(self.dense.queries, ["问题"])
        self.assertEqual(len(self.rerank_calls), 1)
        self.assertFalse(result["abstained"])

    def test_adaptive_routes_to_rung(self) -> None:
        result = run_rung("问题", "adaptive", qtype="global", services=self.services)
        self.assertEqual(result["routed_rung"], "r6_raptor")
        self.assertEqual(result["route_reason"], "type=global")
        self.assertEqual(result["trajectory"][0]["node"], "route")
        self.assertEqual(result["trajectory"][1]["node"], "retrieve_raptor")

    def test_parse_queries_parse_grade_and_reject_bad_rung(self) -> None:
        self.assertEqual(parse_queries("1. 甲\n- 乙\n\n丙"), ["甲", "乙", "丙"])
        self.assertEqual(parse_grade('{"relevant": [2, 2, 9], "verdict": "correct"}', 3), ([2], "correct"))
        self.assertEqual(parse_grade("not json", 3), ([1, 2, 3], "ambiguous"))
        with self.assertRaises(PipelineError):
            run_rung("", "r0_dense", services=self.services)
        with self.assertRaises(PipelineError):
            run_rung("问题", "r9_unknown", services=self.services)


if __name__ == "__main__":
    unittest.main()
