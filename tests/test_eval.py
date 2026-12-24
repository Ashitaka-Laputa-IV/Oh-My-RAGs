"""评测引擎离线测试：指标、题库校验、runner 报告。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ohmyrags.eval import judge, metrics, schema
from ohmyrags.eval.runner import run_eval
from ohmyrags.rag.services import RAGServices


def make_query(qid: str = "q1", abstain: bool = False) -> dict:
    return {
        "qid": qid, "type": "auto", "theme": "person",
        "question": f"问题 {qid}",
        "gold_answer": "答案" if not abstain else "无法回答",
        "gold_doc_ids": [] if abstain else ["d1"],
        "gold_chunk_ids": [] if abstain else ["d1:000"],
        "evidence": "" if abstain else "答案在原文中",
        "should_abstain": abstain,
    }


def make_hit(chunk_id: str = "d1:000", text: str = "答案在原文中", doc_id: str = "d1") -> dict:
    return {"chunk_id": chunk_id, "doc_id": doc_id, "title": "D", "text": text,
            "score": 0.8, "rank": 1, "source": "dense"}


class MetricsTest(unittest.TestCase):
    def test_evidence_in_normalization_and_prefix_fallback(self) -> None:
        self.assertTrue(metrics.evidence_in("父 咸成 福建", "父咸成 福建"))
        self.assertFalse(metrics.evidence_in("短", "完全不存在的证据"))
        long_ev = "一二三四五六七八九十十一十二"
        self.assertTrue(metrics.evidence_in("开头一二三四五六七八九十十一十二结尾", long_ev))
        self.assertTrue(metrics.evidence_in("开头一二三四五六七八九十十一", long_ev))

    def test_retrieval_scores(self) -> None:
        q = make_query()
        hits = [make_hit("x:000", "无关", "x"), make_hit("d1:000", "答案在原文中", "d1")]
        s = metrics.retrieval_scores(q, hits)
        self.assertEqual(s["evidence_recall@1"], 0)
        self.assertEqual(s["evidence_recall@3"], 1)
        self.assertEqual(s["evidence_recall@5"], 1)
        self.assertEqual(s["mrr@10"], 0.5)
        self.assertEqual(s["doc_recall@5"], 1)
        self.assertEqual(s["doc_all@5"], 1)
        self.assertGreater(s["ndcg@10"], 0.0)
        none = metrics.retrieval_scores(make_query(abstain=True), hits)
        self.assertIsNone(none["evidence_recall@1"])
        self.assertIsNone(none["doc@1"])

    def test_score_result_denominators(self) -> None:
        result = {"answer": "答案 [1]", "abstained": False, "hits": [make_hit()],
                  "usage": {"tokens_in": 1000, "tokens_out": 500}}
        s = metrics.score_result(make_query(), result, {"correct": True, "reason": "ok"})
        self.assertEqual(s["correct"], 1)
        self.assertIsNone(s["abstain_correct"])
        self.assertAlmostEqual(s["cost_usd"], 1000 * 0.15 / 1e6 + 500 * 0.60 / 1e6, places=8)

        abstain_q = make_query(abstain=True)
        s2 = metrics.score_result(abstain_q, {"answer": "无法回答", "abstained": True, "hits": []})
        self.assertIsNone(s2["correct"])
        self.assertEqual(s2["abstain_correct"], 1)

        s3 = metrics.score_result(make_query(), {**result, "answer": "无法回答", "abstained": True})
        self.assertEqual(s3["correct"], 0)

    def test_wilson_and_summarize(self) -> None:
        ci = metrics.wilson_ci(9, 10)
        self.assertIsNotNone(ci)
        self.assertLess(ci[0], 0.9)
        self.assertGreater(ci[1], 0.9)
        self.assertIsNone(metrics.wilson_ci(0, 0))
        records = [
            {"rung": "r0_dense", "qid": "q1", "error": None, "correct": 1, "abstain_correct": None,
             "evidence_recall@1": 1, "evidence_recall@3": 1, "evidence_recall@5": 1,
             "doc@1": 1, "doc_recall@3": 1, "doc_recall@5": 1, "doc_all@5": 1,
             "mrr@10": 1.0, "ndcg@10": 1.0, "cost_usd": 0.001, "latency_ms": 100.0},
            {"rung": "r0_dense", "qid": "q2", "error": None, "correct": 0, "abstain_correct": None,
             "evidence_recall@1": 0, "evidence_recall@3": 1, "evidence_recall@5": 1,
             "doc@1": 0, "doc_recall@3": 1, "doc_recall@5": 1, "doc_all@5": 1,
             "mrr@10": 0.5, "ndcg@10": 0.5, "cost_usd": 0.003, "latency_ms": 300.0},
            {"rung": "r0_dense", "qid": "q3", "error": "boom"},
        ]
        summary = metrics.summarize(records)["r0_dense"]
        self.assertEqual(summary["n"], 3)
        self.assertEqual(summary["err"], 1)
        self.assertEqual(summary["accuracy"], 0.5)
        self.assertEqual(summary["evidence_recall@1"], 0.5)
        self.assertEqual(summary["mrr@10"], 0.75)
        self.assertAlmostEqual(summary["usd_cold_per_query"], 0.002)
        self.assertIsNotNone(summary["composite"])
        self.assertEqual(summary["p50_ms"], 100.0)


class SchemaAndRunnerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.chunks = self.dir / "chunks.jsonl"
        self.chunks.write_text(json.dumps({
            "chunk_id": "d1:000", "doc_id": "d1", "title": "D", "theme": "person",
            "seq": 0, "text": "答案在原文中", "start": 0, "end": 6,
        }, ensure_ascii=False) + "\n", encoding="utf-8")
        self.queries = self.dir / "queries.jsonl"
        self.queries.write_text(
            "".join(json.dumps(q, ensure_ascii=False) + "\n"
                    for q in [make_query("q1"), make_query("q2", abstain=True)]),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_load_and_validate(self) -> None:
        qs = schema.load_queries(self.queries)
        self.assertEqual(len(qs), 2)
        chunks = schema.validate_queries(qs, self.chunks)
        self.assertIn("d1:000", chunks)
        bad_path = self.dir / "bad.jsonl"
        bad_path.write_text(
            "".join(json.dumps(q, ensure_ascii=False) + "\n"
                    for q in [make_query("q1"), make_query("q1")]),
            encoding="utf-8",
        )
        with self.assertRaises(schema.EvalDataError):
            schema.load_queries(bad_path)

    def test_validate_rejects_bad_evidence_and_missing_chunk(self) -> None:
        q = make_query()
        q["evidence"] = "不在chunk里"
        with self.assertRaises(schema.EvalDataError):
            schema.validate_queries([q], self.chunks)
        q2 = make_query()
        q2["gold_chunk_ids"] = ["missing:000"]
        with self.assertRaises(schema.EvalDataError):
            schema.validate_queries([q2], self.chunks)

    def test_runner_writes_reports_with_fake_services(self) -> None:
        class FakeDense:
            def search(self, query, k=10):
                return [make_hit()]

        class FakeBM25:
            def search(self, query, k=10):
                return [make_hit("b1:000", "无关", "b1")]

        class FakeModel:
            def invoke(self, prompt):
                return SimpleNamespace(
                    content="无法回答" if "问题 q2" in prompt else "答案 [1]",
                    usage_metadata={"input_tokens": 100, "output_tokens": 20},
                )

        def fake_judge(question, gold, answer):
            return {"correct": True, "reason": "ok"}

        services = RAGServices(
            dense_index=FakeDense(), bm25_index=FakeBM25(), model=FakeModel(),
            rerank_fn=lambda q, hits, top_n=5: hits[:top_n],
        )
        out = self.dir / "out"
        result = run_eval(
            self.queries, ["r0_dense"], workers=1,
            out_dir=out, run_name="test-run", chunks_path=self.chunks,
            services=services, judge_fn=fake_judge,
        )
        self.assertTrue((out / "per_query.jsonl").exists())
        self.assertTrue((out / "summary.json").exists())
        self.assertTrue((out / "leaderboard.md").exists())
        summary = result["summary"]["r0_dense"]
        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["err"], 0)
        self.assertEqual(summary["accuracy"], 1.0)
        self.assertEqual(summary["abstain_accuracy"], 1.0)
        self.assertEqual(summary["evidence_recall@1"], 1.0)
        payload = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["run_name"], "test-run")
        self.assertIn("r0_dense", payload["rungs"])

    def test_judge_abstain_short_circuit_and_error(self) -> None:
        self.assertEqual(judge.judge_answer("q", "a", "无法回答")["correct"], False)
        self.assertFalse(judge.judge_answer("q", "a", "")["correct"])
        class BadModel:
            def with_structured_output(self, schema):
                def invoke(prompt):
                    raise RuntimeError("boom")
                return SimpleNamespace(invoke=invoke)
        with self.assertRaises(judge.JudgeError):
            judge.judge_answer("q", "a", "模型答案", model=BadModel())


if __name__ == "__main__":
    unittest.main()
