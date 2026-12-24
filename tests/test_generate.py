"""生成层与 pipeline 离线测试（fake model，不访问网络）。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from ohmyrags.rag import generate, pipeline


def make_hits() -> list[dict]:
    return [
        {"chunk_id": "c1:001", "doc_id": "c1", "title": "增禄", "text": "父咸成，福建泉州府厦门海防同知。", "score": 0.7},
        {"chunk_id": "c2:000", "doc_id": "c2", "title": "其他", "text": "无关内容", "score": 0.2},
    ]


class FakeModel:
    def __init__(self, content: str) -> None:
        self.content = content
        self.prompts: list[str] = []

    def invoke(self, prompt: str):
        self.prompts.append(prompt)
        return SimpleNamespace(
            content=self.content,
            usage_metadata={"input_tokens": 12, "output_tokens": 5},
        )


class GenerateTest(unittest.TestCase):
    def test_generate_answer_with_context_and_citations(self) -> None:
        fake = FakeModel("他的父亲咸成曾任福建泉州府厦门海防同知。[1]")
        result = generate.generate_answer("增禄的父亲咸成曾任什么官职？", make_hits(), model=fake)
        self.assertFalse(result["abstained"])
        self.assertIn("福建泉州府厦门海防同知", result["answer"])
        self.assertEqual(result["citations"], ["c1:001"])
        self.assertEqual(result["usage"], {"tokens_in": 12, "tokens_out": 5, "llm_calls": 1})
        self.assertIn("[1] （增禄）父咸成", result["context"])
        self.assertIn("增禄的父亲咸成曾任什么官职？", fake.prompts[0])
        self.assertGreaterEqual(result["latency_ms"], 0.0)

    def test_generate_answer_abstains_when_model_says_unanswerable(self) -> None:
        fake = FakeModel("无法回答")
        result = generate.generate_answer("问题", make_hits(), model=fake)
        self.assertTrue(result["abstained"])
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["usage"]["llm_calls"], 1)

    def test_empty_hits_does_not_call_model(self) -> None:
        fake = mock.Mock()
        result = generate.generate_answer("问题", [], model=fake)
        self.assertTrue(result["abstained"])
        self.assertEqual(result["hits"], [])
        self.assertEqual(result["usage"]["llm_calls"], 0)
        fake.invoke.assert_not_called()

    def test_generation_error_wrapped_and_key_redacted(self) -> None:
        fake = mock.Mock()
        fake.invoke.side_effect = RuntimeError("boom secret-key")
        with mock.patch.dict("os.environ", {"OPENCODE_GO_API_KEY": "secret-key"}):
            with self.assertRaises(generate.GenerationError) as ctx:
                generate.generate_answer("问题", make_hits(), model=fake)
        self.assertNotIn("secret-key", str(ctx.exception))
        self.assertIn("***", str(ctx.exception))

    def test_run_rung_r0_dense_calls_dense_and_generate(self) -> None:
        fake_index = mock.Mock()
        fake_index.search.return_value = make_hits()
        fake_model = FakeModel("答案 [1]")
        result = pipeline.run_rung("问题", "r0_dense", dense_index=fake_index, model=fake_model)
        fake_index.search.assert_called_once_with("问题", k=10)
        self.assertEqual(result["rung"], "r0_dense")
        self.assertEqual(result["hits"][0]["chunk_id"], "c1:001")
        self.assertEqual(result["candidates"], make_hits())
        self.assertEqual(result["citations"], ["c1:001"])
        self.assertGreater(result["context_tokens"], 0)

    def test_run_rung_rejects_empty_question_and_unknown_rung(self) -> None:
        with self.assertRaises(pipeline.PipelineError):
            pipeline.run_rung("", "r0_dense")
        with self.assertRaises(pipeline.PipelineError):
            pipeline.run_rung("问题", "r9_unknown")


if __name__ == "__main__":
    unittest.main()
