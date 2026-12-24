"""上下文拼装与引用解析离线测试。"""

from __future__ import annotations

import unittest

from ohmyrags.rag.context import build_context, count_tokens, extract_citations


def hit(chunk_id: str, text: str, title: str = "T") -> dict:
    return {"chunk_id": chunk_id, "doc_id": chunk_id.split(":")[0], "title": title, "text": text, "score": 0.5}


class ContextTest(unittest.TestCase):
    def test_build_context_formats_and_respects_top_k(self) -> None:
        hits = [hit("a:000", "正文一"), hit("b:000", "正文二"), hit("c:000", "正文三")]
        context, kept = build_context(hits, top_k=2, budget=1000)
        self.assertEqual([h["chunk_id"] for h in kept], ["a:000", "b:000"])
        self.assertIn("[1] （T）正文一", context)
        self.assertIn("[2] （T）正文二", context)
        self.assertNotIn("正文三", context)

    def test_build_context_skips_over_budget(self) -> None:
        long_text = "很长的文本" * 200
        hits = [hit("long:000", long_text), hit("short:000", "短文本")]
        first_cost = count_tokens("[1] （T）" + long_text)
        context, kept = build_context(hits, top_k=2, budget=first_cost - 1)
        self.assertEqual([h["chunk_id"] for h in kept], ["short:000"])
        self.assertTrue(context.startswith("[1] （T）短文本"))

    def test_build_context_empty_and_no_title(self) -> None:
        self.assertEqual(build_context([]), ("", []))
        context, kept = build_context([hit("a:000", "正文", title="")], top_k=1, budget=100)
        self.assertEqual(context, "[1] 正文")
        self.assertEqual(len(kept), 1)

    def test_extract_citations(self) -> None:
        hits = [hit("a:000", "a"), hit("b:000", "b"), hit("c:000", "c")]
        self.assertEqual(extract_citations("答案 [2] 和 [1]，再次 [2]，越界 [9]", hits), ["b:000", "a:000"])
        self.assertEqual(extract_citations("无法回答", hits), [])


if __name__ == "__main__":
    unittest.main()
