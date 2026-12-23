"""RRF 融合离线测试。"""

from __future__ import annotations

import unittest

from ohmyrags.rag.fusion import fuse_rrf


def hit(chunk_id: str, text: str = "", source: str = "dense") -> dict:
    return {
        "chunk_id": chunk_id,
        "doc_id": chunk_id.split(":")[0],
        "title": chunk_id,
        "text": text or chunk_id,
        "score": 0.1,
        "rank": 1,
        "source": source,
    }


class FusionTest(unittest.TestCase):
    def test_combines_two_lists_with_reciprocal_rank_scores(self) -> None:
        bm25 = [hit("a:000", source="bm25"), hit("b:000", source="bm25")]
        dense = [hit("b:000"), hit("c:000")]
        out = fuse_rrf(bm25, dense, k=60, top_n=10)
        self.assertEqual([h["chunk_id"] for h in out], ["b:000", "a:000", "c:000"])
        self.assertAlmostEqual(out[0]["score"], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(out[1]["score"], 1 / 61)
        self.assertAlmostEqual(out[2]["score"], 1 / 62)
        self.assertEqual([h["rank"] for h in out], [1, 2, 3])
        self.assertTrue(all(h["source"] == "rrf" for h in out))

    def test_payload_from_first_seen_and_inputs_not_mutated(self) -> None:
        bm25 = [hit("a:000", text="from bm25", source="bm25")]
        dense = [hit("a:000", text="from dense", source="dense")]
        original_bm25 = [dict(h) for h in bm25]
        original_dense = [dict(h) for h in dense]
        out = fuse_rrf(bm25, dense)
        self.assertEqual(out[0]["text"], "from bm25")
        self.assertEqual(bm25, original_bm25)
        self.assertEqual(dense, original_dense)

    def test_top_n_and_empty_inputs(self) -> None:
        out = fuse_rrf([hit("a:000"), hit("b:000"), hit("c:000")], top_n=2)
        self.assertEqual([h["chunk_id"] for h in out], ["a:000", "b:000"])
        self.assertEqual(fuse_rrf(), [])
        self.assertEqual(fuse_rrf([], []), [])
        self.assertEqual(fuse_rrf([hit("a:000")], top_n=0), [])

    def test_single_list_and_k_parameter(self) -> None:
        single = fuse_rrf([hit("a:000"), hit("b:000")])
        self.assertEqual([h["chunk_id"] for h in single], ["a:000", "b:000"])
        self.assertAlmostEqual(single[0]["score"], 1 / 61)
        modified = fuse_rrf([hit("a:000")], k=0)
        self.assertAlmostEqual(modified[0]["score"], 1.0)

    def test_duplicate_within_one_list_counted_once_and_missing_id_skipped(self) -> None:
        hits = [hit("a:000"), hit("a:000"), {"text": "no id"}, hit("b:000")]
        out = fuse_rrf(hits, k=60)
        self.assertAlmostEqual(out[0]["score"], 1 / 61)
        self.assertEqual([h["chunk_id"] for h in out], ["a:000", "b:000"])

    def test_invalid_k_raises(self) -> None:
        with self.assertRaises(ValueError):
            fuse_rrf([hit("a:000")], k=-1)


if __name__ == "__main__":
    unittest.main()
