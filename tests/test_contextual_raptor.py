"""Contextual Retrieval 与 RAPTOR 离线测试（fake embeddings / fake model）。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from langchain_core.embeddings import Embeddings

from ohmyrags.config import CONTEXTUAL_COLLECTION, RAPTOR_COLLECTION
from ohmyrags.eval import metrics
from ohmyrags.rag import bm25
from ohmyrags.rag.contextual import build_contextual_index, generate_contextual
from ohmyrags.rag.dense import DenseIndex
from ohmyrags.rag.raptor import (
    build_raptor_index,
    build_raptor_tree,
    write_raptor_nodes,
)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class FakeEmbeddings(Embeddings):
    """按关键词生成 1024 维向量，便于离线验证 Chroma 检索与聚类。"""

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * 1024
        if "火星" in text:
            v[0] = 1.0
        elif "月球" in text:
            v[1] = 1.0
        elif "苏州" in text:
            v[2] = 1.0
        else:
            v[3] = 1.0
        return v

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class FakeModel:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> SimpleNamespace:
        self.prompts.append(prompt)
        if "维基百科文章" in prompt:
            if "火星一号" in prompt:
                content = "该片段介绍火星一号"
            elif "火星二号" in prompt:
                content = "该片段介绍火星二号"
            elif "月球" in prompt:
                content = "该片段介绍月球"
            else:
                content = "该片段介绍苏州"
        elif "合并成一段" in prompt:
            if "火星" in prompt:
                content = "火星摘要"
            elif "苏州" in prompt:
                content = "苏州摘要"
            else:
                content = "月球摘要"
        else:
            content = "普通回复"
        return SimpleNamespace(content=content,
                               usage_metadata={"input_tokens": 20, "output_tokens": 8})


class ContextualAndRaptorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir = Path(self.tmp.name)
        self.chunks = [
            {"chunk_id": "d1:000", "doc_id": "d1", "title": "火星", "theme": "tech",
             "text": "火星一号是荷兰火星殖民计划。"},
            {"chunk_id": "d2:000", "doc_id": "d2", "title": "月球", "theme": "tech",
             "text": "月球是地球的天然卫星。"},
            {"chunk_id": "d3:000", "doc_id": "d3", "title": "苏州", "theme": "geo",
             "text": "苏州是江苏省的地级市。"},
            {"chunk_id": "d4:000", "doc_id": "d4", "title": "火星二号", "theme": "tech",
             "text": "火星二号是另一个火星计划。"},
        ]
        self.docs = {row["doc_id"]: row["text"] for row in self.chunks}
        self.embeddings = FakeEmbeddings()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_contextual_generate_and_resume(self) -> None:
        out = self.dir / "contextual.jsonl"
        model = FakeModel()
        first = generate_contextual(self.chunks[:2], self.docs, out, workers=1, model=model)
        self.assertEqual(first["written"], 2)
        self.assertEqual(first["failed"], 0)
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[0]["prefix"], "该片段介绍火星一号")
        self.assertTrue(rows[0]["contextual_text"].startswith("该片段介绍火星一号\n"))
        self.assertEqual(rows[0]["usage"]["llm_calls"], 1)
        calls = len(model.prompts)

        second = generate_contextual(self.chunks[:2], self.docs, out, workers=1, model=model)
        self.assertEqual(second["written"], 0)
        self.assertEqual(second["cached"], 2)
        self.assertEqual(len(model.prompts), calls)

        third = generate_contextual(self.chunks, self.docs, out, workers=1, model=model)
        self.assertEqual(third["written"], 2)
        self.assertEqual(third["rows"], 4)

    def test_contextual_indexes_and_retrieval(self) -> None:
        out = self.dir / "contextual.jsonl"
        generate_contextual(self.chunks, self.docs, out, workers=1, model=FakeModel())
        built = build_contextual_index(
            out,
            bm25_dir=self.dir / "bm25-contextual",
            chroma_dir=self.dir / "chroma",
            manifest_path=self.dir / "manifest-contextual.json",
            collection=CONTEXTUAL_COLLECTION,
            embeddings=self.embeddings,
            batch_size=2,
        )
        self.assertEqual(built["dense"]["collection"], CONTEXTUAL_COLLECTION)
        self.assertEqual(built["bm25"]["text_field"], "contextual_text")
        dense = DenseIndex.load(
            out,
            self.dir / "chroma",
            self.dir / "manifest-contextual.json",
            embeddings=self.embeddings,
            collection=CONTEXTUAL_COLLECTION,
        )
        hits = dense.search("火星", k=2, source="dense_contextual")
        self.assertEqual(hits[0]["chunk_id"], "d1:000")
        self.assertEqual(hits[1]["chunk_id"], "d4:000")
        self.assertEqual(hits[0]["source"], "dense_contextual")
        self.assertIn("该片段介绍火星一号", hits[0]["text"])
        index = bm25.load_index(
            out,
            self.dir / "bm25-contextual" / "tokens.jsonl",
            self.dir / "bm25-contextual" / "manifest.json",
            text_field="contextual_text",
            source="bm25_contextual",
        )
        bm25_hits = index.search("荷兰殖民", k=2)
        self.assertTrue(bm25_hits)
        self.assertEqual(bm25_hits[0]["source"], "bm25_contextual")
        self.assertIn("该片段介绍火星一号", bm25_hits[0]["text"])

    def test_raptor_tree_reuse_and_index(self) -> None:
        model = FakeModel()
        nodes = build_raptor_tree(
            self.chunks,
            self.embeddings,
            model=model,
            levels=2,
            per_cluster=2,
            workers=1,
        )
        self.assertTrue(nodes)
        self.assertEqual({node["level"] for node in nodes}, {1, 2})
        level2 = [node for node in nodes if node["level"] == 2]
        self.assertEqual(len(level2), 1)
        self.assertEqual(set(level2[0]["doc_ids"]), {"d1", "d2", "d3", "d4"})
        self.assertTrue(level2[0]["child_ids"])
        self.assertGreaterEqual(len(model.prompts), len(nodes))

        calls = len(model.prompts)
        reused = build_raptor_tree(
            self.chunks,
            self.embeddings,
            model=model,
            levels=2,
            per_cluster=2,
            workers=1,
            existing_rows=nodes,
        )
        self.assertEqual(len(reused), len(nodes))
        self.assertEqual(len(model.prompts), calls)

        out = self.dir / "raptor.jsonl"
        write_raptor_nodes(out, nodes)
        built = build_raptor_index(
            out,
            chroma_dir=self.dir / "chroma",
            manifest_path=self.dir / "manifest-raptor.json",
            collection=RAPTOR_COLLECTION,
            embeddings=self.embeddings,
            batch_size=2,
        )
        self.assertEqual(built["collection"], RAPTOR_COLLECTION)
        index = DenseIndex.load(
            out,
            self.dir / "chroma",
            self.dir / "manifest-raptor.json",
            embeddings=self.embeddings,
            collection=RAPTOR_COLLECTION,
        )
        hits = index.search("火星", k=2, source="raptor")
        self.assertTrue(hits)
        self.assertTrue(hits[0]["chunk_id"].startswith("raptor:"))
        self.assertEqual(hits[0]["source"], "raptor")
        self.assertTrue(hits[0]["doc_ids"])

    def test_raptor_summary_counts_as_doc_relevance(self) -> None:
        query = {
            "gold_doc_ids": ["d1"],
            "evidence": "原始证据不在摘要里",
        }
        hits = [{
            "chunk_id": "raptor:L1:0000", "doc_id": "", "doc_ids": ["d1"],
            "text": "摘要只覆盖文档主题", "score": 0.9, "rank": 1, "source": "raptor",
        }]
        scores = metrics.retrieval_scores(query, hits)
        self.assertEqual(scores["evidence_recall@1"], 1)
        self.assertEqual(scores["doc_recall@1"], 1)
        self.assertEqual(scores["mrr@10"], 1.0)


if __name__ == "__main__":
    unittest.main()
