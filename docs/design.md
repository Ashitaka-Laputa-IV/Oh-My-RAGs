# 设计

## 架构

```text
START → plan → dispatch ─┬→ retrieve_dense
                         ├→ retrieve_hybrid
                         ├→ retrieve_multi
                         ├→ fuse_rrf
                         ├→ rerank
                         ├→ hyde
                         ├→ rewrite_multi_query
                         ├→ generate
                         └→ finalize → END
```

- `plan` 只产出 `plan: list[str]` 与 `cursor`；`dispatch` 读 `plan[cursor]` 条件路由；每个节点做完 `cursor+1` 回 `dispatch`
- **rung 是一行计划表**：`src/ohmyrags/rag/rungs.py`
- `RAGServices` 懒加载并复用 `DenseIndex` / BM25 / `ChatLiteLLM` / rerank，支持测试注入 fake
- `pipeline.run_rung(question, rung)` 返回统一结果：

```python
{
  "rung": str, "question": str,
  "answer": str, "abstained": bool,
  "hits": list[dict],        # 实际进入上下文的 kept top-k
  "candidates": list[dict],  # 生成前的候选（dense/RRF/rerank）
  "context": str, "citations": list[str],
  "usage": {"tokens_in", "tokens_out", "llm_calls"},
  "latency_ms": float, "context_tokens": int,
  "trajectory": [{"node", "detail"}, ...],
}
```

## 当前 rung

| rung | plan |
|---|---|
| `r0_dense` | `retrieve_dense → generate` |
| `r1_hybrid` | `retrieve_hybrid → fuse_rrf → generate` |
| `r2_rerank` | `retrieve_hybrid → fuse_rrf → rerank → generate` |
| `r3_hyde` | `hyde → retrieve_hybrid → fuse_rrf → rerank → generate` |
| `r4_multiquery` | `rewrite_multi_query → retrieve_multi → fuse_rrf → rerank → generate` |

## 检索组件

| 组件 | 文件 | 说明 |
|---|---|---|
| BM25 | `rag/bm25.py` | jieba 切词缓存 + rank_bm25 |
| Dense | `rag/dense.py` + `rag/embeddings.py` | Chroma + BGE-M3 + 内置 cosine relevance |
| RRF | `rag/fusion.py` | `fuse_rrf(*lists, k=60, top_n=20)` |
| Rerank | `rag/rerank.py` | `litellm.rerank(jina_ai/BAAI/bge-reranker-v2-m3)` |
| 生成 | `rag/generate.py` | ChatLiteLLM + 上下文约束 + 引用解析 |
| 图 | `rag/graph.py` | LangGraph StateGraph |

## 关键决策

- **固定 top-5 / 4,000 token**：所有 rung 同一上下文预算
- **无通用 LLM 缓存**：当前按要求不做；评测用 `--limit` + 小规模 smoke 控制成本
- **eval 分母统一**：可答 acc / 弃答 acc 分开，错误题从分母剔除
- **auto50 只是 baseline**：题库较简单，后面另建诊断题集
- **不改 chunks/索引格式**：BM25 缓存和 Chroma dense 索引各自有 manifest 指纹校验
