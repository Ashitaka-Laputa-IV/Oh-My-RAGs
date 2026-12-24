# 设计

## 架构

```text
question + rung（或 adaptive）
  ↓
plan = RUNGS[rung]（adaptive 先规则选 routed_rung）  # rungs.py：每个 rung 一行节点名列表
  ↓
for step in plan:                                    # pipeline.py：普通 Python 循环
    NODES[step](state, services)                     # 节点函数直接读写 state dict
  ↓
result dict
```

- **rung 是一行计划表**：`src/ohmyrags/rag/rungs.py`
- `pipeline.py` 里的节点通过同一套字段交接：多路检索写 `ranked_lists`，共享 `fuse_rrf` 把它合成 `candidates`；只产生一份候选的检索可以直接写 `candidates`。之后的重排、筛选和生成都读取 `candidates`。
- 计划表显式列出全局融合、最终重排和生成。多查询的路内融合、CRAG 的条件重查、Agentic 的逐轮搜索留在各自节点内部。
- `RAGServices` 懒加载并复用基础/contextual/RAPTOR 的 `DenseIndex` 与 BM25、`ChatLiteLLM`、rerank，支持测试注入 fake
- `pipeline.run_rung(question, rung, qtype=...)` 返回统一结果：

```python
{
  "rung": str, "routed_rung": str, "route_reason": str, "question": str,
  "answer": str, "abstained": bool,
  "hits": list[dict],        # 实际进入上下文的 kept top-k
  "candidates": list[dict],  # 生成前的候选（dense/RRF/rerank/grade/agentic）
  "context": str, "citations": list[str],
  "usage": {"tokens_in", "tokens_out", "llm_calls"},
  "latency_ms": float, "context_tokens": int,
  "trajectory": [{"node", "detail"}, ...],   # 按实际执行节点顺序记录
}
```

## 当前 rung

| rung | plan | 说明 |
|---|---|---|
| `r0_dense` | `retrieve_dense → generate` | dense top-k |
| `r1_hybrid` | `retrieve_hybrid → fuse_rrf → generate` | BM25 + dense + RRF |
| `r2_rerank` | `retrieve_hybrid → fuse_rrf → rerank → generate` | 加 BGE reranker |
| `r3_hyde` | `hyde → retrieve_hybrid → fuse_rrf → rerank → generate` | 假设答案检索，原问题 rerank |
| `r4_multiquery` | `rewrite_multi_query → retrieve_multi → fuse_rrf → rerank → generate` | 原问题 + 3 改写 |
| `r5_contextual` | `retrieve_contextual → fuse_rrf → rerank → generate` | 索引侧定位前缀（独立 BM25 + dense） |
| `r6_raptor` | `retrieve_raptor → fuse_rrf → rerank → generate` | 叶子 dense + 摘要树折叠检索 |
| `r7_crag` | `retrieve_hybrid → fuse_rrf → rerank → grade → generate` | 相关性过滤 + 改写重查一次 |
| `r8_agentic` | `retrieve_agentic → rerank → verify → generate` | 最多 4 步 `SEARCH → OBSERVATION` |
| `adaptive` | 规则选上面一档 | 按 qtype/问题长度路由 |

## 检索组件

| 组件 | 文件 | 说明 |
|---|---|---|
| BM25 | `rag/bm25.py` | jieba 切词缓存 + rank_bm25，支持 `text_field` 供 contextual 复用 |
| Dense | `rag/dense.py` + `rag/embeddings.py` | Chroma + BGE-M3 + 内置 cosine relevance，通用 collection 构建 |
| Contextual | `rag/contextual.py` | 定位前缀生成（断点续跑）+ contextual BM25/dense 索引 |
| RAPTOR | `rag/raptor.py` | 归一化向量 + MiniBatchKMeans 聚类 + 递归摘要 + 摘要索引 |
| RRF | `rag/fusion.py` | `fuse_rrf(*lists, k=60, top_n=20)` |
| Rerank | `rag/rerank.py` | `litellm.rerank(jina_ai/BAAI/bge-reranker-v2-m3)` |
| 生成 | `rag/generate.py` | ChatLiteLLM + 上下文约束 + 引用解析 |
| 流水线 | `rag/pipeline.py` | 计划表执行器 + 节点函数（`NODES`） |

## 为什么不用 LangGraph 状态机

详见 [`why-no-langgraph.md`](why-no-langgraph.md)：九档 rung 仍是计划表 + 普通 Python 节点，r7 的重查与 r8 的循环都放在单个节点函数内部；保留 `run_rung` 接口，没有必要为当前规模引入图框架。

## 关键决策

- **固定 top-5 / 4,000 token**：所有 rung 同一上下文预算
- **无通用 LLM 缓存**：当前按要求不做；Contextual/RAPTOR 只做文件级断点续跑，评测用 `--limit` + 小规模 smoke 控制成本
- **eval 分母统一**：可答 acc / 弃答 acc 分开，错误题从分母剔除
- **RAPTOR 摘要命中按 gold 文档覆盖计算**，叶子仍按 evidence 匹配
- **auto50 只是 baseline**：题库较简单，后面另建诊断题集
- **索引独立**：基础、contextual、RAPTOR 各有独立 collection / manifest 指纹校验，不改原始 chunks
