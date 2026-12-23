# Dense 向量索引（Chroma + BGE-M3）

参考主流 LangChain 做法：嵌入模型生成向量 → Chroma 持久化 → 查询时由库计算 cosine relevance。**不保存 cosine 分数，不手算归一化，不手算 `1 - distance`。**

## 选型

| 项 | 值 | 说明 |
|---|---|---|
| 嵌入客户端 | `langchain_litellm.LiteLLMEmbeddings` | 内置重试、超时、OpenAI-compatible 适配 |
| 模型 | `BAAI/bge-m3`（LiteLLM 写 `openai/BAAI/bge-m3`） | 1024 维；BGE-M3 不需要 query 前缀 |
| 提供方 | SiliconFlow `https://api.siliconflow.cn/v1` | `.env` 的 `SILICONFLOW_API_KEY` / `SILICONFLOW_BASE_URL` |
| 向量库 | `langchain_chroma.Chroma` + `chromadb` | 本地持久化 `data/chroma/`，无需独立服务 |
| 距离 | HNSW `space = cosine` | `collection_configuration={"hnsw": {"space": "cosine"}}` |
| 相似度 | `similarity_search_with_relevance_scores()` | LangChain 依据 collection 的 cosine 配置内部转 `1 - distance`，返回 0–1 relevance |

## 存储

```text
data/chroma/                 # Chroma 持久化目录（SQLite + HNSW）
data/manifest-dense.json     # 版本与配置记录
```

Chroma 内部每条记录：`id=chunk_id`、`document=chunk["text"]`、`metadata={chunk_id, doc_id, title, theme}`、`embedding=1024 维向量`。`chunks.jsonl` 和 metadata 不新增 cosine 字段。

`data/manifest-dense.json` 字段：

| 字段 | 说明 |
|---|---|
| `chunks_sha256` | 构建时 `chunks.jsonl` 的 SHA-256 |
| `chunks` | chunk 数 |
| `collection` | `chunks` |
| `model` / `embedding_model` | `openai/BAAI/bge-m3` / `BAAI/bge-m3` |
| `dimension` | `1024` |
| `distance` | `cosine` |
| `batch_size` | `32` |
| `elapsed_sec` / `created_at` | 构建耗时与 UTC 时间 |

## 使用

```bash
# 首次建库（需要 .env 里的 SILICONFLOW_API_KEY）
uv run python -m scripts.build_dense_index

# 重建（chunks 变化或更换模型后）
uv run python -m scripts.build_dense_index --rebuild
```

```python
from ohmyrags.rag.dense import DenseIndex

index = DenseIndex.load()          # 校验 manifest + collection 后打开 data/chroma
hits = index.search("增禄的父亲咸成曾任什么官职？", k=5)
for hit in hits:
    print(hit["rank"], round(hit["score"], 3), hit["chunk_id"], hit["text"][:60])
```

返回结构与 BM25 一致，后续可直接 RRF 融合：

```python
{
  "chunk_id": "...", "doc_id": "...", "title": "...", "text": "...",
  "score": 0.667, "rank": 1, "source": "dense"
}
```

底层直接用 Chroma：

```python
from langchain_chroma import Chroma
from ohmyrags.config import CHROMA_DIR, DENSE_COLLECTION
from ohmyrags.rag.embeddings import build_embeddings

store = Chroma(
    collection_name=DENSE_COLLECTION,
    embedding_function=build_embeddings(),
    persist_directory=str(CHROMA_DIR),
)
pairs = store.similarity_search_with_relevance_scores("问题", k=5)  # [(Document, relevance)]
```

## 校验与失效

- manifest 的 `chunks_sha256`、数量、collection、模型、维度、距离配置任一不匹配 → `DenseIndexError`
- collection 实际文档数不等于 manifest/chunks 数 → `DenseIndexError`
- collection 的 HNSW space 不是 cosine → `DenseIndexError`
- manifest 匹配且 collection 数量一致时再次运行 `build_dense_index` → 打印 `already up to date`，不调用 embedding API
- 已有 collection 但 manifest 缺失/不匹配时，无 `--rebuild` 报错；`--rebuild` 只删除并重建 `chunks` collection
- 建库前先用 `embed_query("维度检查")` 校验返回 1024 维；成功后最后原子写 manifest，中途失败不会留下“已完成”标记
- `SILICONFLOW_API_KEY` 缺失时 `build_embeddings()` 抛 `EmbeddingConfigError`

## 本次实测（2026-12-23）

| 项 | 值 |
|---|---:|
| chunks | 4,736 |
| embedding_model / dimension | `BAAI/bge-m3` / 1024 |
| batch_size | 32 |
| 建库耗时 | 86.93 s |
| `data/chroma` 体积 | 67,270,106 bytes |
| `DenseIndex.load()` + 查询 | 约 0.2–0.4 s |
| 再次运行建库 | `already up to date`（不调 API） |
| 单元测试 | 10 个全部通过（BM25 5 + Dense 5） |

Smoke：查询「增禄的父亲咸成曾任什么官职？」dense top-1 为 `person-744074a4bc14901f:000`（relevance 0.667），top-2 为 `:002`（0.499）；gold evidence chunk `:001` 不在 top-5。BM25 对该问题同样没有命中 `:001`；用原文片段查询时两者都能把 `:001` 排到第 1。这符合基线预期，差异留给后续 hybrid / rerank / contextual。

## 测试

`tests/test_dense.py` 用 `FakeEmbeddings`（1024 维、按关键词定向）离线覆盖：

- 建库生成 manifest 与正确的 Chroma 数量
- 检索返回结构、排序、relevance 范围、`source="dense"`
- manifest 匹配时跳过且不调用 embedding
- chunks 变化后 load 报错、无 `--rebuild` 拒绝覆盖、`--rebuild` 重建成功
- 缺失 manifest 拒绝、缺失 `SILICONFLOW_API_KEY` 抛 `EmbeddingConfigError`

运行：

```bash
uv run python -m unittest discover -s tests -v
```

## 限制与下一步

- 当前只做 dense 索引与检索；hybrid RRF、rerank、contextual/RAPTOR 不在本次范围
- `.env` 只存在本机且已被 `.gitignore` 忽略，不入库、不写日志
- `RERANK_MODEL=BAAI/bge-reranker-v2-m3` 已在 `.env` / `config.py` 预留；后续可用 `litellm.rerank(model="jina_ai/BAAI/bge-reranker-v2-m3", api_base=SiliconFlow...)`（已实测可通，但尚未实现 rerank 模块）
- 只索引 `chunk["text"]`，不拼 title；不手算归一化/分数
