# Rerank 组件（BGE-Reranker-v2-M3）

用 `BAAI/bge-reranker-v2-m3` 对 BM25 / dense（以及未来 RRF 融合）返回的候选 hits 做精排。

## 调用方式

SiliconFlow 上 LiteLLM 没有原生 `siliconflow/` rerank provider，`openai/` provider 也会报 `Unsupported provider: openai`。实测 **`jina_ai/` 适配器 + SiliconFlow `api_base`** 可用：`litellm.rerank()` 返回 `results` 中的 `index` 与 `relevance_score`，不需要手写 HTTP。

```python
from ohmyrags.rag.rerank import rerank_hits

reranked = rerank_hits(
    "增禄的父亲咸成曾任什么官职？",
    dense_hits,          # BM25 / dense / 未来 RRF 的 hit dict 列表，至少含 text
    top_n=5,
)
```

返回新列表（不修改原 hits），结构与 BM25 / dense 一致：

```python
{
  "chunk_id": "...", "doc_id": "...", "title": "...", "text": "...",
  "score": 0.9266,      # reranker relevance_score，越大越相关
  "rank": 1,
  "source": "rerank",
}
```

## 配置

复用 `.env` / `config.py`：

| 变量 | 默认值 |
|---|---|
| `SILICONFLOW_API_KEY` | 必填；缺失抛 `RerankError` |
| `SILICONFLOW_BASE_URL` | `https://api.siliconflow.cn/v1` |
| `RERANK_MODEL` | `BAAI/bge-reranker-v2-m3`（代码拼成 `jina_ai/BAAI/bge-reranker-v2-m3`） |
| `RERANK_TOP_N` | `5` |

## 行为与错误处理

- `hits` 为空或 `top_n <= 0` → 直接返回 `[]`，不调用 API
- `documents = [hit["text"] for hit in hits]`；调用 `litellm.rerank(model="jina_ai/...", query=..., documents=..., top_n=min(top_n, len(hits)), api_base=..., api_key=..., timeout=60)`
- 结果按 `results` 顺序回映到原 `hits[index]`；`index` 越界或 `relevance_score` 缺失的项跳过
- 全部结果无效 → 抛 `RerankError`
- LiteLLM/网络异常包装成 `RerankError`，错误信息中对 API key 脱敏
- 不做失败回退；调用方决定是否降级

## 代码与测试

- `src/ohmyrags/rag/rerank.py`：按 LiteLLM 官方 SDK 直接 `from litellm import rerank` 调用（无工厂封装）；`rerank_hits` 只做项目 hit dict 与 LiteLLM 请求/响应的薄适配，另含 `expected_rerank_model`、`RerankError`
- `tests/test_rerank.py`：6 个离线测试（mock `rerank`），覆盖调用参数、映射/排序、输入不可变、空输入不调用、`top_n` 截断、缺 key、异常脱敏、非法 index

```bash
uv run python -m unittest tests.test_rerank -v
```

## 真实 smoke（2026-12-23）

查询「增禄的父亲咸成曾任什么官职？」：

- dense top-20：gold chunk `person-744074a4bc14901f:001` 排第 **16**
- 接 `rerank_hits(..., top_n=5)` 后：gold chunk 升到第 **3**（score 0.2634）
- top-1 为 `person-744074a4bc14901f:000`（score 0.9266）

说明 reranker 确实能把证据 chunk 向前提，但本查询仍不是第 1；RRF 与评测集接入后再系统评估。

## 限制

- 依赖 `jina_ai/` 适配器访问 SiliconFlow 的兼容性；若 LiteLLM 以后支持 SiliconFlow/OpenAI rerank，或 SiliconFlow 改接口，需改 `expected_rerank_model()`/调用参数并重跑 smoke
- 输入可以是单路 hits 或 RRF 融合后的 hits（融合见 [`fusion.md`](fusion.md)）
- 不缓存 rerank 结果，不持久化
