# 中文维基语料流水线

移植自 `baby-rag-history`：下载快照 → 清洗/筛选/五主题分类 → 长句切分 → 512-token chunk。

各脚本参数与用法见 [`scripts.md`](scripts.md)；数据文件与字段设计见 [`data-structure.md`](data-structure.md)；切块策略见 [`chunking-strategy.md`](chunking-strategy.md)；评测题库见 [`eval-queries.md`](eval-queries.md)；BM25 切词缓存见 [`bm25.md`](bm25.md)；dense 向量索引见 [`embeddings.md`](embeddings.md)；rerank 组件见 [`rerank.md`](rerank.md)；RRF 融合见 [`fusion.md`](fusion.md)；生成层与流水线见 [`generation.md`](generation.md)；Contextual 索引见 [`contextual.md`](contextual.md)；RAPTOR 摘要树见 [`raptor.md`](raptor.md)；整体设计见 [`design.md`](design.md)；不使用 LangGraph 的原因见 [`why-no-langgraph.md`](why-no-langgraph.md)；评测协议见 [`evaluation.md`](evaluation.md)。

## 使用

```bash
uv sync

# 1) 下载 wikimedia/wikipedia 20231101.zh 的 train-00002 分片到 data/raw/
uv run python -m scripts.fetch_wiki

# 2) 清洗、过滤、五主题分类与嵌套抽样 → data/corpus.jsonl + data/manifest.json
#    默认 --size 1000；--classifier rule 可离线运行
uv run python -m scripts.prepare_corpus --size 1000 --classifier llm --workers 24

# 3) 超长句按中文标点拆开，保证后续 chunk 不超过 512 token
uv run python -m scripts.fix_long_sentences

# 4) 切 chunk → data/chunks.jsonl + data/manifest-chunks.json
uv run python -m scripts.build_chunks
```

## 参数

| 项 | 值 |
|---|---|
| 原始分片 | `wikimedia/wikipedia` `20231101.zh` `train-00002-of-00006.parquet` |
| 主题 | person / geo / tech / hist / art，各 200 篇 |
| 过滤 | 800–4000 字、CJK 比例 ≥ 0.3、排除列表/消歧义/车站等标题、去重 |
| 归一化 | `zhconv` 转简体；清理引用标记、空括号、参考文献段等 |
| 抽样 | `blake2b(seed:rank:normalize_title(title))` 确定性嵌套抽样 |
| chunk | chonkie `SentenceChunker`，512 token / overlap 64，`cl100k_base`，分隔符 `。！？；\n` |

`data/` 不入库（约 120 MB parquet + 衍生语料，CC-BY-SA-4.0）。

## 代码结构

```text
src/ohmyrags/            # 核心库（可复用逻辑）
  config.py              # 路径与实验参数
  corpus/                # 语料层
    cleaning.py          # 清洗、过滤、标题归一化
    themes.py            # 五主题分类（规则 / LLM）
    sentences.py         # 超长句切分
    chunking.py          # DocumentChunker（chonkie 封装）
scripts/                 # 一次性流水线 CLI
  fetch_wiki.py
  prepare_corpus.py
  fix_long_sentences.py
  build_chunks.py
```

## 本次运行记录（2026-12-22）

写入文件：`data/manifest.json`、`data/manifest-chunks.json`；原始分片 `zhwiki-00002.parquet` 126,796,358 bytes。

| 项 | 值 |
|---|---:|
| 分类模型 | `deepseek-v4.1-flash`（`--classifier llm --workers 24`） |
| 扫描行数 / 候选数 | 77,197 / 3,600 |
| LLM 调用 / 失败 | 3,600 / 78 |
| prompt tokens / completion tokens | 1,075,080 / 304,693 |
| 估算成本 | $0.3441 |
| 分类阶段耗时 | 657.1 s |
| 长句切分 | 7 处（耗时未单独计时） |
| 切 chunk 耗时 | 1.64 s |
| 产出 | 1,000 篇 / 4,736 chunks / 2,072,091 tokens |
| 下载耗时 | 未计时 |
