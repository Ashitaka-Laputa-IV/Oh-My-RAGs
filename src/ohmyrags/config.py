"""路径与参数。不放业务逻辑。"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

load_dotenv(ROOT / ".env")

# 原始分片与衍生语料文件
RAW_PATH = DATA / "raw" / "zhwiki-00002.parquet"
CORPUS_PATH = DATA / "corpus.jsonl"
CORPUS_MANIFEST_PATH = DATA / "manifest.json"
CHUNKS_PATH = DATA / "chunks.jsonl"
CHUNKS_MANIFEST_PATH = DATA / "manifest-chunks.json"
BM25_DIR = DATA / "bm25"
BM25_TOKENS_PATH = BM25_DIR / "tokens.jsonl"
BM25_MANIFEST_PATH = BM25_DIR / "manifest.json"

# Dense 向量索引

SILICONFLOW_BASE_URL = os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-m3")
RERANK_MODEL = os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RERANK_TOP_N = 5
EMBED_DIMENSION = 1024
TOP_K = 5
MAX_CONTEXT_TOKENS = 4000

# 检索 / 融合深度
RETRIEVE_TOP_K = 10
RRF_K = 60
RRF_TOP_N = 20
MULTI_QUERY_COUNT = 3
MULTI_QUERY_RRF_TOP_N = 10
CHAT_MODEL = os.environ.get("CHAT_MODEL", "opencode_go/deepseek-v4.1-flash")
CHAT_MAX_OUTPUT_TOKENS = 1024
CHAT_JUDGE_MAX_OUTPUT_TOKENS = 1200
CHAT_TIMEOUT_SECONDS = 90
CHAT_MAX_RETRIES = 2
RESULTS_DIR = ROOT / "results"
PRICE_INPUT_PER_TOKEN = 0.15 / 1e6
PRICE_OUTPUT_PER_TOKEN = 0.60 / 1e6
CHROMA_DIR = DATA / "chroma"
DENSE_COLLECTION = "chunks"
DENSE_MANIFEST_PATH = DATA / "manifest-dense.json"
DENSE_BATCH_SIZE = 32

# 抽样
SEED = "42"
SAMPLE_SIZE = 1000
MIN_CHARS = 800
MAX_CHARS = 4000

# 切块
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
ENCODING = "cl100k_base"
DELIM = ["。", "！", "？", "；", "\n"]
INCLUDE_DELIM = "prev"
