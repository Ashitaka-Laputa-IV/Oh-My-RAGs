"""路径与参数。不放业务逻辑。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

# 原始分片与衍生语料文件
RAW_PATH = DATA / "raw" / "zhwiki-00002.parquet"
CORPUS_PATH = DATA / "corpus.jsonl"
CORPUS_MANIFEST_PATH = DATA / "manifest.json"
CHUNKS_PATH = DATA / "chunks.jsonl"
CHUNKS_MANIFEST_PATH = DATA / "manifest-chunks.json"
BM25_DIR = DATA / "bm25"
BM25_TOKENS_PATH = BM25_DIR / "tokens.jsonl"
BM25_MANIFEST_PATH = BM25_DIR / "manifest.json"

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
