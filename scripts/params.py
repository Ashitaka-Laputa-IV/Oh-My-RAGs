"""Corpus and chunking parameters."""

from pathlib import Path

RAW_PATH = Path("data/raw/zhwiki-00002.parquet")
CORPUS_PATH = Path("data/corpus.jsonl")
CORPUS_MANIFEST_PATH = Path("data/manifest.json")
CHUNKS_PATH = Path("data/chunks.jsonl")
CHUNKS_MANIFEST_PATH = Path("data/manifest-chunks.json")

CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
ENCODING = "cl100k_base"
DELIM = ["。", "！", "？", "；", "\n"]
INCLUDE_DELIM = "prev"
