"""Rebuild the vector index from everything in data/knowledge/.  Run after adding or editing documents."""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.chunker import load_corpus, to_dicts  # noqa: E402
from src.retriever import Retriever  # noqa: E402

if config.INDEX_DIR.exists():
    shutil.rmtree(config.INDEX_DIR)

chunks = to_dicts(load_corpus(config.KNOWLEDGE_DIR, config.CHUNK_WORDS, config.CHUNK_OVERLAP))
files = sorted({c["source"] for c in chunks})
print(f"{len(files)} documents -> {len(chunks)} chunks")

r = Retriever()
r.build(chunks)
r.save(config.INDEX_DIR)
print(f"Index built with backend '{r.backend}' at {config.INDEX_DIR}")
