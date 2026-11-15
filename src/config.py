"""Central configuration. Everything can be overridden with environment variables / .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

KNOWLEDGE_DIR = ROOT / "data" / "knowledge"
INDEX_DIR = ROOT / "data" / "index"

# --- chunking ---
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "140"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "30"))

# --- retrieval ---
# "sbert" = semantic embeddings (best); "tfidf" = lightweight fallback, no model download.
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "sbert")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.15"))  # below this we say "I don't know"

# --- LLM ---
# anthropic | openai_compatible (works with Groq, OpenRouter, OpenAI, Ollama...) | none
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic" if os.getenv("ANTHROPIC_API_KEY") else "none")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "llama-3.3-70b-versatile")
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "700"))

APP_NAME = "AurumIQ"
APP_TAGLINE = "Your guide to gold-backed tokens, blockchain and BIGOD"
