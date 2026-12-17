"""
config.py — Central configuration for the Fusion RAG system.
All tuneable knobs live here. Import this in every other module.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
DOCS_DIR        = Path(os.getenv("RAG_DOCS_DIR", BASE_DIR / "documents"))  # raw .txt/.md/.pdf docs (override with RAG_DOCS_DIR)
CHROMA_DIR      = BASE_DIR / "chroma_db"          # persisted vector store
EVAL_DIR        = BASE_DIR / "eval_results"       # evaluation outputs

DOCS_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)
EVAL_DIR.mkdir(exist_ok=True)

# ── LLM ───────────────────────────────────────────────────────────────────
LLM_PROVIDER    = os.getenv("LLM_PROVIDER", "anthropic")   # "anthropic" | "openai"
ANTHROPIC_KEY   = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_KEY      = os.getenv("OPENAI_API_KEY", "")

ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
OPENAI_MODEL    = "gpt-4o-mini"

# ── Embeddings ────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # fast local model; swap for larger if needed

# ── Chunking ──────────────────────────────────────────────────────────────
CHUNK_SIZE      = 512        # tokens per chunk
CHUNK_OVERLAP   = 64         # token overlap between chunks

# ── Retrieval ─────────────────────────────────────────────────────────────
TOP_K_CATEGORY   = 3         # chunks retrieved per matched category
TOP_K_GLOBAL     = 5         # fallback global retrieval count
SCORE_THRESHOLD  = 0.35      # cosine similarity floor (ChromaDB uses distance; 1-score)
FUSION_RRF_K     = 60        # Reciprocal Rank Fusion constant

# ── Hierarchical collections ──────────────────────────────────────────────
CATEGORY_COLLECTION   = "category_summaries"   # one doc per category
CHUNK_COLLECTION_TPL  = "chunks_{category}"    # per-category chunk collection

# ── Evaluation ────────────────────────────────────────────────────────────
EVAL_SAMPLE_SIZE = 20        # how many Q-A pairs to auto-generate for eval

# ── Misc ──────────────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"