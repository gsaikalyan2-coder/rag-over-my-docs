"""Every tunable value of the project. Values come from CLAUDE.md section 2.

API keys are read from environment variables (or a local .env file) and are
empty strings when missing, so importing this module never fails.
"""

import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

# --- Paths -------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_DOCS_DIR = PROJECT_ROOT / "sample_docs"

CHROMA_DIR = DATA_DIR / "chroma"
BM25_PATH = DATA_DIR / "bm25.pkl"
MANIFEST_PATH = DATA_DIR / "manifest.json"
CHAT_HISTORY_PATH = DATA_DIR / "chat_history.json"
ANSWER_CACHE_PATH = DATA_DIR / "answer_cache.json"
FEEDBACK_PATH = DATA_DIR / "feedback.csv"
INGEST_ERRORS_PATH = DATA_DIR / "ingest_errors.log"

EVAL_TESTSET_PATH = PROJECT_ROOT / "evaluation" / "testset.jsonl"
EVAL_REPORTS_DIR = PROJECT_ROOT / "evaluation" / "reports"
EVAL_PROGRESS_PATH = EVAL_REPORTS_DIR / "progress.json"

# --- API keys ----------------------------------------------------------------
load_dotenv(PROJECT_ROOT / ".env")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# --- Ingestion ---------------------------------------------------------------
SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".md", ".txt")
CHUNK_SIZE_CHARS = 1500
CHUNK_OVERLAP_CHARS = 200

OCR_LANGUAGES = "eng+tam+hin"
OCR_MIN_TEXT_CHARS = 50  # pages with less text than this go to OCR
OCR_DPI = 300
WINDOWS_TESSERACT_PATH = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


def find_tesseract() -> str | None:
    """Return the Tesseract program path, or None when it is not installed."""
    from_environment = os.getenv("TESSERACT_CMD")
    if from_environment:
        return from_environment
    from_path = shutil.which("tesseract")
    if from_path:
        return from_path
    if WINDOWS_TESSERACT_PATH.exists():
        return str(WINDOWS_TESSERACT_PATH)
    return None


# --- Embeddings and stores ---------------------------------------------------
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_PASSAGE_PREFIX = "passage: "
EMBEDDING_QUERY_PREFIX = "query: "
EMBEDDING_BATCH_SIZE = 16
CHROMA_COLLECTION = "chunks"
CHROMA_DISTANCE = "cosine"

# --- Retrieval ---------------------------------------------------------------
VECTOR_TOP_K = 20
BM25_TOP_K = 20
RRF_K = 60

RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RERANK_CANDIDATES = 20
FINAL_TOP_K = 5

# PROVISIONAL: both thresholds are starting guesses until the eval tunes them.
GATE_THRESHOLD_RERANK_ON = 0.10  # compared with the rerank score, 0 to 1
GATE_THRESHOLD_RERANK_OFF = 0.80  # compared with the best vector similarity

# --- Toggles -----------------------------------------------------------------
USE_REWRITE_DEFAULT = True
USE_RERANK_DEFAULT = True

# --- Chat memory -------------------------------------------------------------
MEMORY_RECENT_TURNS = 6  # kept word for word
MEMORY_MAX_CHARS = 6000  # above this, the oldest turns are summarised

# --- LLMs --------------------------------------------------------------------
GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_REASONING_EFFORT = "low"
GEMINI_BACKUP_MODEL = "gemini-3.5-flash-lite"
GEMINI_JUDGE_MODEL = "gemini-3.5-flash-lite"

LLM_TEMPERATURE = 0
ANSWER_MAX_TOKENS = 2048
REWRITE_MAX_TOKENS = 1024
SUMMARY_MAX_TOKENS = 1024

LLM_MAX_RETRIES = 2
LLM_TIMEOUT_SECONDS = 30
# Longest wait allowed when following Groq's retry-after header.
MAX_RETRY_WAIT_APP_SECONDS = 20
MAX_RETRY_WAIT_EVAL_SECONDS = 65

# Groq Free plan limits for GROQ_MODEL (Dec 2026).
GROQ_REQUESTS_PER_MINUTE = 10
GROQ_REQUESTS_PER_DAY = 100
GROQ_TOKENS_PER_MINUTE = 8_000
GROQ_TOKENS_PER_DAY = 200_000

# None means: no known limit, only react to rate-limit errors.
GEMINI_REQUESTS_PER_MINUTE: int | None = None
GEMINI_REQUESTS_PER_DAY: int | None = None

# --- Answers -----------------------------------------------------------------
I_DONT_KNOW = "I couldn't find this in your documents."
SOURCES_HEADING = "Sources:"

# --- Evaluation --------------------------------------------------------------
EVAL_PASS_RATE_TARGET = 0.80
