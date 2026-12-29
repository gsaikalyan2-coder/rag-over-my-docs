"""Offline checks that config and contracts hold the values in CLAUDE.md."""

import dataclasses
import os
import subprocess
import sys

import pytest

from rag import config, contracts

EXPECTED_CONFIG = {
    "CHUNK_SIZE_CHARS": 1500,
    "CHUNK_OVERLAP_CHARS": 200,
    "OCR_LANGUAGES": "eng+tam+hin",
    "OCR_MIN_TEXT_CHARS": 50,
    "OCR_DPI": 300,
    "EMBEDDING_MODEL": "intfloat/multilingual-e5-small",
    "EMBEDDING_PASSAGE_PREFIX": "passage: ",
    "EMBEDDING_QUERY_PREFIX": "query: ",
    "EMBEDDING_BATCH_SIZE": 16,
    "CHROMA_DISTANCE": "cosine",
    "VECTOR_TOP_K": 20,
    "BM25_TOP_K": 20,
    "RRF_K": 60,
    "RERANK_MODEL": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "RERANK_CANDIDATES": 20,
    "FINAL_TOP_K": 5,
    "GATE_THRESHOLD_RERANK_ON": 0.10,
    "GATE_THRESHOLD_RERANK_OFF": 0.80,
    "USE_REWRITE_DEFAULT": True,
    "USE_RERANK_DEFAULT": True,
    "MEMORY_RECENT_TURNS": 6,
    "MEMORY_MAX_CHARS": 6000,
    "GROQ_MODEL": "openai/gpt-oss-120b",
    "GROQ_REASONING_EFFORT": "low",
    "GEMINI_BACKUP_MODEL": "gemini-3.5-flash-lite",
    "GEMINI_JUDGE_MODEL": "gemini-3.5-flash-lite",
    "LLM_TEMPERATURE": 0,
    "ANSWER_MAX_TOKENS": 2048,
    "REWRITE_MAX_TOKENS": 1024,
    "SUMMARY_MAX_TOKENS": 1024,
    "LLM_MAX_RETRIES": 2,
    "LLM_TIMEOUT_SECONDS": 30,
    "MAX_RETRY_WAIT_APP_SECONDS": 20,
    "MAX_RETRY_WAIT_EVAL_SECONDS": 65,
    "GROQ_REQUESTS_PER_MINUTE": 10,
    "GROQ_REQUESTS_PER_DAY": 100,
    "GROQ_TOKENS_PER_MINUTE": 8000,
    "GROQ_TOKENS_PER_DAY": 200000,
    "GEMINI_REQUESTS_PER_MINUTE": None,
    "GEMINI_REQUESTS_PER_DAY": None,
    "I_DONT_KNOW": "I couldn't find this in your documents.",
    "EVAL_PASS_RATE_TARGET": 0.80,
    "OCR_TIMEOUT_SECONDS": 120,
    "OCR_MIN_CONFIDENCE": 75,
    "OCR_MIN_LENGTH_RATIO": 0.5,
    "GARBLED_MIN_INDIC_CHARS": 50,
    "GARBLED_MIN_BROKEN_RATE": 0.005,
    "LEGACY_FONT_NAMES": ("chanakya", "krutidev", "devlys", "shusha"),
    "LEGACY_FONT_MIN_SHARE": 0.20,
    "TABLE_MIN_ROWS": 2,
    "TABLE_MIN_COLS": 2,
    "INGEST_LOGIC_VERSION": 1,
    "EMBEDDING_MAX_TOKENS": 512,
}

EXPECTED_DATA_FILES = {
    "CHROMA_DIR": "chroma",
    "BM25_PATH": "bm25.pkl",
    "MANIFEST_PATH": "manifest.json",
    "CHAT_HISTORY_PATH": "chat_history.json",
    "ANSWER_CACHE_PATH": "answer_cache.json",
    "FEEDBACK_PATH": "feedback.csv",
    "INGEST_ERRORS_PATH": "ingest_errors.log",
    "OCR_CACHE_DIR": "ocr_cache",
}


@pytest.mark.parametrize("name, expected", EXPECTED_CONFIG.items())
def test_config_matches_claude_md(name: str, expected: object) -> None:
    assert getattr(config, name) == expected


@pytest.mark.parametrize("name, file_name", EXPECTED_DATA_FILES.items())
def test_generated_files_live_in_data_folder(name: str, file_name: str) -> None:
    assert getattr(config, name) == config.PROJECT_ROOT / "data" / file_name


def test_chunk_has_the_agreed_metadata() -> None:
    field_names = {field.name for field in dataclasses.fields(contracts.Chunk)}
    metadata = {"source", "page", "section", "lang", "kind", "chunk_id"}
    assert field_names == metadata | {"text"}


def test_settings_defaults_are_the_app_defaults() -> None:
    settings = contracts.Settings()
    assert settings.use_rewrite and settings.use_rerank
    assert settings.allow_backup and settings.use_cache
    assert settings.use_memory is True
    assert settings.max_retry_wait_seconds == 20


def test_eval_can_turn_memory_off() -> None:
    assert contracts.Settings(use_memory=False).use_memory is False


def test_contract_data_cannot_be_changed() -> None:
    settings = contracts.Settings()
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.use_rerank = False


def test_tesseract_environment_variable_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TESSERACT_CMD", "custom-tesseract")
    assert config.find_tesseract() == "custom-tesseract"


def test_imports_work_without_keys_and_load_no_models() -> None:
    code = (
        "import sys; from rag import config, contracts; "
        "assert config.GROQ_API_KEY == config.GEMINI_API_KEY == ''; "
        "assert 'torch' not in sys.modules"
    )
    # Empty values also stop a local .env file from supplying real keys.
    environment = {**os.environ, "GROQ_API_KEY": "", "GEMINI_API_KEY": ""}
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=config.PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
