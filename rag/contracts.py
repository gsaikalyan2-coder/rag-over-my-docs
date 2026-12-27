"""Shared types and function signatures: the agreement between the layers.

Dataclasses describe the data that moves between layers. Protocols describe the
public functions each layer must provide; a plain function with the same
parameters satisfies them. This file contains no behaviour.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from rag import config

Language = Literal["en", "ta", "hi"]
ChunkKind = Literal["text", "table", "ocr"]


# --- Errors ------------------------------------------------------------------
class LLMUnavailableError(Exception):
    """No allowed LLM could answer, after retries and any allowed backup."""


class DailyLimitReachedError(LLMUnavailableError):
    """The free daily limit is used up and the backup is not allowed.

    The eval pauses until the next day on this error only.
    """


# --- Data passed between layers ----------------------------------------------
@dataclass(frozen=True)
class Chunk:
    """One piece of a document, as stored in the index."""

    chunk_id: str
    text: str
    source: str  # file name
    page: int | None  # starts at 1; None for DOCX, MD and TXT
    section: str | None  # heading; None when there is none
    lang: Language
    kind: ChunkKind


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk found by search. A score is None when that step did not score it."""

    chunk: Chunk
    vector_score: float | None = None  # cosine similarity, higher is better
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None  # 0 to 1


@dataclass(frozen=True)
class Citation:
    """One source used in an answer. `number` is the n in the inline [n]."""

    number: int
    chunk_id: str
    source: str
    page: int | None
    section: str | None


@dataclass(frozen=True)
class TokenUsage:
    """Tokens spent on LLM calls."""

    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(frozen=True)
class LLMReply:
    """The text returned by an LLM, the model that wrote it and its cost."""

    text: str
    model: str
    usage: TokenUsage


@dataclass(frozen=True)
class Settings:
    """Options for one question. The defaults are the app's; the eval sets its own."""

    use_rewrite: bool = config.USE_REWRITE_DEFAULT
    use_rerank: bool = config.USE_RERANK_DEFAULT
    allow_backup: bool = True  # False in the eval: Gemini is the judge there
    use_cache: bool = True  # False in the eval
    use_memory: bool = True  # False in the eval: every question stands alone
    max_retry_wait_seconds: int = config.MAX_RETRY_WAIT_APP_SECONDS


@dataclass(frozen=True)
class ChatTurn:
    """One question and the answer that was shown for it."""

    question: str
    answer: str


@dataclass(frozen=True)
class ChatHistory:
    """The whole chat: a summary of the oldest turns, then recent turns verbatim."""

    summary: str = ""
    turns: tuple[ChatTurn, ...] = ()


@dataclass(frozen=True)
class RetrievalResult:
    """Everything retrieval hands to generation."""

    standalone_query: str
    chunks: tuple[RetrievedChunk, ...]  # best first
    passed_gate: bool
    usage: TokenUsage  # spent on the rewrite


@dataclass(frozen=True)
class Answer:
    """The final answer, with what the UI and the eval need to show and score it."""

    text: str  # includes the "Sources:" list
    citations: tuple[Citation, ...]
    retrieved: tuple[RetrievedChunk, ...]
    standalone_query: str
    is_i_dont_know: bool
    model: str | None  # None when no LLM wrote the answer
    usage: TokenUsage  # rewrite + answer
    latency_seconds: float
    from_cache: bool = False


@dataclass(frozen=True)
class IngestReport:
    """File names handled by one ingest run."""

    added: tuple[str, ...]
    changed: tuple[str, ...]
    removed: tuple[str, ...]
    failed: tuple[str, ...]


# --- Ingestion ---------------------------------------------------------------
class IngestDocuments(Protocol):
    def __call__(self, docs_dir: Path) -> IngestReport:
        """Index new and changed files and remove deleted ones.

        A file that cannot be read is logged and listed in `failed`.
        """
        ...


class EmbedTexts(Protocol):
    def __call__(self, texts: Sequence[str], prefix: str) -> list[list[float]]:
        """Embed texts with the "passage: " or "query: " prefix from config.

        Retrieval must reuse this function, so the model is loaded only once.
        """
        ...


class TokenizeForBM25(Protocol):
    def __call__(self, text: str) -> list[str]:
        r"""Split text into lowercase words for BM25.

        Ingestion and retrieval must use this same function. Tamil and Hindi
        words must stay whole: plain `\w+` breaks them at vowel signs.
        """
        ...


class GetIndexVersion(Protocol):
    def __call__(self) -> str:
        """Return a value that changes whenever the indexed documents change."""
        ...


# --- Generation: LLM access --------------------------------------------------
class CompleteText(Protocol):
    def __call__(
        self, system: str, prompt: str, max_tokens: int, settings: Settings
    ) -> LLMReply:
        """Ask Groq, retrying as set in config and following `retry-after`.

        Never waits longer than `settings.max_retry_wait_seconds`. When Groq is
        rate-limited, down or timing out, uses Gemini if `settings.allow_backup`.
        Otherwise raises DailyLimitReachedError when the daily limit is used up,
        and LLMUnavailableError for every other failure.
        """
        ...


# --- Retrieval ---------------------------------------------------------------
# Functions that need an LLM receive it as `complete_text` from pipeline.py, so
# this layer never imports the generation layer.
class LoadHistory(Protocol):
    def __call__(self) -> ChatHistory:
        """Load the saved chat, or an empty one when there is none."""
        ...


class AddTurn(Protocol):
    def __call__(
        self,
        history: ChatHistory,
        turn: ChatTurn,
        settings: Settings,
        complete_text: CompleteText,
    ) -> ChatHistory:
        """Return a new history with the turn added, and save it.

        When the history is too long, the oldest turns are summarised. If the
        summary fails, all turns are kept.
        """
        ...


class ClearHistory(Protocol):
    def __call__(self) -> None:
        """Delete the saved chat ("New chat" button)."""
        ...


class RewriteQuery(Protocol):
    def __call__(
        self,
        question: str,
        history: ChatHistory,
        settings: Settings,
        complete_text: CompleteText,
    ) -> tuple[str, TokenUsage]:
        """Turn the question and chat history into one standalone query.

        On failure returns the original question, except DailyLimitReachedError,
        which is passed on so that the eval can pause.
        """
        ...


class HybridSearch(Protocol):
    def __call__(self, query: str) -> list[RetrievedChunk]:
        """Fuse vector and BM25 results with RRF, best first."""
        ...


class Rerank(Protocol):
    def __call__(
        self, query: str, chunks: Sequence[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        """Return the best FINAL_TOP_K chunks with `rerank_score` set (0 to 1)."""
        ...


class PassesGate(Protocol):
    def __call__(self, chunks: Sequence[RetrievedChunk], settings: Settings) -> bool:
        """Tell whether the best score reaches the threshold.

        Uses `rerank_score` when rerank is on and `vector_score` when it is off;
        each has its own threshold. No chunks or no such score means False.
        """
        ...


class Retrieve(Protocol):
    def __call__(
        self,
        question: str,
        history: ChatHistory,
        settings: Settings,
        complete_text: CompleteText,
    ) -> RetrievalResult:
        """Run rewrite, search, rerank and gate, honouring the toggles."""
        ...


# --- Generation --------------------------------------------------------------
class CheckCitations(Protocol):
    def __call__(
        self, text: str, chunks: Sequence[RetrievedChunk]
    ) -> tuple[str, tuple[Citation, ...]]:
        """Remove invalid [n] markers and return the clean text and citations.

        [1] is the first chunk. No citations means the answer must be
        I_DONT_KNOW.
        """
        ...


class GenerateAnswer(Protocol):
    def __call__(
        self, question: str, retrieval: RetrievalResult, settings: Settings
    ) -> Answer:
        """Write a cited answer in the language of the question.

        Returns exactly I_DONT_KNOW, whatever the language, when the gate failed
        (without calling the LLM) or when no citation is valid.
        """
        ...


class GetCachedAnswer(Protocol):
    def __call__(
        self, standalone_query: str, settings: Settings, index_version: str
    ) -> Answer | None:
        """Return the cached answer for this query, toggles and index, if any."""
        ...


class StoreCachedAnswer(Protocol):
    def __call__(self, answer: Answer, settings: Settings, index_version: str) -> None:
        """Save an answer under its standalone query, toggles and index version."""
        ...


# --- Pipeline ----------------------------------------------------------------
class Ask(Protocol):
    def __call__(self, question: str, settings: Settings) -> Answer:
        """Answer one question using the saved chat, and save the new turn.

        When `settings.use_memory` is False, uses an empty ChatHistory and does
        not load, save or change the saved chat.
        """
        ...


# --- Evaluation --------------------------------------------------------------
class JudgeAnswer(Protocol):
    def __call__(self, question: str, expected: str, actual: str) -> bool:
        """Ask Gemini whether the actual answer agrees with the expected one."""
        ...
