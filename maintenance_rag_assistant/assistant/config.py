"""Configuration: every key, model name and tuning value comes from .env.

Patterns:
- Singleton: `get_settings()` is wrapped in `lru_cache`, so .env is parsed once.
- Factory: `build_llm()` and `build_pinecone()` create provider clients in one place;
  nothing else in the code knows which LLM or vector database it's talking to.

Logging: `setup_logging()` configures stdlib `logging` once; every module then
just does `log = logging.getLogger(__name__)`.
"""

import logging
from functools import lru_cache
from logging.handlers import RotatingFileHandler
from pathlib import Path

import truststore
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from pinecone import Pinecone
from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from assistant.costs import UsageCallback
from assistant.enums import LLMProvider, LogLevel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Keys live in ONE shared .env in the workspace folder above all demo projects;
# an optional .env inside this project overrides it. Later files win in pydantic-settings.
ENV_FILES = (PROJECT_ROOT.parent / ".env", PROJECT_ROOT / ".env")
log = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Typed, validated app config.

    pydantic-settings matches each field to an environment variable with the
    same name, case-insensitively (pc_api_key <- PC_API_KEY). `extra="ignore"`
    lets the shared .env hold keys other projects use.
    """

    # env_ignore_empty: `KEY=` counts as "not set", so defaults apply instead of "".
    model_config = SettingsConfigDict(env_file=ENV_FILES, extra="ignore", env_ignore_empty=True)

    # --- LLM (same names as the other projects) ---
    llm_provider: LLMProvider = LLMProvider.CLAUDE
    anthropic_base_url: str | None = None
    anthropic_auth_token: SecretStr | None = None
    anthropic_default_sonnet_model: str = "Claude-Sonnet-5-global"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash"
    llm_temperature: float = 0.0
    max_conversation_history: int = 10
    llm_timeout_s: float = 90.0  # one stalled gateway call must not freeze the demo
    log_level: LogLevel = LogLevel.INFO
    langsmith_project: str | None = None
    langsmith_tracing: bool = False

    # --- Pinecone: one key for the index, embeddings, sparse vectors and reranking ---
    pc_api_key: SecretStr | None = None
    pinecone_index: str = "manualmind"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    embed_model: str = "llama-text-embed-v2"
    embed_dimension: int = 1024
    sparse_model: str = "pinecone-sparse-english-v0"
    rerank_model: str = "bge-reranker-v2-m3"

    # --- Retrieval tuning (the RAG Lab overrides these per run) ---
    top_k: int = 20
    rerank_top_n: int = 5
    naive_top_k: int = 4
    hybrid_alpha: float = 0.6  # 1.0 = pure semantic, 0.0 = pure keyword
    relevance_min_score: float = 0.2

    # --- LLM list prices in USD per million tokens, for the Cost tab (Claude Sonnet 5, Dec 2026) ---
    # Override them to match your model; the measured token counts don't change.
    price_llm_input_per_mtok: float = 2.00
    price_llm_output_per_mtok: float = 10.00

    # --- Chunking ---
    semantic_breakpoint_percentile: float = 90.0
    chunk_min_tokens: int = 60
    chunk_max_tokens: int = 450
    naive_chunk_chars: int = 800

    # --- Paths and app ---
    data_dir: Path = PROJECT_ROOT / "data"
    log_file: Path | None = PROJECT_ROOT / "logs" / "app.log"
    app_title: str = "ManualMind"

    @model_validator(mode="after")
    def _require_provider_key(self) -> "Settings":
        """Fail at startup with a clear message, not mid-demo with a 401."""
        if self.llm_provider is LLMProvider.CLAUDE and not self.anthropic_auth_token:
            raise ValueError("LLM_PROVIDER=claude needs ANTHROPIC_AUTH_TOKEN in .env")
        if self.llm_provider is LLMProvider.GEMINI and not self.gemini_api_key:
            raise ValueError("LLM_PROVIDER=gemini needs GEMINI_API_KEY in .env")
        return self

    @property
    def model_name(self) -> str:
        if self.llm_provider is LLMProvider.CLAUDE:
            return self.anthropic_default_sonnet_model
        return self.gemini_model

    @property
    def manuals_dir(self) -> Path:
        return self.data_dir / "manuals"

    @property
    def chunks_dir(self) -> Path:
        return self.data_dir / "chunks"


@lru_cache
def get_settings() -> Settings:
    """Singleton accessor for Settings.

    `load_dotenv` also copies .env into os.environ: pydantic-settings doesn't, but
    LangChain's LangSmith integration reads LANGSMITH_* from os.environ. Those few
    lines are the whole tracing integration.
    """
    # Use the OS trust store (macOS keychain / Windows cert store) instead of certifi, so the
    # app also works behind TLS-inspecting corporate proxies whose root CA lives there.
    truststore.inject_into_ssl()
    for env_file in reversed(ENV_FILES):  # project first: load_dotenv never overwrites a set variable
        load_dotenv(env_file)
    settings = Settings()
    setup_logging(settings)
    return settings


def setup_logging(settings: Settings) -> None:
    """Console + rotating file at LOG_LEVEL; chatty HTTP libraries stay at WARNING."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if settings.log_file:
        settings.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(settings.log_file, maxBytes=1_000_000, backupCount=5, encoding="utf-8"))
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )
    for noisy in ("httpx", "httpx2", "httpcore", "anthropic", "urllib3", "google_genai", "pinecone", "pdfminer"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    log.info(
        "Logging at %s; provider=%s model=%s pinecone_index=%s langsmith=%s",
        settings.log_level, settings.llm_provider, settings.model_name, settings.pinecone_index,
        settings.langsmith_project if settings.langsmith_tracing else "off",
    )


def build_llm(settings: Settings) -> BaseChatModel:
    """Factory: create the chat model for the configured provider."""
    if settings.llm_provider is LLMProvider.CLAUDE:
        return init_chat_model(
            settings.anthropic_default_sonnet_model,
            model_provider="anthropic",
            base_url=settings.anthropic_base_url,
            api_key=settings.anthropic_auth_token.get_secret_value(),
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_s,
            max_retries=2,
            callbacks=[UsageCallback()],  # counts every call's tokens for the Cost tab
        )
    return init_chat_model(
        settings.gemini_model,
        model_provider="google_genai",
        api_key=settings.gemini_api_key.get_secret_value(),
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_s,
        max_retries=2,
        callbacks=[UsageCallback()],
    )


def build_pinecone(settings: Settings) -> Pinecone:
    """Factory: the Pinecone client (index access, hosted embeddings, sparse vectors, rerank)."""
    if not settings.pc_api_key:
        raise ValueError("Pinecone needs PC_API_KEY in .env")
    return Pinecone(api_key=settings.pc_api_key.get_secret_value())
