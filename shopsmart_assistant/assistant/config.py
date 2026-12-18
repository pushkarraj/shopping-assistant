"""Configuration: every key, model name and setting comes from .env.

Patterns:
- Singleton: `get_settings()` is wrapped in `lru_cache`, so .env is parsed once
  and every module shares the same Settings object.
- Factory: `build_llm()` turns the LLMProvider enum into a configured chat model.
  Callers never import a provider-specific class.

Logging: `setup_logging()` configures Python's stdlib `logging` once.
Every module then just does `log = logging.getLogger(__name__)`.
"""

import logging
from functools import lru_cache
from logging.handlers import RotatingFileHandler
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from assistant.enums import LLMProvider, LogLevel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Keys can live in ONE shared .env in the workspace folder above all demo projects;
# an optional .env inside this project overrides it. Later files win in pydantic-settings.
ENV_FILES = (PROJECT_ROOT.parent / ".env", PROJECT_ROOT / ".env")
log = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Typed, validated app config.

    pydantic-settings matches each field to an environment variable or .env
    entry with the same name, case-insensitively (llm_provider <- LLM_PROVIDER).
    `extra="ignore"` lets a shared .env hold keys this app doesn't
    use (weather, Tavily, and so on) without raising errors.
    """

    # env_ignore_empty: a line like `ANTHROPIC_DEFAULT_SONNET_MODEL=` counts as "not set", so the
    # default is used (or the key check below fails clearly) instead of passing "" to the LLM.
    # Absolute paths, so the app works whatever folder it's started from.
    model_config = SettingsConfigDict(env_file=ENV_FILES, extra="ignore", env_ignore_empty=True)

    # --- Provider and model settings ---
    llm_provider: LLMProvider = LLMProvider.CLAUDE
    anthropic_base_url: str | None = None  # LiteLLM gateway URL
    anthropic_auth_token: SecretStr | None = None  # SecretStr: never printed by accident
    anthropic_default_sonnet_model: str = "Claude-Sonnet-5-global"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash"
    max_conversation_history: int = 10  # how many recent messages the LLM sees
    log_level: LogLevel = LogLevel.INFO
    langsmith_project: str | None = None  # display only; LangChain reads LANGSMITH_* itself
    langsmith_tracing: bool = False

    # --- Specific to this app; the defaults are fine for the demo ---
    llm_temperature: float = 0.0
    data_dir: Path = PROJECT_ROOT / "data"
    log_file: Path | None = PROJECT_ROOT / "logs" / "app.log"  # LOG_FILE= (empty) for console only
    return_window_days: int = 30
    app_title: str = "ShopSmart Assistant"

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
        """The model id for the selected provider (shown in the UI)."""
        if self.llm_provider is LLMProvider.CLAUDE:
            return self.anthropic_default_sonnet_model
        return self.gemini_model


@lru_cache
def get_settings() -> Settings:
    """Singleton accessor for Settings.

    `load_dotenv()` also copies .env into os.environ. pydantic-settings doesn't
    do that, but LangChain's LangSmith integration reads LANGSMITH_TRACING /
    LANGSMITH_API_KEY / LANGSMITH_PROJECT from os.environ. This one line is the
    whole LangSmith integration: every graph run is then traced automatically.
    """
    for env_file in reversed(ENV_FILES):  # project first: load_dotenv never overwrites a set variable
        load_dotenv(env_file)
    settings = Settings()
    setup_logging(settings)
    return settings


def setup_logging(settings: Settings) -> None:
    """Configure the root logger: console + rotating file, at LOG_LEVEL.

    Our modules log at LOG_LEVEL; chatty libraries (HTTP clients) are kept at
    WARNING so the log reads like a story of the agent, not of the network.
    Secrets never reach the log: keys are SecretStr and are never formatted.
    """
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if settings.log_file:
        settings.log_file.parent.mkdir(parents=True, exist_ok=True)
        # ponytail: size-based rotation (5 x 1 MB); ship to a log service if this ever runs in production
        handlers.append(RotatingFileHandler(settings.log_file, maxBytes=1_000_000, backupCount=5, encoding="utf-8"))

    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,  # replace any handlers added earlier by imported libraries
    )
    for noisy in ("httpx", "httpx2", "httpcore", "anthropic", "urllib3", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    log.info(
        "Logging at %s; provider=%s model=%s langsmith=%s",
        settings.log_level, settings.llm_provider, settings.model_name,
        settings.langsmith_project if settings.langsmith_tracing else "off",
    )


def build_llm(settings: Settings) -> BaseChatModel:
    """Factory: create the chat model for the configured provider.

    `init_chat_model` is LangChain's own factory, so we only map our enum to
    its arguments. Adding a provider means adding one branch here.
    """
    if settings.llm_provider is LLMProvider.CLAUDE:
        return init_chat_model(
            settings.anthropic_default_sonnet_model,
            model_provider="anthropic",
            base_url=settings.anthropic_base_url,
            api_key=settings.anthropic_auth_token.get_secret_value(),
            temperature=settings.llm_temperature,
        )
    return init_chat_model(
        settings.gemini_model,
        model_provider="google_genai",
        api_key=settings.gemini_api_key.get_secret_value(),
        temperature=settings.llm_temperature,
    )
