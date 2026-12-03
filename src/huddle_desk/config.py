"""Settings for huddle-desk, read once from environment variables.

``load_dotenv()`` is called only in ``get_settings()``; no other module loads ``.env``.
"""

from __future__ import annotations

import functools
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv

from huddle_desk.logging_setup import configure_logging

logger = logging.getLogger(__name__)

LLM_PROVIDERS = ("nvidia", "google", "groq")
SEARCH_PROVIDERS = ("tavily", "crw")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
LAYA_DEVICES = ("auto", "cpu", "cuda", "mps")


class ConfigError(ValueError):
    """A setting has a value the app cannot use."""


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    nvidia_model: str
    google_model: str
    groq_model: str
    llm_temperature: float
    llm_timeout: float
    section_thinking_enabled: bool
    section_max_tokens: int
    report_max_tokens: int
    search_providers: tuple[str, ...]
    search_max_results: int
    crw_api_url: str | None
    nvidia_api_key: str | None
    google_api_key: str | None
    groq_api_key: str | None
    tavily_api_key: str | None
    crw_api_key: str | None
    default_max_analysts: int
    max_turns: int
    log_level: str
    log_dir: Path
    log_retention_days: int
    laya_model: str
    laya_device: str
    laya_approval_min_confidence: float
    laya_early_stop: bool
    laya_early_stop_min_confidence: float
    laya_source_filter: bool
    laya_source_min_relevance: float

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> "Settings":
        """Build settings from a mapping of env vars. Does not read ``.env``."""

        def get(name: str, default: str | None = None) -> str | None:
            value = environ.get(name)
            return value if value not in (None, "") else default

        llm_provider = _choice("LLM_PROVIDER", get("LLM_PROVIDER", "nvidia"), LLM_PROVIDERS)
        search_providers = _provider_list(get("SEARCH_PROVIDERS", "tavily,crw"))
        log_level = (get("LOG_LEVEL", "INFO") or "INFO").strip().upper()
        if log_level not in LOG_LEVELS:
            raise ConfigError(f"LOG_LEVEL must be one of {', '.join(LOG_LEVELS)}; got {log_level!r}")

        return cls(
            llm_provider=llm_provider,
            nvidia_model=get("NVIDIA_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"),
            google_model=get("GOOGLE_MODEL", "gemini-3.8-flash"),
            groq_model=get("GROQ_MODEL", "openai/gpt-oss-120b"),
            llm_temperature=_number("LLM_TEMPERATURE", get("LLM_TEMPERATURE", "0"), float),
            llm_timeout=_number("LLM_TIMEOUT", get("LLM_TIMEOUT", "180"), float),
            section_thinking_enabled=_bool("SECTION_THINKING_ENABLED", get("SECTION_THINKING_ENABLED", "false")),
            section_max_tokens=_number("SECTION_MAX_TOKENS", get("SECTION_MAX_TOKENS", "4096"), int),
            report_max_tokens=_number("REPORT_MAX_TOKENS", get("REPORT_MAX_TOKENS", "8192"), int),
            search_providers=search_providers,
            search_max_results=_number("SEARCH_MAX_RESULTS", get("SEARCH_MAX_RESULTS", "3"), int),
            crw_api_url=get("CRW_API_URL"),
            nvidia_api_key=get("NVIDIA_API_KEY"),
            google_api_key=get("GOOGLE_API_KEY"),
            groq_api_key=get("GROQ_API_KEY"),
            tavily_api_key=get("TAVILY_API_KEY"),
            crw_api_key=get("CRW_API_KEY"),
            default_max_analysts=_number("DEFAULT_MAX_ANALYSTS", get("DEFAULT_MAX_ANALYSTS", "3"), int),
            max_turns=_number("MAX_TURNS", get("MAX_TURNS", "2"), int),
            log_level=log_level,
            log_dir=Path(get("LOG_DIR", "logs")),
            log_retention_days=_number("LOG_RETENTION_DAYS", get("LOG_RETENTION_DAYS", "7"), int),
            laya_model=get("LAYA_MODEL", "convaiinnovations/laya"),
            laya_device=_choice("LAYA_DEVICE", get("LAYA_DEVICE", "auto"), LAYA_DEVICES),
            laya_approval_min_confidence=_unit_float("LAYA_APPROVAL_MIN_CONFIDENCE", get("LAYA_APPROVAL_MIN_CONFIDENCE", "0.7")),
            laya_early_stop=_bool("LAYA_EARLY_STOP", get("LAYA_EARLY_STOP", "false")),
            laya_early_stop_min_confidence=_unit_float("LAYA_EARLY_STOP_MIN_CONFIDENCE", get("LAYA_EARLY_STOP_MIN_CONFIDENCE", "0.7")),
            laya_source_filter=_bool("LAYA_SOURCE_FILTER", get("LAYA_SOURCE_FILTER", "false")),
            laya_source_min_relevance=_unit_float("LAYA_SOURCE_MIN_RELEVANCE", get("LAYA_SOURCE_MIN_RELEVANCE", "0.25")),
        )


def _choice(name: str, value: str, allowed: tuple[str, ...]) -> str:
    normalized = value.strip().lower()
    if normalized not in allowed:
        raise ConfigError(f"{name} must be one of {', '.join(allowed)}; got {value!r}")
    return normalized


def _provider_list(raw: str) -> tuple[str, ...]:
    names = [item.strip().lower() for item in raw.split(",") if item.strip()]
    if not names:
        raise ConfigError("SEARCH_PROVIDERS must name at least one provider")
    return tuple(_choice("SEARCH_PROVIDERS", name, SEARCH_PROVIDERS) for name in names)


def _number(name: str, value: str, kind: type) -> int | float:
    try:
        return kind(value)
    except ValueError:
        raise ConfigError(f"{name} must be a {kind.__name__}; got {value!r}") from None


def _unit_float(name: str, value: str) -> float:
    number = _number(name, value, float)
    if not 0 <= number <= 1:
        raise ConfigError(f"{name} must be a number from 0 to 1; got {value!r}")
    return number


def _bool(name: str, value: str) -> bool:
    lowered = value.strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    raise ConfigError(f"{name} must be true or false; got {value!r}")


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings. Loads ``.env`` and configures logging on first call only."""
    load_dotenv()
    settings = Settings.from_env(os.environ)
    configure_logging(settings)
    model = {"nvidia": settings.nvidia_model, "google": settings.google_model, "groq": settings.groq_model}
    logger.info(
        "settings: llm_provider=%s llm_model=%s search_providers=%s log_level=%s laya_early_stop=%s laya_source_filter=%s",
        settings.llm_provider,
        model[settings.llm_provider],
        ",".join(settings.search_providers),
        settings.log_level,
        settings.laya_early_stop,
        settings.laya_source_filter,
    )
    return settings
