"""Chat model router: builds the model for the provider named by LLM_PROVIDER."""

from __future__ import annotations

import functools
import logging

import requests
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.types import RetryPolicy

from huddle_desk.config import ConfigError, Settings

logger = logging.getLogger(__name__)

# Node retries for model calls that time out or lose their connection. NVIDIA's client doesn't retry by itself.
LLM_RETRY = RetryPolicy(
    max_attempts=3, retry_on=(requests.Timeout, requests.ConnectionError, TimeoutError)
)

# provider -> (env var name for its key, Settings field holding the key)
_KEY_FIELDS = {
    "nvidia": ("NVIDIA_API_KEY", "nvidia_api_key"),
    "google": ("GOOGLE_API_KEY", "google_api_key"),
    "groq": ("GROQ_API_KEY", "groq_api_key"),
}


@functools.lru_cache(maxsize=4)
def get_llm(settings: Settings) -> BaseChatModel:
    """Build the chat model for ``settings.llm_provider``. Raises ConfigError if its key is missing."""
    provider = settings.llm_provider
    env_name, field = _KEY_FIELDS[provider]
    api_key = getattr(settings, field)
    if not api_key:
        raise ConfigError(f"{env_name} is not set; it is required for LLM_PROVIDER={provider}")

    if provider == "nvidia":
        from langchain_nvidia_ai_endpoints import ChatNVIDIA

        # Replies aren't streamed, so the timeout has to cover the whole generation.
        model = ChatNVIDIA(
            model=settings.nvidia_model,
            temperature=settings.llm_temperature,
            api_key=api_key,
            timeout=settings.llm_timeout,
        )
        model_name = settings.nvidia_model
    elif provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = ChatGoogleGenerativeAI(
            model=settings.google_model,
            temperature=settings.llm_temperature,
            google_api_key=api_key,
            timeout=settings.llm_timeout,
        )
        model_name = settings.google_model
    else:
        from langchain_groq import ChatGroq

        model = ChatGroq(
            model=settings.groq_model,
            temperature=settings.llm_temperature,
            api_key=api_key,
            timeout=settings.llm_timeout,
        )
        model_name = settings.groq_model

    logger.info("LLM ready: provider=%s model=%s", provider, model_name)
    return model


def invoke_writer(
    chat_model: BaseChatModel,
    messages: list[BaseMessage],
    settings: Settings,
    max_tokens: int | None = None,
) -> AIMessage:
    """Invoke the model for a writing step, capped at ``max_tokens`` (default SECTION_MAX_TOKENS).

    The cap covers the model's reasoning as well as its answer on NVIDIA, so a cap that is too
    small returns an empty answer. Thinking mode is an NVIDIA option, controlled by
    SECTION_THINKING_ENABLED; other providers ignore it, with a warning.
    """
    cap = settings.section_max_tokens if max_tokens is None else max_tokens

    if settings.llm_provider == "nvidia":
        thinking_model = chat_model.with_thinking_mode(enabled=settings.section_thinking_enabled)
        # NVIDIA's client names its cap max_completion_tokens; max_tokens is a deprecated alias.
        return thinking_model.bind(max_completion_tokens=cap).invoke(messages)

    if settings.section_thinking_enabled:
        logger.warning(
            "SECTION_THINKING_ENABLED is ignored for provider=%s (it has no thinking mode)",
            settings.llm_provider,
        )
    cap_name = "max_output_tokens" if settings.llm_provider == "google" else "max_tokens"
    return chat_model.bind(**{cap_name: cap}).invoke(messages)
