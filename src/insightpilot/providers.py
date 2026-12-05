"""Choose the LLM backend from settings.

| provider          | cost                     | key env var        |
|-------------------|--------------------------|--------------------|
| gemini (default)  | free tier                | GEMINI_API_KEY     |
| groq              | free tier                | GROQ_API_KEY       |
| openrouter        | free models available    | OPENROUTER_API_KEY |
| ollama            | free, runs locally       | (none)             |
| anthropic         | paid, best quality       | ANTHROPIC_API_KEY  |
| openai_compatible | any other endpoint       | OPENAI_API_KEY     |
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from insightpilot.config import Settings
from insightpilot.llm import LLM, ClaudeLLM, SetupError

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Preset:
    base_url: str | None
    key_env: str | None
    default_model: str | None
    min_interval_s: float  # spacing between calls, to stay under free-tier RPM limits
    max_tokens: int
    key_url: str


PRESETS: dict[str, Preset] = {
    "gemini": Preset("https://generativelanguage.googleapis.com/v1beta/openai/",
                     "GEMINI_API_KEY", "gemini-flash-latest", 6.0, 16000,
                     "https://aistudio.google.com/apikey"),
    "groq": Preset("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b",
                   2.5, 8000, "https://console.groq.com/keys"),
    "openrouter": Preset("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", None, 4.0, 8000,
                         "https://openrouter.ai/keys"),
    "ollama": Preset("http://localhost:11434/v1", None, "qwen3:4b", 0.0, 8000,
                     "https://ollama.com/download"),
    "anthropic": Preset(None, "ANTHROPIC_API_KEY", "claude-opus-5-5", 0.0, 16000,
                        "https://console.anthropic.com"),
    "openai_compatible": Preset(None, "OPENAI_API_KEY", None, 0.0, 8000, ""),
}


def resolved_model(settings: Settings) -> str | None:
    return settings.model or PRESETS[settings.provider].default_model


def missing_setup(settings: Settings) -> str | None:
    """Return a human-readable setup problem, or None if the provider is configured."""
    preset = PRESETS[settings.provider]
    if preset.key_env and not os.environ.get(preset.key_env):
        where = f" Get a key at {preset.key_url}" if preset.key_url else ""
        return f"{preset.key_env} is not set for provider '{settings.provider}'.{where}"
    if not resolved_model(settings):
        return (f"Provider '{settings.provider}' needs INSIGHTPILOT_MODEL to be set "
                "(run `insightpilot models` to list what is available).")
    if settings.provider == "openai_compatible" and not settings.base_url:
        return "Provider 'openai_compatible' needs INSIGHTPILOT_BASE_URL."
    return None


def provider_chain(settings: Settings) -> list[Settings]:
    """Primary provider followed by INSIGHTPILOT_FALLBACK_PROVIDERS.

    Fallback entries are comma-separated `provider` or `provider:model`,
    e.g. "ollama:qwen3:4b,groq".
    """
    chain = [settings]
    for entry in filter(None, (e.strip() for e in settings.fallback_providers.split(","))):
        name, _, model = entry.partition(":")
        if name not in PRESETS:
            raise SetupError(f"Unknown fallback provider {name!r}; choose from {list(PRESETS)}")
        # Fallbacks use their own preset endpoint and spacing, not the primary's overrides.
        chain.append(settings.model_copy(update={
            "provider": name, "model": model or None, "base_url": None,
            "min_seconds_between_calls": None,
        }))
    return chain


def _build(settings: Settings, max_retries: int) -> LLM:
    preset = PRESETS[settings.provider]
    model = resolved_model(settings)
    if settings.provider == "anthropic":
        return ClaudeLLM(settings.model_copy(update={"model": model}), max_retries=max_retries)

    from insightpilot.llm_openai import OpenAICompatLLM

    interval = (settings.min_seconds_between_calls
                if settings.min_seconds_between_calls is not None else preset.min_interval_s)
    return OpenAICompatLLM(
        model=model,
        base_url=_base_url(settings),
        api_key=os.environ.get(preset.key_env, "") if preset.key_env else "ollama",
        max_tokens=min(settings.max_tokens, preset.max_tokens),
        min_interval_s=interval,
        max_retries=max_retries,
        prepare=(_ollama_prepare(model, settings.base_url)
                 if settings.provider == "ollama" else None),
    )


def _base_url(settings: Settings) -> str | None:
    """Endpoint for a provider. Ollama honours OLLAMA_HOST (e.g. from inside Docker)."""
    if settings.base_url:
        return settings.base_url
    if settings.provider == "ollama":
        from insightpilot import ollama

        return f"{ollama._host()}/v1"
    return PRESETS[settings.provider].base_url


def _ollama_prepare(model: str, base_url: str | None):
    """Before the first Ollama call: start the server if needed and check the model exists."""
    def prepare() -> None:
        from insightpilot import ollama

        if not ollama.ensure_running(base_url):
            return  # the request will fail with a connection error that explains itself
        if not ollama.has_model(model, base_url):
            raise SetupError(f"Ollama model '{model}' is not downloaded. "
                             f"Run: insightpilot setup-ollama  (or: ollama pull {model})")
    return prepare


def make_llm(settings: Settings) -> LLM:
    """Build the LLM for a run: one provider, or a failover chain of several."""
    usable, problems = [], []
    for s in provider_chain(settings):
        if problem := missing_setup(s):
            problems.append(problem)
        else:
            usable.append(s)
    if not usable:
        raise SetupError(" | ".join(problems))
    for problem in problems:
        log.warning("Skipping provider: %s", problem)
    if len(usable) == 1:
        return _build(usable[0], max_retries=6)

    from insightpilot.llm_fallback import FallbackLLM

    # Few retries on all but the last provider: fail over fast instead of waiting.
    return FallbackLLM([
        (backend_name(s, usable), _build(s, max_retries=6 if i == len(usable) - 1 else 2))
        for i, s in enumerate(usable)
    ])


def backend_name(settings: Settings, chain: list[Settings]) -> str:
    """The provider, plus the model when the chain uses that provider more than once
    (e.g. Gemini Flash then Gemini Flash-Lite), so each has its own quota cool-down."""
    if sum(s.provider == settings.provider for s in chain) > 1:
        return f"{settings.provider}:{resolved_model(settings)}"
    return settings.provider


def describe_chain(settings: Settings) -> str:
    return " -> ".join(f"{s.provider} ({resolved_model(s)})" for s in provider_chain(settings))


def list_models(settings: Settings) -> list[str]:
    """Model ids the configured provider offers (useful for choosing a free model)."""
    if problem := missing_setup(settings.model_copy(update={"model": "-"})):
        raise SetupError(problem)
    preset = PRESETS[settings.provider]
    if settings.provider == "anthropic":
        import anthropic

        return sorted(m.id for m in anthropic.Anthropic().models.list())
    import openai

    client = openai.OpenAI(base_url=_base_url(settings),
                           api_key=os.environ.get(preset.key_env, "") if preset.key_env
                           else "ollama")
    return sorted(m.id for m in client.models.list())


def provider_status(settings: Settings) -> list[dict]:
    """Readiness of every provider in the chain (no LLM calls; cheap enough for /health)."""
    rows = []
    for s in provider_chain(settings):
        model = resolved_model(s)
        row = {"provider": s.provider, "model": model, "ready": True, "detail": "configured"}
        if problem := missing_setup(s):
            row.update(ready=False, detail=problem)
        elif s.provider == "ollama":
            from insightpilot import ollama

            st = ollama.status(model, s.base_url)
            if not st["installed"]:
                row.update(ready=False, detail="Ollama not installed (https://ollama.com/download)")
            elif not st["running"]:
                # Not an error: it is started automatically on first use.
                row["detail"] = "installed; server starts automatically when needed"
                row["ready"] = True
            elif not st["model_downloaded"]:
                row.update(ready=False, detail=f"model not downloaded: run `insightpilot "
                                               f"setup-ollama` (ollama pull {model})")
            else:
                row["detail"] = "running, model downloaded"
        rows.append(row)
    return rows
