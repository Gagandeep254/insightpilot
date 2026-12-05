"""Thin, testable wrapper around the Anthropic Messages API.

Agents depend on the :class:`LLM` protocol, not on the SDK, so the whole
pipeline can be unit-tested with a scripted fake (see tests/fakes.py).
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import anthropic
from pydantic import BaseModel

from insightpilot.config import Settings

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# USD per 1M tokens: (input, output, cache write (5 min), cache read)
PRICING: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.10),
}

# Models that accept the server-side refusal fallback (`fallbacks: "default"`).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-5",
                   "claude-fable-5-1", "claude-fable-5-2"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    """The model could not produce a usable response."""


class SetupError(LLMError):
    """The LLM provider is not configured (missing key, model or URL)."""


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def add(self, usage: Any) -> None:
        self.calls += 1
        self.input_tokens += getattr(usage, "input_tokens", 0) or 0
        self.output_tokens += getattr(usage, "output_tokens", 0) or 0
        self.cache_read_tokens += getattr(usage, "cache_read_input_tokens", 0) or 0
        self.cache_write_tokens += getattr(usage, "cache_creation_input_tokens", 0) or 0

    def cost_usd(self, model: str) -> float | None:
        prices = PRICING.get(model)
        if prices is None:
            return None
        p_in, p_out, p_write, p_read = prices
        total = (self.input_tokens * p_in + self.output_tokens * p_out
                 + self.cache_write_tokens * p_write + self.cache_read_tokens * p_read)
        return round(total / 1_000_000, 4)


class LLM(Protocol):
    model: str
    usage: Usage

    def complete(self, *, system: str, messages: list[dict], tools: list[dict] | None = None
                 ) -> Any: ...

    def structured(self, *, system: str, messages: list[dict], schema: type[T]) -> T: ...


def _as_api_messages(messages: list[dict]) -> list[dict]:
    """Convert blocks produced by another backend (plain dataclasses) to API dicts.

    Needed when a run fails over between providers mid-conversation.
    """
    def convert(block: Any) -> Any:
        if not dataclasses.is_dataclass(block):
            return block
        if block.type == "tool_use":
            return {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
        return {"type": "text", "text": block.text}

    return [
        {**m, "content": [convert(b) for b in m["content"]]}
        if isinstance(m["content"], list) else m
        for m in messages
    ]


def text_of(response: Any) -> str:
    """Concatenate the text blocks of a response."""
    return "\n".join(b.text for b in response.content if b.type == "text").strip()


class ClaudeLLM:
    """Production implementation backed by Claude."""

    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None,
                 max_retries: int = 4):
        self.settings = settings
        self.model = settings.model
        self.client = client or anthropic.Anthropic(max_retries=max_retries)
        self.usage = Usage()

    def _request_kwargs(self, system: str) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.settings.max_tokens,
            # The system prompt (schema + instructions) is identical on every call
            # of an agent, so cache it.
            "system": [{"type": "text", "text": system,
                        "cache_control": {"type": "ephemeral"}}],
            "output_config": {"effort": self.settings.effort},
        }
        if self.settings.enable_refusal_fallback and self.model in FALLBACK_MODELS:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    def _check(self, response: Any) -> None:
        self.usage.add(response.usage)
        log.debug("LLM call: stop=%s usage=%s", response.stop_reason, response.usage)
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            raise LLMError(f"Model declined the request: {details}")
        if response.stop_reason == "max_tokens":
            log.warning("Response hit max_tokens=%s and was truncated", self.settings.max_tokens)

    def complete(self, *, system: str, messages: list[dict], tools: list[dict] | None = None
                 ) -> Any:
        kwargs = self._request_kwargs(system)
        if tools:
            kwargs["tools"] = tools
        response = self.client.beta.messages.create(messages=_as_api_messages(messages),
                                                    **kwargs)
        self._check(response)
        return response

    def structured(self, *, system: str, messages: list[dict], schema: type[T]) -> T:
        response = self.client.beta.messages.parse(
            messages=_as_api_messages(messages), output_format=schema,
            **self._request_kwargs(system)
        )
        self._check(response)
        if response.parsed_output is None:
            raise LLMError(f"Model returned no valid {schema.__name__}")
        return response.parsed_output
