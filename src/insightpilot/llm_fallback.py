"""Automatic failover between LLM providers.

Example: primary = Gemini (free tier), fallback = Ollama (local). When Gemini's
quota runs out, the network is down, or the provider has an outage, calls move
to the next provider in the chain - even in the middle of an analysis - and the
exhausted provider is skipped for a cool-down period so later runs don't waste
time retrying it.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import anthropic
import openai

from insightpilot.llm import LLM, Usage

log = logging.getLogger(__name__)

COOLDOWN_S = 600.0
_cooldown_until: dict[str, float] = {}
_cooldown_lock = threading.Lock()


def is_failover_error(exc: BaseException) -> bool:
    """Errors that mean "this provider can't serve us right now" (not "our request is bad")."""
    if isinstance(exc, openai.RateLimitError | anthropic.RateLimitError
                  | openai.APIConnectionError | anthropic.APIConnectionError):
        return True  # quota exhausted / rate limited / offline / timeout
    if isinstance(exc, openai.APIStatusError | anthropic.APIStatusError):
        return exc.status_code >= 500  # provider outage
    return False


def _in_cooldown(name: str) -> bool:
    with _cooldown_lock:
        return _cooldown_until.get(name, 0.0) > time.monotonic()


def _start_cooldown(name: str) -> None:
    with _cooldown_lock:
        _cooldown_until[name] = time.monotonic() + COOLDOWN_S


def reset_cooldowns() -> None:
    with _cooldown_lock:
        _cooldown_until.clear()


class FallbackLLM:
    """Implements the LLM protocol by delegating to the first healthy backend."""

    def __init__(self, backends: list[tuple[str, LLM]]):
        if not backends:
            raise ValueError("FallbackLLM needs at least one backend")
        self.backends = backends
        self.usage = Usage()
        for _, backend in backends:
            backend.usage = self.usage  # one shared token counter for the run
        # Skip providers that recently failed, but always keep the last one available.
        self.index = next((i for i, (name, _) in enumerate(backends[:-1])
                           if not _in_cooldown(name)), len(backends) - 1)
        self.models_used: list[str] = []
        self.on_switch: Callable[[str, str], None] | None = None

    @property
    def model(self) -> str:
        used = list(dict.fromkeys(self.models_used))
        return " -> ".join(used) if used else self.backends[self.index][1].model

    @property
    def active_provider(self) -> str:
        return self.backends[self.index][0]

    def complete(self, **kwargs: Any) -> Any:
        return self._call("complete", **kwargs)

    def structured(self, **kwargs: Any) -> Any:
        return self._call("structured", **kwargs)

    def _call(self, method: str, **kwargs: Any) -> Any:
        while True:
            name, backend = self.backends[self.index]
            try:
                result = getattr(backend, method)(**kwargs)
            except Exception as exc:
                if not is_failover_error(exc) or self.index == len(self.backends) - 1:
                    raise
                _start_cooldown(name)
                self.index += 1
                nxt = self.backends[self.index][0]
                msg = f"{name} unavailable ({type(exc).__name__}); switching to {nxt}"
                log.warning(msg)
                if self.on_switch:
                    try:
                        self.on_switch("fallback", msg)
                    except Exception:  # a UI/logging callback must never break failover
                        log.exception("on_switch callback failed")
                continue
            self.models_used.append(backend.model)
            return result
