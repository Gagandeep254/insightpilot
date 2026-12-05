"""LLM backend for any OpenAI-compatible endpoint.

This lets InsightPilot run on free tiers (Google Gemini, Groq, OpenRouter) or
fully locally (Ollama) without changing any agent code.

Internally the agents speak one message format (Anthropic-style content blocks:
``tool_use`` / ``tool_result``). This module translates that format to and from
OpenAI chat-completions on every call, so the agents stay provider-agnostic.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

import openai
from pydantic import BaseModel, ValidationError

from insightpilot.llm import LLMError, Usage

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


# --------------------------------------------------------------------------- response shape
# Mirrors the attributes the agents read from an Anthropic response.


@dataclass
class TextBlock:
    text: str
    type: str = "text"


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict
    raw: dict = field(default_factory=dict)  # provider's original tool_call, resent verbatim
    origin: str = ""  # which endpoint|model produced `raw`
    type: str = "tool_use"


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class ChatResponse:
    content: list[Any]
    stop_reason: str
    usage: TokenUsage


# --------------------------------------------------------------------------- translation


def _get(block: Any, key: str, default: Any = None) -> Any:
    return block.get(key, default) if isinstance(block, dict) else getattr(block, key, default)


def _strip_unsupported(schema: Any) -> Any:
    """Drop JSON-schema keys some OpenAI-compatible servers reject."""
    if isinstance(schema, dict):
        return {k: _strip_unsupported(v) for k, v in schema.items()
                if k not in {"additionalProperties", "strict"}}
    if isinstance(schema, list):
        return [_strip_unsupported(v) for v in schema]
    return schema


def to_openai_tools(tools: list[dict]) -> list[dict]:
    return [{
        "type": "function",
        "function": {
            "name": t["name"],
            "description": t.get("description", ""),
            "parameters": _strip_unsupported(t["input_schema"]),
        },
    } for t in tools]


def to_openai_messages(system: str, messages: list[dict], origin: str | None = None
                       ) -> list[dict]:
    out: list[dict] = [{"role": "system", "content": system}]
    for msg in messages:
        role, content = msg["role"], msg["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if role == "assistant":
            text = "\n".join(_get(b, "text", "") for b in content if _get(b, "type") == "text")
            calls = []
            for b in content:
                if _get(b, "type") != "tool_use":
                    continue
                raw = _get(b, "raw") if _get(b, "origin") == origin else None
                calls.append(raw or {
                    "id": _get(b, "id"),
                    "type": "function",
                    "function": {"name": _get(b, "name"),
                                 "arguments": json.dumps(_get(b, "input") or {})},
                })
            entry: dict[str, Any] = {"role": "assistant", "content": text or None}
            if calls:
                entry["tool_calls"] = calls
            out.append(entry)
        else:  # user turn: tool results become `tool` messages, text stays `user`
            texts = []
            for b in content:
                if _get(b, "type") == "tool_result":
                    out.append({"role": "tool", "tool_call_id": _get(b, "tool_use_id"),
                                "content": str(_get(b, "content", ""))})
                elif _get(b, "type") == "text":
                    texts.append(_get(b, "text", ""))
            if texts:
                out.append({"role": "user", "content": "\n".join(texts)})
    return out


def from_openai_response(resp: Any, origin: str = "") -> ChatResponse:
    choice = resp.choices[0]
    msg = choice.message
    blocks: list[Any] = []
    if msg.content:
        blocks.append(TextBlock(text=msg.content))
    for tc in msg.tool_calls or []:
        try:
            args = json.loads(tc.function.arguments or "{}")
            if not isinstance(args, dict):
                args = {}
        except json.JSONDecodeError:
            args = {}  # the tool handler reports the missing fields back to the model
        raw = tc.model_dump(exclude_none=True)
        call_id = tc.id or f"call_{uuid.uuid4().hex[:12]}"
        raw["id"] = call_id
        blocks.append(ToolUseBlock(id=call_id, name=tc.function.name, input=args, raw=raw,
                                   origin=origin))
    if any(b.type == "tool_use" for b in blocks):
        stop = "tool_use"
    elif choice.finish_reason == "length":
        stop = "max_tokens"
    else:
        stop = "end_turn"
    u = getattr(resp, "usage", None)
    usage = TokenUsage(getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0)
    return ChatResponse(content=blocks, stop_reason=stop, usage=usage)


def extract_json(text: str) -> str:
    """Pull the JSON object out of a reply that may include code fences or prose."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in the reply")
    return text[start:end + 1]


# --------------------------------------------------------------------------- client


class OpenAICompatLLM:
    """LLM protocol implementation over an OpenAI-compatible chat-completions API."""

    _lock = threading.Lock()
    _last_call = 0.0  # shared across instances: free-tier quotas are per account

    def __init__(self, *, model: str, base_url: str, api_key: str, max_tokens: int,
                 min_interval_s: float = 0.0, max_retries: int = 6, client: Any = None,
                 prepare: Callable[[], None] | None = None, timeout_s: float = 600.0):
        self.model = model
        # One-time readiness hook (e.g. start the local Ollama server) run before the first call.
        self._prepare = prepare
        self.max_tokens = max_tokens
        self.min_interval_s = min_interval_s
        # Provider-specific tool-call fields (e.g. Gemini thought signatures) are only
        # replayed to the same endpoint + model that produced them.
        self.origin = f"{base_url}|{model}"
        # The SDK retries 429/5xx with exponential backoff and honours retry-after.
        # Local CPU models can be slow, hence the generous timeout.
        self.client = client or openai.OpenAI(base_url=base_url, api_key=api_key,
                                              max_retries=max_retries, timeout=600)
        self.usage = Usage()
        self._json_mode = True

    def _throttle(self) -> None:
        if self.min_interval_s <= 0:
            return
        with OpenAICompatLLM._lock:
            wait = OpenAICompatLLM._last_call + self.min_interval_s - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            OpenAICompatLLM._last_call = time.monotonic()

    def _chat(self, messages: list[dict], **kwargs: Any) -> Any:
        if self._prepare is not None:
            prepare, self._prepare = self._prepare, None
            prepare()
        self._throttle()
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, max_tokens=self.max_tokens, **kwargs
        )
        if not resp.choices:
            raise LLMError("Provider returned no choices")
        return resp

    def complete(self, *, system: str, messages: list[dict], tools: list[dict] | None = None
                 ) -> ChatResponse:
        kwargs = {"tools": to_openai_tools(tools)} if tools else {}
        response = from_openai_response(
            self._chat(to_openai_messages(system, messages, self.origin), **kwargs),
            self.origin)
        self.usage.add(response.usage)
        if response.stop_reason == "max_tokens":
            log.warning("Response truncated at max_tokens=%s", self.max_tokens)
        return response

    def structured(self, *, system: str, messages: list[dict], schema: type[T]) -> T:
        instructions = (
            f"{system}\n\nRespond with ONLY a JSON object - no prose, no code fences - that "
            f"validates against this JSON schema:\n{json.dumps(schema.model_json_schema())}"
        )
        msgs = to_openai_messages(instructions, messages, self.origin)
        last_error = ""
        for _ in range(3):
            resp = self._json_chat(msgs)
            self.usage.add(from_openai_response(resp).usage)
            raw = resp.choices[0].message.content or ""
            try:
                return schema.model_validate_json(extract_json(raw))
            except (ValidationError, ValueError) as exc:
                last_error = str(exc)[:1500]
                log.info("Structured output invalid, asking the model to fix it: %s", last_error)
                msgs += [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"That reply was invalid: {last_error}\n"
                     "Reply again with only the corrected JSON object."},
                ]
        raise LLMError(f"Model did not return a valid {schema.__name__}: {last_error}")

    def _json_chat(self, msgs: list[dict]) -> Any:
        if self._json_mode:
            try:
                return self._chat(msgs, response_format={"type": "json_object"})
            except openai.BadRequestError:
                log.info("Provider rejected JSON mode; falling back to prompt-only JSON")
                self._json_mode = False
        return self._chat(msgs)
