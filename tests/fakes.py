"""A scripted stand-in for the LLM so the pipeline can be tested offline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from insightpilot.llm import Usage


@dataclass
class Block:
    type: str
    text: str = ""
    id: str = ""
    name: str = ""
    input: dict = field(default_factory=dict)


@dataclass
class Response:
    content: list[Block]
    stop_reason: str = "end_turn"


def text(t: str) -> Response:
    return Response([Block("text", text=t)])


def tool_call(name: str, call_id: str = "t1", **kwargs: Any) -> Response:
    return Response([Block("tool_use", id=call_id, name=name, input=kwargs)], "tool_use")


class ScriptedLLM:
    """Returns queued responses: `completions` for complete(), `structured` by schema."""

    model = "fake-model"

    def __init__(self, completions: list[Response], structured: dict[type, list[Any]]):
        self.completions = list(completions)
        self.structured_queue = {k: list(v) for k, v in structured.items()}
        self.usage = Usage()
        self.calls: list[dict] = []

    def complete(self, *, system, messages, tools=None):
        self.calls.append({"kind": "complete", "messages": list(messages), "tools": tools})
        self.usage.calls += 1
        return self.completions.pop(0)

    def structured(self, *, system, messages, schema):
        self.calls.append({"kind": "structured", "schema": schema})
        self.usage.calls += 1
        return self.structured_queue[schema].pop(0)
