"""Tests for the OpenAI-compatible backend (Gemini / Groq / Ollama ...)."""

import json

import pytest
from openai.types.chat import ChatCompletion

from insightpilot.agents.tools import ANALYST_TOOLS
from insightpilot.config import Settings
from insightpilot.llm import SetupError
from insightpilot.llm_openai import OpenAICompatLLM, to_openai_messages, to_openai_tools
from insightpilot.models import Review
from insightpilot.providers import make_llm, missing_setup


def completion(content=None, tool_calls=None, finish="stop"):
    return ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": content,
                                 "tool_calls": tool_calls}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    })


class FakeCompletions:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeClient:
    def __init__(self, replies):
        self.chat = type("Chat", (), {})()
        self.chat.completions = FakeCompletions(replies)


def make(replies):
    client = FakeClient(replies)
    llm = OpenAICompatLLM(model="m", base_url="http://x", api_key="k", max_tokens=100,
                          client=client)
    return llm, client.chat.completions


def test_tool_call_round_trip():
    call = {"id": "c1", "type": "function",
            "function": {"name": "run_sql", "arguments": '{"sql": "SELECT 1", "purpose": "p"}'},
            "extra_content": {"google": {"thought_signature": "sig"}}}
    llm, api = make([completion(tool_calls=[call], finish="tool_calls")])
    resp = llm.complete(system="s", messages=[{"role": "user", "content": "q"}],
                        tools=ANALYST_TOOLS)

    block = resp.content[0]
    assert resp.stop_reason == "tool_use"
    assert (block.type, block.name, block.input["sql"]) == ("tool_use", "run_sql", "SELECT 1")
    assert llm.usage.input_tokens == 10 and llm.usage.output_tokens == 5
    tools = api.requests[0]["tools"]
    assert tools[0]["type"] == "function"
    assert "additionalProperties" not in json.dumps(tools)

    # Next turn: the assistant tool call is resent verbatim (incl. provider extras such as
    # Gemini thought signatures) and the tool_result becomes a `tool` message.
    history = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": resp.content},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "c1", "content": "[[1]]", "is_error": False},
            {"type": "text", "text": "budget note"},
        ]},
    ]
    msgs = to_openai_messages("sys", history, origin=llm.origin)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "user"]
    assert msgs[2]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig"
    assert msgs[3] == {"role": "tool", "tool_call_id": "c1", "content": "[[1]]"}


def test_bad_tool_arguments_do_not_crash():
    call = {"id": "c1", "type": "function", "function": {"name": "run_sql", "arguments": "{bad"}}
    llm, _ = make([completion(tool_calls=[call])])
    resp = llm.complete(system="s", messages=[{"role": "user", "content": "q"}], tools=[])
    assert resp.content[0].input == {}


def test_structured_output_with_retry_and_fences():
    good = {"approved": True, "issues": [], "summary": "fine"}
    llm, api = make([
        completion("Sure! {\"approved\": \"maybe\"}"),          # invalid -> retry
        completion(f"```json\n{json.dumps(good)}\n```"),        # fenced but valid
    ])
    review = llm.structured(system="s", messages=[{"role": "user", "content": "q"}],
                            schema=Review)
    assert review == Review(**good)
    assert api.requests[0]["response_format"] == {"type": "json_object"}
    assert "invalid" in api.requests[1]["messages"][-1]["content"]


def test_json_mode_fallback_when_unsupported():
    import httpx
    import openai

    err = openai.BadRequestError("no json mode", response=httpx.Response(
        400, request=httpx.Request("POST", "http://x")), body=None)
    llm, api = make([err, completion('{"approved": false, "issues": ["x"], "summary": "s"}')])
    review = llm.structured(system="s", messages=[{"role": "user", "content": "q"}],
                            schema=Review)
    assert review.issues == ["x"]
    assert "response_format" not in api.requests[1]


def test_tool_schema_conversion_keeps_enums():
    tools = to_openai_tools(ANALYST_TOOLS)
    chart = next(t for t in tools if t["function"]["name"] == "create_chart")
    assert chart["function"]["parameters"]["properties"]["chart_type"]["enum"]


def test_provider_setup_messages(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = Settings(provider="gemini")
    assert "GEMINI_API_KEY" in missing_setup(settings)
    with pytest.raises(SetupError):
        make_llm(settings)

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    llm = make_llm(settings)
    assert llm.model == "gemini-flash-latest" and llm.min_interval_s == 6.0

    assert missing_setup(Settings(provider="ollama")) is None
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    assert "INSIGHTPILOT_MODEL" in missing_setup(Settings(provider="openrouter"))
