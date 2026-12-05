"""Failover between providers (e.g. Gemini free tier -> local Ollama)."""

import httpx
import openai
import pytest
from fakes import ScriptedLLM, text, tool_call

from insightpilot.config import Settings
from insightpilot.llm_fallback import FallbackLLM, is_failover_error, reset_cooldowns
from insightpilot.llm_openai import ToolUseBlock, to_openai_messages
from insightpilot.models import AnalysisPlan, AnalysisStep, Review
from insightpilot.orchestrator import Orchestrator
from insightpilot.providers import make_llm


def _status_error(cls, code):
    req = httpx.Request("POST", "http://x")
    return cls("boom", response=httpx.Response(code, request=req), body=None)


QUOTA = _status_error(openai.RateLimitError, 429)


class Failing:
    """A backend that raises `exc` on every call."""

    def __init__(self, exc, model="primary-model"):
        self.exc, self.model, self.calls = exc, model, 0

    def complete(self, **_):
        self.calls += 1
        raise self.exc

    structured = complete


@pytest.fixture(autouse=True)
def _clean_cooldowns():
    reset_cooldowns()
    yield
    reset_cooldowns()


def test_error_classification():
    assert is_failover_error(QUOTA)
    assert is_failover_error(openai.APIConnectionError(request=httpx.Request("GET", "http://x")))
    assert is_failover_error(_status_error(openai.InternalServerError, 503))
    assert not is_failover_error(_status_error(openai.BadRequestError, 400))
    assert not is_failover_error(ValueError("bug"))


def test_switches_on_quota_error_and_stays_switched():
    primary = Failing(QUOTA)
    backup = ScriptedLLM([text("a"), text("b")], {})
    llm = FallbackLLM([("gemini", primary), ("ollama", backup)])
    events = []
    llm.on_switch = lambda stage, msg: events.append((stage, msg))

    assert llm.complete(system="s", messages=[]).content[0].text == "a"
    assert llm.complete(system="s", messages=[]).content[0].text == "b"
    assert primary.calls == 1  # not retried after switching
    assert llm.active_provider == "ollama"
    assert events and events[0][0] == "fallback" and "switching to ollama" in events[0][1]
    assert llm.model == "fake-model"


def test_cooldown_skips_failed_provider_in_next_run():
    FallbackLLM([("gemini", Failing(QUOTA)), ("ollama", ScriptedLLM([text("x")], {}))]
                ).complete(system="s", messages=[])
    fresh_primary = Failing(QUOTA)
    nxt = FallbackLLM([("gemini", fresh_primary), ("ollama", ScriptedLLM([text("y")], {}))])
    assert nxt.active_provider == "ollama"
    nxt.complete(system="s", messages=[])
    assert fresh_primary.calls == 0


def test_broken_switch_callback_does_not_break_failover():
    llm = FallbackLLM([("gemini", Failing(QUOTA)), ("ollama", ScriptedLLM([text("ok")], {}))])

    def broken(stage, msg):
        raise UnicodeEncodeError("charmap", "x", 0, 1, "console can't print emoji")

    llm.on_switch = broken
    assert llm.complete(system="s", messages=[]).content[0].text == "ok"


def test_non_failover_errors_propagate():
    llm = FallbackLLM([("gemini", Failing(ValueError("bug"))),
                       ("ollama", ScriptedLLM([text("x")], {}))])
    with pytest.raises(ValueError):
        llm.complete(system="s", messages=[])


def test_last_provider_error_propagates():
    llm = FallbackLLM([("gemini", Failing(QUOTA)), ("ollama", Failing(QUOTA))])
    with pytest.raises(openai.RateLimitError):
        llm.complete(system="s", messages=[])


def test_full_analysis_survives_mid_run_failover(settings, db):
    """Primary dies after planning; the analysis finishes on the backup provider."""
    plan = AnalysisPlan(is_answerable=True, clarification="", objective="o", hypotheses=["h"],
                        steps=[AnalysisStep(description="d", tables=["orders"])])

    class PlansThenDies(ScriptedLLM):
        def complete(self, **kwargs):
            raise QUOTA

    sql = "SELECT status, COUNT(*) AS n FROM orders GROUP BY status"
    backup = ScriptedLLM(
        [tool_call("run_sql", "t1", sql=sql, purpose="mix"),
         tool_call("record_finding", "t2", headline="h", evidence="e", metric="m",
                   confidence="high"),
         text("done"), text("## Answer\nreport")],
        {Review: [Review(approved=True, issues=[], summary="ok")]},
    )
    primary = PlansThenDies([], {AnalysisPlan: [plan]})
    primary.model = "gemini-model"
    llm = FallbackLLM([("gemini", primary), ("ollama", backup)])
    events = []
    report = Orchestrator(settings, db, llm_factory=lambda: llm).run(
        "Why?", on_event=lambda s, m: events.append(s))

    assert report.status == "completed" and report.findings
    assert "fallback" in events
    assert report.usage.model == "gemini-model -> fake-model"


def test_provider_specific_fields_not_replayed_to_other_provider():
    block = ToolUseBlock(id="c1", name="run_sql", input={"sql": "SELECT 1"},
                         raw={"id": "c1", "type": "function", "extra_content": {"sig": 1},
                              "function": {"name": "run_sql", "arguments": "{}"}},
                         origin="gemini|m")
    history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": [block]}]
    same = to_openai_messages("s", history, origin="gemini|m")[2]["tool_calls"][0]
    other = to_openai_messages("s", history, origin="ollama|q")[2]["tool_calls"][0]
    assert "extra_content" in same
    assert "extra_content" not in other and '"SELECT 1"' in other["function"]["arguments"]


def test_make_llm_builds_chain_and_skips_unconfigured(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    llm = make_llm(Settings(provider="gemini", fallback_providers="ollama:qwen3:4b"))
    assert isinstance(llm, FallbackLLM)
    assert [n for n, _ in llm.backends] == ["gemini", "ollama"]
    assert llm.backends[1][1].model == "qwen3:4b"

    monkeypatch.delenv("GEMINI_API_KEY")
    only_local = make_llm(Settings(provider="gemini", fallback_providers="ollama"))
    assert not isinstance(only_local, FallbackLLM) and only_local.model == "qwen3:4b"


def test_two_models_of_one_provider_have_separate_cooldowns(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    settings = Settings(provider="gemini", model="gemini-flash-latest",
                        fallback_providers="gemini:gemini-flash-lite-latest,ollama:qwen3:4b")
    llm = make_llm(settings)
    assert [n for n, _ in llm.backends] == ["gemini:gemini-flash-latest",
                                            "gemini:gemini-flash-lite-latest", "ollama"]
    llm.backends[0] = (llm.backends[0][0], Failing(QUOTA))
    llm.backends[1] = (llm.backends[1][0], ScriptedLLM([text("lite")], {}))
    assert llm.complete(system="s", messages=[]).content[0].text == "lite"
    # The next run skips only the exhausted Flash model, not every Gemini model.
    assert make_llm(settings).active_provider == "gemini:gemini-flash-lite-latest"
