"""Ollama readiness: auto-start hook, model check and provider status (all mocked)."""

import pytest

from insightpilot import ollama
from insightpilot.config import Settings
from insightpilot.llm import SetupError
from insightpilot.providers import _ollama_prepare, make_llm, provider_status


def test_host_parsing():
    assert ollama._host("http://localhost:11434/v1") == "http://localhost:11434"
    assert ollama._host("http://gpu-box:11434/") == "http://gpu-box:11434"


def test_prepare_starts_server_and_checks_model(monkeypatch):
    calls = []
    monkeypatch.setattr(ollama, "ensure_running", lambda base_url=None: calls.append("up") or True)
    monkeypatch.setattr(ollama, "has_model", lambda model, base_url=None: False)
    with pytest.raises(SetupError, match="setup-ollama"):
        _ollama_prepare("qwen3:4b", None)()
    assert calls == ["up"]


def test_prepare_runs_once_before_first_call(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    llm = make_llm(Settings(provider="gemini", fallback_providers="ollama"))
    runs = []
    llm._prepare = lambda: runs.append(1)

    class Stop(Exception):
        pass

    def fake_create(**_):
        raise Stop

    llm.client.chat.completions.create = fake_create
    for _ in range(2):
        with pytest.raises(Stop):
            llm.complete(system="s", messages=[{"role": "user", "content": "q"}])
    assert runs == [1]


@pytest.mark.parametrize("st, ready, text", [
    ({"installed": False, "running": False, "model_downloaded": None}, False, "not installed"),
    ({"installed": True, "running": False, "model_downloaded": None}, True, "automatically"),
    ({"installed": True, "running": True, "model_downloaded": False}, False, "setup-ollama"),
    ({"installed": True, "running": True, "model_downloaded": True}, True, "running"),
])
def test_provider_status(monkeypatch, st, ready, text):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(ollama, "status", lambda model, base_url=None: {**st, "model": model})
    rows = provider_status(Settings(provider="gemini", fallback_providers="ollama"))
    assert [r["provider"] for r in rows] == ["gemini", "ollama"]
    assert rows[0]["ready"] is False and "GEMINI_API_KEY" in rows[0]["detail"]
    assert rows[1]["ready"] is ready and text in rows[1]["detail"]


def test_requests_follow_ollama_host(monkeypatch):
    """Status checks and LLM requests must hit the same server (e.g. Docker -> host)."""
    monkeypatch.setenv("OLLAMA_HOST", "http://host.docker.internal:11434")
    llm = make_llm(Settings(provider="ollama"))
    assert str(llm.client.base_url).rstrip("/") == "http://host.docker.internal:11434/v1"

    monkeypatch.delenv("OLLAMA_HOST")
    llm = make_llm(Settings(provider="ollama"))
    assert str(llm.client.base_url).rstrip("/") == "http://localhost:11434/v1"
