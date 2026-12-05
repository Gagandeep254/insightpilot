from fastapi.testclient import TestClient

from insightpilot.api import app, get_orchestrator
from insightpilot.charts import to_vega_lite
from insightpilot.models import ChartSpec


def test_health_and_schema(monkeypatch):
    import insightpilot.api as api

    rows = [{"provider": "gemini", "model": "m", "ready": False, "detail": "no key"},
            {"provider": "ollama", "model": "q", "ready": True, "detail": "running"}]
    monkeypatch.setattr(api, "provider_status", lambda settings: rows)
    client = TestClient(app)
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["llm_providers"] == rows

    monkeypatch.setattr(api, "provider_status", lambda settings: rows[:1])
    assert client.get("/health").json()["status"] == "degraded"
    assert "orders" in client.get("/schema").json()


def test_analyze_validates_input():
    app.dependency_overrides[get_orchestrator] = lambda: None
    try:
        assert TestClient(app).post("/analyze", json={"question": "hi"}).status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_vega_lite_types():
    chart = ChartSpec(id="c", title="t", chart_type="line", x="month", y="revenue",
                      color="region", sql="SELECT 1",
                      data=[{"month": "2025-01", "revenue": 10.0, "region": "North"}])
    spec = to_vega_lite(chart)
    assert spec["encoding"]["x"]["type"] == "temporal"
    assert spec["encoding"]["color"]["field"] == "region"
