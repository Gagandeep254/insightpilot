"""REST API.

Run:  uvicorn insightpilot.api:app --reload
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Annotated

import anthropic
import openai
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from insightpilot import __version__
from insightpilot.config import get_settings
from insightpilot.data.schema import SCHEMA_DOCS
from insightpilot.llm import LLMError, SetupError
from insightpilot.models import AnalysisReport
from insightpilot.orchestrator import Orchestrator
from insightpilot.providers import provider_status

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("insightpilot.api")

app = FastAPI(
    title="InsightPilot API",
    version=__version__,
    description="Multi-agent AI data analyst. Ask a business question, get SQL-backed "
    "findings, charts and an executive report.",
)


@lru_cache
def get_orchestrator() -> Orchestrator:
    return Orchestrator()


OrchestratorDep = Annotated[Orchestrator, Depends(get_orchestrator)]


class AnalyzeRequest(BaseModel):
    question: str = Field(min_length=5, max_length=1000,
                          examples=["Why did revenue in the North region drop in 2026?"])


@app.get("/health")
def health() -> dict:
    """Liveness plus the readiness of every LLM provider in the failover chain."""
    providers = provider_status(get_settings())
    return {
        "status": "ok" if any(p["ready"] for p in providers) else "degraded",
        "version": __version__,
        "llm_providers": providers,
    }


@app.get("/schema")
def schema() -> dict:
    return SCHEMA_DOCS


@app.post("/analyze", response_model=AnalysisReport)
def analyze(req: AnalyzeRequest, orchestrator: OrchestratorDep) -> AnalysisReport:
    # A sync endpoint: FastAPI runs it in a worker thread, so the event loop stays free.
    try:
        return orchestrator.run(req.question)
    except SetupError as exc:
        raise HTTPException(503, f"LLM provider not configured: {exc}") from exc
    except (anthropic.AuthenticationError, openai.AuthenticationError) as exc:
        raise HTTPException(500, "LLM provider authentication failed; check the API key") from exc
    except (anthropic.RateLimitError, openai.RateLimitError) as exc:
        raise HTTPException(429, "LLM rate limit / free-tier quota reached; retry later") from exc
    except (anthropic.APIError, openai.APIError) as exc:
        log.exception("LLM provider error")
        raise HTTPException(502, "LLM provider error") from exc
    except LLMError as exc:
        raise HTTPException(422, str(exc)) from exc
