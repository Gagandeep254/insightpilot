from __future__ import annotations

import pytest

from insightpilot.config import Settings
from insightpilot.data.generate import generate
from insightpilot.database import Database


@pytest.fixture(autouse=True)
def _isolate_from_local_env(monkeypatch):
    """Tests must not depend on the developer's .env (provider, fallbacks, keys)."""
    import os

    for key in list(os.environ):
        if key.startswith("INSIGHTPILOT_"):
            monkeypatch.delenv(key)
    monkeypatch.setitem(Settings.model_config, "env_file", None)


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "test.db"
    generate(path, seed=7, n_customers=1500, daily_orders=25)
    return path


@pytest.fixture
def db(db_path):
    return Database(db_path, max_rows=50)


@pytest.fixture
def settings(db_path, tmp_path):
    return Settings(db_path=db_path, runs_dir=tmp_path / "runs", max_agent_steps=6,
                    max_revisions=1)
