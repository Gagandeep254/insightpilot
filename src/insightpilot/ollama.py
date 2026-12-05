"""Helpers that keep the local Ollama fallback ready without manual steps.

- ``ensure_running`` starts ``ollama serve`` in the background if the server is down,
  so a failover to Ollama works even when nobody opened the Ollama app.
- ``status`` reports whether the server is up and the model is downloaded.
- ``pull`` downloads a model (used by ``insightpilot setup-ollama``).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_HOST = "http://localhost:11434"
_start_lock = threading.Lock()


def _host(base_url: str | None = None) -> str:
    """Server root from an OpenAI-style base URL like http://localhost:11434/v1."""
    url = (base_url or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST).rstrip("/")
    if not url.startswith("http"):
        url = f"http://{url}"
    return url.removesuffix("/v1")


def find_binary() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    if sys.platform == "win32":  # default per-user install location
        candidate = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
        if candidate.is_file():
            return str(candidate)
    return None


def is_running(base_url: str | None = None, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{_host(base_url)}/api/version", timeout=timeout):
            return True
    except (urllib.error.URLError, OSError):
        return False


def installed_models(base_url: str | None = None) -> list[str]:
    try:
        with urllib.request.urlopen(f"{_host(base_url)}/api/tags", timeout=5) as resp:
            return [m["name"] for m in json.load(resp).get("models", [])]
    except (urllib.error.URLError, OSError, ValueError):
        return []


def has_model(model: str, base_url: str | None = None) -> bool:
    names = installed_models(base_url)
    wanted = model if ":" in model else f"{model}:latest"
    return wanted in names or model in names


def ensure_running(base_url: str | None = None, wait_s: float = 30.0) -> bool:
    """Start the Ollama server if it isn't running. Returns True when it is reachable."""
    if is_running(base_url):
        return True
    with _start_lock:
        if is_running(base_url):
            return True
        binary = find_binary()
        if binary is None:
            log.warning("Ollama is not installed; cannot start the local fallback")
            return False
        log.info("Starting Ollama server: %s serve", binary)
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS
        subprocess.Popen([binary, "serve"], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                         creationflags=flags, start_new_session=sys.platform != "win32")
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if is_running(base_url):
                return True
            time.sleep(0.5)
    log.warning("Ollama server did not come up within %.0fs", wait_s)
    return False


def status(model: str, base_url: str | None = None) -> dict:
    running = is_running(base_url)
    return {
        "installed": find_binary() is not None,
        "running": running,
        "model": model,
        "model_downloaded": has_model(model, base_url) if running else None,
    }


def pull(model: str) -> int:
    """Download a model with the Ollama CLI, streaming its progress. Returns exit code."""
    binary = find_binary()
    if binary is None:
        raise RuntimeError("Ollama is not installed. Get it from https://ollama.com/download")
    ensure_running()
    return subprocess.call([binary, "pull", model])
