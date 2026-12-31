"""Minimal Ollama chat client (stdlib only).

Configuration comes from the environment:

- ``OLLAMA_HOST``   default ``https://ollama.com`` (use
  ``http://localhost:11434`` for a local Ollama install)
- ``GEMMA_MODEL``   default ``gemma3:4b``
- ``OLLAMA_API_KEY``  sent as a Bearer token when set (Ollama Cloud)

``REQUEST_HOOK`` is an optional callable invoked with the prepared
``urllib.request.Request`` just before it is sent, for deployments
that need custom request signing. It is unused by default.
"""

from __future__ import annotations

import json
import os
import urllib.request

DEFAULT_HOST = "https://ollama.com"
DEFAULT_MODEL = "gemma3:4b"

REQUEST_HOOK = None  # optional callable(Request) -> None


def chat(messages: list[dict], model: str | None = None,
         host: str | None = None, timeout: int = 300) -> str:
    """Send one chat completion and return the reply text."""
    host = (host or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST).rstrip("/")
    model = model or os.environ.get("GEMMA_MODEL", DEFAULT_MODEL)
    payload = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0},
        "messages": messages,
    }
    req = urllib.request.Request(
        host + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    api_key = os.environ.get("OLLAMA_API_KEY")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    if REQUEST_HOOK is not None:
        REQUEST_HOOK(req)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.load(resp)
    return body["message"]["content"]
