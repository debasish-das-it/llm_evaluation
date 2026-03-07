from __future__ import annotations

from typing import Any, Dict, Optional

import ollama


class OllamaChatClient:
    def __init__(self, host: Optional[str] = None):
        # `host` can be local (default) or remote (e.g. http://server:11434)
        self._client = ollama.Client(host=host) if host else ollama.Client()

    def chat(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        options: Optional[Dict[str, Any]] = None,
    ) -> str:
        resp = self._client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options=options or {},
        )

        # python-ollama returns: { 'message': { 'content': '...' }, ... }
        message = resp.get("message") or {}
        return (message.get("content") or "").strip()

    def list_models(self) -> list[str]:
        tags = self._client.list().get("models", [])
        names: list[str] = []
        for t in tags:
            name = t.get("name")
            if name:
                names.append(name)
        return names
