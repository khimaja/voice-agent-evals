"""Judge providers: an OpenAI-compatible HTTP client and a deterministic offline mock."""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Literal, Protocol


@dataclass
class JudgeRequest:
    messages: list[dict[str, str]]
    kind: Literal["rubric", "pairwise"]
    criteria: list[str] = field(default_factory=list)
    scale: tuple[int, int] = (1, 5)


class JudgeProvider(Protocol):
    name: str

    def complete(self, request: JudgeRequest) -> str:
        """Return the model's raw text reply (expected to contain a JSON object)."""


class ProviderError(RuntimeError):
    pass


class OpenAICompatibleProvider:
    """Chat-completions client for OpenAI, vLLM, Ollama, LiteLLM or any compatible server.

    Configured via args or env: ``VAE_JUDGE_BASE_URL`` (default OpenAI),
    ``VAE_JUDGE_API_KEY`` (falls back to ``OPENAI_API_KEY``), ``VAE_JUDGE_MODEL``.
    Stdlib-only (urllib) to keep dependencies minimal.
    """

    RETRY_STATUS = {408, 429, 500, 502, 503, 504}

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        backoff_s: float = 1.0,
        json_mode: bool = True,
    ) -> None:
        self.model = model or os.environ.get("VAE_JUDGE_MODEL", "gpt-4o-mini")
        self.base_url = (
            base_url or os.environ.get("VAE_JUDGE_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.api_key = (
            api_key or os.environ.get("VAE_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        )
        self.timeout, self.max_retries, self.backoff_s = timeout, max_retries, backoff_s
        self.json_mode = json_mode
        self.name = f"openai-compatible:{self.model}"

    def _post(self, payload: dict) -> dict:
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())

    def complete(self, request: JudgeRequest) -> str:
        payload: dict = {"model": self.model, "messages": request.messages, "temperature": 0}
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        for attempt in range(self.max_retries + 1):
            try:
                return self._post(payload)["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                if e.code not in self.RETRY_STATUS or attempt == self.max_retries:
                    raise ProviderError(f"HTTP {e.code} from judge endpoint") from e
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == self.max_retries:
                    raise ProviderError(f"judge endpoint unreachable: {e}") from e
            time.sleep(self.backoff_s * 2**attempt)
        raise ProviderError("unreachable")  # pragma: no cover


class MockProvider:
    """Deterministic offline judge for tests, CI and demos.

    Scores are a hash of the prompt: stable across runs and machines but they carry
    NO information about quality. Use a real model for meaningful judgements.
    """

    name = "mock"

    def complete(self, request: JudgeRequest) -> str:
        digest = hashlib.sha256(
            json.dumps(request.messages, ensure_ascii=False, sort_keys=True).encode()
        ).digest()
        if request.kind == "pairwise":
            winner = ["A", "B", "tie"][digest[0] % 3]
            return json.dumps({"winner": winner, "rationale": "mock judge (hash-based)"})
        lo, hi = request.scale
        scores = {
            cid: {"score": lo + digest[i % len(digest)] % (hi - lo + 1), "rationale": "mock"}
            for i, cid in enumerate(request.criteria)
        }
        return json.dumps({"scores": scores})
