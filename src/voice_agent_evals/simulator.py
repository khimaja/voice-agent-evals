"""Script-driven caller simulator.

Plays scripted user turns against an agent endpoint and produces a timed ``Call``
that can be scored like a recorded one. Speech durations are estimated from word
counts; agent latency is the *measured* wall-clock time of the endpoint call plus a
configurable fixed overhead (e.g. to model STT/TTS time you are not exercising).
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import yaml
from pydantic import BaseModel

from .models import Call, Turn


class Scenario(BaseModel):
    id: str
    language: str = "en"
    scenario: str | None = None
    user_turns: list[str]


def load_scenarios(path: str | Path) -> list[Scenario]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return [Scenario.model_validate(s) for s in data.get("scenarios", [])]


class AgentEndpoint(Protocol):
    def respond(self, call_id: str, history: list[Turn], user_text: str) -> str: ...


class EchoAgent:
    """Tiny local rule-based agent for demos and tests (no network)."""

    def respond(self, call_id: str, history: list[Turn], user_text: str) -> str:
        digits = re.sub(r"\D", "", user_text)
        if len(digits) >= 10:
            return f"Thank you, I have noted {digits[-10:]}. Your booking is confirmed."
        if not history:
            return "Hello! I can help you book an appointment. What day works for you?"
        return f"Got it: {user_text.strip()}. Could you share your phone number?"


class HTTPAgent:
    """POSTs ``{"call_id", "history", "text"}`` to ``url`` and expects ``{"text": ...}``.

    A WebSocket adapter can implement the same ``respond`` method.
    """

    def __init__(self, url: str, timeout: float = 30.0) -> None:
        self.url, self.timeout = url, timeout

    def respond(self, call_id: str, history: list[Turn], user_text: str) -> str:
        body = {
            "call_id": call_id,
            "history": [t.model_dump(include={"speaker", "text"}) for t in history],
            "text": user_text,
        }
        req = urllib.request.Request(
            self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())["text"]


def simulate(
    scenario: Scenario,
    agent: AgentEndpoint,
    *,
    user_ms_per_word: int = 350,
    agent_ms_per_word: int = 300,
    pipeline_overhead_ms: int = 0,
    user_pause_ms: int = 500,
    clock: Callable[[], float] = time.perf_counter,
) -> Call:
    turns: list[Turn] = []
    t = 0
    for text in scenario.user_turns:
        u_end = t + max(1, len(text.split())) * user_ms_per_word
        user = Turn(speaker="user", text=text, start_ms=t, end_ms=u_end)
        started = clock()
        reply = agent.respond(scenario.id, turns, text)
        latency = int((clock() - started) * 1000) + pipeline_overhead_ms
        turns.append(user)
        a_start = u_end + latency
        a_end = a_start + max(1, len(reply.split())) * agent_ms_per_word
        turns.append(Turn(speaker="agent", text=reply, start_ms=a_start, end_ms=a_end))
        t = a_end + user_pause_ms
    return Call(
        call_id=scenario.id,
        language=scenario.language,
        scenario=scenario.scenario,
        turns=turns,
        metadata={"simulated": True},
    )
