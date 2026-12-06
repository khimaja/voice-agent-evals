"""Call transcript data model and loaders (JSON / JSONL)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

Speaker = Literal["user", "agent"]


class Turn(BaseModel):
    """One utterance in a call. Times are milliseconds from call start."""

    speaker: Speaker
    text: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    interrupted: bool = False
    # Ground-truth transcript for STT evaluation; ``text`` is the ASR hypothesis.
    reference: str | None = None

    @model_validator(mode="after")
    def _check_times(self) -> Turn:
        if self.end_ms < self.start_ms:
            raise ValueError(f"end_ms ({self.end_ms}) < start_ms ({self.start_ms})")
        return self

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


class Call(BaseModel):
    call_id: str
    language: str = "en"
    scenario: str | None = None
    turns: list[Turn]
    metadata: dict[str, Any] = Field(default_factory=dict)

    def sorted_turns(self) -> list[Turn]:
        return sorted(self.turns, key=lambda t: (t.start_ms, t.end_ms))


def _iter_records(path: Path):
    if path.suffix == ".jsonl":
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                yield f"{path}:{lineno}", json.loads(line)
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        for i, rec in enumerate(data if isinstance(data, list) else [data]):
            yield f"{path}[{i}]", rec


def load_calls(path: str | Path) -> list[Call]:
    """Load calls from a .json/.jsonl file or a directory of them (recursively)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    if p.is_dir():
        files = sorted(f for f in p.rglob("*") if f.suffix in {".json", ".jsonl"})
    else:
        files = [p]
    calls: list[Call] = []
    seen: set[str] = set()
    for f in files:
        for where, rec in _iter_records(f):
            try:
                call = Call.model_validate(rec)
            except Exception as e:  # pragma: no cover - message enrichment only
                raise ValueError(f"invalid call at {where}: {e}") from e
            if call.call_id in seen:
                raise ValueError(f"duplicate call_id {call.call_id!r} at {where}")
            seen.add(call.call_id)
            calls.append(call)
    return calls
