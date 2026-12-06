"""Rule-based task-completion checks (regex / keyword "slots")."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, model_validator

from .models import Call
from .text import normalize


class Rule(BaseModel):
    name: str
    speaker: Literal["user", "agent", "any"] = "any"
    patterns: list[str] = []  # regexes (case-insensitive); any match passes
    keywords: list[str] = []  # normalised substring match; any match passes
    negate: bool = False  # pass only if nothing matches (e.g. "agent never says X")
    scenarios: list[str] | None = None  # restrict to these call scenarios

    @model_validator(mode="after")
    def _needs_matcher(self) -> Rule:
        if not self.patterns and not self.keywords:
            raise ValueError(f"rule {self.name!r} needs patterns or keywords")
        for p in self.patterns:
            re.compile(p)
        return self

    def applies_to(self, call: Call) -> bool:
        return self.scenarios is None or call.scenario in self.scenarios

    def find(self, call: Call) -> str | None:
        """Return the first matching evidence string, or None."""
        regexes = [re.compile(unicodedata.normalize("NFC", p), re.I) for p in self.patterns]
        keywords = [normalize(k) for k in self.keywords]
        for t in call.sorted_turns():
            if self.speaker != "any" and t.speaker != self.speaker:
                continue
            raw = unicodedata.normalize("NFC", t.text)
            for rx in regexes:
                if m := rx.search(raw):
                    return m.group(0)
            norm = normalize(t.text)
            for k in keywords:
                if k and k in norm:
                    return k
        return None


def load_rules(path: str | Path) -> list[Rule]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return [Rule.model_validate(r) for r in data.get("rules", [])]


def evaluate_outcome(call: Call, rules: list[Rule]) -> dict:
    results = []
    for rule in rules:
        if not rule.applies_to(call):
            continue
        evidence = rule.find(call)
        passed = (evidence is None) if rule.negate else (evidence is not None)
        results.append({"rule": rule.name, "passed": passed, "evidence": evidence})
    completed = all(r["passed"] for r in results) if results else None
    return {"completed": completed, "rules": results}
