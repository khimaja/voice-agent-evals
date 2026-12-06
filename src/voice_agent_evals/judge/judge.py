"""Rubric-based and pairwise LLM-as-judge with JSON parsing, validation and retries."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ..models import Call
from .providers import JudgeProvider, JudgeRequest
from .rubric import Rubric

SYSTEM_PROMPT = (
    "You are a strict QA reviewer for phone/voice AI agents. Transcripts come from speech "
    "recognition and may contain recognition errors; judge the AGENT's behaviour, not the "
    "caller's. Reply with a single JSON object and nothing else."
)


_SWAP = {"A": "B", "B": "A", "tie": "tie"}


class JudgeError(ValueError):
    """The judge reply could not be parsed or failed validation."""


def format_transcript(call: Call) -> str:
    lines = []
    for t in call.sorted_turns():
        flag = " [interrupted]" if t.interrupted else ""
        lines.append(f"[{t.start_ms / 1000:6.1f}s] {t.speaker.upper()}: {t.text}{flag}")
    return "\n".join(lines)


def build_rubric_messages(call: Call, rubric: Rubric) -> list[dict[str, str]]:
    crit = "\n".join(f"- {c.id}: {c.description}" for c in rubric.criteria)
    lo, hi = rubric.scale.min, rubric.scale.max
    example = {c.id: {"score": hi, "rationale": "..."} for c in rubric.criteria[:1]}
    user = (
        f"Rubric: {rubric.name}\n{rubric.description}\n\nScore each criterion from {lo} "
        f"(worst) to {hi} (best):\n{crit}\n\nCall {call.call_id} (language: {call.language}, "
        f"scenario: {call.scenario or 'n/a'}):\n{format_transcript(call)}\n\n"
        f'Return JSON: {{"scores": {{"<criterion_id>": {{"score": int, "rationale": str}}, ...}}}} '
        f"covering every criterion id, e.g. {json.dumps({'scores': example})}"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def build_pairwise_messages(a: Call, b: Call, rubric: Rubric | None) -> list[dict[str, str]]:
    focus = ", ".join(c.id for c in rubric.criteria) if rubric else "overall quality"
    user = (
        f"Two versions of a voice agent handled the same caller scenario. Considering "
        f"{focus}, which agent performed better?\n\n=== Agent A ===\n{format_transcript(a)}\n\n"
        f"=== Agent B ===\n{format_transcript(b)}\n\n"
        'Return JSON: {"winner": "A" | "B" | "tie", "rationale": str}'
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_json_object(text: str) -> dict:
    """Extract the first JSON object from a reply (handles ```json fences and chatter)."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise JudgeError("no JSON object in judge reply") from None
        try:
            obj = json.loads(text[start : end + 1])
        except json.JSONDecodeError as e:
            raise JudgeError(f"malformed JSON in judge reply: {e}") from None
    if not isinstance(obj, dict):
        raise JudgeError("judge reply JSON is not an object")
    return obj


def parse_rubric_reply(text: str, rubric: Rubric) -> dict[str, dict]:
    obj = parse_json_object(text)
    scores = obj.get("scores", obj)
    out = {}
    for c in rubric.criteria:
        item = scores.get(c.id)
        if item is None:
            raise JudgeError(f"missing criterion {c.id!r}")
        raw = item.get("score") if isinstance(item, dict) else item
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise JudgeError(f"non-numeric score for {c.id!r}: {raw!r}") from None
        if not value.is_integer() or not rubric.scale.min <= value <= rubric.scale.max:
            raise JudgeError(f"score for {c.id!r} out of range: {raw!r}")
        rationale = item.get("rationale", "") if isinstance(item, dict) else ""
        out[c.id] = {"score": int(value), "rationale": str(rationale)}
    return out


@dataclass
class JudgeResult:
    call_id: str
    scores: dict[str, dict]
    total: int
    max_total: int
    weighted_pct: float
    attempts: int = 1

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class RubricJudge:
    provider: JudgeProvider
    rubric: Rubric
    max_attempts: int = 3

    def score(self, call: Call) -> JudgeResult:
        messages = build_rubric_messages(call, self.rubric)
        ids = [c.id for c in self.rubric.criteria]
        scale = (self.rubric.scale.min, self.rubric.scale.max)
        for attempt in range(1, self.max_attempts + 1):
            reply = self.provider.complete(JudgeRequest(messages, "rubric", ids, scale))
            try:
                scores = parse_rubric_reply(reply, self.rubric)
            except JudgeError as e:
                if attempt == self.max_attempts:
                    raise JudgeError(f"{call.call_id}: {e} after {attempt} attempts") from e
                messages = messages + [
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": f"Invalid reply ({e}). Return only the JSON."},
                ]
                continue
            w = {c.id: c.weight for c in self.rubric.criteria}
            pct = sum(w[k] * v["score"] for k, v in scores.items()) / (
                sum(w.values()) * self.rubric.scale.max
            )
            return JudgeResult(
                call.call_id,
                scores,
                total=sum(v["score"] for v in scores.values()),
                max_total=self.rubric.max_total,
                weighted_pct=round(100 * pct, 1),
                attempts=attempt,
            )
        raise AssertionError("unreachable")  # pragma: no cover


def aggregate(results: list[JudgeResult], rubric: Rubric) -> dict:
    if not results:
        return {"n": 0}
    n = len(results)
    return {
        "n": n,
        "mean_total": round(sum(r.total for r in results) / n, 2),
        "max_total": rubric.max_total,
        "mean_weighted_pct": round(sum(r.weighted_pct for r in results) / n, 1),
        "per_criterion": {
            c.id: round(sum(r.scores[c.id]["score"] for r in results) / n, 2)
            for c in rubric.criteria
        },
    }


@dataclass
class PairwiseJudge:
    """A/B judge that asks twice with swapped positions to cancel position bias.

    A side only wins if both orderings agree; otherwise the pair is a tie.
    """

    provider: JudgeProvider
    rubric: Rubric | None = None

    def _ask(self, first: Call, second: Call) -> str:
        reply = self.provider.complete(
            JudgeRequest(build_pairwise_messages(first, second, self.rubric), "pairwise")
        )
        winner = str(parse_json_object(reply).get("winner", "")).strip()
        if winner not in _SWAP:
            raise JudgeError(f"invalid pairwise winner {winner!r}")
        return winner

    def compare(self, a: Call, b: Call) -> dict:
        forward = self._ask(a, b)
        backward = _SWAP[self._ask(b, a)]
        winner = forward if forward == backward else "tie"
        return {"call_id": a.call_id, "winner": winner, "votes": [forward, backward]}
