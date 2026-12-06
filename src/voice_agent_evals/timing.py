"""Turn-taking metrics: response latency, barge-in, overlap and silences."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise

from .models import Call


@dataclass(frozen=True)
class TimingConfig:
    long_silence_ms: int = 3000  # mutual silence longer than this is "long"
    barge_in_ok_ms: int = 600  # agent should stop within this after user barges in


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile (same as numpy's default). ``q`` in [0, 100]."""
    if not values:
        return None
    xs = sorted(values)
    k = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (k - lo))


def summarize(values: Sequence[float]) -> dict[str, float | int | None]:
    def pct(q: float) -> float | None:
        p = percentile(values, q)
        return None if p is None else round(p, 1)

    return {
        "n": len(values),
        "mean": round(sum(values) / len(values), 1) if values else None,
        "p50": pct(50),
        "p90": pct(90),
        "p95": pct(95),
        "max": float(max(values)) if values else None,
    }


def merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for s, e in sorted(intervals):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def intersection_ms(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    """Total overlap between two *merged, sorted* interval lists."""
    i = j = total = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        total += max(0, hi - lo)
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def response_latencies(call: Call) -> tuple[list[int], int]:
    """Latency (user end -> agent start) for each agent turn that directly follows a user turn.

    Returns ``(latencies, cut_ins)`` where ``cut_ins`` counts agent turns that started
    before the user finished (negative gap); those are excluded from latencies.
    """
    turns = call.sorted_turns()
    latencies, cut_ins = [], 0
    for prev, cur in pairwise(turns):
        if prev.speaker == "user" and cur.speaker == "agent":
            gap = cur.start_ms - prev.end_ms
            if gap >= 0:
                latencies.append(gap)
            else:
                cut_ins += 1
    return latencies, cut_ins


def barge_in_latencies(call: Call) -> list[int]:
    """For each user turn that starts while the agent is speaking: ms until agent stops."""
    agent = [t for t in call.turns if t.speaker == "agent"]
    out = []
    for u in (t for t in call.turns if t.speaker == "user"):
        for a in agent:
            if a.start_ms < u.start_ms < a.end_ms:
                out.append(a.end_ms - u.start_ms)
                break
    return out


def turn_taking(call: Call, cfg: TimingConfig | None = None) -> dict:
    cfg = cfg or TimingConfig()
    latencies, cut_ins = response_latencies(call)
    barge = barge_in_latencies(call)
    user = merge_intervals((t.start_ms, t.end_ms) for t in call.turns if t.speaker == "user")
    agent = merge_intervals((t.start_ms, t.end_ms) for t in call.turns if t.speaker == "agent")
    speech = merge_intervals(user + agent)
    span = (speech[-1][1] - speech[0][0]) if speech else 0
    gaps = [b[0] - a[1] for a, b in pairwise(speech)]
    return {
        "duration_ms": span,
        "latencies_ms": latencies,
        "latency_ms": summarize(latencies),
        "agent_cut_ins": cut_ins,
        "barge_ins": len(barge),
        "barge_in_latencies_ms": barge,
        "barge_in_handled": sum(1 for b in barge if b <= cfg.barge_in_ok_ms),
        "overlap_ratio": round(intersection_ms(user, agent) / span, 4) if span else 0.0,
        "long_silences": sum(1 for g in gaps if g > cfg.long_silence_ms),
        "max_silence_ms": max(gaps, default=0),
    }
