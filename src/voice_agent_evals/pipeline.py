"""Run all metrics over a set of calls and compare two runs."""

from __future__ import annotations

from collections import defaultdict

from . import __version__
from .judge import PairwiseJudge, RubricJudge, aggregate
from .models import Call
from .outcome import Rule, evaluate_outcome
from .text import EditCounts, rate_dict, stt_quality
from .timing import TimingConfig, summarize, turn_taking


def evaluate(
    calls: list[Call],
    rules: list[Rule] | None = None,
    judge: RubricJudge | None = None,
    cfg: TimingConfig | None = None,
) -> dict:
    cfg = cfg or TimingConfig()
    per_call, judge_results = [], []
    latencies, barge, overlaps = [], [], []
    stt_by_lang: dict[str, dict[str, EditCounts]] = defaultdict(
        lambda: {"word": EditCounts(), "char": EditCounts(), "grapheme": EditCounts()}
    )
    stt_turns: dict[str, int] = defaultdict(int)

    for call in calls:
        tt = turn_taking(call, cfg)
        latencies += tt["latencies_ms"]
        barge += tt["barge_in_latencies_ms"]
        overlaps.append(tt["overlap_ratio"])
        stt = stt_quality(call)
        if stt["turns"]:
            stt_turns[call.language] += stt["turns"]
            for k in ("word", "char", "grapheme"):
                stt_by_lang[call.language][k] += stt[k]
        rec = {
            "call_id": call.call_id,
            "language": call.language,
            "scenario": call.scenario,
            "timing": tt,
            "stt": {
                "turns": stt["turns"],
                "wer": rate_dict(stt["word"]),
                "cer": rate_dict(stt["char"]),
            },
            "outcome": evaluate_outcome(call, rules) if rules else None,
            "judge": None,
        }
        if judge:
            res = judge.score(call)
            judge_results.append(res)
            rec["judge"] = res.to_dict()
        per_call.append(rec)

    total = {"word": EditCounts(), "char": EditCounts(), "grapheme": EditCounts()}
    by_language = {}
    for lang, counts in sorted(stt_by_lang.items()):
        for k in total:
            total[k] += counts[k]
        by_language[lang] = {
            "turns": stt_turns[lang],
            "wer": rate_dict(counts["word"]),
            "cer": rate_dict(counts["char"]),
            "cer_grapheme": rate_dict(counts["grapheme"]),
        }

    outcomes = [o for r in per_call if (o := r["outcome"]) and o["completed"] is not None]
    by_rule: dict[str, list[bool]] = defaultdict(list)
    for o in outcomes:
        for r in o["rules"]:
            by_rule[r["rule"]].append(r["passed"])

    summary = {
        "n_calls": len(calls),
        "languages": sorted({c.language for c in calls}),
        "latency_ms": summarize(latencies),
        "agent_cut_ins": sum(r["timing"]["agent_cut_ins"] for r in per_call),
        "barge_ins": len(barge),
        "barge_in_handled": sum(1 for b in barge if b <= cfg.barge_in_ok_ms),
        "barge_in_latency_ms": summarize(barge),
        "mean_overlap_ratio": round(sum(overlaps) / len(overlaps), 4) if overlaps else None,
        "long_silences": sum(r["timing"]["long_silences"] for r in per_call),
        "stt": {
            "wer": rate_dict(total["word"]),
            "cer": rate_dict(total["char"]),
            "by_language": by_language,
        },
        "task_completion": {
            "evaluated": len(outcomes),
            "completed": sum(1 for o in outcomes if o["completed"]),
            "rate": round(sum(1 for o in outcomes if o["completed"]) / len(outcomes), 4)
            if outcomes
            else None,
            "by_rule": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_rule.items())},
        },
        "judge": None,
    }
    if judge:
        summary["judge"] = {"provider": judge.provider.name, "rubric": judge.rubric.name}
        summary["judge"].update(aggregate(judge_results, judge.rubric))
    return {
        "tool": f"voice-agent-evals {__version__}",
        "config": {"long_silence_ms": cfg.long_silence_ms, "barge_in_ok_ms": cfg.barge_in_ok_ms},
        "summary": summary,
        "calls": per_call,
    }


def headline(summary: dict) -> dict[str, float | None]:
    """Flat dict of the key numbers used for A/B deltas (lower is better unless noted)."""
    judge = summary.get("judge") or {}
    barge = summary["barge_ins"]
    return {
        "latency_p50_ms": summary["latency_ms"]["p50"],
        "latency_p90_ms": summary["latency_ms"]["p90"],
        "latency_p95_ms": summary["latency_ms"]["p95"],
        "barge_in_handled_rate": round(summary["barge_in_handled"] / barge, 4) if barge else None,
        "long_silences": summary["long_silences"],
        "wer": summary["stt"]["wer"]["rate"],
        "task_completion_rate": summary["task_completion"]["rate"],
        "judge_weighted_pct": judge.get("mean_weighted_pct"),
    }


HIGHER_IS_BETTER = {"barge_in_handled_rate", "task_completion_rate", "judge_weighted_pct"}


def compare(
    calls_a: list[Call],
    calls_b: list[Call],
    rules: list[Rule] | None = None,
    judge: RubricJudge | None = None,
    pairwise: PairwiseJudge | None = None,
    cfg: TimingConfig | None = None,
) -> dict:
    rep_a = evaluate(calls_a, rules, judge, cfg)
    rep_b = evaluate(calls_b, rules, judge, cfg)
    ha, hb = headline(rep_a["summary"]), headline(rep_b["summary"])
    deltas = {}
    for k in ha:
        a, b = ha[k], hb[k]
        delta = None if a is None or b is None else round(b - a, 4)
        better = None
        if delta:
            better = "B" if (delta > 0) == (k in HIGHER_IS_BETTER) else "A"
        deltas[k] = {"A": a, "B": b, "delta": delta, "better": better}

    by_id_b = {c.call_id: c for c in calls_b}
    matched = [(a, by_id_b[a.call_id]) for a in calls_a if a.call_id in by_id_b]
    result = {
        "tool": rep_a["tool"],
        "matched_calls": len(matched),
        "unmatched": sorted({c.call_id for c in calls_a} ^ {c.call_id for c in calls_b}),
        "metrics": deltas,
        "pairwise": None,
        "run_a": rep_a,
        "run_b": rep_b,
    }
    if pairwise:
        votes = [pairwise.compare(a, b) for a, b in matched]
        tally = {k: sum(1 for v in votes if v["winner"] == k) for k in ("A", "B", "tie")}
        result["pairwise"] = {"provider": pairwise.provider.name, "tally": tally, "calls": votes}
    return result
