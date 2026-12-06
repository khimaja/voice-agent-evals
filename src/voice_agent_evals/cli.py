"""Command-line interface: ``vae score``, ``vae compare``, ``vae simulate``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .judge import MockProvider, OpenAICompatibleProvider, PairwiseJudge, RubricJudge, load_rubric
from .models import load_calls
from .outcome import load_rules
from .pipeline import compare, evaluate
from .report import render_compare, render_score, write_report
from .simulator import EchoAgent, HTTPAgent, load_scenarios, simulate
from .timing import TimingConfig


def _provider(name: str):
    if name == "mock":
        return MockProvider()
    if name == "openai":
        return OpenAICompatibleProvider()
    return None


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--rubric", help="YAML rubric for the LLM judge")
    p.add_argument("--rules", help="YAML task-completion rules")
    p.add_argument(
        "--judge",
        choices=["none", "mock", "openai"],
        default="none",
        help="judge provider ('openai' = any OpenAI-compatible endpoint, see README)",
    )
    p.add_argument("--long-silence-ms", type=int, default=3000)
    p.add_argument("--barge-in-ok-ms", type=int, default=600)
    p.add_argument("--out", default="vae-report", help="output directory for .md and .json")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vae", description="Evaluate voice AI agent calls.")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("score", help="score a directory/file of calls")
    s.add_argument("calls")
    _common(s)

    c = sub.add_parser("compare", help="A/B compare two runs of the same scenarios")
    c.add_argument("run_a")
    c.add_argument("run_b")
    _common(c)

    m = sub.add_parser("simulate", help="play scripted callers against an agent")
    m.add_argument("scenarios", help="YAML file with a top-level 'scenarios' list")
    m.add_argument("--agent", default="echo", help="'echo' or an http(s) URL")
    m.add_argument("--overhead-ms", type=int, default=0, help="fixed STT+TTS latency to add")
    m.add_argument("--out", required=True, help="output .jsonl file")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "simulate":
        agent = EchoAgent() if args.agent == "echo" else HTTPAgent(args.agent)
        calls = [
            simulate(s, agent, pipeline_overhead_ms=args.overhead_ms)
            for s in load_scenarios(args.scenarios)
        ]
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            "".join(json.dumps(c.model_dump(), ensure_ascii=False) + "\n" for c in calls),
            encoding="utf-8",
        )
        print(f"wrote {len(calls)} simulated calls to {out}")
        return 0

    if args.judge != "none" and not args.rubric:
        print("error: --judge requires --rubric", file=sys.stderr)
        return 2
    cfg = TimingConfig(long_silence_ms=args.long_silence_ms, barge_in_ok_ms=args.barge_in_ok_ms)
    rules = load_rules(args.rules) if args.rules else None
    rubric = load_rubric(args.rubric) if args.rubric else None
    provider = _provider(args.judge)
    judge = RubricJudge(provider, rubric) if provider and rubric else None

    if args.cmd == "score":
        report = evaluate(load_calls(args.calls), rules, judge, cfg)
        md, js = write_report(report, render_score(report), args.out, "report")
    else:
        pairwise = PairwiseJudge(provider, rubric) if provider else None
        run_a, run_b = load_calls(args.run_a), load_calls(args.run_b)
        report = compare(run_a, run_b, rules, judge, pairwise, cfg)
        md, js = write_report(report, render_compare(report), args.out, "compare")
    print(f"wrote {md} and {js}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
