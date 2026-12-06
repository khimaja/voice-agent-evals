import json

from voice_agent_evals.cli import main
from voice_agent_evals.simulator import EchoAgent, Scenario, simulate
from voice_agent_evals.timing import turn_taking


def test_score_end_to_end(examples, tmp_path):
    rc = main(
        [
            "score", str(examples / "calls"),
            "--rubric", str(examples / "rubrics" / "support.yaml"),
            "--rules", str(examples / "rules.yaml"),
            "--judge", "mock",
            "--out", str(tmp_path),
        ]
    )  # fmt: skip
    assert rc == 0
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    s = report["summary"]
    assert s["n_calls"] == 8
    assert s["task_completion"]["completed"] == 7
    assert s["barge_ins"] == 3 and s["barge_in_handled"] == 1
    assert set(s["stt"]["by_language"]) == {"en", "hi", "te"}
    assert s["judge"]["max_total"] == 30
    assert "# Voice agent evaluation report" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_committed_sample_report_is_reproducible(examples, tmp_path):
    main(
        [
            "score", str(examples / "calls"),
            "--rubric", str(examples / "rubrics" / "support.yaml"),
            "--rules", str(examples / "rules.yaml"),
            "--judge", "mock", "--out", str(tmp_path),
        ]
    )  # fmt: skip
    assert (tmp_path / "report.md").read_text(encoding="utf-8") == (
        examples / "report.md"
    ).read_text(encoding="utf-8")


def test_compare_end_to_end(examples, tmp_path):
    rc = main(
        [
            "compare", str(examples / "ab" / "prompt_v1.jsonl"),
            str(examples / "ab" / "prompt_v2.jsonl"),
            "--rules", str(examples / "rules.yaml"),
            "--rubric", str(examples / "rubrics" / "support.yaml"),
            "--judge", "mock", "--out", str(tmp_path),
        ]
    )  # fmt: skip
    assert rc == 0
    result = json.loads((tmp_path / "compare.json").read_text(encoding="utf-8"))
    assert result["matched_calls"] == 3
    m = result["metrics"]
    assert m["latency_p50_ms"]["better"] == "B"
    assert m["task_completion_rate"]["A"] < m["task_completion_rate"]["B"]
    assert sum(result["pairwise"]["tally"].values()) == 3


def test_judge_requires_rubric(examples, tmp_path, capsys):
    assert main(["score", str(examples / "calls"), "--judge", "mock"]) == 2


def test_simulate_cli_and_timeline(examples, tmp_path):
    out = tmp_path / "sim.jsonl"
    assert main(["simulate", str(examples / "scenarios.yaml"), "--out", str(out)]) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2

    ticks = iter([0.0, 0.25, 1.0, 1.25])
    call = simulate(
        Scenario(id="s", user_turns=["book a slot", "9876543210"]),
        EchoAgent(),
        pipeline_overhead_ms=500,
        clock=lambda: next(ticks),
    )
    assert turn_taking(call)["latencies_ms"] == [750, 750]
    assert "confirmed" in call.turns[-1].text
