import pytest
from conftest import make_call

from voice_agent_evals.timing import (
    TimingConfig,
    intersection_ms,
    merge_intervals,
    percentile,
    turn_taking,
)


def test_percentile_linear_interpolation():
    assert percentile([4, 1, 3, 2], 50) == 2.5
    assert percentile([1, 2, 3, 4], 90) == pytest.approx(3.7)
    assert percentile([7], 95) == 7.0
    assert percentile([], 50) is None


def test_merge_and_intersection():
    assert merge_intervals([(5, 8), (0, 2), (1, 3)]) == [(0, 3), (5, 8)]
    assert intersection_ms([(0, 10)], [(2, 4), (8, 12)]) == 4


def test_turn_taking_metrics():
    call = make_call(
        ("agent", 0, 1000),
        ("user", 1500, 2500),
        ("agent", 3000, 5000),  # latency 500
        ("user", 4000, 4500),  # barge-in: agent keeps talking 1000 ms
        ("agent", 9000, 9500),  # latency 4500, preceded by a 4000 ms silence
    )
    m = turn_taking(call)
    assert m["latencies_ms"] == [500, 4500]
    assert m["latency_ms"]["p50"] == 2500.0
    assert m["barge_in_latencies_ms"] == [1000]
    assert m["barge_in_handled"] == 0
    assert m["long_silences"] == 1
    assert m["max_silence_ms"] == 4000
    assert m["overlap_ratio"] == round(500 / 9500, 4)
    assert m["duration_ms"] == 9500


def test_barge_in_threshold_is_configurable():
    call = make_call(("agent", 0, 3000), ("user", 2500, 3500))
    assert turn_taking(call, TimingConfig(barge_in_ok_ms=600))["barge_in_handled"] == 1
    assert turn_taking(call, TimingConfig(barge_in_ok_ms=400))["barge_in_handled"] == 0


def test_agent_cut_in_excluded_from_latency():
    m = turn_taking(make_call(("user", 0, 2000), ("agent", 1800, 3000)))
    assert m["agent_cut_ins"] == 1
    assert m["latencies_ms"] == []
    assert m["latency_ms"]["p50"] is None
