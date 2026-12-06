import pytest
from conftest import make_call

from voice_agent_evals.outcome import Rule, evaluate_outcome, load_rules


def test_regex_keyword_and_negate():
    call = make_call(
        ("agent", 0, 1, "What's your number?"),
        ("user", 2, 3, "it is 98450 12345"),
        ("agent", 4, 5, "Your booking is confirmed."),
        scenario="appointment_booking",
    )
    rules = [
        Rule(name="phone", speaker="user", patterns=[r"(?:\d[\s-]?){9}\d"]),
        Rule(name="confirm", speaker="agent", keywords=["Booking is CONFIRMED"]),
        Rule(name="no_dead_end", speaker="agent", keywords=["call back later"], negate=True),
        Rule(name="support_only", scenarios=["support"], keywords=["refund"]),
    ]
    out = evaluate_outcome(call, rules)
    assert out["completed"] is True
    assert [r["rule"] for r in out["rules"]] == ["phone", "confirm", "no_dead_end"]
    assert out["rules"][0]["evidence"] == "98450 12345"


def test_speaker_filter_and_failure():
    call = make_call(("user", 0, 1, "is my booking confirmed?"), ("agent", 2, 3, "Hmm."))
    out = evaluate_outcome(call, [Rule(name="c", speaker="agent", keywords=["confirmed"])])
    assert out["completed"] is False


def test_rule_needs_matcher():
    with pytest.raises(ValueError):
        Rule(name="empty")


def test_example_rules_load(examples):
    names = [r.name for r in load_rules(examples / "rules.yaml")]
    assert "booking_confirmed" in names and "no_dead_end" in names
