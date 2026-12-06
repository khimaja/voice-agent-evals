from pathlib import Path

import pytest

from voice_agent_evals.models import Call, Turn

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def make_call(*turns: tuple, call_id: str = "c1", **kw) -> Call:
    """Build a call from (speaker, start_ms, end_ms[, text]) tuples."""
    return Call(
        call_id=call_id,
        turns=[
            Turn(speaker=t[0], start_ms=t[1], end_ms=t[2], text=t[3] if len(t) > 3 else "x")
            for t in turns
        ],
        **kw,
    )


@pytest.fixture
def examples() -> Path:
    return EXAMPLES
