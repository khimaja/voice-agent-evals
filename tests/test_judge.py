import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from conftest import make_call

from voice_agent_evals.judge import (
    JudgeError,
    MockProvider,
    OpenAICompatibleProvider,
    PairwiseJudge,
    Rubric,
    RubricJudge,
    aggregate,
    load_rubric,
    parse_json_object,
    parse_rubric_reply,
)

RUBRIC = Rubric.model_validate(
    {
        "name": "t",
        "criteria": [
            {"id": "a", "description": "A", "weight": 3},
            {"id": "b", "description": "B"},
        ],
    }
)


class Scripted:
    """Provider that replays canned replies and records requests."""

    name = "scripted"

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def complete(self, request):
        self.requests.append(request)
        return self.replies.pop(0)


def test_example_rubric_is_30_points(examples):
    rubric = load_rubric(examples / "rubrics" / "support.yaml")
    assert len(rubric.criteria) == 6 and rubric.max_total == 30


def test_parse_json_with_fences_and_chatter():
    assert parse_json_object('```json\n{"x": 1}\n```') == {"x": 1}
    assert parse_json_object('Sure! Here you go: {"x": {"y": 2}} hope it helps') == {"x": {"y": 2}}
    with pytest.raises(JudgeError):
        parse_json_object("no json here")


def test_parse_rubric_reply_validation():
    ok = parse_rubric_reply('{"scores": {"a": {"score": "4"}, "b": 5.0}}', RUBRIC)
    assert ok["a"]["score"] == 4 and ok["b"]["score"] == 5
    for bad in ('{"scores": {"a": 4}}', '{"scores": {"a": 6, "b": 1}}', '{"a": 4.5, "b": 1}'):
        with pytest.raises(JudgeError):
            parse_rubric_reply(bad, RUBRIC)


def test_retry_then_success_and_weighting():
    provider = Scripted("oops", '{"scores": {"a": {"score": 5, "rationale": "ok"}, "b": 1}}')
    res = RubricJudge(provider, RUBRIC).score(make_call(("user", 0, 1)))
    assert res.attempts == 2
    assert res.total == 6 and res.max_total == 10
    assert res.weighted_pct == 80.0  # (3*5 + 1*1) / (4*5)
    assert "Invalid reply" in provider.requests[1].messages[-1]["content"]


def test_retries_exhausted():
    with pytest.raises(JudgeError, match="after 2 attempts"):
        RubricJudge(Scripted("x", "y"), RUBRIC, max_attempts=2).score(make_call(("user", 0, 1)))


def test_mock_is_deterministic_and_valid():
    call = make_call(("user", 0, 1, "hello"))
    r1 = RubricJudge(MockProvider(), RUBRIC).score(call)
    r2 = RubricJudge(MockProvider(), RUBRIC).score(call)
    assert r1 == r2
    agg = aggregate([r1, r2], RUBRIC)
    assert agg["n"] == 2 and agg["mean_total"] == r1.total


def test_pairwise_position_swap_cancels_bias():
    a, b = make_call(("agent", 0, 1, "GOOD")), make_call(("agent", 0, 1, "bad"))
    always_first = Scripted('{"winner": "A"}', '{"winner": "A"}')
    assert PairwiseJudge(always_first).compare(a, b)["winner"] == "tie"
    consistent = Scripted('{"winner": "A"}', '{"winner": "B"}')  # picks GOOD both times
    assert PairwiseJudge(consistent).compare(a, b) == {
        "call_id": "c1",
        "winner": "A",
        "votes": ["A", "A"],
    }


@pytest.fixture
def fake_server():
    state = {"calls": 0, "fail_first": 1, "body": None}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            state["calls"] += 1
            state["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["auth"] = self.headers["Authorization"]
            if state["calls"] <= state["fail_first"]:
                self.send_response(503)
                self.end_headers()
                return
            reply = {"choices": [{"message": {"content": '{"winner": "B"}'}}]}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1", state
    server.shutdown()


def test_openai_compatible_provider_retries(fake_server, monkeypatch):
    url, state = fake_server
    monkeypatch.setenv("VAE_JUDGE_MODEL", "qwen2.5-7b-instruct")
    provider = OpenAICompatibleProvider(base_url=url, api_key="k", backoff_s=0)
    verdict = PairwiseJudge(provider).compare(make_call(("user", 0, 1)), make_call(("user", 0, 1)))
    assert state["calls"] == 3  # one 503 retry + two swapped prompts
    assert state["body"]["model"] == "qwen2.5-7b-instruct"
    assert state["body"]["response_format"] == {"type": "json_object"}
    assert state["auth"] == "Bearer k"
    assert verdict["votes"] == ["B", "A"] and verdict["winner"] == "tie"
