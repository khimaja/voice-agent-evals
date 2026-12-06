# voice-agent-evals

[![CI](https://github.com/khimaja/voice-agent-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/khimaja/voice-agent-evals/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**An evaluation toolkit for voice AI agents** (STT → LLM → TTS bots on phone lines or
WebSockets). Point it at recorded or simulated calls and get one report covering
turn-taking, speech recognition quality, task completion and an LLM-as-judge rubric. It
also runs A/B comparisons between two prompt or model versions.

## Why

Text-chatbot evals miss most of what makes a voice agent feel good or broken:

- **Latency is the UX.** A correct answer that arrives after 2.5 s of dead air still feels broken.
- **Barge-in.** Callers interrupt. Does the agent stop talking, and how fast?
- **ASR errors pile up.** One misheard digit in a phone or order number breaks the task.
  Many production calls in India are in Hindi, Telugu and other Indic languages, and naive
  text normalisation strips their vowel signs.
- **"Did it work?"** is a business question (booking confirmed, number captured), not a
  BLEU score.

`voice-agent-evals` measures each of these with small, deterministic, unit-tested
functions. An LLM judge sits on top for the qualitative criteria.

## Features

- **Turn-taking:** per-turn response latency (p50/p90/p95), barge-in stop latency and
  handled rate, agent cut-ins, overlap ratio, long-silence detection.
- **STT quality:** WER and CER from a Levenshtein alignment written from scratch (S/D/I
  counts). Unicode normalisation handles Indic scripts: it keeps matras and viramas,
  removes danda and ZWJ/ZWNJ, folds nukta forms with NFKC, and offers an optional
  grapheme-level CER. Results are broken down by language.
- **Task completion:** YAML rules (regex/keyword "slots", per-speaker, per-scenario, and
  negated "must never say" rules) with matched evidence.
- **LLM-as-judge:**
  - YAML rubric (the sample has 6 criteria × 5 points = 30, weighted).
  - Strict JSON parsing and validation, with retries that feed the error back to the model.
  - Score aggregation across calls.
  - Pairwise A/B mode that asks twice with the positions swapped to cancel position bias.
- **Pluggable providers:** an OpenAI-compatible HTTP client (OpenAI, vLLM, Ollama, LiteLLM,
  and others; stdlib only, retries with backoff) and a deterministic offline `mock` provider
  for CI.
- **Caller simulator:** plays scripted callers against an `AgentEndpoint` (local echo agent
  or an HTTP endpoint) and records timed calls that you can score.
- **Reports:** Markdown for humans and JSON for dashboards and regression gates.
- **Minimal dependencies:** `pydantic` and `pyyaml`.

## Quickstart

```bash
git clone https://github.com/khimaja/voice-agent-evals && cd voice-agent-evals
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Score the 8 sample calls (6 English, 1 Hindi, 1 Telugu)
vae score examples/calls --rubric examples/rubrics/support.yaml \
    --rules examples/rules.yaml --judge mock --out out/

# A/B compare two prompt versions over the same scenarios
vae compare examples/ab/prompt_v1.jsonl examples/ab/prompt_v2.jsonl \
    --rules examples/rules.yaml --rubric examples/rubrics/support.yaml --judge mock --out out/

# Simulate scripted callers against the local echo agent (or --agent http://host/endpoint)
vae simulate examples/scenarios.yaml --overhead-ms 700 --out out/sim.jsonl
vae score out/sim.jsonl --rules examples/rules.yaml --out out/sim
```

Each command writes `report.md` and `report.json` (or `compare.md`/`compare.json`).

### Using a real judge model

Any OpenAI-compatible `/chat/completions` endpoint works:

```bash
# Self-hosted with vLLM
export VAE_JUDGE_BASE_URL=http://localhost:8000/v1
export VAE_JUDGE_MODEL=Qwen/Qwen2.5-7B-Instruct
export VAE_JUDGE_API_KEY=dummy            # falls back to OPENAI_API_KEY

vae score examples/calls --rubric examples/rubrics/support.yaml --judge openai --out out/
```

The `mock` judge hashes the prompt. Its scores are stable, so CI is reproducible, but
**they carry no information about quality**. Use it only to test the pipeline.

## Call format

One call per `.json` file, or one call per line in `.jsonl`. Times are in ms from call
start. For user turns, `text` is the ASR hypothesis and the optional `reference` is the
ground truth used for WER/CER.

```json
{
  "call_id": "en_booking_bargein",
  "language": "en",
  "scenario": "appointment_booking",
  "turns": [
    {"speaker": "agent", "text": "Doctor Rao has openings tomorrow at 9 AM, 11 AM, 2 PM and",
     "start_ms": 6200, "end_ms": 9100, "interrupted": true},
    {"speaker": "user", "text": "eleven works", "reference": "Eleven works.",
     "start_ms": 8700, "end_ms": 9900}
  ]
}
```

## Metric definitions

| Metric | Definition |
|---|---|
| Response latency | For each agent turn that directly follows a user turn: `agent.start_ms − user.end_ms`. Reported as p50/p90/p95/mean/max (linear-interpolated percentiles). |
| Agent cut-in | An agent turn that starts before the preceding user turn ends. It is counted separately and excluded from latency. |
| Barge-in | A user turn that starts while an agent turn is in progress. **Barge-in stop latency** = `agent.end_ms − user.start_ms`. It is *handled* if ≤ `--barge-in-ok-ms` (default 600). |
| Overlap ratio | Duration where user and agent speech overlap ÷ call span (from first speech start to last speech end). |
| Long silence | A gap with no speech from either side that is longer than `--long-silence-ms` (default 3000). |
| WER | `(S + D + I) / N` over words after normalisation (NFKC, casefold, punctuation/symbols removed, apostrophes dropped, ZWJ/ZWNJ removed). Pooled over turns, not averaged per turn. |
| CER | Same as WER, over Unicode code points with spaces removed. *CER (graphemes)* groups each combining mark with its base character, which is closer to how Indic text is perceived. |
| Task completion | A call is complete when every rule that applies to its scenario passes. A `negate: true` rule passes only if nothing matches. |
| Judge score | Sum of the criterion scores (for example /30), plus a weighted percentage `Σ wᵢ·sᵢ / (Σ wᵢ · max)`. |

## Architecture

```mermaid
flowchart LR
    subgraph Inputs
        R[Recorded calls<br/>JSON / JSONL]
        S[Scenarios YAML] --> SIM[Caller simulator] --> EP[AgentEndpoint<br/>echo / HTTP]
        EP --> SC[Simulated calls]
    end
    R --> L[Loader + pydantic model]
    SC --> L
    L --> T[Turn-taking<br/>latency, barge-in, overlap, silence]
    L --> W[STT quality<br/>WER / CER, Indic-aware]
    L --> O[Outcome rules<br/>regex / keyword slots]
    L --> J[LLM judge<br/>rubric + pairwise]
    J --> P{{Provider}}
    P --> OA[OpenAI-compatible<br/>OpenAI / vLLM / Ollama]
    P --> MK[Mock - offline, deterministic]
    T & W & O & J --> AGG[Pipeline aggregation]
    AGG --> MD[report.md]
    AGG --> JS[report.json]
    AGG --> AB[compare A vs B]
```

```
src/voice_agent_evals/
├── models.py      # Turn / Call + JSON/JSONL loader
├── timing.py      # turn-taking metrics
├── text.py        # normalisation, alignment, WER/CER
├── outcome.py     # task-completion rules
├── judge/         # rubric, providers (openai-compatible, mock), rubric + pairwise judges
├── simulator.py   # scripted caller, AgentEndpoint, EchoAgent, HTTPAgent
├── pipeline.py    # evaluate() and compare()
├── report.py      # Markdown rendering
└── cli.py         # `vae score | compare | simulate`
```

## Example output

Below is an excerpt of [`examples/report.md`](examples/report.md). It was produced by
running the first Quickstart command on the bundled **synthetic** calls. The numbers
describe that sample data and nothing else. The judge column comes from the mock provider.

| Metric | Value |
|---|---|
| Response latency p50 / p90 / p95 | 800 / 1,660 / 2,340 ms (n=23) |
| Barge-ins handled (agent stops ≤ 600 ms) | 1 / 3 |
| Barge-in stop latency p50 / max | 1,100 / 1,800 ms |
| Agent cut-ins (spoke before user finished) | 1 |
| Mean overlap ratio | 1.4% |
| Long silences (> 3000 ms) | 1 |
| WER / CER (all languages) | 7.2% / 3.4% |
| Task completion | 7 / 8 (87.5%) |

| Language | User turns | WER | CER | CER (graphemes) |
|---|---|---|---|---|
| en | 21 | 6.2% | 2.8% | 2.8% |
| hi | 4 | 5.9% | 1.5% | 2.2% |
| te | 4 | 16.7% | 9.5% | 10.5% |

The A/B report ([`examples/compare.md`](examples/compare.md)) compares the two synthetic
prompt versions. On these three scripted calls, v2 lowers p50 latency from 1,700 to 650 ms,
handles the barge-in, and raises task completion from 66.7% to 100%.

The test suite checks that `examples/report.md` regenerates byte-for-byte.

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -q
```

## Roadmap

- [ ] Audio-level timing: derive turn timestamps from stereo recordings with VAD (e.g. Silero) instead of trusting logs
- [ ] WebSocket `AgentEndpoint` adapter and LLM-driven (persona-based) simulated callers
- [ ] Number/date-aware normalisation for WER ("three pm" ≈ "3 PM"), plus Indic numerals and transliteration
- [ ] Judge calibration: agreement with human labels (Cohen's κ) and multi-sample voting
- [ ] Regression gates: `vae score --fail-if "latency_p95_ms>1500"` for CI
- [ ] HTML report with per-call timelines

## License

[MIT](LICENSE) © Himaja Kolavennu
