# Contributing

Thanks for your interest! Bug reports, new metrics and judge providers are welcome.

1. Fork and create a branch: `git checkout -b feat/my-metric`
2. Set up: `python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"`
3. Make the change **with tests** (metrics must be deterministic and unit-tested).
4. Run `ruff check . && ruff format --check . && pytest -q`.
5. If your change affects report output, regenerate the samples:
   ```bash
   vae score examples/calls --rubric examples/rubrics/support.yaml --rules examples/rules.yaml --judge mock --out examples
   vae compare examples/ab/prompt_v1.jsonl examples/ab/prompt_v2.jsonl --rules examples/rules.yaml --rubric examples/rubrics/support.yaml --judge mock --out examples
   ```
6. Open a PR describing the motivation and how you tested it.

Please keep runtime dependencies minimal (currently `pydantic` and `pyyaml`) and never
commit real customer call data — use synthetic transcripts.
