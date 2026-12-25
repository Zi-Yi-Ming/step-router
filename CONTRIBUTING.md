# Contributing to Step Router

Bug reports and experiment ideas are welcome in English or Chinese. Use a small synthetic example that another person can run without an account.

## Local checks

Use Python 3.12 from the repository root. Install the declared dependency for structured router-config validation. The HTTP tests use a local loopback server.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m step_router demo
python -m step_router probe --target direct --size-k 8
```

The last command prints a 16-request plan and sends zero requests.

## Changes

1. Start a focused branch from the latest `main`. Describe the behavior you want to change.
2. Include a regression test for a bug, or a baseline and reproducible trace for a policy change.
3. Open a pull request. List the checks you ran and distinguish offline, mock and live results.

Use synthetic fixtures. Keep credentials, raw prompts, model responses, private traces and generated reports out of the repository and issue tracker. If a credential has been exposed, revoke it at the issuer before discussing the incident.

## Experiment reports

Record the commit, route, model IDs, context target, number of repeats and outcome of each run. Report missing telemetry as unknown. Compare total cached input with total prompt input over the same observations. Include output tokens and a task-quality check before claiming that an approach saves money.
