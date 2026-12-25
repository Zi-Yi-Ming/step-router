# Phase 4C-1 reproducibility audit

- Date: 2026-12-25
- Scope: semantic-routing dataset, frozen policy, Kai model identity, evaluation code, native Router experiment, tests, report, dependencies, and portability.
- Method: direct file inspection plus read-only SHA-256/JSON/count checks. No Git, Docker, model, API, download, or test-suite execution was performed for this audit.
- Recorded source revision in run manifests: `5ac3c0ee9a7a944a1b90cca3f75df73d283b58e8` (not independently checked because Git was out of scope).

## Verdict

The dataset, split, schema, frozen policy, model artifact, Router template, and final aggregate quality counts are internally consistent. The final path used real Kai inference through `vllm-srun` and real vLLM Semantic Router containers with a local Mock Step Plan backend; it made zero real Step Plan calls.

The submission is **not a self-contained inference or performance reproduction package**. Version-controlled sanitized held-out decision evidence supports a lightweight aggregate routing recheck, but raw observations and model weights are intentionally excluded. A reader can recheck the reported routing counts without the original results, yet exact raw-observation recomputation still requires excluded files, and real forward passes or performance measurements require a full model/Router rerun.

Any delivery review should retain the limitations below. No known material reproducibility blocker remains within the documented boundary; focused tests, compilation, and repository-state checks remain release responsibilities.

## Verified provenance

| Item | Verified value |
|---|---|
| Dataset version | `semantic-routing-synthetic-v1` |
| Dataset schema | `1` |
| Dataset SHA-256 | `e8fb09100fe02f4b40266e1a0b8e6c520b361be44e15702ee96ce304379a87d7` |
| Schema SHA-256 | `7ca60b496a872a7cee0991489cf2d4002910e63e8fcbf86cd049d717b7da81e1` |
| Split | 40 development / 80 held-out test |
| Families | 60 total; 20 development / 40 test; exactly two cases per family; no cross-split family |
| Difficulty | 40 easy / 40 medium / 40 hard |
| Language | 43 zh / 48 en / 29 mixed |
| Policy revision | `phase-4c-1-v1.1` |
| Policy SHA-256 | `2f5f1518adfc2a9ab2025f896b74dc839525012dfb4f32a8ddb586b437f1162a` |
| Policy binding | Final `evaluation-v4/run.json` records the same revision and SHA-256 |
| Native Router template SHA-256 | `f740b0ada08a16fb764940b7efeecadb96d7f557647fb98f7cfeb897c19613ad` |
| Router image | `ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0` |
| Router image ID | `sha256:ec2ff450838e5caefbf97e1834319e12e740765f99296cda70a1f17b7fd07c28` |
| Model | `vllm-sr/Decision-2.0-Kai-0.6B` |
| Model revision | `cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764` |
| Model manifest SHA-256 | `ca7bf2cff1494a5bfc51f4271f52557da0f3ce3b6f0f6e7a2b4118cb4965e92e` |
| Model aggregate SHA-256 | `bb806f31a14d4532a1b5e00984442128f47f46cbbc68e57e7623327c81cfb983` |
| Model parameters / input limit | 597,103,104 / 8,192 tokens |
| Final inference runtime | `vllm-srun 0.2.0`, CPU, FP32, 8 threads, one sequence |
| Recorded evaluator host | Windows 11 build 22631, Python 3.12.10, PyYAML 6.0.3 |
| Recorded Docker Engine | 29.4.3 |

The model aggregate SHA-256 was recomputed from the manifest's normalized `identity.fingerprint_files` map and matched. The manifest file, backbone weight, and decision-head weight also matched their recorded SHA-256 values.

## Environment matrix

| Path | Required environment | Model/API/key needs | Status |
|---|---|---|---|
| Offline held-out aggregate recheck | Python 3.12; `tests/fixtures/semantic_routing/heldout_decisions.json`; `scripts/recheck_semantic_evaluation.py` | None | Reproducible from submitted files |
| Offline R0/R1 | Python 3.12; standard library; PyYAML for repository router validation | None | Reproducible from submitted files |
| Offline R0–R4 from saved observations | Python 3.12; supplied `decisions.jsonl` and R2 JSONL | None | Requires excluded raw observations |
| R2 native capture | Python 3.12, PyYAML, Docker Engine, pinned Router image, local Mock Step Plan | No real key; script injects `validation-only` | Re-runnable with Docker/image |
| Kai `srun` inference | Python 3.12, `psutil`, Docker, pinned image, verified local model directory | No real key | Re-runnable with model weights |
| Native semantic Router | R2 capture environment plus external `vllm-srun` on port 18100 | No real key | Re-runnable with model weights |
| Direct `decision2` inference | Model-package runtime dependencies, including Torch/Safetensors/Tokenizers/Transformers | No hosted key; model files required | Exploratory; not the final path |
| Real Step Plan paths | Hosted endpoint and credential | Real `STEP_PLAN_API_KEY` | Out of scope; zero calls in final run |

### Required versus exploratory dependencies

- `requirements.txt` declares the production dependency `PyYAML>=6.0,<7`; the recorded version was 6.0.3.
- `requirements-semantic-evaluation.txt` adds the experiment-only dependency `psutil>=7.0,<8`; the recorded version was 7.2.2. `scripts/run_kai_semantic_decisions.py --runtime srun` imports it through `hardware_metadata()`.
- Docker CLI/daemon and the pinned Router image are required for native capture and `srun`.
- `.venv-semantic/pyvenv.cfg` uses `include-system-site-packages = true`. Its application packages are `accelerate 1.16.0` and `peft 0.22.0` (plus pip); neither is required by the final `srun` HTTP path. Treat the environment as exploratory, not a locked runtime.
- `kai-run.json` records Torch `2.14.1+cpu`, Transformers `5.17.0`, Hugging Face Hub `1.33.0`, and `psutil 7.2.2`. These values are collected by importing packages in the **runner host**, not inside the Router/`vllm-srun` container.
- The model manifest's build-reference requirements (Python 3.12.13, Torch 2.12.0 ROCm build, Safetensors 0.8.0, Tokenizers 0.23.2, Transformers 5.17.0) are provenance for the artifact build, not evidence of the final container's installed versions.
- The immutable Router image ID is the strongest available pin for the actual container. Container-internal Python/Torch/Transformers versions were not independently recorded.

## Reproduction commands

Run from the repository root. Output directories for the full evaluator must not already exist. The first command is the lightweight aggregate recheck; the remaining commands document full experiment reproduction and require the stated tools and artifacts.

### 1. Lightweight offline aggregate recheck

```bash
python scripts/recheck_semantic_evaluation.py \
  --decisions tests/fixtures/semantic_routing/heldout_decisions.json
```

This rechecks the held-out aggregate routing metrics from the version-controlled decision evidence. It works without model weights, Docker, a real API, credentials, or the original `results/` directory. It does **not** rerun Kai, reproduce native inference, validate per-case preprocessing equivalence, or regenerate latency, throughput, cold-start, memory, or real-forward-pass measurements. Those require rerunning the corresponding experiments.

### 2. Base environment and focused checks

```bash
python -m pip install -r requirements-semantic-evaluation.txt
python -m unittest discover -s tests -p "test_semantic*.py" -v
python -m unittest discover -s tests -p "test_kai_semantic_decisions.py" -v
```

### 3. Deterministic offline baselines R0/R1

```bash
python scripts/evaluate_semantic_routing.py \
  --dataset tests/fixtures/semantic_routing/cases.json \
  --output-dir results/repro-r01 \
  --split test --strategies R0,R1 \
  --policy config/semantic-routing-policy.json \
  --seed 20261225 --run-id repro-r01
```

### 4. Native rule baseline R2

```bash
python scripts/capture_native_semantic_routing.py \
  --dataset tests/fixtures/semantic_routing/cases.json \
  --output-dir results/repro-r2 \
  --split test \
  --template config/router.yaml \
  --entrypoint step-router \
  --run-id repro-r2
```

The capture script starts the Mock Step Plan backend, injects dummy credentials, renders the template, starts an owned Router container, records provenance, and removes the container. It does not contact a real provider.

### 5. Start the pinned Kai runtime

Model weights are excluded from the submission. Place a verified copy of `vllm-sr/Decision-2.0-Kai-0.6B@cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764` at `models/Decision-2.0-Kai-0.6B-cd49ea3813fd/` and verify its manifest/model hashes before starting.

Bash:

```bash
docker run -d \
  --name step-router-kai-cd49ea3813fd \
  -p 127.0.0.1:18100:8100 \
  --mount type=bind,source="$(pwd)/models/Decision-2.0-Kai-0.6B-cd49ea3813fd",target=/model,readonly \
  --entrypoint vllm-srun \
  ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0 \
  serve /model --device cpu --threads 8 --host 0.0.0.0 --port 8100 \
  --offline --no-enable-shared-context --max-num-seqs 1 \
  --max-num-batched-tokens 65536 --dtype float32 \
  --forward-timeout-seconds 120
```

PowerShell:

```powershell
docker run -d `
  --name step-router-kai-cd49ea3813fd `
  -p 127.0.0.1:18100:8100 `
  --mount "type=bind,source=$($PWD.Path)/models/Decision-2.0-Kai-0.6B-cd49ea3813fd,target=/model,readonly" `
  --entrypoint vllm-srun `
  ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0 `
  serve /model --device cpu --threads 8 --host 0.0.0.0 --port 8100 `
  --offline --no-enable-shared-context --max-num-seqs 1 `
  --max-num-batched-tokens 65536 --dtype float32 `
  --forward-timeout-seconds 120
```

Verify the served identity before using the endpoint:

```bash
python -c "import json,urllib.request; d=json.load(urllib.request.urlopen('http://127.0.0.1:18100/v1/models')); c=d['data'][0]; assert c['model_sha256']=='bb806f31a14d4532a1b5e00984442128f47f46cbbc68e57e7623327c81cfb983'; assert c['ready'] is True; print(c['id'], c['model_sha256'])"
```

Also verify the local image ID before the run:

```bash
docker image inspect ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0 --format '{{.Id}}'
# Expected: sha256:ec2ff450838e5caefbf97e1834319e12e740765f99296cda70a1f17b7fd07c28
```

### 6. Kai decisions and technical repeats

```bash
python scripts/run_kai_semantic_decisions.py \
  --dataset tests/fixtures/semantic_routing/cases.json \
  --output-dir results/repro-kai \
  --split test --runtime srun \
  --base-url http://127.0.0.1:18100 \
  --runtime-container step-router-kai-cd49ea3813fd \
  --input-view current-user \
  --question-profile upstream-canonical \
  --threads 8 --warmup 3 --performance-repeats 3 \
  --run-id repro-kai
```

Do not pass `--model-load-ms` unless cold-start time was independently measured. The final value 31,700 ms was supplied by the operator and is not a deterministic benchmark.

### 7. Native semantic Router capture

```bash
python scripts/capture_native_semantic_routing.py \
  --dataset tests/fixtures/semantic_routing/cases.json \
  --output-dir results/repro-semantic-native \
  --split test \
  --template config/semantic-routing-evaluation.yaml \
  --entrypoint step-router-semantic \
  --run-id repro-semantic-native
```

The template attaches to `http://host.docker.internal:18100`; it does not start the Kai runtime. The capture script waits for Router deployment readiness but does not itself assert the endpoint's model SHA-256, so the preceding identity check is required.

### 8. Offline R0–R4 metrics from saved observations

```bash
python scripts/evaluate_semantic_routing.py \
  --dataset tests/fixtures/semantic_routing/cases.json \
  --output-dir results/repro-evaluation \
  --split test --strategies R0,R1,R2,R3,R4 \
  --decisions results/repro-kai/decisions.jsonl \
  --r2-results results/repro-r2/r2-native.jsonl \
  --hybrid-mode protect_only --confidence-threshold 0.5 \
  --policy config/semantic-routing-policy.json \
  --seed 20261225 --run-id repro-evaluation
```

To reproduce the exact saved numbers rather than a new run, substitute the excluded original observation files and verify their hashes:

- Kai decisions: `3714944ea85e9a83ae162b183c2b4f863c3c0cb96dec38cf52c8d75dc616a847`
- R2 test observations: `7f93de1f3c1ba42ab7c6f5a1f0be3ca8cf65fd0018db0e371cc9f5305642e700`

### 9. Paired family-cluster bootstrap

```bash
python scripts/bootstrap_semantic_metrics.py \
  --dataset tests/fixtures/semantic_routing/cases.json \
  --predictions results/repro-evaluation/predictions.jsonl \
  --output results/repro-evaluation/family-bootstrap.json \
  --split test --pairs R2:R3,R2:R4,R3:R4 \
  --resamples 5000 --seed 20261225
```

The corrected implementation preserves duplicate family draws with `Counter` weights. The regenerated `family-bootstrap.json` references `scripts/bootstrap_semantic_metrics.py` and its SHA-256, and `docs/semantic-routing-evaluation.md` now displays the matching intervals.

## Portability and hidden assumptions

- All source/config paths in this document are repository-relative; machine-specific absolute paths are excluded.
- Raw `results/**/router.runtime.yaml` files contain dynamic localhost ports and rendered mock endpoints. They are run evidence, not portable configs, and must not be submitted.
- `models/**/*.source.json` records an absolute Hugging Face cache path. Model directories and markers are excluded.
- `scripts/capture_native_semantic_routing.py` and the evaluator invoke `git rev-parse` internally to record provenance. The evaluator tolerates a missing Git executable and records `null`; the capture script has no missing-binary fallback and can fail during metadata finalization. This audit did not invoke Git.
- The capture scripts use temporary directories for rendered config/model-view staging but persist the needed runtime config and observations under the selected output directory. No temporary helper script is required for submission.
- `results/semantic-evaluation-20261225-final/family_bootstrap.py` is a legacy hard-coded helper and is excluded. It collapses duplicate cluster draws with `set(sampled_families)` and is superseded by `scripts/bootstrap_semantic_metrics.py`; do not use the legacy helper.
- The final `srun` decision records have `tokenizer_sha256: null`; tokenizer identity is indirectly pinned by the verified model manifest and aggregate model SHA-256.
- No real API key is required for the final mock-backed path. The capture script supplies the literal dummy value `validation-only`; `.env` is neither required nor included.
- Repository readers can run the lightweight aggregate recheck and reproduce R0/R1 without models. They cannot reproduce the original raw observations, per-case inference provenance, or performance from the submission alone because those observations and weights are excluded; R3/R4/native additionally require Kai weights for a fresh run.
