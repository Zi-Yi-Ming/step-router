"""Read selected fields from an existing StepThesis JSONL file without API calls."""

import json
from collections import defaultdict

from .client import count, usage_fields
from .experiment import ALIAS, STEP, FLASH, PATTERNS


def pick(*values):
    return next((v for v in values if v is not None), None)


def timing(value):
    if type(value) in (int, float) and 0 <= value < float("inf"):
        return value
    return None


def load_rows(path):
    """Keep incomplete or unknown records out of aggregate metrics."""
    models = {STEP: STEP, FLASH: FLASH, "step5": STEP, "step37-flash": FLASH,
              **{alias: key for key, alias in ALIAS.items()}}
    rows, skipped = [], 0
    lengths = defaultdict(int)
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            state = str(obj.get("status", "")).lower()
            mode = str(obj.get("mode", "")).lower()
            if state.startswith(("skipped", "pending", "not_run")):
                skipped += 1
                continue
            if (mode in {"mock", "simulation", "dry-run", "dry_run"} or
                    obj.get("mock") or obj.get("dry_run") or "mock" in state):
                raise ValueError("mock")
            if obj.get("observed") is False or obj.get("data_source") == "mock":
                raise ValueError("mock")
            group = str(pick(obj.get("group"), obj.get("group_id"))).upper()
            if group not in PATTERNS:
                raise ValueError("group")
            model = models[pick(obj.get("model"), obj.get("model_id"), obj.get("requested_model"))]
            turn = lengths[group] % 4
            expected = STEP if PATTERNS[group][turn] == "S" else FLASH
            if model != expected or obj.get("turn", turn + 1) != turn + 1:
                raise ValueError("order")
            if (obj.get("ok") is False or obj.get("success") is False or obj.get("error")
                    or state not in {"", "ok", "success", "passed", "completed", "200"}):
                raise ValueError("status")
            usage = obj.get("usage") or {}
            fields = usage_fields(usage)
            prompt = count(pick(obj.get("prompt_tokens"), obj.get("prompt"), fields["prompt"]))
            cached = count(pick(obj.get("cached_tokens"), obj.get("cached"),
                                usage.get("cached_tokens"), fields["cached"]))
            if not prompt or (cached is not None and cached > prompt):
                raise ValueError("tokens")
            output = count(pick(obj.get("completion_tokens"), obj.get("output"), fields["output"]))
            row = dict(group=group, mode="import", turn=turn + 1, model=model, ok=True,
                       reason="import", prompt=prompt, cached=cached, output=output,
                       switched=bool(turn and PATTERNS[group][turn] != PATTERNS[group][turn-1]),
                       first_reasoning_ms=timing(obj.get("first_reasoning_ms")),
                       first_content_ms=timing(pick(obj.get("first_content_ms"), obj.get("ttft_ms"))),
                       elapsed_ms=timing(pick(obj.get("total_latency_ms"), obj.get("latency_ms"), obj.get("elapsed_ms"))),
                       reasoning=count(pick(obj.get("reasoning_tokens"), fields["reasoning"])),
                       public_cny=None)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"Line {line_no}: unsupported or inconsistent record. "
                             "Check group, model, status, usage and turn order.") from exc
        rows.append(row)
        lengths[group] += 1
    if skipped and rows:
        raise ValueError("Mixed pending and completed rows. Import one completed run at a time.")
    if not skipped and not rows:
        raise ValueError("Empty input file.")
    if any(n % 4 for n in lengths.values()):
        raise ValueError("Incomplete four-turn sequence. No metrics published.")
    return rows, skipped
