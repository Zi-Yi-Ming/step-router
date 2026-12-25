"""Fixed replays and a small, inspectable routing policy. No network I/O."""

from dataclasses import dataclass

STEP, FLASH = "step-5", "step-3.7-flash"
ALIAS = {STEP: "stepthesis/step5", FLASH: "stepthesis/step37-flash"}
PATTERNS = {"A": "SSSS", "B": "FFFF", "C": "SSFS", "D": "SFSF"}
LABELS = {"A": "Step 5", "B": "Flash", "C": "Switch back", "D": "Alternate",
          "E": "Per-turn", "F": "Cache-aware", "G": "Cache-aware lookahead"}

# Deliberately exogenous. The two policies see exactly the same task labels.
# Each new turn replays a canonical transcript, never variable model output.
TRACE = (
    (0.90, "Consider a race between a retry and cancellation in the last handler."),
    (0.25, "Find the handler name referenced by the last fixture."),
    (0.22, "Find the test name for this regression."),
    (0.85, "Check whether the proposed change preserves idempotency."),
)

# Illustrative public API prices per million tokens, not Step Plan credits.
# https://platform.stepfun.com/docs/zh/guides/pricing/details
RATES = {STEP: (7.0, 0.70, 20.0), FLASH: (1.35, 0.27, 8.1)}


def price(model, prompt, hit, output):
    cold, warm, generated = RATES[model]
    return ((prompt - hit) * cold + hit * warm + output * generated) / 1_000_000


def cost_components(model, prompt, hit, output):
    """Return CNY cost components using the per-million-token rate table."""
    cold, warm, generated = RATES[model]
    cached_input = hit * warm / 1_000_000
    uncached_input = (prompt - hit) * cold / 1_000_000
    output_cost = output * generated / 1_000_000
    return {
        "cached_input": cached_input,
        "uncached_input": uncached_input,
        "output": output_cost,
        "total": cached_input + uncached_input + output_cost,
    }


@dataclass(frozen=True)
class Decision:
    model: str
    reason: str


def select_model(complexity, prompt, seen, expected_output=32):
    """Choose for a single turn using estimated reusable prefix lengths."""
    if not 0 <= complexity <= 1 or prompt < 1 or expected_output < 0:
        raise ValueError("expected complexity in [0,1], positive prompt and nonnegative output")
    if any(count < 0 or count > prompt for count in seen.values()):
        raise ValueError("cached tokens must be between 0 and prompt length")
    costs = {m: price(m, prompt, seen.get(m, 0), expected_output)
             for m in (STEP, FLASH)}
    if complexity >= 0.7:
        return Decision(STEP, "complexity"), costs
    best = min(costs, key=costs.get)
    return Decision(best, "warm-prefix" if best == STEP else "lower-cost"), costs


def choose(group, index, prompt, seen):
    """seen maps model to the size of its last prefix in this append-only run."""
    if group in PATTERNS:
        code = PATTERNS[group][index]
        return Decision(STEP if code == "S" else FLASH, "fixed")
    if group == "E":
        if TRACE[index][0] >= 0.7:
            return Decision(STEP, "complexity")
        return Decision(FLASH, "simple")
    if group != "F":
        raise ValueError("unknown policy")
    bounded = {m: min(prompt, length) for m, length in seen.items()}
    return select_model(TRACE[index][0], prompt, bounded)[0]


def fixture(tag, size_k):
    # Approximate size only. Tokenization is model-dependent.
    lines = []
    for n in range(size_k * 48):
        lines.append(f"def test_retry_{n:04d}():\n    assert handler_{n:04d}(retry=True) == 200\n")
    return [
        {"role": "system", "content": f"Run {tag}. This is a cache probe. "
         "For each check respond only with OK. Do not explain."},
        {"role": "user", "content": "Synthetic regression fixtures:\n" + "".join(lines)},
    ]


def transcript(base, index):
    messages = list(base)
    for turn in range(index + 1):
        if turn:
            messages.append({"role": "assistant", "content": "OK"})
        messages.append({"role": "user", "content": TRACE[turn][1] + " Reply only OK."})
    return messages


def summarize(rows):
    result = []
    for group in dict.fromkeys(r["group"] for r in rows):
        batch = [r for r in rows if r["group"] == group]
        good = [r for r in batch if r["ok"]]

        def total(key):
            values = [r[key] for r in good]
            if len(good) != len(batch) or any(v is None for v in values):
                return None
            return sum(values)

        prompt, cached = total("prompt"), total("cached")
        covered = sum(r["cached"] is not None for r in good)
        complete = bool(prompt) and cached is not None
        result.append({
            "group": group, "strategy": LABELS.get(group, group),
            "requests": len(batch), "ok": len(good), "observed": covered,
            "switches": sum(r["switched"] for r in batch),
            "prompt": prompt, "cached": cached,
            "uncached": prompt - cached if complete else None,
            "hit_rate": cached / prompt if complete else None,
            "output": total("output"), "public_cny": total("public_cny"),
        })
    return result
