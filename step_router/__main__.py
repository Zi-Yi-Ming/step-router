"""Run from the checkout with python -m step_router."""

import argparse
import json
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from . import __version__


def simulate(model, prompt, seen):
    # Ideal retention and independent models. No invented timings.
    return dict(ok=True, prompt=prompt, cached=seen.get(model, 0), output=32,
                reasoning=None, ttft_ms=None, elapsed_ms=None,
                first_reasoning_ms=None, first_content_ms=None)


def run_group(endpoint, group, fixed, run_id, size_k, keys):
    from .experiment import TRACE, Decision, choose, fixture, price, transcript
    tag = f"{run_id}-{group}"
    base = fixture(tag, size_k) if not fixed else None
    previous = last_end = None
    estimate = size_k * 1024
    seen = {}
    for i in range(1 if fixed else len(TRACE)):
        if fixed:
            decision = Decision(fixed, "smoke")
            messages = [{"role": "user", "content": f"Probe {tag}. Reply only OK."}]
        else:
            decision = choose(group, i, estimate, seen)
            messages = transcript(base, i)
        model = decision.model
        now = perf_counter()
        gap = round((now - last_end) * 1000, 2) if last_end is not None else None
        if endpoint == "simulation":
            data = simulate(model, estimate, seen)
            gap = None
        else:
            from . import client
            data = client.call(endpoint, model, messages, tag, keys[endpoint])
        last_end = perf_counter()
        prompt, cached, output = (data[k] for k in ("prompt", "cached", "output"))
        public_cny = None
        if data["ok"] and None not in (prompt, cached, output):
            public_cny = price(model, prompt, cached, output)
        yield dict(data, group=group, mode=endpoint, turn=i + 1, model=model,
                   switched=previous is not None and model != previous,
                   reason=decision.reason, gap_ms=gap, public_cny=public_cny,
                   predicted_cached=None if fixed else seen.get(model, 0),
                   uncached=None if cached is None else prompt - cached)
        if not data["ok"]:
            return
        # Only a prefix-length proxy. Never replace an unobserved hit with it.
        seen[model] = prompt if prompt is not None else estimate
        estimate = seen[model] + 32
        previous = model


def decide(argv):
    parser = argparse.ArgumentParser(prog="python -m step_router decide")
    parser.add_argument("--prompt", type=int, required=True)
    parser.add_argument("--complexity", type=float, required=True)
    parser.add_argument("--step-cached", type=int, default=0)
    parser.add_argument("--flash-cached", type=int, default=0)
    parser.add_argument("--output", type=int, default=32)
    args = parser.parse_args(argv)
    from .experiment import FLASH, STEP, select_model
    try:
        decision, costs = select_model(args.complexity, args.prompt, {
            STEP: args.step_cached, FLASH: args.flash_cached}, args.output)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps({"model": decision.model, "reason": decision.reason,
                      "estimated_public_cny": costs}, indent=2))
    return 0


def import_report(argv):
    parser = argparse.ArgumentParser(prog="python -m step_router report")
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    from .importer import load_rows
    from .report import write_report
    from .experiment import summarize
    try:
        rows, skipped = load_rows(args.input)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if skipped:
        print(f"PENDING | {skipped} skipped records | no measurements, no API calls")
        return 0
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(5)
    folder = args.out / ("import-" + run_id)
    folder.mkdir(parents=True, exist_ok=False)
    meta = dict(version=__version__, run_id=run_id, command="report",
                target="import", planned=len(rows), size_k=None)
    write_report(folder, meta, rows, summarize(rows))
    print(folder / "report.html")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    return _dispatch(argv)


def _dispatch(argv):
    if argv[:1] == ["router"]:
        from . import router
        return router.main(argv[1:])
    if argv[:1] == ["code"]:
        from . import launcher
        return launcher.main(argv[1:])
    if argv[:1] == ["verify"]:
        from . import verify
        return verify.main(argv[1:])
    if argv[:1] == ["cache"]:
        from . import cache
        return cache.main(argv[1:])
    if argv[:1] == ["report"]:
        return import_report(argv[1:])
    if argv[:1] == ["decide"]:
        return decide(argv[1:])
    return _run_lab(argv)


def _run_lab(argv):
    parser = argparse.ArgumentParser(description="Step Router | cache-aware routing lab",
                                     epilog="More commands: code --help (Step Code launcher), "
                                            "decide --help (single turn), report --help (JSONL import)")
    parser.add_argument("cmd", choices=["demo", "smoke", "probe"])
    parser.add_argument("--size-k", type=int, choices=[1, 8, 16, 32, 64], default=8)
    parser.add_argument("--target", choices=["direct", "router", "both"])
    parser.add_argument("--policies", action="store_true", help="add E and F to the probe")
    parser.add_argument("--live", action="store_true", help="send real streaming requests")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    if args.cmd == "demo" and (args.live or args.target):
        parser.error("demo is offline; omit --live and --target")
    if args.cmd == "probe" and args.target == "both":
        parser.error("probe one endpoint at a time")
    if args.cmd != "probe" and args.policies:
        parser.error("--policies is only used with probe")

    from .experiment import FLASH, STEP, TRACE, summarize

    def plan(cmd, target, policies):
        if cmd == "smoke":
            targets = ["direct", "router"] if target == "both" else [target]
            for endpoint in targets:
                for model in (STEP, FLASH):
                    yield endpoint, endpoint + "-" + model, model
        else:
            for group in ("ABCDEF" if policies or cmd == "demo" else "ABCD"):
                yield target, group, None

    target = args.target or {"demo": "simulation", "smoke": "both", "probe": "direct"}[args.cmd]
    jobs = list(plan(args.cmd, target, args.policies))
    limit = sum(1 if model else len(TRACE) for _, _, model in jobs)
    if args.cmd != "demo" and not args.live:
        print(f"DRY RUN | {target} | {limit} planned requests | 0 sent")
        print("Groups:", ", ".join(group for _, group, _ in jobs))
        print("Use --live to run. No automatic retries or endpoint fallback.")
        return 0
    from .report import write_report
    keys = {}
    if args.live:
        from . import client
        try:
            keys = client.credentials({ep for ep, _, _ in jobs})
        except (ValueError, EOFError, OSError) as exc:
            print("Credential unavailable. Check .env or process variables.",
                  type(exc).__name__, file=sys.stderr)
            return 2
    if args.cmd == "probe" and args.live:
        from . import cache
        probe_env = client.load_project_env(Path.cwd())
        if target == "direct":
            probe_env["STEP_PLAN_API_KEY"] = keys["direct"]
        else:
            probe_env["STEP_ROUTER_API_KEY"] = keys["router"]
        result = cache.run_experiment(
            probe_env, args.out,
            context_tokens=args.size_k * 1024, repeats=1, policies=args.policies,
            stream=True, target=target,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if result["status"] == "skipped_missing_env":
            return 2
        return 1 if result["status"] == "failed" else 0
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}-{secrets.token_hex(5)}"
    folder = args.out / f"{args.cmd}-{run_id}"
    folder.mkdir(parents=True, exist_ok=False)
    meta = dict(version=__version__, run_id=run_id, command=args.cmd, target=target,
                planned=limit, size_k=args.size_k if args.cmd != "smoke" else None)
    (folder / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    rows = []
    print(f"{target.upper()} | {limit} planned | {folder}")
    with (folder / "turns.jsonl").open("x", encoding="utf-8") as stream:
        for job in jobs:
            for row in run_group(*job, run_id, args.size_k, keys):
                rows.append(row)
                print(json.dumps(row), file=stream, flush=True)
                if not row["ok"]:
                    print("Stopped:", row["group"], row["error"], file=sys.stderr)
                    break
            if not rows[-1]["ok"]:
                break
    summary = summarize(rows)
    write_report(folder, meta, rows, summary)
    for item in summary:
        hit = item["hit_rate"]
        label = "n/a" if hit is None else f"{hit:.1%}"
        print(f'{item["group"]:22} {item["ok"]}/{item["requests"]} ok | '
              f'{item["switches"]} switches | hit {label}')
    print(folder / "report.html")
    return 0 if len(rows) == limit and all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
