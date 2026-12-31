#!/usr/bin/env python3
"""Run the ``sr`` Step Router launcher from a checkout without PYTHONPATH.

The Step Router package is loaded from this repository, not from the caller's
working directory, so a project cannot shadow the launcher with a local
``step_router`` module.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    cwd = Path.cwd().resolve()
    cleaned = []
    for entry in sys.path:
        if entry in ("", "."):
            continue
        try:
            if Path(entry).resolve() == cwd:
                continue
        except OSError:
            pass
        cleaned.append(entry)
    sys.path[:] = [str(ROOT)] + cleaned
    from step_router.launcher import main as launcher_main

    return launcher_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
