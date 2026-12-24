from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Mapping

_ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]*$")


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError("invalid .env line")
        name, value = line.split("=", 1)
        name = name.strip()
        if not _ENV_NAME.fullmatch(name):
            raise ValueError("invalid .env variable name")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        else:
            value = re.sub(r"\s+#.*$", "", value).rstrip()
        values[name] = value
    return values


def load_project_env(root: Path, process_env: Mapping[str, str] | None = None) -> dict[str, str]:
    merged = parse_env_file(root / ".env")
    merged.update(os.environ if process_env is None else process_env)
    return merged
