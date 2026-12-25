"""Load TOML configs (stdlib tomllib, so the core needs no installs)."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load(name: str) -> dict:
    path = Path(name)
    if not path.is_absolute() and not path.exists():
        path = ROOT / "configs" / (name if name.endswith(".toml") else f"{name}.toml")
    with path.open("rb") as f:
        return tomllib.load(f)


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Tiny .env reader so we don't need python-dotenv. Never overrides real env vars."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
