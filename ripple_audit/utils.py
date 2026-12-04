"""Shared configuration, provenance, and serialization helpers."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
from typing import Any, Iterable


def load_config(path: str | Path) -> dict[str, Any]:
    import yaml
    with Path(path).open() as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("configuration must be a mapping")
    return config


def resolve_path(config: dict[str, Any], key: str, *, required: bool = False) -> Path | None:
    env = os.environ.get(key)
    value = env or config.get("paths", {}).get(key.lower()) or config.get("paths", {}).get(key)
    if not value:
        if required:
            raise FileNotFoundError(f"{key} is required")
        return None
    path = Path(value).expanduser().resolve()
    if required and not path.exists():
        raise FileNotFoundError(f"{key} does not exist: {path}")
    return path


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: str | Path, rows: Iterable[dict[str, Any]], fields: list[str] | None = None) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    records = list(rows)
    names = fields or (list(records[0]) if records else [])
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names, extrasaction="ignore")
        if names:
            writer.writeheader(); writer.writerows(records)


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path); destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def stable_id(prefix: str, *parts: Any, length: int = 14) -> str:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:length]
    return f"{prefix}_{digest}"


def provenance(repo: Path, config: dict[str, Any], seed: int) -> dict[str, Any]:
    def git(*args: str) -> str:
        result = subprocess.run(["git", *args], cwd=repo, text=True, capture_output=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else "UNAVAILABLE"
    versions: dict[str, str] = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "pandas", "scipy", "skimage", "matplotlib", "xarray", "yaml"):
        try:
            module = __import__(name); versions[name] = str(getattr(module, "__version__", "unknown"))
        except Exception as exc:
            versions[name] = f"UNAVAILABLE:{type(exc).__name__}"
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "random_seed": seed,
        "versions": versions,
        "configuration": config,
    }


def initialize_output(root: Path) -> None:
    for relative in (
        "diagnostics", "catalogs", "matching", "tables", "review/blinded",
        "review/bookkeeping", "figures", "manuscript", "logs", "runs",
    ):
        (root / relative).mkdir(parents=True, exist_ok=True)
