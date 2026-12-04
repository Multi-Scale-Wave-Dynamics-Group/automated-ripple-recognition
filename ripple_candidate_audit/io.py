from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str] | None = None) -> None:
    values = list(rows)
    columns = fields or (list(values[0]) if values else [])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        if columns:
            writer.writeheader()
            writer.writerows(values)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_id(prefix: str, seed: int, value: str, length: int = 12) -> str:
    token = hashlib.sha256(f"{prefix}|{seed}|{value}".encode()).hexdigest()[:length].upper()
    return prefix + token


def git_state(repo: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(args, cwd=repo, check=False, text=True, capture_output=True).stdout.strip()
    status = run("git", "status", "--porcelain")
    return {
        "commit": run("git", "rev-parse", "HEAD"),
        "dirty": bool(status),
        "status_line_count": len(status.splitlines()) if status else 0,
        "status_sha256": hashlib.sha256(status.encode()).hexdigest(),
    }


def software_versions() -> dict[str, str]:
    result = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("numpy", "scipy", "matplotlib", "xarray", "netCDF4", "skimage"):
        try:
            module = __import__(name)
            result[name] = str(getattr(module, "__version__", "unknown"))
        except Exception as exc:
            result[name] = f"unavailable: {type(exc).__name__}"
    return result


def provenance(repo: Path, config: Path, checkpoint: Path, components: Path,
               manual: Path, seed: int) -> dict[str, Any]:
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_state(repo),
        "canonical_configuration": str(config.resolve()),
        "canonical_configuration_sha256": sha256(config),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256(checkpoint),
        "component_catalog": str(components.resolve()),
        "component_catalog_sha256": sha256(components),
        "manual_catalog": str(manual.resolve()),
        "manual_catalog_sha256": sha256(manual),
        "random_seed": seed,
        "software": software_versions(),
    }


def resolve(repo: Path, cli_value: str | None, env_name: str, fallback: str) -> Path:
    value = cli_value or os.environ.get(env_name) or fallback
    path = Path(value)
    return (path if path.is_absolute() else repo / path).resolve()


def initialize(root: Path) -> None:
    for name in (
        "audit", "diagnostics", "catalogs", "component_masks", "candidates/full_roi",
        "candidates/local_crop", "review/blinded_morphology", "review/bookkeeping",
        "figures", "supplement", "manuscript", "rebuttal", "results", "runs",
    ):
        (root / name).mkdir(parents=True, exist_ok=True)

