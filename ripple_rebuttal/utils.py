"""Shared provenance, configuration, CSV, and resumability helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ENV_PATHS = (
    "REPO_ROOT",
    "RAW_IMAGE_ROOT",
    "PATCH_DATA_ROOT",
    "MANUAL_CATALOG_PATH",
    "ANNOTATION_PATH",
    "OUTPUT_ROOT",
    "AUDIT_LABEL_PATH",
)


class RebuttalError(RuntimeError):
    """An explicit, user-actionable experiment error."""


def repo_root() -> Path:
    return Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parents[1])).resolve()


def resolve_path(value: str | os.PathLike[str] | None, *, required: bool = False) -> Path | None:
    if value in (None, "", "null"):
        if required:
            raise RebuttalError("required path is unset")
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = repo_root() / path
    return path.resolve()


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load JSON or YAML, with JSON requiring no third-party dependency."""
    source = resolve_path(path, required=True)
    assert source is not None
    text = source.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RebuttalError(
                f"{source} is not JSON-compatible YAML and PyYAML is unavailable"
            ) from exc
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise RebuttalError(f"configuration must be a mapping: {source}")
    data["_config_path"] = str(source)
    return data


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(config: Mapping[str, Any], length: int = 12) -> str:
    clean = {k: v for k, v in config.items() if not k.startswith("_")}
    return hashlib.sha256(canonical_json(clean).encode()).hexdigest()[:length]


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        stream.write(text)
        temporary = Path(stream.name)
    temporary.replace(path)


def write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]], fields: Sequence[str] | None = None) -> None:
    records = list(rows)
    if fields is None:
        fields = list(records[0]) if records else []
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", newline="", encoding="utf-8", dir=path.parent, delete=False) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in records:
            writer.writerow({field: na(row.get(field)) for field in fields})
        temporary = Path(stream.name)
    temporary.replace(path)


def na(value: Any) -> Any:
    if value is None or value == "":
        return "NA"
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return "NA"
    return value


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def git_provenance(root: Path | None = None) -> dict[str, Any]:
    root = root or repo_root()
    def run(*args: str) -> str:
        try:
            return subprocess.check_output(args, cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return "UNKNOWN"
    commit = run("git", "rev-parse", "HEAD")
    status = run("git", "status", "--porcelain")
    return {"git_commit": commit, "git_dirty": status not in ("", "UNKNOWN")}


def package_versions() -> dict[str, str]:
    packages: dict[str, str] = {}
    for name in ("numpy", "pandas", "torch", "torchvision", "sklearn", "scipy", "xarray", "matplotlib"):
        try:
            module = __import__(name)
            packages[name] = str(getattr(module, "__version__", "UNKNOWN"))
        except Exception:
            packages[name] = "NOT_INSTALLED"
    if packages["torch"] != "NOT_INSTALLED":
        import torch  # type: ignore
        packages["cuda"] = str(getattr(torch.version, "cuda", None) or "NONE")
        packages["cudnn"] = str(torch.backends.cudnn.version() or "NONE")
    else:
        packages.update({"cuda": "UNAVAILABLE", "cudnn": "UNAVAILABLE"})
    packages.update({"python": sys.version.split()[0], "platform": platform.platform()})
    return packages


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    try:
        import numpy as np  # type: ignore
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch  # type: ignore
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def run_directory(output_root: Path, stage: str, config: Mapping[str, Any], *, create: bool = True) -> Path:
    run_id = f"{stage}-{config_hash(config)}"
    path = output_root / "runs" / run_id
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def status_record(
    run_dir: Path,
    stage: str,
    status: str,
    *,
    reason: str | None = None,
    config: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if status not in {"COMPLETED", "NOT_RUN", "FAILED", "DRY_RUN", "SKIPPED_RESUME"}:
        raise ValueError(f"invalid stage status: {status}")
    record: dict[str, Any] = {
        "stage": stage,
        "status": status,
        "reason": reason or "",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **git_provenance(),
        "versions": package_versions(),
    }
    if config is not None:
        record["config_hash"] = config_hash(config)
        record["config"] = {k: v for k, v in config.items() if not k.startswith("_")}
    if extra:
        record.update(extra)
    write_json(run_dir / "status.json", record)
    return record


def completed(run_dir: Path) -> bool:
    path = run_dir / "status.json"
    if not path.exists():
        return False
    try:
        return json.loads(path.read_text())["status"] == "COMPLETED"
    except (KeyError, json.JSONDecodeError):
        return False


def environment_paths(overrides: Mapping[str, str | None] | None = None) -> dict[str, Path | None]:
    values = dict(overrides or {})
    result: dict[str, Path | None] = {}
    for name in ENV_PATHS:
        raw = values.get(name) or os.environ.get(name)
        if name == "REPO_ROOT" and not raw:
            raw = str(repo_root())
        if name == "OUTPUT_ROOT" and not raw:
            raw = "outputs"
        result[name] = resolve_path(raw)
    return result


def parse_timestamp(value: str) -> datetime:
    text = value.strip().replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(text)
    except ValueError as exc:
        raise RebuttalError(f"malformed timestamp: {value!r}") from exc

