"""Deterministic observing-night/event grouped repeated splits."""

from __future__ import annotations

import collections
import hashlib
import random
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping

from .utils import RebuttalError, parse_timestamp


REQUIRED_INPUT_FIELDS = ("source_filename", "timestamp", "class_label")
SPLITS = ("train", "validation", "test")


def season_for_month(month: int, mapping: Mapping[str, Iterable[int]]) -> str:
    hits = [name for name, months in mapping.items() if month in {int(value) for value in months}]
    if len(hits) != 1:
        raise RebuttalError(f"month {month} must occur exactly once in season mapping; found {hits}")
    return hits[0]


def observing_night(timestamp: str, boundary_hour: int = 12) -> str:
    """Assign local timestamps before the boundary hour to the preceding date."""
    value = parse_timestamp(timestamp)
    if not 0 <= boundary_hour <= 23:
        raise ValueError("night boundary hour must be in [0, 23]")
    session_date = (value - timedelta(hours=boundary_hour)).date()
    return session_date.isoformat()


class _UnionFind:
    def __init__(self, values: Iterable[str]):
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def enrich_manifest(
    rows: Iterable[Mapping[str, Any]],
    seasons: Mapping[str, Iterable[int]],
    *,
    night_boundary_hour: int = 12,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for index, original in enumerate(rows):
        row = dict(original)
        missing = [field for field in REQUIRED_INPUT_FIELDS if row.get(field) in (None, "", "NA")]
        if missing:
            raise RebuttalError(f"manifest row {index} missing required fields: {', '.join(missing)}")
        timestamp = parse_timestamp(str(row["timestamp"]))
        row.setdefault("image_or_patch_id", f"sample_{index:08d}")
        row.setdefault("event_id", "NA")
        row.setdefault("source_catalog", "unknown")
        row.setdefault("quality_control_status", "valid")
        row["observing_night_id"] = row.get("observing_night_id") or observing_night(str(row["timestamp"]), night_boundary_hour)
        row["year"] = timestamp.year
        row["month"] = timestamp.month
        row["season"] = season_for_month(timestamp.month, seasons)
        if row.get("patch_hash") in (None, "", "NA"):
            path = Path(str(row["source_filename"]))
            if path.exists() and path.is_file():
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            else:
                # A stable identity digest is useful for manifests, but cannot
                # prove content uniqueness when the file is absent.
                digest = "IDENTITY:" + hashlib.sha256(
                    f"{row['source_filename']}|{row['timestamp']}|{row['image_or_patch_id']}".encode()
                ).hexdigest()
                row["quality_control_status"] = "unverified_hash" if row["quality_control_status"] == "valid" else row["quality_control_status"]
            row["patch_hash"] = digest
        output.append(row)
    return output


def _atomic_groups(rows: list[dict[str, Any]]) -> dict[str, list[int]]:
    nights = sorted({str(row["observing_night_id"]) for row in rows})
    uf = _UnionFind(nights)
    by_event: dict[str, set[str]] = collections.defaultdict(set)
    for row in rows:
        event = str(row.get("event_id", "NA"))
        if event not in {"", "NA", "None"}:
            by_event[event].add(str(row["observing_night_id"]))
    for event_nights in by_event.values():
        ordered = sorted(event_nights)
        for night in ordered[1:]:
            uf.union(ordered[0], night)
    groups: dict[str, list[int]] = collections.defaultdict(list)
    for index, row in enumerate(rows):
        groups[uf.find(str(row["observing_night_id"]))].append(index)
    return dict(groups)


def repeated_group_splits(
    rows: Iterable[Mapping[str, Any]],
    seasons: Mapping[str, Iterable[int]],
    *,
    repeats: int = 3,
    seed: int = 731,
    fractions: Mapping[str, float] | None = None,
    night_boundary_hour: int = 12,
) -> list[dict[str, Any]]:
    """Return repeated 70/15/15-like splits with atomic night/event groups.

    A deterministic greedy objective balances group count, sample count, and
    year/season/class strata. Event IDs union nights before assignment.
    """
    fractions = dict(fractions or {"train": 0.70, "validation": 0.15, "test": 0.15})
    if set(fractions) != set(SPLITS) or abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError("split fractions must define train/validation/test and sum to one")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    base = enrich_manifest(rows, seasons, night_boundary_hour=night_boundary_hour)
    groups = _atomic_groups(base)
    if len(groups) < 3:
        raise RebuttalError("at least three independent night/event groups are required")
    all_strata = collections.Counter((str(r["year"]), str(r["season"]), str(r["class_label"])) for r in base)
    result: list[dict[str, Any]] = []
    for repeat in range(repeats):
        rng = random.Random(seed + repeat)
        ordered = list(groups.items())
        rng.shuffle(ordered)
        ordered.sort(key=lambda item: len(item[1]), reverse=True)
        assigned: dict[str, str] = {}
        sample_counts = collections.Counter()
        group_counts = collections.Counter()
        stratum_counts: dict[str, collections.Counter] = {name: collections.Counter() for name in SPLITS}
        total_samples = len(base)
        total_groups = len(groups)
        group_targets = {name: int(fractions[name] * total_groups) for name in SPLITS}
        for name in sorted(SPLITS, key=lambda value: (-(fractions[value] * total_groups - group_targets[value]), SPLITS.index(value))):
            if sum(group_targets.values()) >= total_groups:
                break
            group_targets[name] += 1
        for position, (group_id, indices) in enumerate(ordered):
            group_strata = collections.Counter((str(base[i]["year"]), str(base[i]["season"]), str(base[i]["class_label"])) for i in indices)
            candidates = [name for name in SPLITS if group_counts[name] < group_targets[name]]
            scored = []
            for name in candidates:
                # Largest groups are processed first. Fill each split relative
                # to its own sample/stratum target while respecting the exact
                # group-count quota. This avoids sending every large group to
                # the 70% split simply because its absolute target is largest.
                sample_fill = (sample_counts[name] + len(indices)) / max(1.0, fractions[name] * total_samples)
                stratum_fill = sum(
                    (stratum_counts[name][key] + count) / max(1.0, fractions[name] * all_strata[key])
                    for key, count in group_strata.items()
                ) / max(1, len(group_strata))
                scored.append((sample_fill + 0.15 * stratum_fill, SPLITS.index(name), name))
            name = min(scored)[2]
            assigned[group_id] = name
            sample_counts[name] += len(indices)
            group_counts[name] += 1
            stratum_counts[name].update(group_strata)
        for index, row in enumerate(base):
            record = dict(row)
            root = next(group_id for group_id, indices in groups.items() if index in indices)
            record.update({"split": assigned[root], "repeat_number": repeat, "random_seed": seed + repeat})
            result.append(record)
    validate_splits(result)
    return result


def validate_splits(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    records = list(rows)
    errors: list[str] = []
    summary: dict[str, Any] = {"repeats": {}}
    for repeat in sorted({int(row["repeat_number"]) for row in records}):
        subset = [row for row in records if int(row["repeat_number"]) == repeat]
        for field in ("observing_night_id", "event_id", "patch_hash"):
            seen: dict[str, str] = {}
            for row in subset:
                value = str(row.get(field, "NA"))
                if field == "event_id" and value in {"NA", "", "None"}:
                    continue
                split = str(row["split"])
                if value in seen and seen[value] != split:
                    errors.append(f"repeat {repeat}: {field} {value} crosses {seen[value]}/{split}")
                seen[value] = split
        counts: dict[str, Any] = {}
        for split in SPLITS:
            part = [row for row in subset if row["split"] == split]
            counts[split] = {
                "samples": len(part),
                "nights": len({row["observing_night_id"] for row in part}),
                "class_counts": dict(collections.Counter(str(row["class_label"]) for row in part)),
                "year_counts": dict(collections.Counter(str(row["year"]) for row in part)),
                "season_counts": dict(collections.Counter(str(row["season"]) for row in part)),
            }
        summary["repeats"][str(repeat)] = counts
    summary["errors"] = errors
    if errors:
        raise RebuttalError("split leakage detected:\n" + "\n".join(errors[:20]))
    return summary
