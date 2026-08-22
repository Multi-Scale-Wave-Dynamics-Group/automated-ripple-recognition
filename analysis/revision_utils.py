#!/usr/bin/env python3
"""Shared utilities for the reproducible AMT revision workflow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "analysis" / "revision_config.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def resolve_path(value: str | Path | None) -> Path | None:
    if value in (None, "", "null"):
        return None
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def ensure_output_dirs() -> None:
    for relative in (
        "revision_outputs/metrics",
        "revision_outputs/figures",
        "revision_outputs/tables",
        "revision_outputs/source_data",
        "revision_outputs/logs",
        "revision_outputs/manuscript_snippets",
        "revision_outputs/diagnostics",
    ):
        (ROOT / relative).mkdir(parents=True, exist_ok=True)


def write_csv(frame: pd.DataFrame, relative: str) -> Path:
    path = ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def write_text(text: str, relative: str) -> Path:
    path = ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
    return path


def write_json(data: Any, relative: str) -> Path:
    path = ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def save_figure(fig: plt.Figure, stem: str | Path, config: dict[str, Any]) -> list[Path]:
    stem_path = ROOT / stem
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    options = config["figures"]
    written: list[Path] = []
    if options.get("save_pdf", True):
        path = stem_path.with_suffix(".pdf")
        fig.savefig(path, bbox_inches="tight")
        written.append(path)
    if options.get("save_png", True):
        path = stem_path.with_suffix(".png")
        fig.savefig(path, dpi=int(options.get("dpi", 600)), bbox_inches="tight")
        written.append(path)
    plt.close(fig)
    return written


def season_from_month(month: int, seasons: dict[str, list[int]]) -> str:
    for name, months in seasons.items():
        if int(month) in months:
            return name.capitalize()
    raise ValueError(f"month {month} is not assigned to a season")


def latex_table(frame: pd.DataFrame, caption: str, label: str, float_format: str = "%.3f") -> str:
    return frame.to_latex(index=False, escape=True, float_format=float_format, caption=caption, label=label)


def finite_pearson(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    from scipy.stats import pearsonr

    valid = pd.concat([x, y], axis=1).dropna()
    if len(valid) < 2 or valid.iloc[:, 0].nunique() < 2 or valid.iloc[:, 1].nunique() < 2:
        return np.nan, np.nan, len(valid)
    result = pearsonr(valid.iloc[:, 0].to_numpy(float), valid.iloc[:, 1].to_numpy(float))
    return float(result.statistic), float(result.pvalue), len(valid)
