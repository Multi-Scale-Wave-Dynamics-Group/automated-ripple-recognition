"""Deterministic ablation-grid and validation-only operating-point helpers."""

from __future__ import annotations

from collections import defaultdict
from typing import Any,Iterable,Sequence


def run_grid(*, repeats: int, seed: int) -> list[dict[str,Any]]:
    return [{"split_repeat":repeat+1,"random_seed":seed+repeat,"normalization":normalization,"architecture":architecture,"run_id":f"repeat_{repeat+1:02d}_{normalization}_{architecture}_seed{seed+repeat}"}
            for repeat in range(repeats) for normalization in ("standard","mad") for architecture in ("baseline","se_cnn")]


def validate_pairing(rows: Iterable[dict[str,Any]]) -> None:
    grouped=defaultdict(set)
    for row in rows: grouped[(int(row["split_repeat"]),int(row["random_seed"]))].add((row["normalization"],row["architecture"]))
    expected={(n,a) for n in ("standard","mad") for a in ("baseline","se_cnn")}
    if not grouped or any(values!=expected for values in grouped.values()): raise ValueError("each repeat/seed must contain the complete paired 2 x 2 grid")


def select_validation_threshold(rows: Sequence[dict[str,Any]], thresholds: Sequence[float]) -> tuple[float,list[dict[str,float]]]:
    """Maximize binary F1 using validation rows only; deterministic high-threshold tie break."""
    if not rows or any(row.get("split")!="validation" for row in rows): raise ValueError("threshold selection accepts validation rows only")
    records=[]
    for threshold in thresholds:
        tp=sum(int(row["label"])==1 and float(row["model_score"])>=threshold for row in rows)
        fp=sum(int(row["label"])==0 and float(row["model_score"])>=threshold for row in rows)
        fn=sum(int(row["label"])==1 and float(row["model_score"])<threshold for row in rows)
        precision=tp/(tp+fp) if tp+fp else 0.0; recall=tp/(tp+fn) if tp+fn else 0.0; f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
        records.append({"threshold":float(threshold),"precision":precision,"recall":recall,"f1":f1})
    best=max(records,key=lambda row:(row["f1"],row["threshold"]))
    return best["threshold"],records


def factorial_contrasts(values: dict[tuple[str,str],float]) -> dict[str,float]:
    required={(n,a) for n in ("standard","mad") for a in ("baseline","se_cnn")}
    if set(values)!=required: raise ValueError("complete factorial cell values required")
    a=values[("standard","baseline")]; b=values[("mad","baseline")]; c=values[("standard","se_cnn")]; d=values[("mad","se_cnn")]
    return {"mad_effect_baseline":b-a,"mad_effect_se_cnn":d-c,"se_effect_standard":c-a,"se_effect_mad":d-b,"interaction":(d-c)-(b-a)}
