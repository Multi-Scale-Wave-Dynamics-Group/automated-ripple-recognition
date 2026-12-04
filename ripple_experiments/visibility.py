"""Case selection, blinded crossover randomization, forms, and packages."""

from __future__ import annotations

import hashlib
import json
import csv
from pathlib import Path
import random
from typing import Any,Iterable

from .preprocessing import normalize_mad, normalize_standard


RESPONSE_FIELDS=["blind_id","reviewer_id","session_id","session_date","ripple_like_present","confidence","band_visibility","at_least_two_coherent_bands","temporal_coherence","artifact_suspected","comments"]


def select_cases(pool: Iterable[dict[str,Any]], *, positive_count: int, negative_count: int,
                 seed: int) -> list[dict[str,Any]]:
    """Deterministic stratum-round-robin selection without model scores."""
    rows=[dict(row) for row in pool if str(row.get("image_availability","available"))=="available"]
    if any("model_score" in row for row in rows):
        # Scores may exist in a private source manifest but are deliberately
        # removed and never enter the selection key.
        for row in rows: row.pop("model_score",None)
    rng=random.Random(seed); selected=[]
    for label,target in (("positive",positive_count),("negative",negative_count)):
        candidates=[row for row in rows if row.get("reference_class")==label]
        groups={}
        for row in candidates: groups.setdefault(str(row.get("selection_stratum","unstratified")),[]).append(row)
        for values in groups.values(): rng.shuffle(values)
        keys=sorted(groups); rng.shuffle(keys)
        while len([row for row in selected if row["reference_class"]==label])<target and any(groups.values()):
            for key in keys:
                if groups[key] and len([row for row in selected if row["reference_class"]==label])<target:
                    selected.append(groups[key].pop())
        if len([row for row in selected if row["reference_class"]==label])<target:
            raise ValueError(f"insufficient {label} cases for requested target {target}")
    return sorted(selected,key=lambda row:row["case_id"])


def crossover_schedule(cases: Iterable[dict[str,Any]], *, reviewers=("A","B"), seed: int=731) -> list[dict[str,Any]]:
    """Balance session-1 conditions within class; session 2 is opposite."""
    cases=sorted((dict(row) for row in cases),key=lambda row:row["case_id"]); output=[]
    for reviewer_index,reviewer in enumerate(reviewers):
        rng=random.Random(seed+reviewer_index*1009)
        first={}
        for reference_class in sorted({row["reference_class"] for row in cases}):
            subset=[row for row in cases if row["reference_class"]==reference_class]; rng.shuffle(subset)
            for index,row in enumerate(subset): first[row["case_id"]]="C" if index%2==0 else "M"
        for session in (1,2):
            session_rows=[]
            for row in cases:
                condition=first[row["case_id"]] if session==1 else ("M" if first[row["case_id"]]=="C" else "C")
                token=f"{seed}|{reviewer}|{session}|{row['case_id']}|{condition}"
                blind_id="V"+hashlib.sha256(token.encode()).hexdigest()[:10].upper()
                session_rows.append({"reviewer":reviewer,"session":session,"blind_id":blind_id,"case_id":row["case_id"],"normalization_condition":condition,"reference_class":row["reference_class"]})
            rng.shuffle(session_rows)
            for order,item in enumerate(session_rows,1): item["presentation_order"]=order; output.append(item)
    return output


def validate_schedule(schedule: Iterable[dict[str,Any]]) -> None:
    rows=list(schedule); by_pair={}
    for row in rows:
        key=(row["reviewer"],row["case_id"]); by_pair.setdefault(key,[]).append(row)
    for key,items in by_pair.items():
        if len(items)!=2 or {int(row["session"]) for row in items}!={1,2} or {row["normalization_condition"] for row in items}!={"C","M"}:
            raise ValueError(f"incomplete/opposite-condition crossover for {key}")
        if len({row["blind_id"] for row in items})!=2: raise ValueError(f"blind IDs repeat for {key}")
    for reviewer in {row["reviewer"] for row in rows}:
        session1=[row for row in rows if row["reviewer"]==reviewer and int(row["session"])==1]
        for reference in {row["reference_class"] for row in session1}:
            subset=[row for row in session1 if row["reference_class"]==reference]
            counts=[sum(row["normalization_condition"]==condition for row in subset) for condition in ("C","M")]
            if abs(counts[0]-counts[1])>1: raise ValueError("session-1 conditions are unbalanced within reference class")


def write_schedule_and_forms(schedule: list[dict[str,Any]], output: Path) -> None:
    from ripple_rebuttal.utils import write_csv
    validate_schedule(schedule)
    private=output/"human_visibility/private/randomization_key.csv"; write_csv(private,schedule)
    for reviewer in sorted({row["reviewer"] for row in schedule}):
        for session in (1,2):
            rows=sorted((row for row in schedule if row["reviewer"]==reviewer and int(row["session"])==session),key=lambda row:int(row["presentation_order"]))
            destination=output/f"human_visibility/reviewer_{reviewer}_session{session}_form.csv"; destination.parent.mkdir(parents=True,exist_ok=True)
            with destination.open("w",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=RESPONSE_FIELDS); writer.writeheader()
                for row in rows: writer.writerow({"blind_id":row["blind_id"],"reviewer_id":reviewer,"session_id":session})


def _crop(array,x,y,size):
    import numpy as np
    half=size//2; x=int(round(float(x))); y=int(round(float(y)))
    result=np.full((size,size),np.nan,float); x0=x-half; y0=y-half; x1=x0+size; y1=y0+size
    sx0=max(0,x0); sy0=max(0,y0); sx1=min(array.shape[1],x1); sy1=min(array.shape[0],y1)
    result[sy0-y0:sy1-y0,sx0-x0:sx1-x0]=array[sy0:sy1,sx0:sx1]
    return result


def render_packages(cases: list[dict[str,Any]], schedule: list[dict[str,Any]], output: Path,
                    *, standard_k: float, crop_size: int=121, epsilon: float=1e-6) -> int:
    """Render identical crops/sequences with only normalization changed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    lookup={row["case_id"]:row for row in cases}; completed=0
    for item in schedule:
        case=lookup[item["case_id"]]
        differences=[np.load(path) for path in json.loads(case["difference_frame_paths"])]
        contexts=[np.load(path) for path in json.loads(case["context_frame_paths"])] if case.get("context_frame_paths") else []
        normalized=[(normalize_mad(frame,epsilon=epsilon)[0] if item["normalization_condition"]=="M" else normalize_standard(frame,k=standard_k,epsilon=epsilon)[0]) for frame in differences]
        columns=len(normalized); rows=2 if contexts else 1
        fig,axes=plt.subplots(rows,columns,figsize=(2.2*columns,2.2*rows),squeeze=False,constrained_layout=True)
        for index,image in enumerate(normalized):
            if contexts:
                context=_crop(contexts[index],case["crop_x"],case["crop_y"],crop_size); lo,hi=np.nanpercentile(context,[1,99])
                axes[0,index].imshow(context,cmap="gray",origin="upper",vmin=lo,vmax=hi,interpolation="nearest")
            axes[rows-1,index].imshow(_crop(image,case["crop_x"],case["crop_y"],crop_size),cmap="gray",origin="upper",vmin=0,vmax=1,interpolation="nearest")
            axes[0,index].set_title(f"Δt={(index-(columns//2))*2:+d} min")
            for axis in axes[:,index]: axis.set_xticks([]); axis.set_yticks([])
        fig.suptitle(item["blind_id"])
        destination=output/f"human_visibility/reviewer_{item['reviewer']}/session_{item['session']}/{item['blind_id']}.png"
        destination.parent.mkdir(parents=True,exist_ok=True); fig.savefig(destination,dpi=120); plt.close(fig); completed+=1
    return completed
