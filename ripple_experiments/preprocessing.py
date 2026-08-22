"""Locked, mask-aware differencing and normalization primitives."""

from __future__ import annotations

from datetime import datetime
import math
from typing import Any, Iterable, Sequence

import numpy as np


def parse_time(value: Any) -> datetime:
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def pair_adjacent_frames(rows: Iterable[dict[str, Any]], *, expected_delta_minutes: float,
                         tolerance_seconds: float) -> list[dict[str, Any]]:
    """Pair consecutive same-night frames and explicitly record gap failures."""
    ordered=sorted((dict(row) for row in rows),key=lambda row:(str(row["observing_night"]),parse_time(row["timestamp"])))
    result=[]
    for previous,current in zip(ordered,ordered[1:]):
        if previous["observing_night"]!=current["observing_night"]: continue
        seconds=(parse_time(current["timestamp"])-parse_time(previous["timestamp"])).total_seconds()
        target=expected_delta_minutes*60
        result.append({"previous_frame_id":previous["frame_id"],"current_frame_id":current["frame_id"],
                       "previous_timestamp":previous["timestamp"],"current_timestamp":current["timestamp"],
                       "delta_seconds":seconds,"usable":abs(seconds-target)<=tolerance_seconds,
                       "reason":"" if abs(seconds-target)<=tolerance_seconds else "timestamp_gap_outside_tolerance"})
    return result


def signed_time_difference(previous: np.ndarray, current: np.ndarray,
                           valid_mask: np.ndarray | None = None) -> tuple[np.ndarray,np.ndarray]:
    """Return ``current - previous`` and the joint finite validity mask."""
    old,new=np.asarray(previous,float),np.asarray(current,float)
    if old.shape!=new.shape: raise ValueError("difference frames must have identical shapes")
    valid=np.isfinite(old)&np.isfinite(new)
    if valid_mask is not None:
        supplied=np.asarray(valid_mask,bool)
        if supplied.shape!=old.shape: raise ValueError("valid mask shape does not match frames")
        valid &= supplied
    difference=np.full(old.shape,np.nan,float); difference[valid]=new[valid]-old[valid]
    return difference,valid


def _values(image: np.ndarray, valid_mask: np.ndarray | None) -> tuple[np.ndarray,np.ndarray]:
    array=np.asarray(image,float); valid=np.isfinite(array)
    if valid_mask is not None:
        mask=np.asarray(valid_mask,bool)
        if mask.shape!=array.shape: raise ValueError("valid mask shape does not match image")
        valid &= mask
    values=array[valid]
    if not values.size: raise ValueError("image has no finite valid pixels")
    return array,valid


def normalize_mad(image: np.ndarray, *, valid_mask: np.ndarray | None = None,
                  epsilon: float = 1e-6) -> tuple[np.ndarray,dict[str,float]]:
    """Normalize as ``clip((D-m)/(8*MAD+epsilon)+0.5, 0, 1)``."""
    if epsilon<=0: raise ValueError("epsilon must be positive")
    array,valid=_values(image,valid_mask); values=array[valid]
    center=float(np.median(values)); spread=float(np.median(np.abs(values-center)))
    result=np.full(array.shape,np.nan,float)
    unbounded=(values-center)/(8*spread+epsilon)+0.5
    result[valid]=np.clip(unbounded,0,1)
    clipped=float(np.mean((unbounded<=0)|(unbounded>=1)))
    return result,{"center":center,"spread":spread,"epsilon":epsilon,"scale_k":8.0,"clipped_fraction":clipped,"valid_pixels":int(valid.sum())}


def normalize_standard(image: np.ndarray, *, k: float, valid_mask: np.ndarray | None = None,
                       epsilon: float = 1e-6) -> tuple[np.ndarray,dict[str,float]]:
    """Normalize as ``clip((D-mu)/(k*sigma+epsilon)+0.5, 0, 1)``."""
    if epsilon<=0 or k<=0: raise ValueError("epsilon and k must be positive")
    array,valid=_values(image,valid_mask); values=array[valid]
    center=float(np.mean(values)); spread=float(np.std(values))
    result=np.full(array.shape,np.nan,float)
    unbounded=(values-center)/(k*spread+epsilon)+0.5
    result[valid]=np.clip(unbounded,0,1)
    clipped=float(np.mean((unbounded<=0)|(unbounded>=1)))
    return result,{"center":center,"spread":spread,"epsilon":epsilon,"scale_k":float(k),"clipped_fraction":clipped,"valid_pixels":int(valid.sum())}


def select_standard_k(training_frames: Sequence[np.ndarray], *,
                      frame_splits: Sequence[str] | None = None,
                      valid_masks: Sequence[np.ndarray | None] | None = None,
                      candidates: Sequence[float] = (2,3,4,5,6,8,10,12,16),
                      epsilon: float = 1e-6) -> tuple[float,list[dict[str,float]]]:
    """Match median MAD clipping using training frames only, without labels."""
    if not training_frames: raise ValueError("at least one training frame is required")
    if frame_splits is not None and (len(frame_splits)!=len(training_frames) or any(value!="train" for value in frame_splits)):
        raise ValueError("scale selection accepts training frames only")
    masks=list(valid_masks) if valid_masks is not None else [None]*len(training_frames)
    if len(masks)!=len(training_frames): raise ValueError("mask/frame length mismatch")
    targets=[normalize_mad(frame,valid_mask=mask,epsilon=epsilon)[1]["clipped_fraction"] for frame,mask in zip(training_frames,masks)]
    target=float(np.median(targets)); records=[]
    for k in candidates:
        clips=[normalize_standard(frame,k=float(k),valid_mask=mask,epsilon=epsilon)[1]["clipped_fraction"] for frame,mask in zip(training_frames,masks)]
        median_clip=float(np.median(clips))
        records.append({"k":float(k),"median_standard_clipped_fraction":median_clip,"median_mad_clipped_fraction":target,"absolute_difference":abs(median_clip-target)})
    selected=min(records,key=lambda row:(row["absolute_difference"],row["k"]))["k"]
    return selected,records
