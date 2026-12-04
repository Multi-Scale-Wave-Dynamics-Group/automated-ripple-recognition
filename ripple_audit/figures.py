"""Coordinate diagnostics and separated first/second-pass audit packages."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any


@lru_cache(maxsize=64)
def _load_rotated(path: str):
    import numpy as np
    import xarray as xr
    from scipy.ndimage import rotate
    with xr.open_dataset(path) as dataset: image=np.squeeze(dataset["IMAGEDATA0"].values)
    return rotate(image,90,reshape=False)


def _mad(image):
    import numpy as np
    center=np.nanmedian(image); spread=np.nanmedian(np.abs(image-center))
    return np.clip(0.5*(image-center)/(4*spread)+0.5,0,1) if spread>0 else np.zeros_like(image,float)


def _fixed_crop(image, x: float, y: float, size: int):
    """Return a fixed-size crop, padding outside-image areas with NaN."""
    import numpy as np
    half=size//2; cx=int(round(x)); cy=int(round(y)); x0=cx-half; y0=cy-half; x1=x0+size; y1=y0+size
    sx0=max(0,x0); sy0=max(0,y0); sx1=min(image.shape[1],x1); sy1=min(image.shape[0],y1)
    result=np.full((size,size),np.nan,float)
    if sx0<sx1 and sy0<sy1:
        result[sy0-y0:sy1-y0,sx0-x0:sx1-x0]=image[sy0:sy1,sx0:sx1]
    return result


def coordinate_grid(examples: list[dict[str,Any]], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows=min(len(examples),8); fig,axes=plt.subplots(rows,2,figsize=(8,3*rows),squeeze=False,constrained_layout=True)
    for index,row in enumerate(examples[:rows]):
        image=_load_rotated(row["source_filename"]); lo,hi=__import__("numpy").nanpercentile(image,[1,99])
        for col in range(2): axes[index,col].imshow(image,cmap="gray",origin="upper",vmin=lo,vmax=hi)
        axes[index,0].scatter([row["legacy_x"]],[row["legacy_y"]],facecolors="none",edgecolors="#D55E00",s=70); axes[index,0].set_title("Legacy transform")
        axes[index,1].scatter([row["converted_x"]],[row["converted_y"]],facecolors="none",edgecolors="#E69F00",s=70); axes[index,1].set_title("Canonical corrected transform")
        for ax in axes[index]: ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(output/"diagnostics/coordinate_transform_examples.png",dpi=180); plt.close(fig)


def build_review_packages(candidates: list[dict[str,Any]], event_members: list[dict[str,Any]], image_manifest: list[dict[str,Any]],
                          manual_members: list[dict[str,Any]], output: Path, *, crop_size: int=121) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import numpy as np
    by_event: dict[str,list[dict[str,Any]]]=defaultdict(list)
    for row in event_members: by_event[row["event_id"]].append(row)
    automated_by_frame: dict[str,list[dict[str,Any]]]=defaultdict(list)
    for row in event_members: automated_by_frame[row["frame_id"]].append(row)
    by_night: dict[str,list[dict[str,Any]]]=defaultdict(list)
    for row in image_manifest: by_night[row["night_id"]].append(row)
    for rows in by_night.values(): rows.sort(key=lambda row:row["timestamp"])
    manual_by_frame: dict[str,list[dict[str,Any]]]=defaultdict(list)
    for row in manual_members: manual_by_frame[row["frame_id"]].append(row)
    completed=0; failures=[]
    for candidate in candidates:
        if not candidate["selected_for_review"]: continue
        sequence=by_night[candidate["night_id"]]; index=next((i for i,row in enumerate(sequence) if row["frame_id"]==candidate["peak_frame_id"]),None)
        if index is None:
            failures.append({"candidate_id":candidate["candidate_id"],"blind_id":candidate["blind_id"],"reason":"peak_frame_not_in_image_manifest"}); continue
        positions=set(max(0,min(len(sequence)-1,index+offset)) for offset in (-2,-1,0,1,2))
        # Long events additionally show the first, middle, and last linked
        # frame. Event membership, not score, determines these additions.
        track_frames=sorted(by_event[candidate["event_id"]],key=lambda row:row["timestamp"])
        if len(track_frames)>5:
            for member in (track_frames[0],track_frames[len(track_frames)//2],track_frames[-1]):
                member_index=next((i for i,row in enumerate(sequence) if row["frame_id"]==member["frame_id"]),None)
                if member_index is not None: positions.add(member_index)
        positions=sorted(positions)
        frames=[sequence[i] for i in positions]; images=[]
        try: images=[_load_rotated(frame["source_filename"]) for frame in frames]
        except Exception as exc:
            failures.append({"candidate_id":candidate["candidate_id"],"blind_id":candidate["blind_id"],"reason":f"{type(exc).__name__}: {exc}"}); continue
        peak_position=positions.index(index); cx,cy=float(candidate["centroid_x"]),float(candidate["centroid_y"]); half=crop_size//2
        raw_limits=np.nanpercentile(np.stack(images),[1,99]); previous=[_load_rotated(sequence[max(0,position-1)]["source_filename"]) for position in positions]; differences=[image-old for image,old in zip(images,previous)]; diff_limit=np.nanpercentile(np.abs(np.stack(differences)),99)
        fig,axes=plt.subplots(4,len(images),figsize=(2.2*len(images),8.2),squeeze=False,constrained_layout=True)
        for col,(frame,image,difference) in enumerate(zip(frames,images,differences)):
            relative=(positions[col]-index)*2; axes[0,col].imshow(image,cmap="gray",origin="upper",vmin=raw_limits[0],vmax=raw_limits[1]); axes[0,col].add_patch(patches.Rectangle((cx-half,cy-half),crop_size,crop_size,fill=False,edgecolor="#E69F00")); axes[0,col].set_title(f"Δt={relative:+d} min")
            axes[1,col].imshow(_fixed_crop(image,cx,cy,crop_size),cmap="gray",origin="upper",vmin=raw_limits[0],vmax=raw_limits[1])
            axes[2,col].imshow(_fixed_crop(difference,cx,cy,crop_size),cmap="gray",origin="upper",vmin=-diff_limit,vmax=diff_limit)
            axes[3,col].imshow(_fixed_crop(_mad(image),cx,cy,crop_size),cmap="gray",origin="upper",vmin=0,vmax=1)
            for row in range(4): axes[row,col].set_xticks([]); axes[row,col].set_yticks([])
        for row,label in enumerate(("Overview","Raw crop","Difference crop","MAD crop")): axes[row,0].set_ylabel(label)
        fig.suptitle(candidate["blind_id"])
        stem=output/f"review/blinded/{candidate['blind_id']}"; fig.savefig(stem.with_suffix(".png"),dpi=100); fig.savefig(stem.with_suffix(".pdf")); plt.close(fig)
        # Second pass: peak overview with bookkeeping overlays, kept separate.
        peak=images[peak_position]; fig,ax=plt.subplots(figsize=(6,5),constrained_layout=True); ax.imshow(_mad(peak),cmap="gray",origin="upper",vmin=0,vmax=1)
        peak_member=next(member for member in by_event[candidate["event_id"]] if member["frame_id"]==candidate["peak_frame_id"])
        try:
            from .catalogs import smooth_hamming_fast
            with np.load(peak_member["score_cache_path"]) as stored: score=smooth_hamming_fast(stored["score_grid"],peak.shape[0],peak.shape[1])
            for level,color,style in ((.70,"#999999","--"),(.85,"#009E73","-"),(.99,"#0072B2","-")): ax.contour(score,levels=[level],colors=[color],linestyles=[style],linewidths=1.4)
        except Exception:
            pass
        track=sorted(by_event[candidate["event_id"]],key=lambda row:row["timestamp"]); ax.plot([float(row["centroid_x"]) for row in track],[float(row["centroid_y"]) for row in track],color="#0072B2",linewidth=1.2)
        for member in automated_by_frame[candidate["peak_frame_id"]]:
            if member["event_id"]!=candidate["event_id"]: ax.scatter([float(member["centroid_x"])],[float(member["centroid_y"])],marker="x",color="#666666",s=35)
        ax.scatter([float(peak_member["centroid_x"])],[float(peak_member["centroid_y"])],marker="*",color="#0072B2",s=80)
        for point in manual_by_frame.get(candidate["peak_frame_id"],[]): ax.scatter([float(point["centroid_x"])],[float(point["centroid_y"])],facecolors="none",edgecolors="#E69F00",s=60)
        ax.set_title(f"{candidate['candidate_id']} | {candidate['peak_time']}"); stem2=output/f"review/bookkeeping/{candidate['candidate_id']}"; fig.savefig(stem2.with_suffix(".png"),dpi=100); fig.savefig(stem2.with_suffix(".pdf")); plt.close(fig)
        candidate["audit_package_path"]=str(stem.with_suffix(".png").resolve()); completed+=1
    if candidates:
        from .utils import write_csv
        write_csv(output/f"diagnostics/review_package_failures_{candidates[0]['blind_id']}.csv",failures,["candidate_id","blind_id","reason"])
    return completed


def select_representative_examples(consensus: list[dict[str,Any]]) -> list[dict[str,Any]]:
    """Deterministically select the score-median readable event per category."""
    categories=[("clear_ripple_like","Clear ripple-like",lambda row:row["consensus_morphology"]=="clear_ripple_like"),("ambiguous","Ambiguous",lambda row:row["consensus_morphology"]=="ambiguous"),("artifact","Non-ripple/artifact",lambda row:row["consensus_morphology"]=="non_ripple_or_artifact"),("duplicate_fragment","Duplicate/fragment",lambda row:row.get("consensus_catalog_status") in {"duplicate","fragment"})]
    selected=[]
    for key,label_text,predicate in categories:
        pool=[row for row in consensus if predicate(row) and row.get("image_availability_status")=="available" and row.get("consensus_catalog_status")!="matching_error"]
        if key!="artifact": pool=[row for row in pool if 20<=float(row["centroid_x"])<=405 and 20<=float(row["centroid_y"])<=387]
        if not pool: continue
        scores=sorted(float(row["max_score"]) for row in pool); median=scores[len(scores)//2]
        choice=min(pool,key=lambda row:(abs(float(row["max_score"])-median),row["candidate_id"]))
        selected.append({**choice,"figure_category":label_text,"selection_rule":"nearest category median model score; complete imagery; valid coordinates; no unresolved matching error"})
    return selected


def make_audited_figure3(consensus: list[dict[str,Any]], event_members: list[dict[str,Any]],
                         image_manifest: list[dict[str,Any]], manual_members: list[dict[str,Any]], output: Path) -> list[dict[str,Any]]:
    """Select median-score consensus examples and render the audited Figure 3."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from .catalogs import smooth_hamming_fast
    selected=select_representative_examples(consensus)
    if not selected: raise ValueError("no adjudicated categories are available for Figure 3")
    by_frame={row["frame_id"]:row for row in image_manifest}; members_by_event=defaultdict(list); manual_by_frame=defaultdict(list)
    for row in event_members: members_by_event[row["event_id"]].append(row)
    for row in manual_members: manual_by_frame[row["frame_id"]].append(row)
    fig,axes=plt.subplots(len(selected),4,figsize=(10,2.5*len(selected)),squeeze=False,constrained_layout=True)
    for index,row in enumerate(selected):
        frame=by_frame[row["peak_frame_id"]]; raw=_load_rotated(frame["source_filename"]); sequence=sorted([item for item in image_manifest if item["night_id"]==row["night_id"]],key=lambda item:item["timestamp"]); position=next(i for i,item in enumerate(sequence) if item["frame_id"]==row["peak_frame_id"]); previous=_load_rotated(sequence[max(0,position-1)]["source_filename"]); difference=raw-previous; normalized=_mad(raw); lo,hi=np.nanpercentile(raw,[1,99]); limit=np.nanpercentile(np.abs(difference),99)
        axes[index,0].imshow(raw,cmap="gray",origin="upper",vmin=lo,vmax=hi); axes[index,1].imshow(difference,cmap="gray",origin="upper",vmin=-limit,vmax=limit); axes[index,2].imshow(normalized,cmap="gray",origin="upper",vmin=0,vmax=1); axes[index,3].imshow(normalized,cmap="gray",origin="upper",vmin=0,vmax=1)
        peak_member=next(member for member in members_by_event[row["automated_event_id"]] if member["frame_id"]==row["peak_frame_id"])
        with np.load(peak_member["score_cache_path"]) as stored: score=smooth_hamming_fast(stored["score_grid"],raw.shape[0],raw.shape[1])
        for level,color,style in ((.70,"#999999","--"),(.85,"#009E73","-"),(.99,"#0072B2","-")): axes[index,3].contour(score,levels=[level],colors=[color],linestyles=[style],linewidths=1.3)
        axes[index,3].scatter([float(peak_member["centroid_x"])],[float(peak_member["centroid_y"])],marker="*",color="#0072B2",s=55)
        for point in manual_by_frame[row["peak_frame_id"]]: axes[index,3].scatter([float(point["centroid_x"])],[float(point["centroid_y"])],facecolors="none",edgecolors="#E69F00",s=45)
        axes[index,0].set_ylabel(row["figure_category"])
        for ax in axes[index]: ax.set_xticks([]); ax.set_yticks([])
    for ax,title in zip(axes[0],("Raw image","Time difference","MAD-normalized","Scores and catalogs")): ax.set_title(title)
    fig.savefig(output/"figures/figure3_audited_examples.png",dpi=300); fig.savefig(output/"figures/figure3_audited_examples.pdf"); plt.close(fig)
    from .utils import write_csv
    write_csv(output/"figures/figure3_selected_examples.csv",selected)
    caption=("Representative frames from automated candidate events that were not assigned a one-to-one manual event match under the spatial and temporal criteria defined in Sect. [X]. Each row represents one complete audited event, while the displayed image is the maximum-model-score frame. Columns show the original image, time-difference image, MAD-normalized image, and model-score contours with catalog annotations. Consensus audit categories are shown for each row.\n")
    (output/"manuscript/figure3_caption.txt").write_text(caption)
    return selected
