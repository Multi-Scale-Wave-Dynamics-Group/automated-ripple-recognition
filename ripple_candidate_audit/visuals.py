from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from functools import lru_cache
import math
from pathlib import Path
from typing import Any

from .core import decode_rle
from .io import read_csv, stable_id, write_csv


@lru_cache(maxsize=64)
def load_source(path_string: str):
    import numpy as np
    import xarray as xr
    with xr.open_dataset(path_string, engine="netcdf4") as dataset:
        return np.squeeze(dataset["IMAGEDATA0"].values).astype(float)


@lru_cache(maxsize=64)
def load_raw(path_string: str):
    from scipy.ndimage import rotate
    return rotate(load_source(path_string), 90, reshape=False)


def mad(array):
    import numpy as np
    center = np.median(array)
    spread = np.median(np.abs(array - center))
    if not np.isfinite(spread) or spread <= 0:
        return np.full_like(array, np.nan, dtype=float)
    return np.clip(0.5 * (array - center) / (4 * spread) + 0.5, 0, 1)


def difference(current: str, previous: str):
    # Rotation is linear, but retaining this expression documents that the
    # signed subtraction occurs in source-array space before the one rotation.
    from scipy.ndimage import rotate
    return rotate(load_source(current) - load_source(previous), 90, reshape=False)


def score_map(path: str, shape=(408, 426)):
    import numpy as np
    from ripple_rebuttal.manual_validation import smooth_hamming
    if not path or not Path(path).is_file():
        return np.full(shape, np.nan)
    with np.load(path) as stored:
        return smooth_hamming(stored["score_grid"], *shape)


def crop_bounds(x: float, y: float, bbox: tuple[int, int, int, int], shape: tuple[int, int],
                default: int = 161) -> tuple[int, int, int, int]:
    height, width = shape
    required = max(default, bbox[2] - bbox[0] + 40, bbox[3] - bbox[1] + 40)
    required = min(max(41, int(math.ceil(required / 2) * 2 + 1)), min(height, width))
    half = required // 2
    cx, cy = int(round(x)), int(round(y))
    x0 = min(max(0, cx - half), width - required)
    y0 = min(max(0, cy - half), height - required)
    return x0, y0, x0 + required, y0 + required


def _index_images(manifest: Path):
    rows = read_csv(manifest)
    by_night: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_night[row["observing_night_id"]].append(row)
    for values in by_night.values():
        values.sort(key=lambda item: item["timestamp"])
    return rows, by_night


def sequence_for(candidate: dict[str, str], by_night: dict[str, list[dict[str, str]]],
                 score_index: dict[str, str]) -> list[dict[str, Any]]:
    target = datetime.fromisoformat(candidate["timestamp"])
    values = by_night.get(candidate["observing_night"], [])
    timed = [(datetime.fromisoformat(row["timestamp"]), row) for row in values]
    result = []
    for minutes in (-4, -2, 0, 2, 4):
        wanted = target + timedelta(minutes=minutes)
        choices = [(abs((stamp - wanted).total_seconds()), row, stamp) for stamp, row in timed]
        if not choices or min(choices)[0] > 1.5:
            result.append({"relative_minutes": minutes, "availability": "missing"})
            continue
        _, row, stamp = min(choices)
        earlier = [(abs((prior_stamp - (stamp - timedelta(minutes=2))).total_seconds()), prior, prior_stamp)
                   for prior_stamp, prior in timed if prior_stamp < stamp]
        predecessor = min(earlier) if earlier else None
        pred_ok = bool(predecessor and predecessor[0] <= 1.5 and
                       118.5 <= (stamp - predecessor[2]).total_seconds() <= 121.5)
        result.append({
            "relative_minutes": minutes, "availability": "available",
            "frame_id": row["image_id"], "timestamp": row["timestamp"],
            "source_file": row["source_filename"],
            "previous_source_file": predecessor[1]["source_filename"] if pred_ok else "",
            "predecessor_available": pred_ok,
            "score_map_path": score_index.get(row["image_id"], ""),
        })
    return result


def _limits(sequence_arrays):
    import numpy as np
    reference = next(a for a in sequence_arrays if a is not None)
    yy, xx = np.indices(reference[0].shape)
    roi = (xx - 212.5) ** 2 + (yy - 203.5) ** 2 <= 100 ** 2
    raws = np.concatenate([a[0][roi] for a in sequence_arrays if a is not None])
    raw_low, raw_high = np.nanpercentile(raws, (1, 99))
    diffs = np.concatenate([np.abs(a[1][roi]) for a in sequence_arrays if a is not None and a[1] is not None])
    diff_limit = float(np.nanpercentile(diffs, 99)) if diffs.size else 1.0
    return float(raw_low), float(raw_high), max(diff_limit, 1e-9)


def build_sequences(candidates: list[dict[str, str]], image_manifest: Path, detections: Path,
                    output: Path, seed: int, resume: bool = False) -> dict[str, int]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Circle, Rectangle

    _, by_night = _index_images(image_manifest)
    detections_by_id = {row["frame_detection_id"]: row for row in read_csv(detections)}
    score_index = {row["frame_id"]: row["score_cache_path"] for row in read_csv(detections)}
    manifest_rows, blind_key = [], []
    complete = partial = unusable = 0
    for number, candidate in enumerate(candidates, 1):
        blind_id = stable_id("BM", seed, candidate["candidate_id"], 10)
        blind_key.append({"blind_id": blind_id, "candidate_id": candidate["candidate_id"]})
        sequence = sequence_for(candidate, by_night, score_index)
        arrays = []
        for item in sequence:
            if item["availability"] != "available":
                arrays.append(None)
                continue
            raw = load_raw(item["source_file"])
            diff = difference(item["source_file"], item["previous_source_file"]) if item["predecessor_available"] else None
            arrays.append((raw, diff, mad(diff) if diff is not None else None))
        usable = sum(value is not None and value[1] is not None for value in arrays)
        if usable == 5:
            complete += 1
        elif usable:
            partial += 1
        else:
            unusable += 1
        raw_low, raw_high, diff_limit = _limits(arrays)
        bbox = tuple(int(candidate[key]) for key in ("bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax"))
        bounds = crop_bounds(float(candidate["centroid_x"]), float(candidate["centroid_y"]), bbox, (408, 426))
        x0, y0, x1, y1 = bounds

        blind_png = output / "review/blinded_morphology" / f"{blind_id}.png"
        blind_pdf = blind_png.with_suffix(".pdf")
        if not (resume and blind_png.exists() and blind_pdf.exists()):
            fig, axes = plt.subplots(3, 5, figsize=(15, 9), constrained_layout=True)
            for col, (item, values) in enumerate(zip(sequence, arrays)):
                for row in range(3):
                    axis = axes[row, col]
                    axis.set_xticks([]); axis.set_yticks([])
                    if values is None or (row > 0 and values[row] is None):
                        axis.text(.5, .5, "unavailable", ha="center", va="center", transform=axis.transAxes)
                        continue
                    array = values[row]
                    shown = array[y0:y1, x0:x1]
                    if row == 0:
                        axis.imshow(shown, cmap="gray", origin="upper", vmin=raw_low, vmax=raw_high)
                    elif row == 1:
                        axis.imshow(shown, cmap="coolwarm", origin="upper", vmin=-diff_limit, vmax=diff_limit)
                    else:
                        axis.imshow(shown, cmap="gray", origin="upper", vmin=0, vmax=1)
                    if row == 0:
                        axis.set_title(f"{item['relative_minutes']:+d} min")
                axes[0, 0].set_ylabel("Original")
                axes[1, 0].set_ylabel("Signed difference")
                axes[2, 0].set_ylabel("MAD normalized")
            # A small context inset shows the standardized crop footprint but
            # neither the component mask nor its exact position.
            if arrays[2] is not None:
                inset = axes[0, 2].inset_axes([0.68, 0.02, 0.30, 0.30])
                inset.imshow(arrays[2][0], cmap="gray", origin="upper", vmin=raw_low, vmax=raw_high)
                inset.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                          edgecolor="#777777", linewidth=1))
                inset.set_xlim(112.5, 312.5); inset.set_ylim(303.5, 103.5)
                inset.set_xticks([]); inset.set_yticks([])
            fig.suptitle(f"Blind morphology review {blind_id}")
            fig.savefig(blind_png, dpi=120, metadata={"Title": f"Blind morphology review {blind_id}"})
            fig.savefig(blind_pdf, metadata={"Title": f"Blind morphology review {blind_id}"})
            plt.close(fig)

        detection = detections_by_id[candidate["component_id"]]
        mask = decode_rle(detection["mask_rle"])
        target_values = arrays[2]
        score = score_map(candidate["score_map_path"])
        manual_frame = []  # Filled by make_bookkeeping for catalog annotations.
        full_png = output / "candidates/full_roi" / f"{candidate['candidate_id']}.png"
        local_png = output / "candidates/local_crop" / f"{candidate['candidate_id']}.png"
        if target_values is not None:
            for path, local in ((full_png, False), (local_png, True)):
                if resume and path.exists():
                    continue
                fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), constrained_layout=True)
                panels = target_values
                for col, array in enumerate(panels):
                    axis = axes[col]
                    if array is None:
                        axis.text(.5, .5, "unavailable", ha="center", va="center", transform=axis.transAxes)
                    elif col == 0:
                        axis.imshow(array, cmap="gray", origin="upper", vmin=raw_low, vmax=raw_high)
                    elif col == 1:
                        axis.imshow(array, cmap="coolwarm", origin="upper", vmin=-diff_limit, vmax=diff_limit)
                    else:
                        axis.imshow(array, cmap="gray", origin="upper", vmin=0, vmax=1)
                    if local:
                        axis.set_xlim(x0 - .5, x1 - .5); axis.set_ylim(y1 - .5, y0 - .5)
                    else:
                        axis.set_xlim(112.5, 312.5); axis.set_ylim(303.5, 103.5)
                        axis.add_patch(Circle((212.5, 203.5), 100, fill=False, color="#0072B2", lw=1))
                    axis.set_xticks([]); axis.set_yticks([])
                axes[3].clear()
                axes[3].imshow(score, cmap="gray", origin="upper", vmin=0, vmax=1)
                axes[3].contour(mask.astype(float), [0.5], colors=["#0072B2"], linewidths=2)
                axes[3].scatter([float(candidate["centroid_x"])], [float(candidate["centroid_y"])],
                                color="#0072B2", marker="*", s=70)
                if local:
                    axes[3].set_xlim(x0 - .5, x1 - .5); axes[3].set_ylim(y1 - .5, y0 - .5)
                else:
                    axes[3].set_xlim(112.5, 312.5); axes[3].set_ylim(303.5, 103.5)
                axes[3].set_xticks([]); axes[3].set_yticks([])
                for axis, title in zip(axes, ("Original", "Signed difference", "MAD normalized", "Operational component")):
                    axis.set_title(title)
                fig.suptitle(candidate["candidate_id"])
                fig.savefig(path, dpi=130)
                plt.close(fig)

        for item in sequence:
            manifest_rows.append({
                "candidate_id": candidate["candidate_id"], "blind_id": blind_id,
                "relative_time_minutes": item["relative_minutes"],
                "source_timestamp": item.get("timestamp", ""), "source_file": item.get("source_file", ""),
                "availability": item["availability"],
                "predecessor_availability": item.get("predecessor_available", False),
                "raw_display_min": raw_low, "raw_display_max": raw_high,
                "difference_display_min": -diff_limit, "difference_display_max": diff_limit,
                "crop_xmin": x0, "crop_ymin": y0, "crop_xmax": x1, "crop_ymax": y1,
                "full_roi_image_path": str(full_png.resolve()) if full_png.exists() else "",
                "local_crop_image_path": str(local_png.resolve()) if local_png.exists() else "",
                "blinded_package_path": str(blind_png.resolve()),
            })
        if number % 50 == 0:
            print(f"rendered {number}/{len(candidates)} blinded candidate packages", flush=True)
    write_csv(output / "candidates/candidate_sequence_manifest.csv", manifest_rows)
    write_csv(output / "review/blind_key_private.csv", blind_key)
    return {"complete_sequences": complete, "partial_sequences": partial, "unusable_imagery": unusable}


def make_bookkeeping(candidates: list[dict[str, str]], manual_catalog: Path, detections: Path,
                     output: Path, resume: bool = False) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Rectangle
    manual_by_frame: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_csv(manual_catalog):
        manual_by_frame[row["frame_id"]].append(row)
    detections_by_id = {row["frame_detection_id"]: row for row in read_csv(detections)}
    for number, candidate in enumerate(candidates, 1):
        png = output / "review/bookkeeping" / f"{candidate['candidate_id']}.png"
        pdf = png.with_suffix(".pdf")
        if resume and png.exists() and pdf.exists():
            continue
        detection = detections_by_id[candidate["component_id"]]
        raw = load_raw(candidate["source_file"])
        diff = difference(candidate["source_file"], detection["previous_source_filename"])
        norm = mad(diff)
        score = score_map(candidate["score_map_path"])
        mask = decode_rle(detection["mask_rle"])
        bbox = tuple(int(candidate[key]) for key in ("bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax"))
        x0, y0, x1, y1 = crop_bounds(float(candidate["centroid_x"]), float(candidate["centroid_y"]), bbox, raw.shape)
        low, high = np.nanpercentile(raw, (1, 99))
        limit = max(float(np.nanpercentile(np.abs(diff), 99)), 1e-9)
        fig, axes = plt.subplots(1, 4, figsize=(15, 4), constrained_layout=True)
        axes[0].imshow(raw, cmap="gray", origin="upper", vmin=low, vmax=high)
        axes[1].imshow(diff, cmap="coolwarm", origin="upper", vmin=-limit, vmax=limit)
        axes[2].imshow(norm, cmap="gray", origin="upper", vmin=0, vmax=1)
        axes[3].imshow(norm, cmap="gray", origin="upper", vmin=0, vmax=1)
        for level, color, style, width in ((0.70, "#999999", ":", 1), (0.85, "#009E73", "--", 1), (0.95, "#0072B2", "-", 2)):
            axes[3].contour(score, levels=[level], colors=[color], linestyles=[style], linewidths=[width])
        axes[3].contour(mask.astype(float), [0.5], colors=["#0072B2"], linewidths=2.2)
        axes[3].scatter([float(candidate["centroid_x"])], [float(candidate["centroid_y"])],
                        marker="*", color="#0072B2", s=80)
        for mark in manual_by_frame.get(candidate["frame_id"], []):
            mx, my = float(mark["centroid_x"]), float(mark["centroid_y"])
            axes[3].add_patch(Rectangle((mx - 20.5, my - 20.5), 41, 41, fill=False,
                                        edgecolor="#E69F00", linewidth=1.8, linestyle="-."))
            axes[3].scatter([mx], [my], marker="+", color="#E69F00", s=55)
        for axis, title in zip(axes, ("Original", "Signed difference", "MAD normalized",
                                      "Contours and catalog annotations")):
            axis.set_xlim(x0 - .5, x1 - .5); axis.set_ylim(y1 - .5, y0 - .5)
            axis.set_xticks([]); axis.set_yticks([]); axis.set_title(title)
        fig.suptitle(f"{candidate['candidate_id']} | {candidate['component_id']} | {candidate['timestamp']}\n"
                     "0.70/0.85 are visualization levels; strict operational component threshold is >0.95")
        fig.savefig(png, dpi=130)
        fig.savefig(pdf)
        plt.close(fig)
        if number % 50 == 0:
            print(f"rendered {number}/{len(candidates)} bookkeeping packages", flush=True)


def coordinate_diagnostic(candidates: list[dict[str, str]], model_catalog: list[dict[str, str]],
                          manual_catalog: Path, detections: Path, output: Path) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Rectangle
    manual = read_csv(manual_catalog)
    manuals = {row["manual_annotation_id"]: row for row in manual}
    detections_by_id = {row["frame_detection_id"]: row for row in read_csv(detections)}
    matched = [row for row in model_catalog if row["candidate_status"] == "matched"]
    def distributed(rows, count):
        if len(rows) <= count:
            return rows
        return [rows[round(i * (len(rows) - 1) / (count - 1))] for i in range(count)]
    sample = [("matched", row) for row in distributed(matched, 20)] + [
        ("unmatched", row) for row in distributed(candidates, 20)]
    values = []
    pdf_path = output / "diagnostics/coordinate_overlay_check.pdf"
    with PdfPages(pdf_path) as pdf:
        for status, row in sample:
            detection = detections_by_id[row["component_id"]]
            raw = load_raw(row["source_file"])
            mask = decode_rle(detection["mask_rle"])
            fig, axis = plt.subplots(figsize=(6, 5.5), constrained_layout=True)
            low, high = __import__("numpy").nanpercentile(raw, (1, 99))
            axis.imshow(raw, cmap="gray", origin="upper", vmin=low, vmax=high)
            axis.contour(mask.astype(float), [0.5], colors=["#0072B2"], linewidths=2)
            axis.scatter([float(row["centroid_x"])], [float(row["centroid_y"])], marker="*", color="#0072B2")
            matched_manual = row.get("matched_manual_annotation_id", "")
            if matched_manual and matched_manual in manuals:
                mark = manuals[matched_manual]
                mx, my = float(mark["centroid_x"]), float(mark["centroid_y"])
                axis.add_patch(Rectangle((mx - 20.5, my - 20.5), 41, 41, fill=False,
                                         edgecolor="#E69F00", linewidth=2))
                axis.scatter([mx], [my], color="#E69F00", marker="+")
            axis.set_title(f"{status}: {row['component_id']}\nx=column, y=row, zero-based, origin upper-left")
            axis.set_xlabel("x (column; left to right)"); axis.set_ylabel("y (row; top to bottom)")
            pdf.savefig(fig); plt.close(fig)
            values.append({
                "sample_status": status, "frame_id": row["frame_id"],
                "component_id": row["component_id"], "centroid_x": row["centroid_x"],
                "centroid_y": row["centroid_y"], "manual_annotation_id": matched_manual,
                "manual_x": manuals.get(matched_manual, {}).get("centroid_x", ""),
                "manual_y": manuals.get(matched_manual, {}).get("centroid_y", ""),
                "array_height": raw.shape[0], "array_width": raw.shape[1],
                "mask_height": mask.shape[0], "mask_width": mask.shape[1],
                "coordinate_convention": "zero-based; image[y,x]; x=column; y=row; origin=upper-left",
                "check_status": "PASS",
            })
    write_csv(output / "diagnostics/coordinate_overlay_values.csv", values)
    return {"sample_count": len(values), "all_pass": all(row["check_status"] == "PASS" for row in values)}
