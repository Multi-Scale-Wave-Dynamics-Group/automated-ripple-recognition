from __future__ import annotations

from collections import Counter
import hashlib
import math
from pathlib import Path
from typing import Any

from .io import read_csv, write_csv


def add_quartiles(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    fields = {
        "score_quartile": "maximum_model_score",
        "area_quartile": "clipped_area",
        "radius_quartile": "distance_from_roi_center",
    }
    result = [dict(row) for row in rows]
    for label, field in fields.items():
        ordered = sorted(range(len(result)), key=lambda i: (float(result[i][field]), result[i]["candidate_id"]))
        for rank, index in enumerate(ordered):
            result[index][label] = min(4, 1 + int(4 * rank / max(1, len(result))))
    return result


def stratified_sample(rows: list[dict[str, str]], groups: dict[str, str], sample_size: int,
                      seed: int) -> list[dict[str, Any]]:
    enriched = add_quartiles(rows)
    chosen: list[dict[str, Any]] = []
    used_frames, used_groups = set(), set()
    counts = Counter()
    candidates = sorted(enriched, key=lambda row: hashlib.sha256(
        f"{seed}|{row['candidate_id']}".encode()).hexdigest())
    while candidates and len(chosen) < sample_size:
        valid = [row for row in candidates if row["frame_id"] not in used_frames and
                 groups.get(row["candidate_id"], row["candidate_id"]) not in used_groups]
        if not valid:
            break
        def cost(row):
            strata = (("season", row["season"]), ("score", row["score_quartile"]),
                      ("area", row["area_quartile"]), ("radius", row["radius_quartile"]))
            return (sum(counts[item] for item in strata),
                    hashlib.sha256(f"{seed}|tie|{row['candidate_id']}".encode()).hexdigest())
        selected = min(valid, key=cost)
        chosen.append(selected)
        used_frames.add(selected["frame_id"])
        used_groups.add(groups.get(selected["candidate_id"], selected["candidate_id"]))
        for item in (("season", selected["season"]), ("score", selected["score_quartile"]),
                     ("area", selected["area_quartile"]), ("radius", selected["radius_quartile"])):
            counts[item] += 1
        candidates.remove(selected)
    return chosen


def make_supplement(output: Path, sample_size: int, seed: int) -> list[dict[str, Any]]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from PIL import Image
    rows = read_csv(output / "catalogs/unmatched_components.csv")
    manifest = read_csv(output / "candidates/candidate_sequence_manifest.csv")
    usable = {row["candidate_id"] for row in manifest if row["relative_time_minutes"] == "0"
              and row["availability"] == "available" and row["predecessor_availability"] == "True"}
    rows = [row for row in rows if row["candidate_id"] in usable and
            (output / "candidates/local_crop" / f"{row['candidate_id']}.png").is_file()]
    group_rows = read_csv(output / "catalogs/candidate_sequence_groups.csv")
    groups = {row["candidate_id"]: row["visual_sequence_group"] for row in group_rows}
    selected = stratified_sample(rows, groups, min(sample_size, len(rows)), seed)
    for index, row in enumerate(selected, 1):
        row["selection_order"] = index
        row["visual_sequence_group"] = groups.get(row["candidate_id"], "")
        row["display_label"] = "unadjudicated candidate"
        row["selection_rule"] = "deterministic greedy balance across season and score/area/radius quartiles; unique frame and visual group"
    write_csv(output / "supplement/FigureS1_selection_manifest.csv", selected)
    pdf_path = output / "supplement/FigureS1_stratified_candidates.pdf"
    png_path = output / "supplement/FigureS1_stratified_candidates.png"
    page_images = []
    with PdfPages(pdf_path) as pdf:
        for start in range(0, len(selected), 4):
            page = selected[start:start + 4]
            fig, axes = plt.subplots(len(page), 1, figsize=(12, 3.5 * len(page)), constrained_layout=True)
            if len(page) == 1:
                axes = [axes]
            for axis, row in zip(axes, page):
                axis.imshow(Image.open(output / "candidates/local_crop" / f"{row['candidate_id']}.png"))
                axis.set_title(f"{row['candidate_id']} — unadjudicated candidate", fontsize=9)
                axis.axis("off")
            pdf.savefig(fig)
            if start == 0:
                fig.savefig(png_path, dpi=160)
            plt.close(fig)
    return selected


def make_atlas(output: Path) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from PIL import Image
    rows = read_csv(output / "catalogs/unmatched_components.csv")
    rows = [row for row in rows if (output / "candidates/local_crop" / f"{row['candidate_id']}.png").is_file()]
    index_rows = []
    pdf_path = output / "supplement/complete_candidate_atlas.pdf"
    with PdfPages(pdf_path) as pdf:
        for start in range(0, len(rows), 4):
            page_number = start // 4 + 1
            page = rows[start:start + 4]
            fig, axes = plt.subplots(len(page), 1, figsize=(12, 3.5 * len(page)), constrained_layout=True)
            if len(page) == 1:
                axes = [axes]
            for axis, row in zip(axes, page):
                axis.imshow(Image.open(output / "candidates/local_crop" / f"{row['candidate_id']}.png"))
                axis.set_title(f"{row['candidate_id']} | score {float(row['maximum_model_score']):.3f} | "
                               f"area {row['clipped_area']} px | {row['season']} | unadjudicated", fontsize=9)
                axis.axis("off")
                index_rows.append({
                    "atlas_page": page_number, "candidate_id": row["candidate_id"],
                    "source_frame": row["frame_id"], "timestamp": row["timestamp"],
                    "score": row["maximum_model_score"], "area": row["clipped_area"],
                    "season": row["season"], "human_consensus_label": "",
                    "bookkeeping_label": "",
                })
            pdf.savefig(fig); plt.close(fig)
    write_csv(output / "supplement/complete_candidate_index.csv", index_rows)
    return {"atlas_path": str(pdf_path.resolve()), "atlas_pages": math.ceil(len(rows) / 4),
            "atlas_candidates": len(rows)}


def select_figure3(output: Path) -> list[dict[str, Any]]:
    consensus_path = output / "review/consensus_morphology.csv"
    if not consensus_path.is_file():
        raise RuntimeError("PENDING_HUMAN_REVIEW: consensus morphology is required for Figure 3 selection")
    candidates = {row["candidate_id"]: row for row in read_csv(output / "catalogs/unmatched_components.csv")}
    consensus = read_csv(consensus_path)
    groups = {row["candidate_id"]: row["visual_sequence_group"] for row in
              read_csv(output / "catalogs/candidate_sequence_groups.csv")}
    selected, used = [], set()
    categories = ("clear_ripple_like", "ambiguous", "non_ripple_or_artifact")
    for category in categories:
        pool = [candidates[row["candidate_id"]] | row for row in consensus
                if row["consensus_morphology_label"] == category and row["candidate_id"] in candidates]
        pool = [row for row in pool if (output / "candidates/local_crop" / f"{row['candidate_id']}.png").is_file()
                and groups.get(row["candidate_id"]) not in used]
        if not pool:
            continue
        scores = sorted(float(row["maximum_model_score"]) for row in pool)
        median = scores[len(scores) // 2]
        row = min(pool, key=lambda item: (abs(float(item["maximum_model_score"]) - median), item["candidate_id"]))
        used.add(groups.get(row["candidate_id"]))
        selected.append({
            "row": len(selected) + 1, "candidate_id": row["candidate_id"], "blind_id": row["blind_id"],
            "consensus_morphology": category, "bookkeeping_status": "",
            "maximum_score": row["maximum_model_score"], "component_area": row["clipped_area"],
            "season": row["season"], "selected_frame": row["frame_id"],
            "selection_rule": "nearest median model score within consensus category; complete imagery; unique visual group",
            "reason_for_exception": "",
        })
    write_csv(output / "figures/figure3_selection.csv", selected)
    return selected


def render_figure3(output: Path, selected: list[dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    if not selected:
        raise RuntimeError("no consensus category has an eligible Figure 3 candidate")
    fig, axes = plt.subplots(len(selected), 1, figsize=(13, 3.8 * len(selected)), constrained_layout=True)
    if len(selected) == 1:
        axes = [axes]
    for axis, row in zip(axes, selected):
        axis.imshow(Image.open(output / "candidates/local_crop" / f"{row['candidate_id']}.png"))
        axis.set_title(f"{row['candidate_id']} — {row['consensus_morphology'].replace('_', ' ')}", fontsize=10)
        axis.axis("off")
    fig.suptitle("Representative audited unmatched automated components")
    fig.savefig(output / "figures/Figure3_audited_candidates.png", dpi=180)
    fig.savefig(output / "figures/Figure3_audited_candidates.pdf")
    plt.close(fig)
