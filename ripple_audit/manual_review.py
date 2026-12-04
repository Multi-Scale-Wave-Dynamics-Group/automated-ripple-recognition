"""Interactive two-stage review of manual ripple locations.

The first stage hides every existing annotation so that missed-ripple discovery
is not anchored by the catalog.  After the reviewer locks the frame decision,
the second stage overlays the manual locations for explicit adjudication.
"""

from __future__ import annotations

from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


FRAME_LABELS = {
    "p": "ripple_present",
    "n": "no_ripple",
    "a": "ambiguous",
    "u": "unusable",
}
MARK_COLORS = {
    "unreviewed": "#FFB000",
    "correct": "#0072B2",
    "incorrect": "#D55E00",
    "uncertain": "#CC79A7",
}


def read_audit_manifest(path: Path) -> list[dict[str, Any]]:
    """Load a one-row-per-annotation manifest and group it into frame cases."""
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"blind_frame_id", "source_filename"}
    missing = required - set(rows[0] if rows else ())
    if missing:
        raise ValueError(f"audit manifest is missing columns: {sorted(missing)}")

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["blind_frame_id"]].append(row)
    cases = []
    for blind_id, frame_rows in grouped.items():
        first = frame_rows[0]
        annotations = []
        for row in frame_rows:
            if not row.get("manual_annotation_id", "").strip():
                continue
            annotations.append(
                {
                    "manual_annotation_id": row["manual_annotation_id"],
                    "x": float(row["centroid_x"]),
                    "y": float(row["centroid_y"]),
                }
            )
        cases.append(
            {
                "blind_frame_id": blind_id,
                "source_filename": first["source_filename"],
                "previous_source_filename": first.get(
                    "previous_source_filename", ""
                ),
                "following_source_filename": first.get(
                    "following_source_filename", ""
                ),
                "annotations": annotations,
                "review_order": int(first.get("review_order") or len(cases) + 1),
            }
        )
    return sorted(cases, key=lambda row: row["review_order"])


def nearest_item(
    x: float, y: float, items: list[dict[str, Any]]
) -> tuple[dict[str, Any] | None, float]:
    """Return the closest item containing x/y coordinates and its distance."""
    if not items:
        return None, math.inf
    item = min(
        items,
        key=lambda value: math.hypot(x - float(value["x"]), y - float(value["y"])),
    )
    return item, math.hypot(x - float(item["x"]), y - float(item["y"]))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_image(path: str) -> np.ndarray | None:
    if not path:
        return None
    import xarray as xr
    from scipy.ndimage import rotate

    source = Path(path)
    if not source.is_file():
        return None
    with xr.open_dataset(source) as dataset:
        variable = "IMAGEDATA0"
        if variable not in dataset:
            variable = next(iter(dataset.data_vars))
        image = np.asarray(dataset[variable].values).squeeze()
    if image.ndim != 2:
        raise ValueError(f"expected a 2-D image in {source}, found {image.shape}")
    return rotate(image, 90, reshape=False)


def _mad_display(image: np.ndarray) -> np.ndarray:
    finite = image[np.isfinite(image)]
    if not finite.size:
        return np.zeros_like(image, dtype=float)
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    if mad <= 0:
        return np.zeros_like(image, dtype=float)
    return np.clip((image - median) / (8.0 * mad) + 0.5, 0, 1)


class ManualLocationAudit:
    """Matplotlib GUI for blind discovery followed by manual-mark review."""

    def __init__(
        self,
        manifest: Path,
        reviewer_id: str,
        output: Path,
        *,
        roi_center_x: float = 212.5,
        roi_center_y: float = 203.5,
        roi_radius: float = 150.0,
        support_size: int = 41,
        mark_pick_radius: float = 24.0,
        show: bool = True,
    ):
        import matplotlib
        import matplotlib.pyplot as plt

        # Matplotlib normally binds plain "s" to its Save Figure dialog.  Audit
        # results are autosaved as tables, so retain only Ctrl+S for that GUI
        # action and prevent an unnecessary image-save prompt.
        matplotlib.rcParams["keymap.save"] = ["ctrl+s"]
        self.manifest = manifest.resolve()
        self.reviewer_id = reviewer_id.strip()
        if not self.reviewer_id:
            raise ValueError("reviewer ID cannot be empty")
        self.output = output.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.cases = read_audit_manifest(self.manifest)
        if not self.cases:
            raise ValueError("audit manifest contains no frame cases")
        self.roi_center = (roi_center_x, roi_center_y)
        self.roi_radius = roi_radius
        self.support_size = support_size
        self.mark_pick_radius = mark_pick_radius
        self.state_path = self.output / f"reviewer_{self.reviewer_id}_session.json"
        self.state = self._load_or_create_state()
        self.index = self._resume_index()
        self.missed_click_mode = False
        self.manual_choice = "correct"

        self.fig, self.axes = plt.subplots(1, 3, figsize=(16, 6.2))
        self.fig.subplots_adjust(
            left=0.04, right=0.99, bottom=0.18, top=0.80, wspace=0.25
        )
        self._create_controls()
        self.fig.canvas.mpl_connect("button_press_event", self.onclick)
        self.fig.canvas.mpl_connect("key_press_event", self.onkey)
        self.render()
        if show:
            plt.show()

    def _create_controls(self) -> None:
        """Create clickable controls so the audit does not require shortcuts."""
        from matplotlib.widgets import Button

        def add_button(
            bounds: tuple[float, float, float, float], label: str, callback
        ) -> Button:
            button = Button(self.fig.add_axes(bounds), label)
            button.on_clicked(callback)
            return button

        y, height = 0.045, 0.065
        self.frame_buttons = {
            "ripple_present": add_button(
                (0.035, y, 0.105, height),
                "Ripple present",
                lambda _event: self._set_frame_label("ripple_present"),
            ),
            "no_ripple": add_button(
                (0.150, y, 0.105, height),
                "No ripple",
                lambda _event: self._set_frame_label("no_ripple"),
            ),
            "ambiguous": add_button(
                (0.265, y, 0.105, height),
                "Ambiguous",
                lambda _event: self._set_frame_label("ambiguous"),
            ),
            "unusable": add_button(
                (0.380, y, 0.105, height),
                "Unusable",
                lambda _event: self._set_frame_label("unusable"),
            ),
        }
        self.manual_buttons = {
            "correct": add_button(
                (0.035, y, 0.105, height),
                "Correct",
                lambda _event: self._set_manual_choice("correct"),
            ),
            "incorrect": add_button(
                (0.150, y, 0.105, height),
                "Incorrect",
                lambda _event: self._set_manual_choice("incorrect"),
            ),
            "uncertain": add_button(
                (0.265, y, 0.105, height),
                "Uncertain",
                lambda _event: self._set_manual_choice("uncertain"),
            ),
        }
        self.action_button = add_button(
            (0.555, y, 0.18, height), "Reveal marks", self._on_action
        )
        self.previous_button = add_button(
            (0.755, y, 0.10, height), "Previous", self._on_previous
        )
        self.quit_button = add_button(
            (0.875, y, 0.085, height), "Save & quit", self._on_quit
        )

    @staticmethod
    def _style_button(button, selected: bool) -> None:
        color = "#9FD5B3" if selected else "0.92"
        button.color = color
        button.ax.set_facecolor(color)

    def _set_frame_label(self, label: str) -> None:
        if self.case_state["stage"] != "blind":
            return
        self.case_state["frame_label"] = label
        if not self.case_state["started_utc"]:
            self.case_state["started_utc"] = _utc_now()
        self._save()
        self.render()

    def _set_manual_choice(self, status: str) -> None:
        self.manual_choice = status
        self.render()

    def _on_action(self, _event=None) -> None:
        if self.case_state["stage"] == "blind":
            self._reveal()
        else:
            self._complete_and_advance()

    def _on_previous(self, _event=None) -> None:
        if self.index > 0:
            self.index -= 1
            self.missed_click_mode = False
            self.render()

    def _on_quit(self, _event=None) -> None:
        import matplotlib.pyplot as plt

        self._save()
        plt.close(self.fig)
        print(f"Session saved to {self.state_path}")

    def _blank_case_state(self, case: dict[str, Any]) -> dict[str, Any]:
        return {
            "blind_frame_id": case["blind_frame_id"],
            "stage": "blind",
            "frame_label": "",
            "blind_clicks": [],
            "post_reveal_clicks": [],
            "manual_status": {
                row["manual_annotation_id"]: "unreviewed"
                for row in case["annotations"]
            },
            "review_complete": False,
            "started_utc": "",
            "revealed_utc": "",
            "completed_utc": "",
        }

    def _load_or_create_state(self) -> dict[str, Any]:
        case_ids = [case["blind_frame_id"] for case in self.cases]
        if self.state_path.is_file():
            state = json.loads(self.state_path.read_text())
            if state.get("manifest") != str(self.manifest):
                raise ValueError(
                    f"{self.state_path} belongs to a different audit manifest"
                )
            if state.get("case_ids") != case_ids:
                raise ValueError(
                    "audit manifest order/content changed since this session began"
                )
            return state
        return {
            "schema_version": 1,
            "reviewer_id": self.reviewer_id,
            "manifest": str(self.manifest),
            "case_ids": case_ids,
            "created_utc": _utc_now(),
            "updated_utc": _utc_now(),
            "cases": {
                case["blind_frame_id"]: self._blank_case_state(case)
                for case in self.cases
            },
        }

    def _resume_index(self) -> int:
        migrated = False
        for index, case in enumerate(self.cases):
            state = self.state["cases"][case["blind_frame_id"]]
            # Older sessions only set review_complete when the reviewer clicked
            # "Next frame".  If the window was closed after the final mark was
            # reviewed, restarting would therefore reopen an already validated
            # frame.  Treat those fully reviewed records as complete and move
            # on to the next untouched frame.
            if not state["review_complete"] and self._review_requirements_met(state):
                state["review_complete"] = True
                state["completed_utc"] = (
                    state["completed_utc"]
                    or self.state.get("updated_utc")
                    or _utc_now()
                )
                migrated = True
            if not state["review_complete"]:
                if migrated:
                    self._save()
                return index
        if migrated:
            self._save()
        return 0

    @staticmethod
    def _review_requirements_met(state: dict[str, Any]) -> bool:
        return state["stage"] == "revealed" and all(
            status != "unreviewed" for status in state["manual_status"].values()
        )

    @property
    def case(self) -> dict[str, Any]:
        return self.cases[self.index]

    @property
    def case_state(self) -> dict[str, Any]:
        return self.state["cases"][self.case["blind_frame_id"]]

    def _save(self) -> None:
        self.state["updated_utc"] = _utc_now()
        temporary = self.state_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.state, indent=2) + "\n")
        temporary.replace(self.state_path)
        self._write_csv_outputs()

    def _write_csv(self, path: Path, fields: list[str], rows: list[dict[str, Any]]):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def _write_csv_outputs(self) -> None:
        frame_rows, mark_rows, click_rows = [], [], []
        for case in self.cases:
            state = self.state["cases"][case["blind_frame_id"]]
            frame_rows.append(
                {
                    "reviewer_id": self.reviewer_id,
                    "blind_frame_id": case["blind_frame_id"],
                    "review_order": case["review_order"],
                    "frame_label": state["frame_label"],
                    "blind_ripple_click_count": len(state["blind_clicks"]),
                    "manual_mark_count": len(case["annotations"]),
                    "post_reveal_ripple_click_count": len(
                        state["post_reveal_clicks"]
                    ),
                    "manual_locations_revealed": state["stage"] == "revealed",
                    "review_complete": state["review_complete"],
                    "started_utc": state["started_utc"],
                    "revealed_utc": state["revealed_utc"],
                    "completed_utc": state["completed_utc"],
                }
            )
            for annotation in case["annotations"]:
                closest, distance = nearest_item(
                    annotation["x"], annotation["y"], state["blind_clicks"]
                )
                mark_rows.append(
                    {
                        "reviewer_id": self.reviewer_id,
                        "blind_frame_id": case["blind_frame_id"],
                        "manual_annotation_id": annotation[
                            "manual_annotation_id"
                        ],
                        "displayed_x": annotation["x"],
                        "displayed_y": annotation["y"],
                        "manual_location_status": state["manual_status"].get(
                            annotation["manual_annotation_id"], "unreviewed"
                        ),
                        "nearest_blind_click_id": (
                            closest["click_id"] if closest else ""
                        ),
                        "nearest_blind_click_distance_pixels": (
                            distance if closest else ""
                        ),
                    }
                )
            all_annotations = case["annotations"]
            for phase, clicks in (
                ("blind_discovery", state["blind_clicks"]),
                ("post_reveal", state["post_reveal_clicks"]),
            ):
                for click in clicks:
                    closest, distance = nearest_item(
                        click["x"], click["y"], all_annotations
                    )
                    click_rows.append(
                        {
                            "reviewer_id": self.reviewer_id,
                            "blind_frame_id": case["blind_frame_id"],
                            "click_id": click["click_id"],
                            "phase": phase,
                            "x": click["x"],
                            "y": click["y"],
                            "nearest_manual_annotation_id": (
                                closest["manual_annotation_id"] if closest else ""
                            ),
                            "nearest_manual_distance_pixels": (
                                distance if closest else ""
                            ),
                        }
                    )
        stem = f"reviewer_{self.reviewer_id}"
        self._write_csv(
            self.output / f"{stem}_frame_review.csv",
            list(frame_rows[0]),
            frame_rows,
        )
        self._write_csv(
            self.output / f"{stem}_manual_mark_review.csv",
            [
                "reviewer_id",
                "blind_frame_id",
                "manual_annotation_id",
                "displayed_x",
                "displayed_y",
                "manual_location_status",
                "nearest_blind_click_id",
                "nearest_blind_click_distance_pixels",
            ],
            mark_rows,
        )
        self._write_csv(
            self.output / f"{stem}_additional_ripple_clicks.csv",
            [
                "reviewer_id",
                "blind_frame_id",
                "click_id",
                "phase",
                "x",
                "y",
                "nearest_manual_annotation_id",
                "nearest_manual_distance_pixels",
            ],
            click_rows,
        )

    def _load_panels(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        target = _load_image(self.case["source_filename"])
        if target is None:
            raise FileNotFoundError(self.case["source_filename"])
        previous = _load_image(self.case["previous_source_filename"])
        following = _load_image(self.case["following_source_filename"])
        previous_difference = (
            target - previous if previous is not None else np.zeros_like(target)
        )
        following_difference = (
            following - target if following is not None else np.zeros_like(target)
        )
        return (
            _mad_display(target),
            _mad_display(previous_difference),
            _mad_display(following_difference),
        )

    def _draw_roi(self, axis) -> None:
        from matplotlib.patches import Circle

        axis.add_patch(
            Circle(
                self.roi_center,
                self.roi_radius,
                fill=False,
                edgecolor="white",
                linewidth=1.0,
                linestyle="--",
                alpha=0.7,
            )
        )

    def _draw_clicks(self, axis, clicks, *, color: str, prefix: str) -> None:
        for number, click in enumerate(clicks, 1):
            axis.scatter(
                [click["x"]],
                [click["y"]],
                s=95,
                marker="o",
                facecolors="none",
                edgecolors=color,
                linewidths=2,
            )
            axis.text(
                click["x"] + 4,
                click["y"] - 4,
                f"{prefix}{number}",
                color=color,
                fontsize=8,
                weight="bold",
            )

    def _draw_annotations(self, axis) -> None:
        from matplotlib.patches import Rectangle

        half = self.support_size / 2
        for number, annotation in enumerate(self.case["annotations"], 1):
            status = self.case_state["manual_status"].get(
                annotation["manual_annotation_id"], "unreviewed"
            )
            color = MARK_COLORS[status]
            x, y = annotation["x"], annotation["y"]
            axis.add_patch(
                Rectangle(
                    (x - half, y - half),
                    self.support_size,
                    self.support_size,
                    fill=False,
                    edgecolor=color,
                    linewidth=2,
                )
            )
            marker = {
                "unreviewed": "+",
                "correct": "o",
                "incorrect": "x",
                "uncertain": "D",
            }[status]
            scatter_options = {
                "marker": marker,
                "s": 95,
                "color": color,
                "linewidths": 2,
            }
            if marker in {"o", "D"}:
                scatter_options.pop("color")
                scatter_options.update(
                    {"facecolors": "none", "edgecolors": color}
                )
            axis.scatter([x], [y], **scatter_options)
            axis.text(
                x + 5,
                y - 5,
                f"M{number}",
                color="white",
                fontsize=8,
                weight="bold",
                bbox={
                    "facecolor": color,
                    "alpha": 0.75,
                    "edgecolor": "none",
                    "pad": 1,
                },
            )

    def render(self) -> None:
        panels = self._load_panels()
        titles = (
            "Source image (MAD display)",
            "Target minus previous frame",
            "Following frame minus target",
        )
        for axis, image, title in zip(self.axes, panels, titles):
            axis.clear()
            axis.imshow(image, cmap="gray", origin="upper", vmin=0, vmax=1)
            axis.set_title(title)
            axis.set_xlabel("x (column)")
            axis.set_ylabel("y (row)")
            self._draw_roi(axis)
            self._draw_clicks(
                axis,
                self.case_state["blind_clicks"],
                color="#00E5FF",
                prefix="B",
            )
            if self.case_state["stage"] == "revealed":
                self._draw_annotations(axis)
                self._draw_clicks(
                    axis,
                    self.case_state["post_reveal_clicks"],
                    color="#59FF69",
                    prefix="A",
                )

        blind_stage = self.case_state["stage"] == "blind"
        for label, button in self.frame_buttons.items():
            button.ax.set_visible(blind_stage)
            self._style_button(button, self.case_state["frame_label"] == label)
        for status, button in self.manual_buttons.items():
            button.ax.set_visible(not blind_stage)
            self._style_button(button, self.manual_choice == status)

        if blind_stage:
            instruction = (
                "BLIND DISCOVERY — manual marks hidden | left click every ripple; "
                "right click removes nearest | choose a frame label below, then Reveal"
            )
            frame_label = self.case_state["frame_label"]
            blind_clicks = self.case_state["blind_clicks"]
            if not frame_label:
                action_text, action_ready = "Choose a label", False
            elif frame_label == "ripple_present" and not blind_clicks:
                action_text, action_ready = "Click ripple(s)", False
            elif frame_label == "no_ripple" and blind_clicks:
                action_text, action_ready = "Remove clicks", False
            else:
                action_text, action_ready = "Reveal marks", True
            self.action_button.label.set_text(action_text)
        else:
            mode = "ON" if self.missed_click_mode else "OFF"
            remaining = sum(
                status == "unreviewed"
                for status in self.case_state["manual_status"].values()
            )
            instruction = (
                "MANUAL AUDIT — choose a status below, then left click each mark | "
                "right=incorrect, middle=uncertain | "
                f"m toggles add-missed mode ({mode}); z removes last added | "
                f"{remaining} mark(s) remain"
            )
            self.action_button.label.set_text(
                "Next frame" if remaining == 0 else f"Review {remaining} mark(s)"
            )
            action_ready = remaining == 0
        self._style_button(self.action_button, action_ready)
        label = self.case_state["frame_label"] or "not set"
        self.fig.suptitle(
            f"{self.case['blind_frame_id']} | {self.index + 1}/{len(self.cases)} | "
            f"blind frame label: {label}\n{instruction}",
            fontsize=11,
        )
        self.fig.canvas.draw_idle()

    def _new_click(self, phase: str, x: float, y: float) -> dict[str, Any]:
        count = len(self.case_state["blind_clicks"]) + len(
            self.case_state["post_reveal_clicks"]
        )
        return {
            "click_id": f"{self.case['blind_frame_id']}_C{count + 1:02d}",
            "x": round(float(x), 2),
            "y": round(float(y), 2),
            "phase": phase,
        }

    def onclick(self, event) -> None:
        if event.inaxes not in self.axes or event.xdata is None or event.ydata is None:
            return
        x, y = float(event.xdata), float(event.ydata)
        state = self.case_state
        if not state["started_utc"]:
            state["started_utc"] = _utc_now()
        if state["stage"] == "blind":
            if event.button == 1:
                state["blind_clicks"].append(self._new_click("blind", x, y))
                state["frame_label"] = "ripple_present"
            elif event.button == 3:
                closest, distance = nearest_item(x, y, state["blind_clicks"])
                if closest is not None and distance <= self.mark_pick_radius:
                    state["blind_clicks"].remove(closest)
            self._save()
            self.render()
            return

        if self.missed_click_mode:
            if event.button == 1:
                state["post_reveal_clicks"].append(
                    self._new_click("post_reveal", x, y)
                )
                self._save()
                self.render()
            return
        closest, distance = nearest_item(x, y, self.case["annotations"])
        if closest is None or distance > self.mark_pick_radius:
            print("Click closer to a manual center, or press m to add a missed ripple.")
            return
        status = {
            1: self.manual_choice,
            3: "incorrect",
            2: "uncertain",
        }.get(event.button)
        if status:
            state["manual_status"][closest["manual_annotation_id"]] = status
            if self._review_requirements_met(state):
                state["review_complete"] = True
                if not state["completed_utc"]:
                    state["completed_utc"] = _utc_now()
            self._save()
            self.render()

    def _reveal(self) -> None:
        state = self.case_state
        if not state["frame_label"]:
            print("Set the blind frame label first: p, n, a, or u.")
            return
        if state["frame_label"] == "ripple_present" and not state["blind_clicks"]:
            print("A ripple-present frame needs at least one blind ripple click.")
            return
        if state["frame_label"] == "no_ripple" and state["blind_clicks"]:
            print("Remove blind ripple clicks before labeling the frame no-ripple.")
            return
        state["stage"] = "revealed"
        state["revealed_utc"] = _utc_now()
        self._save()
        self.render()

    def _complete_and_advance(self) -> None:
        state = self.case_state
        if state["stage"] != "revealed":
            print("Press Enter to lock the blind decision and reveal manual marks.")
            return
        unreviewed = [
            value
            for value in state["manual_status"].values()
            if value == "unreviewed"
        ]
        if unreviewed:
            print(f"Review all manual marks first ({len(unreviewed)} remain).")
            return
        state["review_complete"] = True
        state["completed_utc"] = _utc_now()
        self._save()
        if self.index + 1 < len(self.cases):
            self.index += 1
            self.missed_click_mode = False
            self.render()
        else:
            print(f"Audit complete. Results saved in {self.output}")

    def onkey(self, event) -> None:
        key = (event.key or "").lower()
        if self.case_state["stage"] == "blind" and key in FRAME_LABELS:
            self._set_frame_label(FRAME_LABELS[key])
        elif self.case_state["stage"] == "blind" and key in {"enter", "return"}:
            self._reveal()
        elif self.case_state["stage"] == "revealed" and key == "m":
            self.missed_click_mode = not self.missed_click_mode
            self.render()
        elif self.case_state["stage"] == "revealed" and key == "z":
            if self.case_state["post_reveal_clicks"]:
                self.case_state["post_reveal_clicks"].pop()
                self._save()
                self.render()
        elif (
            self.case_state["stage"] == "revealed"
            and key in {"enter", "return", "right", "s"}
        ):
            self._complete_and_advance()
        elif key == "b":
            self._on_previous()
        elif key == "q":
            self._on_quit()


def run_audit_cli(arguments: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Blind discovery + revealed manual-location audit"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roi-center-x", type=float, default=212.5)
    parser.add_argument("--roi-center-y", type=float, default=203.5)
    parser.add_argument("--roi-radius", type=float, default=150)
    parser.add_argument("--support-size", type=int, default=41)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate and summarize the manifest without opening a window",
    )
    args = parser.parse_args(arguments)
    cases = read_audit_manifest(args.manifest)
    if args.dry_run:
        print(
            f"Valid audit manifest: {len(cases)} frames, "
            f"{sum(len(case['annotations']) for case in cases)} manual marks"
        )
        return
    ManualLocationAudit(
        args.manifest,
        args.reviewer,
        args.output,
        roi_center_x=args.roi_center_x,
        roi_center_y=args.roi_center_y,
        roi_radius=args.roi_radius,
        support_size=args.support_size,
    )
