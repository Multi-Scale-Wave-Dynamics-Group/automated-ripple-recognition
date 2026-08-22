from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ripple_audit.manual_review import (
    ManualLocationAudit,
    nearest_item,
    read_audit_manifest,
)


def test_nearest_item():
    items = [{"x": 10, "y": 10, "name": "a"}, {"x": 30, "y": 30, "name": "b"}]
    item, distance = nearest_item(13, 14, items)
    assert item["name"] == "a"
    assert distance == 5


def test_audit_manifest_groups_annotations(tmp_path: Path):
    path = tmp_path / "audit.csv"
    path.write_text(
        "blind_frame_id,manual_annotation_id,centroid_x,centroid_y,"
        "source_filename,previous_source_filename,following_source_filename,"
        "review_order\n"
        "F2,M2,2,3,/two.nc,,,2\n"
        "F1,M1,4,5,/one.nc,,,1\n"
        "F1,M3,6,7,/one.nc,,,1\n"
    )
    cases = read_audit_manifest(path)
    assert [case["blind_frame_id"] for case in cases] == ["F1", "F2"]
    assert len(cases[0]["annotations"]) == 2
    assert cases[0]["annotations"][1]["manual_annotation_id"] == "M3"


def test_clickable_choices_and_next_frame(tmp_path: Path, monkeypatch):
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    manifest = tmp_path / "audit.csv"
    manifest.write_text(
        "blind_frame_id,manual_annotation_id,centroid_x,centroid_y,"
        "source_filename,previous_source_filename,following_source_filename,"
        "review_order\n"
        "F1,M1,10,12,/one.nc,,,1\n"
        "F2,M2,20,22,/two.nc,,,2\n"
    )
    monkeypatch.setattr(
        ManualLocationAudit,
        "_load_panels",
        lambda self: (np.zeros((32, 32)),) * 3,
    )
    audit = ManualLocationAudit(
        manifest, "test", tmp_path / "results", show=False
    )
    try:
        audit._set_frame_label("no_ripple")
        audit._on_action()
        assert audit.case_state["stage"] == "revealed"
        assert audit.action_button.label.get_text() == "Review 1 mark(s)"

        audit._set_manual_choice("uncertain")
        audit.onclick(
            SimpleNamespace(
                inaxes=audit.axes[0],
                xdata=10,
                ydata=12,
                button=1,
            )
        )
        assert audit.case_state["manual_status"]["M1"] == "uncertain"
        assert audit.case_state["review_complete"]
        assert audit.action_button.label.get_text() == "Next frame"

        audit._on_action()
        assert audit.index == 1
        assert audit.case["blind_frame_id"] == "F2"
    finally:
        plt.close(audit.fig)


def test_restart_skips_fully_reviewed_legacy_frame(tmp_path: Path, monkeypatch):
    import json
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    manifest = tmp_path / "audit.csv"
    manifest.write_text(
        "blind_frame_id,manual_annotation_id,centroid_x,centroid_y,"
        "source_filename,previous_source_filename,following_source_filename,"
        "review_order\n"
        "F1,M1,10,12,/one.nc,,,1\n"
        "F2,M2,20,22,/two.nc,,,2\n"
    )
    monkeypatch.setattr(
        ManualLocationAudit,
        "_load_panels",
        lambda self: (np.zeros((32, 32)),) * 3,
    )
    output = tmp_path / "results"
    first = ManualLocationAudit(manifest, "test", output, show=False)
    state_path = first.state_path
    try:
        # Reproduce a session written by the old GUI: validation is finished,
        # but the reviewer quit before pressing "Next frame".
        first.case_state["stage"] = "revealed"
        first.case_state["frame_label"] = "ripple_present"
        first.case_state["manual_status"]["M1"] = "correct"
        first._save()
    finally:
        plt.close(first.fig)

    saved = json.loads(state_path.read_text())
    saved["cases"]["F1"]["review_complete"] = False
    saved["cases"]["F1"]["completed_utc"] = ""
    state_path.write_text(json.dumps(saved))

    restarted = ManualLocationAudit(manifest, "test", output, show=False)
    try:
        assert restarted.index == 1
        assert restarted.case["blind_frame_id"] == "F2"
        assert restarted.case_state["stage"] == "blind"
        assert restarted.state["cases"]["F1"]["review_complete"]
    finally:
        plt.close(restarted.fig)
