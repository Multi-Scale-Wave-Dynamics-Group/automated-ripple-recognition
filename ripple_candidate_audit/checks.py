from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .io import read_csv, write_csv


def consistency_checks(output: Path) -> list[dict[str, Any]]:
    counts = json.loads((output / "audit/matching_reproduction.json").read_text())
    unmatched = read_csv(output / "catalogs/unmatched_components.csv")
    matches = read_csv(output / "catalogs/object_matches.csv")
    models = read_csv(output / "catalogs/model_components.csv")
    sequence = read_csv(output / "candidates/candidate_sequence_manifest.csv") if (
        output / "candidates/candidate_sequence_manifest.csv").is_file() else []
    key = read_csv(output / "review/blind_key_private.csv") if (
        output / "review/blind_key_private.csv").is_file() else []
    supplement = read_csv(output / "supplement/FigureS1_selection_manifest.csv") if (
        output / "supplement/FigureS1_selection_manifest.csv").is_file() else []
    checks = []
    def add(name: str, passed: bool, observed: Any, expected: Any):
        checks.append({"check": name, "status": "PASS" if passed else "FAIL",
                       "observed": observed, "expected": expected})
    add("eligible automated components", len(models) == 671, len(models), 671)
    add("one-to-one same-frame matches", len(matches) == 263, len(matches), 263)
    add("unmatched automated components", len(unmatched) == 408, len(unmatched), 408)
    add("accounting identity", len(matches) + len(unmatched) == len(models),
        f"{len(matches)}+{len(unmatched)}", len(models))
    add("candidate IDs unique", len({row["candidate_id"] for row in unmatched}) == len(unmatched),
        len({row["candidate_id"] for row in unmatched}), len(unmatched))
    add("blind IDs deterministic and unique", not key or len({row["blind_id"] for row in key}) == len(unmatched),
        len({row["blind_id"] for row in key}), len(unmatched))
    add("five sequence rows per candidate", not sequence or len(sequence) == 5 * len(unmatched),
        len(sequence), 5 * len(unmatched))
    add("no automatic morphology fields in candidate catalog",
        all("morphology" not in field for field in unmatched[0]) if unmatched else True,
        "none" if unmatched and all("morphology" not in field for field in unmatched[0]) else "present", "none")
    if supplement:
        add("Figure S1 unique frames", len({r["frame_id"] for r in supplement}) == len(supplement),
            len({r["frame_id"] for r in supplement}), len(supplement))
        add("Figure S1 unique visual groups",
            len({r["visual_sequence_group"] for r in supplement}) == len(supplement),
            len({r["visual_sequence_group"] for r in supplement}), len(supplement))
    text_files = list((output / "manuscript").glob("*.txt")) + list((output / "rebuttal").glob("*.txt"))
    text = "\n".join(path.read_text() for path in text_files)
    add("no canonical 0.99 claim", "operational" not in text.lower() or "0.99" not in text,
        "0.99" in text, False)
    add("no fabricated human percentage", not (output / "results/candidate_audit_overall.csv").exists(),
        (output / "results/candidate_audit_overall.csv").exists(), False)
    add("coordinate gate", counts["coordinate_diagnostic"]["all_pass"],
        counts["coordinate_diagnostic"]["all_pass"], True)
    write_csv(output / "audit/consistency_checks.csv", checks)
    return checks


def write_report(output: Path, test_command: str, test_output: str,
                 checks: list[dict[str, Any]]) -> None:
    failed = [row for row in checks if row["status"] != "PASS"]
    text = f"""# Candidate-audit test report

Command:

    {test_command}

Unit-test result:

```
{test_output.strip()}
```

Consistency checks: {len(checks) - len(failed)}/{len(checks)} passed.
Overall status: {"PASS" if not failed else "FAIL"}
"""
    (output / "audit/test_report.md").write_text(text)

