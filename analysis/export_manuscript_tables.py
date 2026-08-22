#!/usr/bin/env python3
"""Export manuscript-ready tables and cautious text snippets from CSV outputs."""

from __future__ import annotations

import argparse

import pandas as pd

from revision_utils import DEFAULT_CONFIG, ROOT, latex_table, load_config, write_text


def f(value: float, digits: int = 3) -> str:
    return "NA" if pd.isna(value) else f"{value:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    patch = pd.read_csv(ROOT / "revision_outputs/metrics/patch_metrics.csv").iloc[0]
    event = pd.read_csv(ROOT / "revision_outputs/metrics/event_metrics.csv").iloc[0]
    correlation = pd.read_csv(ROOT / "revision_outputs/metrics/daily_correlation.csv").iloc[0]
    seasonal = pd.read_csv(ROOT / "revision_outputs/metrics/seasonal_counts.csv")
    threshold = pd.read_csv(ROOT / "revision_outputs/metrics/threshold_sensitivity.csv") if (ROOT / "revision_outputs/metrics/threshold_sensitivity.csv").exists() else pd.DataFrame()
    write_text(latex_table(pd.DataFrame([event]).drop(columns=["definition_status"]), "Event metrics under the provisional matching definition.", "tab:event_metrics"), "revision_outputs/tables/table_event_metrics.tex")
    reported = config["manuscript_reported"]
    metrics_text = f"""# Metrics results text

## 1. Patch-level metrics paragraph

The currently recoverable saved result is a 194-patch validation evaluation, not the manuscript's independently identified test set. At the minimum-validation-loss SE-CNN epoch, accuracy was {f(patch.accuracy)}, ripple-class precision was {f(patch.precision)}, recall was {f(patch.recall)}, and F1-score was {f(patch.f1)} (TP={int(patch.true_positives)}, FP={int(patch.false_positives)}, TN={int(patch.true_negatives)}, FN={int(patch.false_negatives)}). These values should not replace the manuscript-reported test accuracy/precision/recall/F1 of {reported['patch_accuracy']:.2f}/{reported['patch_precision']:.2f}/{reported['patch_recall']:.2f}/{reported['patch_f1']:.2f} until the test predictions are supplied.

## 2. Event matching definition paragraph

Frame detections were provisionally linked when consecutive detections were separated by no more than one 2-min frame and 8 pixels in centroid distance. Manual and automated events were then assigned one-to-one when their time intervals overlapped and their mean centroids were within 20 pixels. Event recovery is the number of matched manual events divided by all manual events; automated agreement is the number of matched automated events divided by all automated events. These tolerances reproduce parts of the manuscript and legacy code but require author confirmation.

## 3. Event-count paragraph

The manuscript reports approximately 720 manual events, 952 automated events, and 650 overlaps. The available derived files and provisional linker yield {int(event.manual_events)} manual and {int(event.automated_events)} automated linked events with {int(event.matched_manual_events)} matches; these do not reproduce the manuscript values. We therefore retain the reported values as unverified and identify the authoritative event catalogs and matching implementation as required revision inputs.

## 4. Daily correlation paragraph

Under the provisional event definition and calendar-complete zero-filled daily series, Pearson correlation was r={f(correlation.pearson_r)} (p={f(correlation.p_value)}, n={int(correlation.n_valid_daily_points)} days). This differs from the manuscript's r=0.84 and must not replace it until the event definition is confirmed.

## 5. Seasonal-count paragraph

Using March–May, June–August, September–November, and December–February for spring, summer, autumn, and winter, respectively, the provisional counts were: {', '.join(f"{row.season} {int(row['SE-CNN'])} automated/{int(row.Manual)} manual" for _, row in seasonal.iterrows())}. These counts are descriptive sensitivity results, not confirmed replacements for the manuscript values.

## 6. Figure 6 local-time paragraph

Figure 6 reports event counts by America/Denver civil-time hour for each season. Because low-count seasons and the event linker introduce sampling uncertainty, the distributions are described without strong physical interpretation; peak bins and sample sizes are tabulated in the associated diagnostic.

## 7. Figure 7 lifetime-caution paragraph

The available manual catalog contains frame-level point annotations without authoritative event start and end times. The earlier figure assigned all manual annotations to the first duration bin, so it does not support a like-for-like lifetime comparison. The revised figure shows automated linked durations and explicitly marks manual durations as unavailable.

## 8. Probability-score interpretation paragraph

Sliding-window softmax outputs are treated as model scores. A score threshold of 0.99 is the stated catalog decision rule and the only score contour shown. No probability-calibration analysis is available, so the scores are not interpreted as calibrated occurrence probabilities.

## 9. Threshold-sensitivity paragraph

{('The saved 2003/2004 score maps were reprocessed from 0.70 to 0.99. Counts, recovery, automated agreement, daily correlation, and seasonal bias vary across this range; absolute values remain conditional on the provisional event linker.' if len(threshold) else 'Threshold-sensitivity results are pending execution of the supplied score-map reprocessing script.')}

## 10. MAD-normalization comparison paragraph

Raw, time-differenced, and MAD-normalized examples demonstrate the visual effect of preprocessing. A causal quantitative ablation is not available because the supplied model was trained for MAD-normalized inputs and matched alternative-preprocessing models/predictions were not supplied. Directly applying that model to raw inputs would be an invalid distribution-shift comparison.
"""
    write_text(metrics_text, "revision_outputs/manuscript_snippets/metrics_results_text.md")
    methods = """# Event matching methods text

For the reproducibility analysis, detections in successive 2-min frames were linked by a nearest-active-track rule when centroid separation was no greater than 8 pixels; a track accepted at most one detection per frame. Manual and automated event tracks were assigned one-to-one using minimum centroid distance when their time intervals overlapped and their mean centroids were within 20 pixels. The event recovery rate was defined as $N_{\mathrm{matched\ manual}}/N_{\mathrm{manual}}$, and automated agreement as $N_{\mathrm{matched\ automated}}/N_{\mathrm{automated}}$. These numerical choices are provisional pending author confirmation and should not be presented as the final manuscript method until confirmed.
"""
    write_text(methods, "revision_outputs/manuscript_snippets/event_matching_methods_text.md")
    captions = """# Figure caption updates

- **Figure 2:** Training and validation F1-score, validation precision, validation recall, and validation loss for the SE-CNN and baseline CNN. Open vermillion circles identify epochs with validation F1 decreases greater than 0.05. Curves are from the saved 194-patch validation split.
- **Figure 3:** Raw image, MAD-normalized image, and model-score contours. Blue contours show the score threshold 0.99. Bright-yellow stars mark manual annotations, dashed bright-yellow circles show the centered 150-pixel-radius region of each frame, and blue stars mark automated regions. Scores are not calibrated probabilities.
- **Figure 4:** (a) Daily manual and SE-CNN event counts. (b) Daily difference (SE-CNN minus manual), with zero indicated by the dashed line. Results use the stated event definition.
- **Figure 5:** (a) Seasonal manual and SE-CNN counts for spring (March–May), summer (June–August), autumn (September–November), and winter (December–February). (b) SE-CNN-minus-manual difference.
- **Figure 6:** Local-time event counts by season, with total sample size shown for each catalog. Times are America/Denver civil time.
- **Figure 7:** Automated linked-duration distributions by season. Manual durations are not shown because the supplied manual catalog lacks independently curated event start/end times.
- **Figure 8:** Image-plane first-to-last event motion directions in 30° bins. Percentages and sample sizes are shown; geographic direction requires projection verification.
"""
    write_text(captions, "revision_outputs/manuscript_snippets/figure_caption_updates.md")
    reviewer = """# Technical response summary for reviewers

We created a command-line revision workflow that exports patch confusion metrics, documents the exact event-matching formulas, rebuilds daily/seasonal/local-time/lifetime/direction source data, sweeps the saved model scores across seven thresholds, and regenerates figures with the Okabe–Ito palette. The audit identified three issues requiring correction or author input: saved training artifacts represent an 80/20 stochastic validation split rather than the manuscript's stated grouped 70/15/15 split; the stored catalog was extracted with code threshold 0.90 rather than the manuscript threshold 0.99; and manual frame annotations do not contain comparable lifetimes. Accordingly, no unsupported manuscript number or lifetime claim was silently retained. The revised Figure 4 uses stacked panels, Figure 7 explicitly states the manual-duration limitation, and all score language avoids assuming calibration or observer independence.
"""
    write_text(reviewer, "revision_outputs/manuscript_snippets/reviewer_response_metrics_summary.md")
    print("exported manuscript tables and snippets")


if __name__ == "__main__":
    main()
