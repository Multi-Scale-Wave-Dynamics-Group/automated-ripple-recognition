#!/usr/bin/env python3
"""Create a clearly separated revised manuscript copy without editing the source."""

from __future__ import annotations

import re
from pathlib import Path

from revision_utils import ROOT


def replace_paragraph(text: str, start: str, end: str, replacement: str) -> str:
    pattern = re.escape(start) + r".*?" + re.escape(end)
    # A callable replacement preserves LaTeX backslashes; a plain replacement
    # string would reinterpret ``\t`` and ``\r`` in commands such as
    # ``\textbf`` and ``\ref``.
    updated, count = re.subn(pattern, lambda _: replacement, text, count=1, flags=re.DOTALL)
    if count != 1:
        raise ValueError(f"could not replace paragraph starting {start!r}")
    return updated


def main() -> None:
    source = ROOT / "template_arxiv.tex"
    output_dir = ROOT / "manuscript_revised"
    output_dir.mkdir(parents=True, exist_ok=True)
    text = source.read_text(encoding="utf-8")
    text = text.replace("\\usepackage{wrapfig}", "\\usepackage{wrapfig}\n\\usepackage{lineno}")
    text = text.replace("\\begin{document}\n", "\\begin{document}\n\\linenumbers\n")
    text = text.replace("\\section{Discussion}", "\\section{Discussion and Summary}")
    text = text.replace("vanllia CNN", "baseline CNN").replace("vanilla CNN", "baseline CNN")
    replacements = {
        "F1score_comparison.png": "../revision_outputs/figures/fig2_training_curves_revised.pdf",
        "ripple_daily_difference.png": "../revision_outputs/figures/fig4_daily_counts_two_panel.pdf",
        "ripple_seasonal_total_2003_2004.png": "../revision_outputs/figures/fig5_seasonal_counts_colorblind.pdf",
        "ripple_seasonal_lt_2003_2004.png": "../revision_outputs/figures/fig6_local_time_counts_colorblind.pdf",
        "ripple_seasonal_lifetime_2003_2004.png": "../revision_outputs/figures/fig7_lifetime_distributions_revised.pdf",
        "ripple_seasonal_direction_2003_2004.png": "../revision_outputs/figures/fig8_direction_distributions_colorblind.pdf",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    example_pattern = r"\\begin\{figure\}\[t\].*?\\label\{fig:cnn-recognition\}\s*\\end\{figure\}"
    example = r"""\begin{figure}[t]
    \centering
    \includegraphics[width=\linewidth]{../revision_outputs/figures/fig3_detection_example_revised.pdf}
    \caption{Raw images, MAD-normalized images, and SE-CNN score contours for four example frames. Blue contours indicate the score threshold 0.99. Bright-yellow stars mark manual annotations, dashed bright-yellow circles show the centered 150-pixel-radius region of each frame, and blue stars mark automated regions. Scores are not assumed to be calibrated probabilities.}
    \label{fig:cnn-recognition}
\end{figure}"""
    text, count = re.subn(example_pattern, lambda _: example, text, count=1, flags=re.DOTALL)
    if count != 1:
        raise ValueError("could not replace Figure 3 block")
    old_captions = {
        "Training and validation F1-score curves for RippleSE (SE-CNN) and RippleCNN (baseline CNN) models across 30 epochs. The baseline CNN model reaches the early-stopping criterion after the training and validation losses converge and exhibit minimal further improvement.":
            "Training and validation F1-score, validation precision, validation recall, and validation loss for the SE-CNN and baseline CNN. Open vermillion circles identify validation F1 decreases greater than 0.05. Curves use the saved 194-patch validation split.",
        "Daily ripple counts and model–human detection differences over time (2003–2004). Teal circles represent daily ripple counts predicted by the machine learning model, red crosses denote human-annotated counts, and the black line shows the daily difference (Model - Human) referenced to the right axis. The dashed horizontal line indicates zero difference.":
            "Daily event comparison under the provisional linking rule. (a) Manual and SE-CNN daily counts. (b) Daily difference (SE-CNN minus manual), with the dashed line indicating zero.",
        "Seasonal ripple counts comparison between the model and human annotations. Bar charts show the total number of detected ripple events in each season (Spring, Summer, Autumn, Winter) for SE-CNN and human observations during 2003 and 2004.":
            "Seasonal counts under the provisional event rule for spring (March–May), summer (June–August), autumn (September–November), and winter (December–February). The second panel shows SE-CNN minus manual counts.",
        "Seasonal distribution of ripple occurrence as a function of local time (LT) hour for spring, summer, autumn, and winter. Bars show the number of detected ripple events in each LT bin, with green representing model detections and red representing human-identified events.":
            "Seasonal event counts by America/Denver civil-time hour. Manual annotations are orange and SE-CNN detections are blue; panel legends include sample sizes.",
        "Seasonal distribution of ripple lifetimes. Histograms present ripple event counts grouped by lifetime categories (0–5, 5–10, 10–20, 20–40, 40–60, 60–120, and 120+ minutes) for each season, comparing model detections (green) and human annotations (red).":
            "Automated linked-duration distributions by season. Manual durations are not shown because the supplied manual catalog lacks independently curated event start and end times.",
        "Seasonal distributions of ripple propagation directions derived from the automated detection model (green) and human annotations (red). Each panel shows the percentage of ripple motions within $30^\\circ$ azimuthal sectors for Spring, Summer, Autumn, and Winter, respectively.":
            "First-to-last image-plane event motion directions in $30^\\circ$ bins under the provisional linker. Orange denotes manual tracks and blue denotes SE-CNN tracks; geographic direction requires projection verification.",
    }
    for old, new in old_captions.items():
        text = text.replace(old, new)
    text = text.replace("objective quantification", "reproducible quantification")
    text = text.replace("objective metrics", "quantitative metrics")
    text = text.replace("objectively and efficiently", "reproducibly and efficiently")
    text = text.replace("more objective and scalable", "more consistent and scalable")
    text = text.replace("reliable and objective surrogate", "reproducible comparison tool")

    text = replace_paragraph(
        text,
        "The model was trained using binary cross-entropy loss",
        "between precision and recall, respectively.",
        "The model was trained using binary cross-entropy loss and Adam with the saved hyperparameters. \\textbf{TODO(author): reconcile the manuscript's image-grouped 70/15/15 train/validation/test description with the supplied configuration, which records a patch-level stratified 80/20 train/validation split and no independent test export.} Until that export is supplied, the reproducible repository metrics are described as validation results.",
    )
    text = replace_paragraph(
        text,
        "After training, the SE-CNN model was applied",
        "temporal evolution across the full airglow dataset.",
        "After training, the SE-CNN was applied with a 5-pixel sliding-window stride. The manuscript specifies a catalog score threshold of 0.99, within-frame merging below 8 pixels, and consecutive-frame event linking. \\textbf{TODO(author): confirm the exact temporal/spatial event-linking and manual-to-automated matching tolerances; the supplied legacy extraction code is set to threshold 0.90 and uses a different same-day grouping rule.} Model outputs are referred to as scores because calibration has not been established.",
    )
    text = replace_paragraph(
        text,
        "The performance of the SE-CNN and baseline CNN",
        "desirable for climatological completeness.",
        "The SE-CNN and baseline CNN validation histories are compared in Figure~\\ref{fig:cnn-SE-comparison}. The recoverable minimum-validation-loss SE-CNN confusion matrix contains 97 true positives, 3 false positives, 86 true negatives, and 8 false negatives (accuracy 0.943, ripple precision 0.970, recall 0.924, and F1-score 0.946; $n=194$). \\textbf{TODO(author): supply the independent test predictions before retaining or replacing the draft's reported test metrics.}",
    )
    text = replace_paragraph(
        text,
        "Event-level validation provides a physically meaningful assessment.",
        "subjective manual thresholds.",
        "Event-level validation requires an explicit event and matching definition. The draft reports approximately 720 manual events, 952 automated events, and 650 overlaps. \\textbf{TODO(author): supply the authoritative catalogs or matching output underlying these values.} The reproducible provisional linker does not recover those counts, so they are not treated as verified results in this revision copy.",
    )
    text = replace_paragraph(
        text,
        "Temporal variability is reproduced with high fidelity.",
        "enhanced sensitivity.",
        "Daily counts are shown in Figure~\\ref{fig:ripple_direction}. Under the explicitly provisional event linker, the calendar-complete daily correlation is reported only as a sensitivity result; it must not replace the draft's $r=0.84$ until the authoritative event definition is confirmed.",
    )
    text = replace_paragraph(
        text,
        "Seasonal statistics show consistent large-scale structure.",
        "reported by \\cite{li2017characteristics}.",
        "Seasonal counts use spring (March--May), summer (June--August), autumn (September--November), and winter (December--February). Figure~\\ref{fig:seasonal_ripple} reports provisional counts and differences; physical interpretation is deferred until the event catalogs and linker are confirmed.",
    )
    text = replace_paragraph(
        text,
        "Lifetime distributions further demonstrate consistency.",
        "shorter segments.",
        "The available manual catalog contains frame-level point annotations without independently curated start and end times. The previous plotting code assigned every manual point to the first lifetime bin; therefore Figure~\\ref{fig:lifetime} now shows only automated linked durations and no manual--automated lifetime-equivalence claim is made.",
    )
    output = output_dir / "template_arxiv_revised.tex"
    output.write_text(text, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
