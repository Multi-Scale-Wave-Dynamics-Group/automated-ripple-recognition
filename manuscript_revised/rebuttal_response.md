# Response to Reviewers

## “Automated Classification of Ripple-Scale Structures in Mesospheric Airglow Images Using Convolutional Neural Networks”

Jiahui Hu et al.

We thank both reviewers for their careful and constructive assessments. Their comments prompted a complete audit of the training, validation, coordinate, event-linking, and figure lineages. That audit showed that several claims in the original submission were stronger than the recoverable evidence. We therefore narrowed the paper from a validated ripple climatology to an evaluation of a patch-classification and candidate-localization workflow. In particular, we removed the reported 90% event recovery, 32% event excess, daily correlation, manual–automated lifetime agreement, and causal seasonal interpretation. We also distinguish ripple-scale image morphology from its physical origin: imagery alone cannot determine whether a structure is an instability feature, part of gravity-wave breaking, or a secondary gravity wave.

The principal new quantitative result is a corrected 12-run, 2 × 2 ablation crossing MAD and conventional normalization with an SE-CNN and a matched baseline CNN. Three repeated, observing-night-grouped train/validation/test partitions were used. The reconstructed data contain 725 manually centered positive patches and 725 spatially separated background patches. These backgrounds were not independently adjudicated as difficult negatives, which is now stated as a limitation. On the grouped test partitions, MAD + SE-CNN obtained F1 = 0.825 ± 0.053 and PR-AUC = 0.924 ± 0.039; conventional normalization + SE-CNN obtained F1 = 0.809 ± 0.016 and PR-AUC = 0.921 ± 0.021. The corresponding baseline-CNN F1 scores were 0.719 ± 0.063 and 0.715 ± 0.026. Thus, the reconstructed experiment supports the SE architecture on these data, but does not establish a stable independent advantage of MAD normalization.

We also corrected the manual-coordinate transform and re-audited the archived score maps at the manuscript threshold of 0.99. The archive contains only 469 manually selected positive frames, with 725 manual support locations and 841 retained automated regions. A retained component intersected 353/725 (48.7%) of the original 41 × 41 manual support boxes, and 297/841 (35.3%) automated regions intersected at least one manual support. Exact annotation-pixel containment was 209/725 (28.8%). These are conditional, same-frame localization results on positive frames; they do not measure specificity, quiet-frame false alarms, physical-event recovery, or full-archive seasonal occurrence. The revised paper uses precisely that interpretation.

## Response to Reviewer 1

### General presentation, completeness, and line numbering

**Comment.** Please add line numbers and address missing references, unreferenced figures, and misleading or incomplete statements.

**Response.** We agree. Continuous line numbering is enabled in the revised source. The Methods now define the architecture, normalization, patch construction, data partitions, model score, spatial localization criterion, and the distinction between frame-, region-, and event-level counting. Every retained figure is cited in the text, figure captions identify the counting unit and evaluation cohort, and the unsupported climatological figures and interpretations have been removed from the evidentiary core. Terminology and claims were audited throughout the Abstract, Results, and Discussion.

**Change in the manuscript.** We expanded the Methods and rewrote the Abstract, Results, and Discussion around the grouped patch ablation and conditional positive-frame localization audit. The final section is titled “Discussion and Summary.”

### Additional automated detections and example cases

**Comment.** The original manuscript attributed the larger automated count to better selection capability. Please show examples and determine whether those detections are real ripples.

**Response.** The audit does not support that attribution. The old seasonal products compared unlike counting units—957 same-day spatial groups and 725 manual frame-level points—and were generated only from 469 frames already selected for containing manual annotations. They could neither establish physical event counts nor reveal deployment false alarms. In a deterministic 24-region frame-level pilot drawn from those manually positive frames, Reviewer A classified 15 regions as clear ripple-like, 4 as ambiguous, and 5 as non-ripple or artifact. This single-reviewer pilot is neither an event-level nor full-archive sample, and Reviewer B review and adjudication remain incomplete. We therefore do not use these preliminary percentages to estimate the fraction of real additional events, do not report them as consensus results, and do not use selected examples as quantitative validation.

**Change in the manuscript.** The 952-versus-720 comparison, 32% excess, “enhanced sensitivity” explanation, and confirmatory visual-inspection statement were removed. Unmatched outputs are called candidate regions and are explicitly described as requiring independent review.

### MAD normalization versus network architecture

**Comment.** Is the difference caused by the network or by MAD normalization, and does MAD improve human visibility?

**Response.** We addressed the model question with the corrected repeated 2 × 2 ablation. Across the reconstructed grouped test partitions, the SE-CNN exceeded the matched baseline under both normalizations: F1 increased from 0.719 to 0.825 with MAD and from 0.715 to 0.809 with conventional normalization. In contrast, SE-CNN performance under MAD and conventional normalization was similar (F1 0.825 versus 0.809; PR-AUC 0.924 versus 0.921), and full-image candidate rates varied substantially among repeats. The current evidence therefore supports the architecture comparison more clearly than a general MAD advantage.

Human visibility is a different endpoint. Raw, differenced, and MAD-normalized examples can illustrate preprocessing, but model performance cannot establish what a person sees. Because a blinded crossover visibility review has not been completed, we make no human-visibility claim.

**Change in the manuscript.** We added the repeated ablation and report means and standard deviations over three grouped partitions. We removed claims that MAD necessarily reveals otherwise invisible ripples or that model detections demonstrate improved human visibility.

### Autumn discrepancy and seasonal interpretation

**Comment.** Why was the automated–manual difference concentrated in autumn?

**Response.** The original comparison cannot answer this question because it mixed counting units and used a manual-positive-frame cohort. A corrected provisional event audit does place the largest raw discrepancy in autumn, but it remains conditional on manual-catalog nights, an unvalidated score threshold, and provisional linking rules. The effect also changes across model repeats and preprocessing configurations. These facts favor methodological explanations—coverage, image conditions, thresholding, coordinate handling, and event fragmentation—over a physical attribution. No winds, temperatures, tides, or multi-instrument observations were analyzed to test a dynamical cause.

**Change in the manuscript.** We removed the autumn climatology claim and all causal explanations involving background winds, tides, stability, or gravity-wave filtering. Seasons are defined as March–May, June–August, September–November, and December–February only where diagnostic sensitivity results are discussed.

### Test representativeness, hard negatives, and patch-selection robustness

**Comment.** Why did the apparent over-detection not occur in the test set? Did the test set contain comparable patches, and how robust are the results to patch selection?

**Response.** The recoverable legacy directory contains 526 ripple and 447 non-ripple patches, but no source-image, night, event, selection-method, or semantic-negative provenance. The saved code makes a stratified patch-level 80/20 split rather than the image-grouped 70/15/15 split stated in the original paper. Consequently, leakage and negative-set representativeness cannot be assessed for that legacy result.

For the new ablation we reconstructed 725 positive and 725 spatially separated background patches and grouped complete observing nights and event unions across three partitions. This corrects direct night/event leakage in the reconstructed experiment. It does not create an independently adjudicated hard-negative set: clouds, stars, image edges, large-scale waves, and detector artifacts are not reliably categorized. We therefore report the grouped patch results but do not claim robustness to hard-negative composition, patch resampling, or full-night deployment.

**Change in the manuscript.** The “approximately 1,500 samples per class,” random-sampling, and independent legacy-test claims were removed. The revised text reports the exact reconstructed sample counts, split unit, repeats, and negative-label limitation.

### Baseline CNN and unstable validation F1

**Comment.** Explain the baseline CNN and the large validation F1 drops.

**Response.** The baseline uses the same six-layer convolutional backbone but omits SE recalibration; it is an architecture comparator and is not used as the final catalog model. In the archived training history, the largest SE-CNN F1 decreases at epochs 5, 9, and 11 were recall-driven (ΔF1 = −0.416, −0.346, and −0.237; Δrecall = −0.320, −0.294, and −0.201). The legacy validation pipeline applied random rotations up to 180° during validation, causing the evaluated inputs to change from epoch to epoch; the small 194-patch split amplified this variability.

**Change in the manuscript.** “Vanilla CNN” was replaced by “baseline CNN,” its role is defined, and the revised training-history figure shows precision, recall, F1, and loss. The text identifies stochastic validation augmentation as a flaw in the legacy evaluation rather than a physical/model result.

### Spatial coincidence and event recovery

**Comment.** Define spatial coincidence and the stated 90% event-recovery metric.

**Response.** Event recovery would be the number of unique manual events assigned one-to-one to an automated event divided by the total number of manual events. However, the 650 matches supporting the reported 90% value cannot be reproduced. The tested provisional event workflow links successive detections with an 8-pixel centroid gate and matches overlapping tracks one-to-one with a 20-pixel gate, but those values are not an author-validated physical event definition. We therefore removed the 90% result.

For the recoverable legacy data we instead report a frame-localization audit whose rule is fully specified: at score threshold 0.99, an annotation is supported when a retained connected-component mask intersects its corrected-coordinate 41 × 41 support box in the same frame. The two incidence denominators are reported separately because one broad component may intersect multiple supports. Exact point containment is retained as a stricter sensitivity analysis.

**Change in the manuscript.** The revised Results separate conditional frame localization from event and deployment validation, define all denominators, and do not present provisional event counts as findings.

### Figures, colors, local time, lifetimes, and objectivity language

**Comment.** Improve and discuss Figures 4–8, avoid red/green combinations, explain the absence of manual durations above five minutes, and remove repeated claims that the network is more objective.

**Response.** Revised figures use the Okabe–Ito palette, thicker lines, larger markers, and redundant marker/line encodings. More importantly, the audit showed that the old manual lifetime histogram was not a duration measurement: every manual point was assigned to the first duration bin. The source catalog has no independently curated start and end times. We therefore removed the manual–automated lifetime comparison. Local-time, propagation-direction, and seasonal event plots depend on a provisional event linker and are not treated as validated physical results.

The model applies a repeatable learned rule, but it inherits the labels, sampling decisions, preprocessing, and thresholds chosen by people. We use “repeatable” or “scalable,” not “objective,” and explicitly state those dependencies.

**Change in the manuscript.** The invalid lifetime claim and causal direction/local-time interpretations were removed. No manual duration distribution is shown. Color and layout improvements are retained for the methodological figures.

### Comparison with earlier studies

**Comment.** Compare the results with other ripple studies and support the discussion with citations.

**Response.** We agree with the requested comparison, but the audit changes what can responsibly be compared. Because the present work does not establish a full-archive event climatology, we do not claim agreement or disagreement in seasonal occurrence, duration, or direction with prior physical studies. The revised Discussion instead compares measurement targets: patch classification, object localization, event construction, and physical attribution are distinct endpoints, and differences in site, observing period, preprocessing, threshold, event definition, and auxiliary measurements prevent a direct climatological comparison at this stage.

**Change in the manuscript.** Unsupported cross-study and dynamical statements were removed; the scope is now methodological validation and its limits.

## Response to Reviewer 2

### Algorithm description and accessibility

**Comment.** Describe the algorithm in substantially more detail for airglow researchers who may wish to apply it.

**Response.** We expanded the description of the 41 × 41 patch construction, six convolutional layers (16, 32, 32, 64, 64, and 128 filters), 3 × 3 kernels, stride and padding, batch normalization, rectified linear unit (ReLU), pooling, fully connected classifier, and SE squeeze, excitation, and channel-scaling operations. A channel is defined as one learned feature map; (C), (H), and (W) denote channel count, height, and width. We specify the spatial median/MAD operation, clipping, 5-pixel sliding-window stride, binary training labels, score threshold, component extraction, coordinate convention, and evaluation units.

**Change in the manuscript.** The architecture description and SE equations were expanded, and model output is consistently called a score rather than a probability.

### Morphology versus physical origin

**Comment.** Ripple-scale structures can be secondary gravity waves; horizontal wavelength alone does not identify the physical mechanism.

**Response.** We agree. The classifier detects image morphology and cannot distinguish an instability feature, gravity-wave breaking signature, or secondary gravity wave without auxiliary measurements. We therefore use “ripple-scale structure” for the target and reserve physical attribution for studies with appropriate wind, temperature, or multi-instrument evidence.

**Change in the manuscript.** The Abstract, Introduction, Results, title framing, and Discussion no longer equate every detected structure with instability or gravity-wave breaking.

### Abbreviations, camera geometry, and OH emission altitude

**Comment.** Define abbreviations and report camera field of view, maximum zenith angle, physical patch size, and suitable OH-layer references.

**Response.** You Only Look Once (YOLO), all-sky imaging (ASI), charge-coupled device (CCD), convolutional neural network (CNN), squeeze-and-excitation (SE), and median absolute deviation (MAD) are expanded at first use. The camera has a nominal approximately 180° fisheye field of view. A scientifically usable zenith-angle mask and projection calibration were not recoverable. Because fisheye scale is position-dependent, assigning one physical dimension to a 41 × 41 patch would be misleading. The revised text reports the pixel dimensions and this limitation rather than an unsupported kilometre value. It also describes the OH emission altitude as nominal and variable rather than a fixed geometric surface.

**Change in the manuscript.** The “roughly fixed km-scale area” statement and unsupported maximum-zenith-angle implication were removed.

### Time differencing and MAD normalization

**Comment.** Explain time differencing, which waves it enhances or suppresses, and whether the median is computed over space or time.

**Response.** The recoverable normalization computes the median and MAD spatially over all finite pixels in each patch or frame; it is not a temporal median. The archived data are described as approximately two-minute signed differences, but the repository does not establish whether the stored image variable is raw or already differenced upstream. We therefore distinguish the verified normalization from the unverified upstream differencing provenance. Conceptually, differencing suppresses static or slowly varying backgrounds and enhances translating or evolving structure; slowly evolving waves may be attenuated, while rapid motion may produce paired positive/negative features or decorrelation. It changes the measurement selection function and is not a neutral visualization step.

**Change in the manuscript.** The spatial scope and exact MAD equation are stated. The differencing discussion is explicitly qualified by the unresolved upstream provenance.

### Figure legibility and model-score interpretation

**Comment.** Improve figure legibility and clarify whether outputs are probabilities.

**Response.** Training labels are binary. A sigmoid/softmax output is a ranking and thresholding score and is not automatically a calibrated probability of physical ripple occurrence. The repeated experiment reports Brier score and expected calibration error descriptively, but no operational probability calibration is claimed. Figure contours and captions therefore use “model score.” Revised plots use thicker nonwhite contours, larger symbols, and color-vision-accessible colors.

**Change in the manuscript.** Probability language was replaced by score language, and visualization thresholds are distinguished from the 0.99 threshold used only for the legacy conditional localization audit.

### Seasonal, local-time, lifetime, and direction results

**Comment.** Discuss Figures 4–7, define seasons, compare with prior studies, and avoid unsupported physical attribution.

**Response.** The current audit does not validate a full-archive physical event catalog. The provisional workflow produces 503 manual and 9,956 automated tracks with 123 matches, not the originally reported 720, 952, and 650, and candidate rates vary strongly among model repeats. Those numbers diagnose sensitivity to thresholding and linking; they are not adopted as climatological results. We consequently removed seasonal ranking, local-time peaks, lifetime agreement, propagation anisotropy, and causal atmospheric interpretation from the principal findings. Where seasons occur in diagnostic material they are defined as spring (March–May), summer (June–August), autumn (September–November), and winter (December–February).

**Change in the manuscript.** The paper no longer claims a validated event climatology. It explains what additional evidence is needed: a locked operating point, complete-archive exposure, an author-validated event definition, adjudicated hard negatives and unmatched candidates, and auxiliary observations for physical attribution.

### Final section title

**Comment.** Rename the final section “Discussion and Summary.”

**Response.** Implemented.

## Summary of the revised evidentiary claims

The revised manuscript makes four bounded claims. First, the SE-CNN outperforms the matched baseline CNN on the reconstructed, observing-night-grouped patch task under both tested normalizations. Second, MAD and conventional normalization yield similar mean SE-CNN patch discrimination in this experiment, so a general MAD advantage is not established. Third, the archived score maps provide conditional localization information on manually selected positive frames, not event-level or deployment validation. Fourth, the current data and human review do not support claims about additional physical ripples, a full-archive climatology, manual–automated lifetime agreement, or a unique physical generation mechanism.

We appreciate the reviewers’ comments. They led to a substantially more transparent paper whose conclusions now match the recoverable data and analysis lineage.
