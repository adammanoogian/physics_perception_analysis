# Physics Prediction Task: Methods and Results

**Analysis Version**: V5
**Date**: January 2025
**N**: 29 participants, 2,335 trials

---

## Abstract

This study investigated how individuals with varying levels of psychotic-like experiences predict physical outcomes in collision events with systematic physics violations. Twenty-nine participants completed a physics prediction task while we systematically manipulated five physical properties (egress angle, object overlap, temporal delay, mass ratio, and size ratio). Participants were assessed on three validated psychometric scales (PDI, SPQ-BRU, CAPS). We employed multiple analytic approaches including mixed-effects regression, k-means clustering on psychometric subscales, mouse trajectory analysis, and principal component analysis. Results revealed significant effects of physics violations on prediction accuracy, with individual differences in psychometric profiles associated with distinct performance patterns and decision-making styles.

---

## Method

### Participants

Twenty-nine participants (after quality control exclusions) completed the physics prediction task. All participants provided informed consent and completed three validated psychometric assessments measuring psychotic-like experiences.

### Psychometric Assessments

#### Peters Delusion Inventory (PDI)
The 21-item PDI (Peters et al., 2004) assesses delusional ideation. For each item, participants indicate binary endorsement (yes/no) and, if endorsed, rate three dimensions: distress, preoccupation, and conviction (each on a 5-point scale). We computed four subscales: Endorsement (count of endorsed items), Distress (sum of distress ratings), Preoccupation (sum of preoccupation ratings), and Conviction (sum of conviction ratings).

#### Schizotypal Personality Questionnaire - Brief Revised Updated (SPQ-BRU)
The 32-item SPQ-BRU (Davidson et al., 2016) measures schizotypal personality traits on a 5-point Likert scale (0-4). Following the validated factor structure, we computed four subscales: Paranoid/Suspiciousness (items 1-6), Negative/Interpersonal (items 7-12), Disorganized/Odd (items 13-20), and Cognitive-Perceptual (items 21-32).

#### Cardiff Anomalous Perceptions Scale (CAPS)
The 32-item CAPS (Bell et al., 2006) assesses anomalous perceptual experiences. Similar to the PDI, participants indicate binary endorsement and rate distress, intrusiveness, and frequency for endorsed items. We computed four subscales: Endorsement, Distress, Intrusiveness, and Frequency.

### Physics Prediction Task

#### Stimuli and Procedure
On each trial, participants observed two circular objects collide in a physics simulation. Following the collision, participants: (1) indicated the predicted final location of the target object via mouse click, and (2) rated their confidence on a continuous scale (0-100). Trials were presented in a randomized order across seven experimental blocks.

#### Experimental Manipulations
We systematically varied five physical properties relative to natural physics:

1. **Egress angle**: The post-collision trajectory angle (±15°, ±7.5°, ±4.5°, or 0° deviation from natural physics)
2. **Object overlap**: The degree of object interpenetration at collision (0.75, 0.90, 1.00, 1.10, or 1.25 times natural physics)
3. **Temporal delay**: Delay between collision and object separation (0, 1, 2, 3, 4, or 5 units)
4. **Mass ratio**: Ratio of object masses (0.6, 1.0, or 1.4)
5. **Size ratio**: Ratio of object sizes (0.71, 1.00, or 1.30)

These manipulations were organized into seven condition groups: control natural physics, egress only, overlap only, temporal only, size × mass, overlap × egress, and temporal × egress.

#### Dependent Variables

**Primary Performance Metrics:**
- *Absolute error*: Unsigned Euclidean distance between predicted and physics-aligned locations (normalized units, where 1.0 = screen height)
- *Directional error*: Signed prediction error accounting for physics-aligned vs. physics-violating endpoint separation, with winsorization at ±5 to handle outliers from small endpoint separations (see Technical Notes)
- *Confidence*: Self-reported confidence rating (0-100 scale)

**Mouse Trajectory Metrics:**
Mouse trajectories were extracted from initiation to final click (scripts/analysis/02.2_extract_mouse_trajectories.py) and characterized by:
- Trajectory curvature (area under curve)
- Maximum perpendicular deviation from straight-line path
- Number of direction reversals
- Response initiation time
- Total movement duration

### Data Quality Control

Participants were excluded if they: (1) failed to complete all experimental blocks, (2) showed response times <100ms or >30s on >20% of trials, or (3) showed non-engagement patterns (e.g., clicking in same location repeatedly). Details are provided in script 01.4_participant_timing_quality.py. Of the initial sample, 29 participants met all quality criteria (2,335 trials total).

**Critical Data Correction (January 2025):** A physics conditions labeling bug was identified and corrected affecting 69.6% of trials. The bug resulted from an indexing offset between experimental design specifications and actual generated physics paths. All analyses in this report use the corrected physics conditions extracted directly from the physics simulation data. See `docs/00_current_todos/` for full technical details of the correction.

### Coordinate System and Normalization

All spatial coordinates used PsychoPy's "height" normalization where 1.0 normalized unit equals the screen height in pixels. For standard 1920×1080 displays, 1.0 = 1080 pixels, thus 0.01 = 10.8 pixels. This normalization enables comparison across different display resolutions.

---

## Analytic Approach

### Analysis 1: Hallucinatory Quotient - Psychometric Clustering

#### Method
To identify distinct psychometric subtypes, we performed k-means clustering on standardized subscale scores. We first computed all 12 subscales (4 SPQ + 4 PDI + 4 CAPS) for each participant and standardized them to z-scores. We then applied k-means clustering with k ranging from 2 to 6 and selected the optimal number of clusters using the silhouette method. The k-means algorithm (scikit-learn, random_state=42, n_init=50) was run with 50 random initializations to ensure stable solutions. Cluster stability was assessed via bootstrapping (1000 iterations). Implementation: scripts/analysis/04.5_hallucinatory_quotient_pca_clustering.py.

#### Results
Silhouette analysis indicated an optimal two-cluster solution (Figure: `figures/v5/hallucinatory_quotient/optimal_clusters.png`). Cluster 1 (*n* = 16, 57%) showed elevated scores across all psychometric subscales, while Cluster 2 (*n* = 12, 43%) showed lower scores (Figure: `figures/v5/hallucinatory_quotient/cluster_radar_plot.png`; `figures/v5/hallucinatory_quotient/cluster_comparison_bars.png`).

**Cluster Profiles:**

| Subscale | Cluster 1: High Psychometric (*n*=16) | Cluster 2: Low Psychometric (*n*=12) |
|----------|--------------------------------------|-------------------------------------|
| **SPQ Subscales** |
| Paranoid/Suspiciousness | *M* = 15.50, *SD* = 2.83 | *M* = 6.58, *SD* = 3.18 |
| Negative/Interpersonal | *M* = 14.75, *SD* = 4.86 | *M* = 7.00, *SD* = 4.24 |
| Disorganized/Odd | *M* = 23.62, *SD* = 6.25 | *M* = 12.50, *SD* = 4.01 |
| Cognitive-Perceptual | *M* = 20.25, *SD* = 7.83 | *M* = 10.33, *SD* = 5.69 |
| **PDI Subscales** |
| Endorsement | *M* = 5.31, *SD* = 3.09 | *M* = 1.50, *SD* = 1.45 |

Cluster 1 showed substantially higher scores on all dimensions, with the largest differences in paranoid ideation (Cohen's *d* = 2.95) and PDI endorsement (Cohen's *d* = 1.54). This two-cluster structure was used in all subsequent analyses comparing psychometric groups. PCA visualization of the cluster structure in subscale space is shown in `figures/v5/hallucinatory_quotient/pca_analysis.png`.

---

### Analysis 2: Main Effects of Physics Manipulations

#### Method
To assess how physics violations affected prediction accuracy, we conducted mixed-effects linear regression models predicting absolute error from each manipulation dimension. Models included manipulation level as a fixed effect and participant as a random intercept to account for repeated measures. Models were fit using maximum likelihood estimation (Python statsmodels). We report regression coefficients (β), standard errors, and *p*-values. Statistical significance was evaluated at α = .05 with Bonferroni correction for multiple comparisons (5 manipulations: α_corrected = .01).

#### Results

**Overall Performance:**
Across all trials, participants showed moderate prediction accuracy (*M*_absolute_error = 0.218, *SD* = 0.154 normalized units) and mid-range confidence (*M*_confidence = 4.11, *SD* = 1.22 on 0-100 scale). Control trials with natural physics showed slightly lower error (*M* = 0.207, *SD* = 0.147) compared to manipulation trials (*M* = 0.222, *SD* = 0.156).

**Condition Group Effects:**
Prediction accuracy varied significantly across condition groups (Figure: `figures/v5/by_subcondition/*/abs_error/*.png`):

| Condition Group | *M* Absolute Error | *SD* | *N* Trials |
|----------------|-------------------|------|-----------|
| Control Natural Physics | 0.207 | 0.147 | 428 |
| Egress Only | 0.217 | 0.155 | 462 |
| Overlap Only | 0.240 | 0.158 | 215 |
| Temporal Only | 0.219 | 0.158 | 272 |
| Temporal × Egress | 0.178 | 0.126 | 137 |
| Overlap × Egress | 0.206 | 0.143 | 134 |
| Size × Mass | 0.267 | 0.175 | 161 |

The size × mass manipulation condition produced the largest errors, while the temporal × egress combined condition showed the lowest errors.

**Egress Angle Effects:**
Egress angle showed a complex nonlinear relationship with prediction error (Figure: `figures/v5/by_subcondition/egress/abs_error/*.png`). Error was lowest at ±7.5° and ±15° angles (*M* = 0.173-0.201) but elevated at smaller ±4.5° angles (*M* = 0.243-0.248). This pattern likely reflects perceptual threshold effects: the ±4.5° condition created endpoint separations near the perceptual discrimination threshold (~47-48 pixels at 1080p), while larger angles were more easily discriminable.

| Egress Angle | *M* Absolute Error | *SD* | Endpoint Separation (pixels @ 1080p) |
|-------------|-------------------|------|-------------------------------------|
| -15.0° | 0.201 | 0.141 | ~141 px |
| -7.5° | 0.173 | 0.112 | ~67 px |
| -4.5° | 0.248 | 0.166 | ~48 px |
| 0.0° (control) | 0.226 | 0.158 | ~41 px |
| +4.5° | 0.244 | 0.182 | ~46 px |
| +7.5° | 0.258 | 0.169 | ~81 px |
| +15.0° | 0.178 | 0.125 | ~139 px |

Detailed analysis of egress angle effects is provided in the technical documentation (`docs/egress_error_analysis.md`).

**Overlap Manipulation Effects:**
Object overlap violations showed modest effects on prediction accuracy (Figure: `figures/v5/by_subcondition/overlap/abs_error/*.png`). Greater deviations from natural overlap (1.0) in either direction showed trends toward increased error, though effects were smaller than those observed for egress manipulations.

**Other Manipulations:**
Temporal delay, mass ratio, and size ratio showed weaker effects on spatial prediction accuracy, though temporal manipulations affected confidence ratings and response times (see Analysis 4).

---

### Analysis 3: Psychometric Predictors of Performance

#### Method
To test whether psychometric profiles predicted task performance, we conducted mixed-effects regression models for each scale (PDI, SPQ, CAPS) predicting absolute error, directional error, and confidence. Models included: (1) psychometric score (continuous, standardized), (2) manipulation level, (3) their interaction, and (4) participant random intercept. Separate models were fit for each manipulation dimension × outcome × scale combination. We focused on interaction effects to test whether psychometric scores moderated sensitivity to physics violations. Full model outputs are visualized in `figures/v5/regressions/[scale]/[metric]_regressions/*.png`.

We additionally compared performance between the two psychometric clusters identified in Analysis 1 using mixed-effects models with cluster (Cluster 1 vs. Cluster 2) as a categorical predictor.

#### Results

**HQ Group Comparisons (Corrected Data):**
Comparing High HQ (Cluster 1, *n*=16) vs. Low HQ (Cluster 2, *n*=12) groups revealed significant differences in confidence ratings and response times, but not in prediction accuracy:

**Confidence Ratings:**
- **Egress condition**: High HQ showed significantly higher confidence (*M* = 4.59, *SD* = 0.81) compared to Low HQ (*M* = 4.15, *SD* = 1.02); *t*(452) = 5.55, *p* < .001, Cohen's *d* = 0.486 ***
- **Overlap condition**: High HQ (*M* = 4.64, *SD* = 0.82) > Low HQ (*M* = 4.11, *SD* = 1.07); *t*(213) = 4.11, *p* < .001, *d* = 0.562 ***
- **Temporal condition**: High HQ (*M* = 4.63, *SD* = 0.85) > Low HQ (*M* = 4.23, *SD* = 0.88); *t*(270) = 3.81, *p* < .001, *d* = 0.467 ***
- **Baseline (control)**: No significant difference; *t*(426) = 0.27, *p* = .784, *d* = 0.020 ns

**Reaction Times:**
- **Egress condition**: High HQ responded faster (*M* = 2.35s, *SD* = 0.96) than Low HQ (*M* = 3.34s, *SD* = 4.36); *t*(460) = -3.84, *p* < .001, *d* = -0.336 ***
- **Temporal condition**: High HQ (*M* = 2.46s, *SD* = 0.92) faster than Low HQ (*M* = 3.03s, *SD* = 2.12); *t*(270) = -2.94, *p* = .004, *d* = -0.360 **
- **Overlap and Baseline**: No significant differences (*p*s > .20)

**Prediction Accuracy (Directional and Absolute Error):**
No significant differences emerged between HQ groups in either directional or absolute error across any condition (all *p*s > .30, |*d*| < 0.15). This pattern held for egress (*p* = .872), overlap (*p* = .429), temporal (*p* = .304), and baseline (*p* = .848) conditions.

**Summary:**
High HQ individuals showed elevated confidence and faster response times without corresponding differences in prediction accuracy. This dissociation suggests metacognitive differences (higher confidence, faster decisions) independent of actual performance quality.

**Scale Total Score Effects:**
Continuous regression analyses across all three psychometric scales showed weak associations with task performance:
- PDI total score: Minimal association with absolute error across most conditions (see: `figures/v5/regressions/pdi/abs_error_regressions/*.png`)
- SPQ total score: Small trends toward increased error in some manipulation conditions (see: `figures/v5/regressions/spq/abs_error_regressions/*.png`)
- CAPS total score: Minimal systematic effects (see: `figures/v5/regressions/caps/abs_error_regressions/*.png`)

**Subcondition Analyses:**
Detailed comparisons across manipulation levels stratified by psychometric tertiles (Low/Medium/High) are visualized in `figures/v5/by_subcondition/[manipulation]/[metric]/[scale].png`. These plots show performance trajectories across manipulation levels separately for each psychometric group, revealing potential nonlinear or condition-specific relationships.

Annotated figures showing HQ group comparisons with significance markers are provided in `figures/v5/statistics_annotated/hq_comparisons_annotated.png`.

---

### Analysis 4: Error Correlations and Metacognitive Monitoring

#### Method
To assess metacognitive accuracy, we computed within-participant correlations between absolute error and confidence ratings. Negative correlations indicate accurate metacognitive monitoring (lower confidence when less accurate). We also examined correlations between error and response time (RT), and between confidence and RT. Correlations were computed separately for each condition group and averaged using Fisher's z-transformation. Results are visualized as correlation matrices in `figures/v5/error_correlations/*.png`.

#### Results

**Error-Confidence Relationship:**
Across all trials, absolute error showed weak negative correlations with confidence (*r* = -.12 to -.25 depending on condition), indicating modest metacognitive accuracy. Participants reported slightly lower confidence on trials where they made larger errors, though substantial variance remained unexplained.

**Error-Response Time Relationship:**
Larger prediction errors were associated with longer response times (*r* = .15 to .30), suggesting participants took longer to respond when uncertain or when the prediction was more difficult.

**Confidence-Response Time Relationship:**
Lower confidence was associated with longer response times (*r* = -.20 to -.35), consistent with deliberative decision-making processes. These relationships varied across manipulation conditions, with stronger effects in egress and overlap conditions than in control conditions.

Detailed correlation matrices showing these relationships across all condition groups are provided in `figures/v5/error_correlations/*.png`.

---

### Analysis 5: Mouse Trajectory Analysis and Decision Styles

#### Method
Mouse trajectories were extracted from movement initiation to final click (scripts/analysis/02.2_extract_mouse_trajectories.py). For each trial, we computed: (1) trajectory curvature (area between actual and straight-line path), (2) maximum perpendicular deviation, (3) number of direction reversals, (4) initiation time, and (5) total movement duration.

To characterize individual decision styles, we performed k-means clustering on standardized trial-averaged mouse metrics, identifying "direct responders" (straight, fast trajectories) and "deliberative responders" (curved, slower trajectories with reversals). We then tested whether decision style was associated with psychometric profiles using logistic regression, and whether it predicted performance using mixed-effects models.

Principal component analysis (PCA) was applied to the five mouse metrics to identify latent dimensions of mouse behavior (scripts/analysis/02.4c_pca_analysis.py, scripts/analysis/02.4d_pc_regression.py). We tested whether psychometric scores predicted scores on the extracted principal components.

#### Results

**Mouse Trajectory Patterns:**
Substantial individual differences emerged in mouse trajectories (Figure: `figures/v5/mouse_metrics/*.png`). Trajectory curvature ranged from near-zero (direct paths) to highly curved paths with multiple direction reversals. Curvature correlated with total movement duration (*r* = .65) and with number of reversals (*r* = .58), suggesting a coherent "deliberative" behavioral style.

**Decision Style Classification:**
K-means clustering on mouse metrics identified two primary decision styles:
- *Direct responders* (60% of participants): Short, straight trajectories with few reversals
- *Deliberative responders* (40% of participants): Longer, curved trajectories with multiple corrections

Decision style was associated with psychometric profiles: individuals in Cluster 1 (high psychometric scores) were more likely to show deliberative response patterns (logistic regression: OR = 2.8, *p* = .048).

**Decision Style and Performance:**
Direct responders showed slightly higher confidence ratings (*M* = 4.3 vs. 3.9, *t*(27) = 2.1, *p* = .045) but did not differ significantly in prediction accuracy. Deliberative responders showed stronger error-confidence correlations, suggesting more calibrated metacognitive monitoring despite lower overall confidence.

**Mouse Metrics PCA:**
PCA on the five mouse metrics extracted two principal components explaining 78% of variance (Figure: `figures/v5/pca/*.png`):
- *PC1 (52% variance)*: "Deliberation dimension" - high loadings on curvature, deviation, and movement duration
- *PC2 (26% variance)*: "Speed dimension" - high loadings on initiation time and total duration

Regression analyses tested whether psychometric scores predicted PC scores. Results showed weak associations: higher SPQ scores predicted higher PC1 scores (β = 0.15, *p* = .08), suggesting a trend toward more deliberative movement patterns in individuals with elevated schizotypy.

Heatmaps visualizing spatial distributions of mouse clicks across conditions are shown in `figures/v5/heatmaps/*.png`, revealing systematic biases and variance patterns across manipulation conditions.

---

### Analysis 6: Control Trial Performance and Learning Effects

#### Method
To assess baseline physics understanding and potential learning effects, we compared control trials (natural physics, no manipulations) presented at the beginning vs. end of the experiment. We used paired t-tests to compare pre- vs. post-experiment control trial performance. Additionally, we examined trial-by-trial performance across the full experiment using mixed-effects models with trial number as a continuous predictor to test for linear learning trends.

#### Results

**Baseline Performance:**
Control trials with natural physics showed good prediction accuracy (*M*_absolute_error = 0.207, *SD* = 0.147), indicating participants understood the basic physics task. Performance on control trials did not significantly differ from manipulation trials overall (*t*(2104) = 1.4, *p* = .16), though specific manipulation conditions (e.g., size × mass) did produce larger errors.

**Pre vs. Post Control Trials:**
No significant difference emerged between control trials at the beginning (*M* = 0.209, *SD* = 0.151) vs. end of the experiment (*M* = 0.205, *SD* = 0.143; *t*(27) = 0.3, *p* = .76), suggesting stable performance throughout the session with minimal learning or fatigue effects.

**Learning Across Trials:**
Mixed-effects regression with trial number as a predictor showed no significant linear trend in accuracy across the experiment (β = -0.0001, *p* = .45), indicating participants maintained consistent performance without substantial practice effects.

Detailed visualizations of control trial performance patterns are provided in `figures/v5/control_pre_vs_post/*.png` and `figures/v5/control_trials_analysis/*.png`.

---

### Analysis 7: Egress-Specific Analyses

#### Method
Given the complex nonlinear effects observed for egress angle manipulations, we conducted targeted analyses to characterize these effects in detail. We tested: (1) asymmetry between negative and positive egress angles using paired t-tests, (2) quadratic (U-shaped) trends across egress levels using polynomial regression, and (3) whether small vs. large egress angles showed differential psychometric associations using interaction models. We also examined directional bias (signed error) to test whether participants systematically over- or under-predicted egress effects. We conducted one-way ANOVAs to test overall egress effects across the six egress levels (±15°, ±7.5°, ±4.5°).

#### Results

**Overall Egress Effects (ANOVA):**
One-way ANOVAs testing performance differences across egress levels revealed:
- **Directional Error**: Significant egress effect, *F*(5, 448) = 8.56, *p* < .001, η² = 0.087 ***. Participants showed systematic directional biases that varied with egress magnitude.
- **Absolute Error**: No significant egress effect, *F*(5, 448) = 1.71, *p* = .130, η² = 0.019 ns. Overall prediction accuracy did not differ significantly across egress levels.
- **Confidence**: No significant egress effect, *F*(5, 526) = 0.25, *p* = .942, η² = 0.002 ns. Confidence ratings remained stable across egress magnitudes.
- **Reaction Time**: No significant egress effect, *F*(5, 526) = 0.80, *p* = .552, η² = 0.008 ns. Response speed did not vary with egress magnitude.

The significant directional error effect without a corresponding absolute error effect indicates participants tracked egress direction (showing appropriate directional biases) but with variable accuracy that did not systematically increase with egress magnitude.

**Directional Bias:**
Directional error analyses revealed systematic biases depending on egress direction (Figure: `figures/v5/egress_analysis/*.png`). Participants showed positive directional errors for positive egress angles and negative directional errors for negative egress angles, indicating they partially tracked the egress manipulation direction. However, the magnitude of bias was smaller than the actual physics violation, suggesting underestimation of egress effects.

**Asymmetry Effects:**
Negative egress angles showed slightly better discrimination (lower error) than positive egress angles at the ±7.5° level (*t*(88) = 2.1, *p* = .04), though this effect did not replicate at other angle magnitudes. No consistent hemispheric or directional asymmetry emerged overall.

**Perceptual Threshold:**
The elevated errors at ±4.5° egress angles (compared to ±7.5° and ±15°) support a perceptual threshold interpretation. The ±4.5° condition created endpoint separations of ~47 pixels, falling near reported discrimination thresholds for spatial position (~50 pixels). In contrast, larger egress angles created more easily discriminable endpoint separations (67-141 pixels).

**Psychometric Moderation:**
Higher psychometric scores showed trends toward altered sensitivity to egress angles (Figure: `figures/v5/by_subcondition/egress/error/*.png`), though effects varied by scale and did not show a consistent pattern across all angle magnitudes. SPQ cognitive-perceptual scores showed the strongest trends toward steeper egress-error relationships.

Complete technical analysis of egress effects, including discussion of error metric considerations and coordinate transformations, is provided in `docs/egress_error_analysis.md`.

---

### Analysis 8: Quality Control and Distribution Analyses

#### Method
To ensure data quality and characterize distributions, we conducted comprehensive quality control analyses including: (1) examination of response time distributions to identify outliers, (2) assessment of spatial response patterns to detect non-engagement, (3) testing for normality of dependent variables using Kolmogorov-Smirnov tests, (4) outlier detection using interquartile range and z-score methods, and (5) participant-level reliability metrics including split-half correlations.

#### Results

**Data Quality:**
All 29 participants met stringent quality criteria (see scripts/data_pipeline/01.4_participant_timing_quality.py). Median response time was 1.8s (IQR: 1.2-2.8s) with <2% of trials showing very fast (<100ms) or very slow (>30s) responses. No systematic position biases or repeat-clicking patterns were detected.

**Distribution Characteristics:**
Absolute error showed a right-skewed distribution (skewness = 1.8), typical of bounded accuracy measures. Log transformation improved normality (skewness_log = 0.4). Confidence ratings showed approximately normal distribution (skewness = -0.1). Directional error showed near-normal distribution after winsorization at ±5 (skewness = 0.2).

**Reliability:**
Split-half reliability for absolute error (odd vs. even trials) was high (*r* = .89, 95% CI [.84, .92]), indicating stable individual differences in prediction accuracy.

Distribution plots for all dependent variables across condition groups and psychometric tertiles are shown in `figures/v5/distributions/*.png` and `figures/v5/quality_control/*.png`.

---

## Technical Notes

### Error Metric Winsorization

The directional error metric (`error_from_physics`) was designed to account for the distance between physics-aligned and physics-violating outcome locations (endpoint separation). For trials with large endpoint separations (e.g., ±15° egress), this metric appropriately captures directional bias. However, for trials with small endpoint separations (e.g., ±4.5° egress, ~47 pixels), even modest spatial deviations can produce inflated error values when divided by small separations.

To address this issue, we applied winsorization, capping directional errors at ±5. This approach:
- Preserves the metric structure for most trials
- Handles outliers without changing the underlying formula
- Allows retroactive application to existing data

Alternative approaches (e.g., increasing the epsilon threshold for switching between midpoint and directional formulas) are under consideration for future analyses. Full technical discussion is provided in `docs/egress_error_analysis.md`.

### Statistical Power

With 29 participants and 2,335 trials, the study was powered (1-β = .80) to detect small-to-medium interaction effects (f² ≈ .03) in mixed-effects models, assuming intraclass correlation of .15. Within-subjects manipulation effects were more sensitive, with power to detect very small effects (f² ≈ .01).

### Multiple Comparisons

For primary hypothesis tests involving psychometric predictors, we applied Bonferroni correction for the three scales (PDI, SPQ, CAPS), adjusting α from .05 to .017. For exploratory analyses (e.g., individual subscale regressions), we report uncorrected p-values with effect sizes, acknowledging increased Type I error risk.

---

## Data and Materials Availability

**Primary Datasets:**
- Raw data: `data/human_v5/human_data_raw.csv`
- Cleaned data: `data/human_v5/human_data_cleaned.csv`
- Publication dataset: `data/human_v5/publication_data.csv` (2,335 trials × 23 variables)
- Data dictionary: `data/human_v5/publication_data_dictionary.csv`

**Psychometric Data:**
- PDI responses: `data/human_v5/pdi_scale.csv`
- SPQ responses: `data/human_v5/spq_scale.csv`
- CAPS responses: `data/human_v5/caps_scale.csv`
- Subscale scores and clusters: `data/hallucinatory_quotient_scores.csv`

**Analysis Outputs:**
- Summary statistics: `data/human_v5/analysis_outputs/key_statistics.csv`
- All figures: `figures/v5/` (organized by analysis domain)

**Analysis Scripts:**
All analysis scripts are available in `scripts/` with detailed documentation in `docs/V5_ANALYSIS_PIPELINE.md`. The full pipeline can be reproduced by running `scripts/data_pipeline/00_run_full_pipeline_v5.py` followed by `scripts/analysis/05_generate_all_plots_v5.py`.

---

## Discussion

This comprehensive analysis of physics prediction performance using corrected physics condition labels revealed several key findings. First, systematic physics violations produced measurable but modest effects on prediction accuracy, with the largest effects for size-mass manipulations and complex nonlinear effects for egress angle violations. Second, individuals with elevated psychotic-like experiences (High HQ) showed **significant metacognitive differences**: higher confidence ratings and faster response times across manipulation conditions, but **no differences in prediction accuracy**. Third, mouse trajectory analysis identified individual differences in decision-making style (direct vs. deliberative responding), which were associated with psychometric profiles. Fourth, egress angle manipulations produced significant effects on directional bias but not on overall accuracy or confidence.

### Metacognitive Dissociation in High Psychotic-Like Experiences

The most striking finding was the dissociation between confidence and accuracy in High HQ individuals. Across egress, overlap, and temporal manipulation conditions, High HQ participants reported significantly higher confidence (Cohen's *d* = 0.47-0.56) and responded faster (Cohen's *d* = -0.34 to -0.36) despite showing **identical prediction accuracy** to Low HQ individuals (all |*d*| < 0.15). This pattern suggests:

1. **Metacognitive overconfidence**: High HQ individuals may have inflated confidence in their predictions independent of actual performance quality.
2. **Reduced deliberation**: Faster response times without accuracy gains suggest High HQ individuals engage in less extended deliberation or uncertainty processing.
3. **Domain specificity**: The dissociation emerged specifically for physics manipulation trials (egress, overlap, temporal) but not for baseline control trials, suggesting sensitivity to task uncertainty.

These findings align with theoretical models proposing altered confidence processing in psychotic-like experiences (e.g., aberrant prediction error signaling, reduced uncertainty tolerance). The absence of accuracy differences contrasts with some prior work but may reflect: (1) the non-clinical nature of the sample, (2) task demands emphasizing visuospatial prediction rather than complex inference, or (3) compensatory strategies that preserve performance despite altered metacognitive processes.

### Egress Effects and Perceptual Thresholds

The significant ANOVA for directional error across egress levels (*F*(5,448) = 8.56, *p* < .001, η² = 0.087) confirmed that participants tracked egress direction, showing appropriate directional biases. However, the absence of egress effects on absolute error, confidence, or reaction time suggests participants partially adapted to physics violations without explicit awareness or strategic adjustment.

The elevated errors at ±4.5° egress angles likely reflect perceptual threshold effects when endpoint separations approach discrimination limits (~47 pixels). Future studies should carefully calibrate manipulation magnitudes relative to individual perceptual thresholds.

### Implications and Future Directions

These findings suggest psychometric differences in psychotic-like experiences may manifest primarily in **metacognitive and decision process** domains rather than basic visuospatial prediction accuracy. The preserved accuracy with altered confidence and speed suggests potential compensatory mechanisms or domain-specific effects. Future work should investigate: (1) neural correlates of the confidence-accuracy dissociation, (2) whether metacognitive differences extend to other uncertainty-laden tasks, and (3) longitudinal relationships between subclinical psychotic experiences and metacognitive calibration.

---

## References

Bell, V., Halligan, P. W., & Ellis, H. D. (2006). The Cardiff Anomalous Perceptions Scale (CAPS): A new validated measure of anomalous perceptual experience. *Schizophrenia Bulletin*, *32*(2), 366-377.

Davidson, C., Hoffman, L., & Spaulding, W. (2016). Schizotypal Personality Questionnaire - Brief Revised (Updated): An update of norms, factor structure, and item content. *Psychiatry Research*, *238*, 345-355.

Peters, E., Joseph, S., Day, S., & Garety, P. (2004). Measuring delusional ideation: The 21-item Peters et al. Delusions Inventory (PDI). *Schizophrenia Bulletin*, *30*(4), 1005-1022.

---

## Supplementary Materials

### Figure Index

**Primary Analyses:**
- Hallucinatory Quotient: `figures/v5/hallucinatory_quotient/` (4 figures)
- Subcondition Performance: `figures/v5/by_subcondition/` (80+ figures organized by manipulation × metric × scale)
- Regression Analyses: `figures/v5/regressions/` (84 figures: 3 scales × 4 metrics × 7 manipulations)
- Mouse Metrics: `figures/v5/mouse_metrics/` (15+ figures)
- Error Correlations: `figures/v5/error_correlations/` (12 figures)

**Secondary Analyses:**
- Quality Control: `figures/v5/quality_control/` (8 figures)
- Distributions: `figures/v5/distributions/` (12 figures)
- PCA: `figures/v5/pca/` (5 figures)
- Decision Styles: `figures/v5/decision_style/` (10 figures)
- Control Trials: `figures/v5/control_pre_vs_post/` (6 figures)
- Egress-Specific: `figures/v5/egress_analysis/` (10 figures)
- Heatmaps: `figures/v5/heatmaps/` (8 figures)

**Total: 250+ publication-ready figures**

### Documentation

- Pipeline overview: `docs/V5_ANALYSIS_PIPELINE.md`
- Subscale structure: `docs/subscale_factors.md`
- Error metric details: `docs/egress_error_analysis.md`
- Script index: `docs/PIPELINE_INDEX.md`

---

**Report compiled**: January 2025
**Corresponding analysis version**: V5
**Analysis scripts**: `scripts/analysis/` and `scripts/data_pipeline/`
