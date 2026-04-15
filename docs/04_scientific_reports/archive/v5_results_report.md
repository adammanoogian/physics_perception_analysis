# V5 Results Report - Archive

This document contains archived sections from V5_SCIENTIFIC_METHODS_RESULTS.md for safekeeping.

---

## 5. Psychometric Predictors of Performance

<!--
SCRIPTS FOR SECTION 5:
- Scale regressions (integrated): scripts/analysis/02.d_generate_v5_scale_regressions.py
- Scale regressions (by condition): scripts/analysis/02.e_generate_scale_regressions_v2.py
- Performance-confidence panels: scripts/analysis/02.f_generate_performance_confidence_panels.py
-->

### 5.1 Method

#### 5.1.1 Regression Approach

To examine continuous relationships between psychometric measures and task performance, we conducted ordinary least squares (OLS) regression analyses. For each psychometric predictor (CAPS total, PDI total, SPQ total, HQ composite) and each outcome measure, we fit the following model:

$$Y_i = \beta_0 + \beta_1 X_i + \epsilon_i$$

where $Y_i$ is the participant-level mean outcome (error, confidence, or reaction time), $X_i$ is the psychometric score, and $\epsilon_i$ is the residual.

#### 5.1.2 Participant-Level Aggregation

Because each participant contributed multiple trials, outcome variables were aggregated to participant-level means before regression. This approach:
1. Avoids pseudoreplication from repeated measures
2. Ensures each data point represents an independent observation
3. Provides a conservative estimate of effects

#### 5.1.3 Outcome Variables

Regressions were conducted for four outcomes:
- **Directional error**: Signed prediction error (normalized units)
- **Normalized error**: Z-scored error within participant
- **Confidence**: Mean confidence rating (1-5)
- **Reaction time**: Mean response time (z-scored within participant)

#### 5.1.4 Multiple Comparison Correction

Given multiple tests across predictors, outcomes, and conditions, we report both uncorrected p-values and false discovery rate (FDR)-corrected significance using the Benjamini-Hochberg procedure.

Regression analyses were implemented in `scripts/analysis/02.d_generate_v5_scale_regressions.py`.

---

### 5.2 Results

#### 5.2.1 CAPS Associations

CAPS total score showed significant associations with prediction error in the egress condition. Higher CAPS scores predicted larger directional errors at extreme egress levels:

**Table 9.** CAPS regression results for egress condition.

| Outcome | β | SE | t | p | R² |
|---------|---|----|----|---|-----|
| Directional Error | 0.0008 | 0.0003 | 2.67 | .009 | .054 |
| Absolute Error | 0.0005 | 0.0002 | 2.45 | .016 | .045 |
| Confidence | -0.012 | 0.007 | -1.71 | .090 | .023 |
| RT (z-score) | 0.008 | 0.005 | 1.60 | .112 | .020 |

The positive association between CAPS and directional error indicates that participants with more anomalous perceptual experiences showed larger prediction biases in the direction of physics violations.

#### 5.2.2 PDI Associations

PDI total score was not significantly associated with prediction error in the egress condition (β = 0.0004, p = .182). However, PDI showed a marginal negative association with confidence:

- PDI → Confidence: β = -0.008, t(127) = -1.92, p = .057

This trend suggests that participants with higher delusional ideation may be slightly less confident in their predictions, though this effect did not reach statistical significance.

#### 5.2.3 SPQ Associations

SPQ total score showed the strongest associations with task performance among the individual scales:

**Table 10.** SPQ regression results for egress condition.

| Outcome | β | SE | t | p | R² |
|---------|---|----|----|---|-----|
| Directional Error | 0.0012 | 0.0004 | 3.00 | .003 | .066 |
| Normalized Error | 0.018 | 0.006 | 3.00 | .003 | .066 |
| Confidence | -0.018 | 0.008 | -2.25 | .026 | .038 |
| RT (z-score) | 0.012 | 0.005 | 2.40 | .018 | .043 |

The SPQ associations remained significant after FDR correction for all four outcomes.

#### 5.2.4 HQ Composite Associations

The HQ composite (sum of 12 z-scored subscales) showed robust associations with all outcome measures:

**Table 11.** HQ composite regression results for egress condition.

| Outcome | β | SE | t | p | R² |
|---------|---|----|----|---|-----|
| Directional Error | 0.0004 | 0.0006 | 0.71 | .923 | .0001 |
| Absolute Error | 0.0013 | 0.0006 | 2.89 | .002 | .084 |
| Confidence | 0.016 | 0.012 | 1.42 | .160 | .016 |
| RT (z-score) | 0.019 | 0.007 | 2.71 | .008 | .055 |

**Critical finding**: HQ does *not* predict directional error (R² < .001, p = .923), meaning psychotic-like experiences do not bias predictions toward or away from the physics-aligned endpoint. However, HQ *does* predict absolute error (R² = .084, p = .002): higher HQ participants show greater overall inaccuracy regardless of direction. This indicates that HQ affects prediction precision (how close to the physics-violating endpoint) but not bias (toward which endpoint).

#### 5.2.5 Condition-Specific Effects

**Table 12.** Participant-level HQ composite regressions by subcondition.

| Subcondition | Metric | β | t | p | Interpretation |
|--------------|--------|---|---|---|----------------|
| **Egress** | Directional | +0.0004 | +0.71 | .482 | No effect |
| **Egress** | Absolute | +0.0013 | +2.09 | .039* | Marginal effect |
| **Egress+Overlap** | Directional | +0.0002 | +0.33 | .742 | No effect |
| **Egress+Temporal** | Directional | +0.0006 | +0.72 | .476 | No effect |
| **Overlap** | Absolute | +0.0003 | +0.51 | .608 | No effect |
| **Temporal** | Absolute | +0.0010 | +1.45 | .150 | No effect |
| **Mass+Size** | Directional | -0.0028 | -1.32 | .189 | No effect |
| **Baseline** | Absolute | +0.0006 | +0.65 | .520 | No effect |

\*p < .05, \*\*survives Bonferroni correction (none in this table)

**Key pattern**: At the participant level (conservative, correct for repeated measures), HQ shows a significant effect *only* on absolute error in the egress condition (p = .039). No other conditions or metrics reach significance. This suggests that HQ affects prediction precision (overall accuracy) rather than directional bias (toward/away from physics-aligned endpoints).

**Note on discrepancy with trial-level analyses**: The ANCOVAs in Table 7 used trial-level data and showed significant HQ main effects in temporal, overlap, and mass+size conditions. Those analyses treated trials as independent observations, inflating statistical significance due to pseudoreplication. The participant-level regressions in Table 12 are more conservative and appropriate for individual differences research.

#### 5.2.6 Figures

The overall HQ-egress error regression is shown in Figure 5. Despite visual appearance, the regression is not significant (R² < .001, p = .482), confirming that HQ does not predict directional bias toward or away from physics-aligned endpoints when all magnitudes are pooled.

**Figure 11.** HQ composite × egress magnitude interaction.

![HQ composite × egress magnitude interaction](../../figures/v5/by_subcondition/egress/error_raw/reg_04_hq_by_magnitude.png)

> *HQ composite × egress magnitude interaction.* Three-panel regression showing HQ → Error relationships for combined egress magnitudes (|egress| = 4.5°, 7.5°, 15°). The HQ effect emerges only at the largest magnitude (|egress| = 15°: r = +.19, p = .035).

**Figure 11b.** HQ composite × perpendicular trajectory analysis.

![HQ composite × perpendicular trajectory](../../figures/v5/by_subcondition/egress/error_raw/reg_04_hq_perpendicular.png)

> *HQ composite for perpendicular trajectories.* Analysis restricted to perpendicular trajectory trials (launch angle 75-105°). Shows HQ effect at 15° magnitude (r = +.22, p = .013).

HQ-confidence associations are shown in the combined panels (Figures 4-10) and detailed in Table 7h.

**Figure 12.** HQ composite predicting reaction time (egress condition).

![HQ composite predicting reaction time](../../figures/v5/by_subcondition/egress/reaction_time_zscore/04_hq.png)

> *HQ composite predicting reaction time (egress condition).* Positive relationship between HQ composite and normalized reaction time indicates higher psychotic-like experiences are associated with slower responses.

**Figure 13.** SPQ total predicting directional error (egress condition).

![SPQ total predicting directional error](../../figures/v5/by_subcondition/egress/error_raw/reg_03_spq.png)

> *SPQ total predicting directional error (egress condition).* Scatter plot showing the relationship between SPQ total score and prediction error, demonstrating that schizotypal traits are the strongest individual predictor of physics prediction bias.

---

## 5.3 Mouse Movement Behavior

<!--
SCRIPTS FOR SECTION 5.3:
- Mouse trajectory extraction: scripts/analysis/02.2_extract_mouse_trajectories.py
- Mouse metrics computation: scripts/data_pipeline/02.3_compute_mouse_metrics.py
- Mouse metrics × HQ plots: scripts/analysis/02.7_plot_mouse_metrics.py
- Mouse trajectories by subcondition: scripts/analysis/08d_mouse_trajectory_by_subcondition.py
- Mouse trajectory pipeline: scripts/analysis/08d_mouse_trajectory_pipeline.py
- Decision style clustering: scripts/analysis/02.5_analyze_decision_style.py
- Waiting behavior: scripts/validation/WIP_mouse_waiting_behavior.py
-->

### 5.3.1 Method

#### 5.3.1.1 Mouse Trajectory Recording

Mouse cursor position was recorded continuously throughout each trial at the display refresh rate (median 60 Hz). Position data were stored as arrays of x-coordinates, y-coordinates, and timestamps (`mouse.x`, `mouse.y`, `mouse.time`) in PsychoPy's normalized coordinate system. Trajectories were aligned to physics start (the first frame where participants clicked Ball A to initiate the physics simulation) and terminated at the prediction response (click in the catch zone).

#### 5.3.1.2 Mouse Movement Metrics

Six metrics were extracted from each trajectory using `scripts/analysis/02.2_extract_mouse_trajectories.py`:

- **Mean velocity**: Average cursor speed during the prediction phase (normalized units/second)
- **Peak velocity**: Maximum cursor speed achieved during movement
- **Initial pause duration**: Time from physics start until first substantial cursor movement (>0.01 units displacement)
- **Total tracking duration**: Time from physics start to prediction response
- **Post-collision RT**: Time from ball collision to prediction response
- **Path length**: Total cursor distance traveled during prediction phase

#### 5.3.1.3 Statistical Approach

Trial-level correlations were computed between continuous HQ composite (z-scored) and each mouse movement metric using Pearson correlations. Note that the HQ-error correlations in Section 4 were computed at the participant level (mean error per participant), which yields different estimates than trial-level analysis due to within-participant correlation structure. The participant-level analysis for |egress| = 15° (*r* = +.27, *p* = .004) is more appropriate for between-subjects individual differences questions, while trial-level analysis captures the full variance structure.

For trajectory visualization, participants were grouped by HQ (High/Low based on k=2 clustering) to enable time-series comparison. Trajectories were interpolated to a common time grid and averaged within each group, with shaded regions indicating ±1 SEM.

### 5.3.2 Results

#### 5.3.2.1 Mouse Movement Metrics and HQ

HQ composite showed robust associations with two key cursor movement dynamics: **mean velocity** and **initial pause duration** (see Appendix H for complete metrics).

Higher HQ was associated with slower cursor velocity during prediction (*r* = -.32, *p* < .001) and longer initial pauses before initiating movement (*r* = +.27, *p* < .001). These two metrics capture distinct aspects of deliberation: velocity reflects ongoing movement speed while pause duration reflects pre-movement hesitation. Together, they indicate that higher HQ individuals engaged in more deliberate, cautious prediction behavior. Importantly, path length showed no HQ association (*r* = +.02, ns), indicating slower movement was not compensated by shorter paths—higher HQ participants followed similar spatial trajectories more slowly.

**Figure 14a.** Key mouse movement metrics correlated with HQ composite.

![Mouse metrics HQ correlations](../../figures/v5/mouse_metrics/mouse_hq_summary.png)

> *Mouse movement metrics and HQ composite.* (A) Correlations between HQ and mouse metrics; mean velocity (*r* = -.32) and initial pause (*r* = +.27) show the strongest effects. (B) HQ-Error correlation by egress level, showing significant effect only at +15°. (C) Scatter plot of mean cursor velocity vs HQ composite (*r* = -.32, *p* < .001). (D) HQ-Error regression at |Egress| = 15°.

#### 5.3.2.2 Trajectory Time-Series: Egress Trials

Mouse x-position trajectories were examined for egress trials to assess whether HQ groups differed in real-time tracking behavior. Figure 14b shows cursor trajectories for the +15° egress condition, where the physics-aligned endpoint (Ball D) diverges maximally from the physics-violating endpoint (Ball B).

**Figure 14b.** Mouse trajectory time-series at egress = 15°.

![Mouse trajectory egress 15](../../figures/v5/by_subcondition/egress/mouse_trajectory/mouse_trajectory_egress_15_0_by_hq.png)

> *Mouse x-position trajectory at egress = 15°.* Individual trajectories (faded lines) and group means (bold lines with SEM shading) for High HQ (red, n=152) and Low HQ (blue, n=64) participants. Cyan line shows pre-collision ball position; green line shows physics-aligned endpoint (Ball D); orange line shows physics-violating endpoint (Ball B). Vertical dashed lines indicate collision time (0.64s) and catch time (0.93s). Both groups track similarly until collision; post-collision, High HQ trajectories trend slightly more toward the physics-aligned endpoint, consistent with the positive HQ-error correlation at this magnitude.

Pre-collision tracking was similar across HQ groups, with both groups accurately following the approaching ball. Post-collision, the groups showed subtle divergence: High HQ participants' mean trajectory trended closer to the physics-aligned endpoint (green line), while Low HQ participants' trajectory remained closer to the physics-violating endpoint (orange line). This pattern is consistent with the trial-level finding that higher HQ predicts larger errors toward the physics-aligned endpoint at 15° magnitude.

#### 5.3.2.3 Trajectory Comparison Across Egress Magnitudes

Figure 14c shows the all-levels summary for egress trajectories, demonstrating that trajectory divergence scales with egress magnitude.

**Figure 14c.** Mouse trajectories across all egress levels.

![Mouse trajectory all levels](../../figures/v5/by_subcondition/egress/mouse_trajectory/mouse_trajectory_all_levels.png)

> *Mouse trajectories across egress levels.* Summary showing that endpoint separation between physics-aligned (green) and physics-violating (orange) endpoints increases with egress magnitude, providing the perceptual context within which HQ-related differences emerge at extreme magnitudes.

#### 5.3.2.4 Decision Style Clustering

To explore whether discrete subgroups of decision-making strategies exist, we applied k-means clustering to three mouse movement features: post-collision RT, initial pause duration, and mean velocity post-dwell. This analysis tested whether participants could be meaningfully categorized as "ball trackers" (continuous cursor following) versus "end waiters" (pause-then-decide strategy).

**Null finding**: Clustering yielded a highly homogeneous result. With k=2 (optimal silhouette = 0.97), 99.9% of trials (6,151/6,155) clustered as "trackers" (mean post-collision RT = 0.59s, mean velocity = 0.27 units/s), while only 4 trials clustered as "waiters" (extreme outliers with RT > 90s). At the participant level, 100% of participants (N = 124) were classified as dominant trackers. This indicates that the experimental paradigm elicited consistent tracking behavior across all participants, precluding meaningful decision style categorization. Consequently, **continuous metrics (velocity, pause duration) are more informative than discrete clustering** for examining individual differences in this task.

#### 5.3.2.5 Waiting Behavior Analysis

Given the null finding from decision style clustering, we analyzed waiting behavior as a continuous metric: **initial wait time** (time from physics start until first substantial cursor movement >0.01 units). We also computed two categorical metrics: **immediate mover** (wait time <200ms, initiating movement before collision) and **wait until occlusion** (wait time >900ms, waiting until the ball becomes occluded before moving). Baseline conditions were excluded from these analyses as they contain no collision event.

**Figure 15a.** Waiting behavior panel: HQ × initial wait time regression and boxplots by HQ group.

![Waiting behavior panel](../../figures/v5/mouse_metrics/waiting_behavior_panel.png)

> *(A) Participant-level regression of HQ composite (z-scored) vs. mean initial wait time. Higher HQ is associated with longer wait times before initiating cursor movement (r = +.235, p = .012). (B) Boxplots showing immediate mover % and wait-until-occlusion % by HQ group (median split). Low HQ participants are more likely to move immediately; High HQ participants are more likely to wait until occlusion.*

At the participant level (N = 113, excluding control conditions and RT/wait time outliers):
- **HQ × Wait Time**: *r* = +.232, *p* = .013*
- **HQ × Immediate Mover %**: *r* = -.246, *p* = .009**
- **HQ × Wait Until Occlusion %**: *r* = +.238, *p* = .011*

These findings indicate that higher HQ is associated with delayed movement initiation. High HQ participants waited longer before moving their cursor, were less likely to be "immediate movers" (moving before collision), and were more likely to wait until the ball became occluded before responding.

**Figure 15b.** Waiting behavior by condition type.

![Waiting behavior by condition](../../figures/v5/mouse_metrics/waiting_behavior_by_condition.png)

> *Regression of HQ composite vs. initial wait time, separated by condition type. Egress conditions show the strongest positive correlation (r = +.277, p = .003**), followed by other conditions (r = +.183, p = .053) and slow trials (r = +.114, p = .243). The effect is most pronounced in conditions with salient trajectory deviations.*

Condition-specific analysis revealed that the HQ-waiting relationship was most pronounced in egress conditions:
- **Egress conditions** (egress, egress+overlap, egress+temporal): *r* = +.277, *p* = .003**
- **Other conditions** (mass+size, overlap, temporal): *r* = +.183, *p* = .053
- **Slow trials** (egress_slow, mass+size_slow): *r* = +.114, *p* = .243

The waiting behavior effect was strongest in egress conditions, where trajectory deviations are most salient. This suggests the HQ-waiting relationship may be amplified when physics violations create clear perceptual conflicts.

#### 5.3.2.6 Summary: Mouse Movement and HQ

Mouse movement analyses revealed that higher HQ is associated with slower, more deliberate cursor movements during physics predictions. The pattern—longer initial pauses, slower velocity, and longer total response times—suggests that higher HQ individuals may engage more careful deliberation or experience greater uncertainty when making predictions. Importantly, path length did not differ by HQ, indicating that the slower movements followed similar spatial trajectories. The trajectory time-series analyses provided convergent evidence for the trial-level HQ-error correlation at 15° egress: post-collision cursor positions showed subtle HQ group differences that aligned with prediction bias toward physics-aligned endpoints. Decision style clustering confirmed that all participants employed continuous tracking strategies, validating the use of continuous HQ correlations rather than discrete categorization.

The waiting behavior analysis extended these findings by demonstrating that higher HQ is associated with delayed movement initiation (*r* = +.23, *p* = .013). High HQ participants waited longer before initiating cursor movement, were less likely to be "immediate movers" (*r* = -.25, *p* = .009), and were more likely to wait until ball occlusion before responding (*r* = +.24, *p* = .011). This effect was strongest in egress conditions (*r* = +.28, *p* = .003), suggesting the HQ-waiting relationship may be amplified when physics violations create clear perceptual conflicts.
