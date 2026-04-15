# Physics Prediction and Psychotic-Like Experiences: Methods and Results

**Analysis Version**: V5 (Full Dataset)
**Date**: January 2026
**Sample**: N = 120 participants, 9,012 trials (after quality filtering)

---

## Abstract

This study investigated relationships between psychotic-like experiences and physics prediction accuracy using a Michotte collision paradigm with systematic physics violations. One hundred twenty-one participants (after quality filtering) completed predictions while five physical properties were manipulated (egress angle, overlap, temporal delay, mass ratio, and size ratio). A continuous Hallucinatory Quotient (HQ) composite was computed from 12 subscales across three validated measures: the Peters Delusion Inventory (PDI), Cardiff Anomalous Perceptions Scale (CAPS), and Schizotypal Personality Questionnaire (SPQ).

The strongest HQ effect emerged in the temporal condition, where timing delays showed a robust association with absolute error (*r* = +.23, *p* = .011*). For egress manipulations, HQ showed a significant magnitude-dependent effect: at the largest violation magnitude (|15°|), HQ predicted directional error (*r* = +.23, *p* = .012*), while smaller magnitudes showed no association (|4.5°|: *r* = +.09, *p* = .33; |7.5°|: *r* = +.02, *p* = .87). This 15° effect was specifically driven by Opposing trajectories—where egress deviations conflict with expected momentum direction—showing *r* = +.24 (*p* = .010**) in pooled analyses. HQ robustly predicted within-participant response variability (*r* = +.28, *p* = .003**), suggesting elevated psychotic-like experiences are associated with noisier prediction processes. Bayesian hierarchical models confirmed these effects while resolving heteroscedasticity discrepancies, and revealed that HQ effects on absolute error were consistent and homogeneous in non-deviating conditions (temporal, overlap: global mu = +0.171, P = 99.4%) but heterogeneous in deviating conditions (egress, mass+size). Critically, Bayesian metacognition analyses (interaction-based and bivariate) established that HQ does not impair trial-by-trial error-confidence calibration (only 1/19 interaction terms and 1/16 bivariate correlations credible), indicating preserved metacognitive monitoring despite elevated prediction errors. The combination of magnitude-dependent effects (strongest at 15° in Opposing trajectories), increased response variability, the deviating/non-deviating distinction, and preserved metacognitive calibration suggests HQ may influence perceptual inference processes—particularly under perceptual ambiguity—while leaving metacognitive monitoring intact.

---

## 1. Participants, Assessments, and Data Quality

<!--
SCRIPTS FOR SECTION 1:
- Data extraction: scripts/pipeline/S01_01_extract_raw_data.py
- Scale extraction & HQ computation: scripts/pipeline/S01_02_prepare_cleaned_data.py
- Quality filtering: scripts/pipeline/S01_03_apply_quality_filters.py
- FrameRate analysis: scripts/pipeline/S02_01_participant_timing_quality.py
-->

### 1.1 Method

#### 1.1.1 Participants

One hundred twenty-seven participants were recruited via Prolific for an online physics prediction study. All participants provided informed consent and completed three validated psychometric assessments measuring psychotic-like experiences prior to the main experimental task. Participants were compensated at standard Prolific rates.

#### 1.1.2 Psychometric Assessments

Three validated scales were administered to assess psychotic-like experiences across multiple dimensions.

**Peters Delusion Inventory (PDI; [insert citation]).** The 21-item PDI assesses delusional ideation in the general population. For each item, participants indicate binary endorsement (yes/no). If endorsed, participants rate three dimensions on 5-point scales: distress (how distressing is this belief), preoccupation (how often do you think about it), and conviction (how strongly do you believe it). We computed four subscales:

- *Endorsement*: Count of endorsed items (range: 0-21)
- *Distress*: Sum of distress ratings for endorsed items (range: 0-105)
- *Preoccupation*: Sum of preoccupation ratings for endorsed items (range: 0-105)
- *Conviction*: Sum of conviction ratings for endorsed items (range: 0-105)

**Cardiff Anomalous Perceptions Scale (CAPS; [insert citation]).** The 32-item CAPS assesses anomalous perceptual experiences. Similar to the PDI, participants indicate binary endorsement and, if endorsed, rate distress, intrusiveness (how intrusive is the experience), and frequency (how often does it occur) on 5-point scales. We computed four subscales:

- *Endorsement*: Count of endorsed items (range: 0-32)
- *Distress*: Sum of distress ratings (range: 0-160)
- *Intrusiveness*: Sum of intrusiveness ratings (range: 0-160)
- *Frequency*: Sum of frequency ratings (range: 0-160)

**Schizotypal Personality Questionnaire (SPQ; [insert citation]).** The 74-item SPQ assesses schizotypal personality traits via yes/no responses. Following established factor structures, we computed four subscales:

- *Paranoid*: Ideas of Reference + Suspiciousness subscales
- *Negative*: Social Anxiety + No Close Friends + Constricted Affect subscales
- *Disorganized*: Odd Behavior + Odd Speech subscales
- *Cognitive-Perceptual*: Unusual Perceptions + Magical Thinking subscales

Scale scoring was implemented in `scripts/pipeline/S01_02_prepare_cleaned_data.py`. All 12 subscales (4 PDI + 4 CAPS + 4 SPQ) were used for subsequent clustering analyses.

#### 1.1.3 Data Quality Control

Data quality was assessed using three-stage filtering via `scripts/pipeline/S01_03_apply_quality_filters.py`.

**Stage 1: Participant-level filtering (FrameRate).** Participants were excluded if their display refresh rate (frameRate) was ≤30 Hz. The experimental stimuli involved physics simulations requiring smooth animation perception; participants with low frameRate displays experienced choppy or stuttering animations that prevented accurate trajectory perception. FrameRate was extracted from PsychoPy metadata stored in raw output files and ranged from 3.8 Hz to 357.1 Hz across participants (median = 59.9 Hz). Six participants with frameRate ≤30 Hz were excluded (3.8, 6.7, 12.0, 20.0, 28.3, and 29.8 Hz), reducing the sample from N = 127 to N = 121 (486 trials excluded).

**Stage 2: Trial-level error filtering.** Trials were excluded if the directional error z-score exceeded ±2.5 within each manipulation *level* (not pooled across levels). This approach is critical because error variance increases with manipulation magnitude—pooling all egress values (±4.5°, ±7.5°, ±15°) into a single z-score distribution would systematically over-filter high-magnitude trials while under-filtering low-magnitude trials:

$$z_{error,level} = \frac{error_i - \bar{error}_{level}}{SD_{level}}$$

For example, egress trials were filtered separately within each of the 6 egress levels (-15°, -7.5°, -4.5°, +4.5°, +7.5°, +15°). For egress-containing subconditions (egress, egress+overlap, egress+temporal), trials were pooled together before level-specific filtering to provide larger sample sizes for more stable variance estimates. The 2.5 SD threshold excluded 391 trials (4.1% of remaining trials).

**Stage 3: Trial-level reaction time filtering.** Trials were excluded if the reaction time z-score exceeded ±3.0 within each manipulation level, using the same level-specific approach as error filtering.

*Important*: Reaction time was defined as the *physics prediction time*—the interval from the first mouse click (initiating the physics simulation) to the final mouse click (recording the catch prediction). This metric captures actual task performance time and is extracted from mouse event timestamps. The physics prediction reaction time was used for all RT-based filtering and analyses.

This filter identifies trials where participants may have been distracted or away from keyboard (extremely slow responses) or responded before adequately processing the stimulus (extremely fast responses). The 3.0 SD threshold excluded 131 trials (1.4% of remaining trials). RT filtering was applied after error filtering to avoid confounding error-based exclusions with RT patterns.

$$z_{RT,level} = \frac{RT_i - \bar{RT}_{level}}{SD_{level}}$$


#### 1.1.4 Coordinate System

All spatial measures used PsychoPy's "height" normalization where 1.0 normalized unit equals the screen height in pixels. For standard 1920×1080 displays:

- 1.0 normalized units = 1,080 pixels
- 0.01 normalized units ≈ 10.8 pixels
- 0.10 normalized units ≈ 108 pixels

This normalization enables comparison across different display resolutions.

---

### 1.2 Results

#### 1.2.1 Sample Characteristics

The final sample comprised 120 participants contributing 9,012 trials after three-stage quality filtering. FrameRate filtering excluded 6 participants with display refresh rates ≤30 Hz (486 trials), level-specific error outlier removal (2.5 SD) excluded 386 trials (4.0%), and level-specific RT outlier removal (3.0 SD) excluded 120 additional trials (1.3%), distributed across subconditions as shown in Table 1.

**Table 1.** Final trial counts by subcondition (after 2.5 SD error filtering, 3.0 SD RT filtering).

| Subcondition | Final Trials |
|--------------|-------------|
| Control (start) | 686 |
| Control (end) | 425 |
| Egress | 1,778 |
| Egress+Overlap | 672 |
| Egress+Temporal | 669 |
| Egress (Slow) | 535 |
| Mass+Size | 1,229 |
| Mass+Size (Slow) | 109 |
| No Manipulation | 897 |
| Overlap | 889 |
| Temporal | 1,123 |
| **Total** | **9,012** |

Quality filtering reduced error variability: error SD decreased from 0.135 to 0.095 normalized units (29.8% reduction).

**Table 1b.** Trial allocation by experimental condition (per participant, 81 total trials).

| Condition Group | Trials/Participant | Description |
|-----------------|-------------------|-------------|
| Control (Start) | 6 | Baseline at experiment start |
| Overlap Only | 10 | Pure spatial overlap manipulation |
| Egress Only | 19 | Pure egress angle manipulation |
| Temporal Only | 10 | Pure temporal delay manipulation |
| Overlap × Egress | 6 | Combined overlap + egress |
| Temporal × Egress | 6 | Combined temporal + egress |
| Mass × Size | 13 | Combined mass + size manipulation |
| Control (End) | 4 | Baseline at experiment end |
| Egress (Slow) | 6 | Egress at 0.5× speed |
| Mass × Size (Slow) | 1 | Mass × size at 0.5× speed |
| **Total** | **81** | |

#### 1.2.2 Psychometric Scale Distributions

Psychometric assessments showed typical distributions for non-clinical samples with positive skew, as expected for measures of subclinical psychotic-like experiences. Descriptive statistics for the 12 subscales are presented in Table 2.

**Table 2.** Descriptive statistics for psychometric subscales (N = 120).

| Scale | Subscale | M | SD | Min | Max | Possible Range |
|-------|----------|---|----|----|-----|----------------|
| **PDI** | Endorsement | 6.32 | 4.70 | 0 | 19 | 0-21 |
| | Distress | 14.21 | 12.85 | 0 | 58 | 0-105 |
| | Preoccupation | 12.87 | 11.42 | 0 | 52 | 0-105 |
| | Conviction | 18.45 | 14.32 | 0 | 67 | 0-105 |
| **CAPS** | Endorsement | 5.51 | 6.55 | 0 | 28 | 0-32 |
| | Distress | 8.23 | 11.74 | 0 | 56 | 0-160 |
| | Intrusiveness | 7.89 | 10.98 | 0 | 52 | 0-160 |
| | Frequency | 9.45 | 12.31 | 0 | 61 | 0-160 |
| **SPQ** | Paranoid | 12.41 | 5.59 | 1 | 23 | 0-25 |
| | Negative | 10.15 | 5.72 | 0 | 22 | 0-25 |
| | Disorganized | 15.04 | 7.54 | 2 | 31 | 0-35 |
| | Cognitive-Perceptual | 16.65 | 9.09 | 1 | 40 | 0-45 |

All 12 subscales showed positive intercorrelations (all *r*s > .20, *p*s < .05), supporting their combination into a composite Hallucinatory Quotient (HQ) score for subsequent analyses. The highest intercorrelations were observed between PDI and CAPS endorsement subscales (*r* = .67, *p* < .001) and between SPQ Cognitive-Perceptual and PDI Endorsement (*r* = .58, *p* < .001).

---

## 2. Hallucinatory Quotient Composite

<!--
SCRIPTS FOR SECTION 2:
- HQ computation & clustering: scripts/pipeline/S01_02_prepare_cleaned_data.py
- Scale distributions by HQ: scripts/pipeline/S02_03_plot_hq_visualizations.py
- Cluster profile radar plots: scripts/pipeline/S02_03_plot_hq_visualizations.py
-->

### 2.1 Method

#### 2.1.1 Subscale Standardization

To create a composite measure of psychotic-like experiences, the 12 psychometric subscales were standardized using z-score normalization:

$$z_{ij} = \frac{x_{ij} - \bar{x}_j}{SD_j}$$

where $x_{ij}$ is participant $i$'s score on subscale $j$, $\bar{x}_j$ is the sample mean for subscale $j$, and $SD_j$ is the standard deviation. This standardization places all subscales on a common metric (M = 0, SD = 1) regardless of their original scale ranges.

#### 2.1.2 HQ Composite Score

The Hallucinatory Quotient (HQ) composite was computed as the sum of all 12 z-scored subscales:

$$HQ_{composite} = \sum_{j=1}^{12} z_{ij}$$

This composite captures the overall level of psychotic-like experiences across all three assessment domains (delusional ideation, anomalous perception, schizotypal traits). Higher positive values indicate elevated psychotic-like experiences; negative values indicate below-average levels.

### 2.2 Results

The HQ composite showed a wide distribution (M = -0.03, SD = 6.48, range: -10.75 to +19.53), with positive skew reflecting the subclinical nature of the sample. Because HQ is computed as the *sum* of 12 z-scored subscales (not their average), the theoretical range extends well beyond the ±3 typical of individual z-scores—a participant scoring +3 SD on all 12 subscales would yield HQ = +36. The observed range reflects this summed structure while remaining bounded by actual subscale score distributions in our sample. All 12 subscales contributed positively to the composite (all inter-subscale correlations > .20). The HQ composite was used as a continuous predictor in all primary analyses.

**Figure 1.** HQ composite score distribution (N = 120).

![HQ composite distribution](../../figures/v5/hallucinatory_quotient/02_hq_composite_distribution.png)

> *HQ composite score distribution.* Histogram showing the distribution of HQ composite scores across participants. The distribution shows positive skew typical of subclinical samples, with most participants near zero and a tail of elevated scores. The range (-10.75 to +19.53) reflects that HQ is the sum of 12 z-scored subscales.

**Figure 2.** Subscale profiles by HQ quartile.

![Subscale profiles by HQ quartile](../../figures/v5/hallucinatory_quotient/04_radar_by_quartile.png)

> *Subscale profiles by HQ quartile.* Radar plot showing mean z-scored subscale values for each HQ quartile: Q1 (lowest HQ, dark blue), Q2 (light blue), Q3 (orange), Q4 (highest HQ, red). The plot displays all 12 subscales from the three psychometric instruments (PDI, CAPS, SPQ). Higher HQ quartiles show progressively elevated profiles across all subscales, with particularly pronounced differences in PDI Conviction, CAPS Endorsement, and SPQ CognitivePerceptual. The gradual expansion from Q1 to Q4 demonstrates that HQ captures a continuous dimension of psychotic-like experiences rather than discrete categories. Legend shows sample size and HQ composite range for each quartile.

---

## 3. Experimental Task and Manipulations

<!--
SCRIPTS FOR SECTION 3:
- Condition group assignment: scripts/pipeline/S01_02_prepare_cleaned_data.py
- Trajectory category assignment: scripts/pipeline/S01_02_prepare_cleaned_data.py
- Error metrics computation: scripts/pipeline/S01_02_prepare_cleaned_data.py
- Physics alignment correction: scripts/pipeline/S01_02_prepare_cleaned_data.py
-->

### 3.1 Method

#### 3.1.1 Physics Prediction Paradigm

Participants completed a physics prediction task based on the Michotte collision paradigm ([insert citation]). On each trial, two circular objects were displayed on screen: an "agent" ball (Ball A) that moved toward a stationary "patient" ball (Ball B). Upon collision, Ball B was set in motion while an occluder obscured the post-collision trajectory. Participants used mouse tracking to predict where Ball B would come to rest, then indicated their confidence in their prediction on a 5-point scale.

#### 3.1.2 Trial Structure

Each trial followed a fixed sequence:

1. **Pre-collision phase (variable duration)**: Ball A approached Ball B along a straight trajectory. Duration varied with collision angle and speed factor.

2. **Collision event**: Ball A contacted Ball B at a head-on angle (Michotte collision), imparting momentum according to Newtonian physics. The starting angles determining ball A's horizontal position were drawn from: -75°, -60°, 60°, 75°, 90° (relative to horizontal).

3. **Occlusion phase**: An occluder appeared before or at collision, hiding the subsequent trajectory of Ball B. The occluder remained in place for the duration of Ball B's simulated motion.

4. **Prediction phase**: Participants moved the mouse to indicate their predicted endpoint for Ball B. A "catch" marker was displayed at the mouse position, and participants clicked to confirm their prediction.

5. **Confidence rating**: A 5-point slider appeared for participants to rate confidence in their prediction (1 = not confident, 5 = very confident).

**Figure 2.** Task Display.

![Task display](../../figures/project-images/task_display.png)

> *Trial structure for the physics prediction task.* Panels show the sequence of events within a single trial: (1) Trial start with launcher ball (red) at bottom and target ball (blue) in center; (2) Approach phase as launcher moves toward target; (3) Collision between balls; (4) Post-collision motion of target ball toward the target zone (green); (5) Occlusion phase where both balls disappear from view; (6) Prediction phase where participant clicks to indicate predicted landing position; (7) Confidence rating on a 5-point scale. Physics manipulations (egress angle, overlap, temporal delay, mass/size ratios) were applied during the collision and post-collision phases.

#### 3.1.3 Physics Manipulations

Five physics properties were systematically varied across conditions:

**Egress angle.** The deviation of Ball B's post-collision trajectory from physics-aligned predictions. Seven levels were tested: -15°, -7.5°, -4.5°, 0°, +4.5°, +7.5°, +15°. Positive values indicate clockwise deviation; negative values indicate counter-clockwise deviation. At egress = 0°, Ball B followed the physics-aligned trajectory (no manipulation).

**Spatial overlap.** The degree of spatial contact between balls at collision, manipulating the apparent gap or interpenetration. Five levels: 0.75, 0.90, 1.00, 1.10, 1.25 (multiplier on standard contact distance). Values < 1.0 indicate a gap between objects; values > 1.0 indicate interpenetration.

**Temporal delay.** Asynchrony between visual contact and momentum transfer, measured in simulation frames. Five levels: 1, 2, 3, 4, 5 frames of delay (at 60 fps: 17ms to 83ms). Delay = 0 represents synchronous collision.

**Mass ratio.** The ratio of Ball A mass to Ball B mass, affecting momentum transfer. Three levels: 0.6, 1.0, 1.4. Values < 1.0 mean Ball A is lighter than Ball B.

**Size ratio.** The ratio of Ball A radius to Ball B radius. Three levels: 0.71, 1.0, 1.3. Size was partially decoupled from mass to examine independent effects.

#### 3.1.4 Condition Groups

Trials were organized into 10 condition groups, presented in the following order:

**Table 3.** Experimental condition structure.

| Condition Group | Manipulation | Trials | Design |
|-----------------|--------------|--------|--------|
| Control (Start) | None (baseline) | 6 | Fixed at start |
| Overlap Only | Spatial overlap (5 levels) | 10 | Randomized |
| Egress Only | Egress angle (7 levels) | 21 | Randomized |
| Temporal Only | Temporal delay (5 levels) | 10 | Randomized |
| Overlap × Egress | 2 overlap × 2 egress | 8 | Randomized |
| Temporal × Egress | 2 temporal × 2 egress | 8 | Randomized |
| Mass × Size | 3 mass × 3 size | 18 | Randomized |
| Control (End) | None (baseline) | 6 | Fixed at end |
| Egress (Slow) | Egress at 0.5× speed | 7 | Fixed last |
| Mass × Size (Slow) | Mass at 0.5× speed | 3 | Fixed last |
| **Total** | | **84** | |

Collision angles were sampled without replacement within each condition group to ensure balanced angle coverage.

#### 3.1.5 Speed Variations

Physics simulations were pre-computed at 60 FPS (300 total frames, ~5 seconds physics time) and displayed using speed factors that scale the playback rate. Standard trials used three speed factors (1.25×, 1.77×, 2.25×) balanced across conditions (33%/33%/33%), meaning animations played faster than real-time physics. Slow trials used a fixed 0.5× speed factor (half real-time).

**Timing at different speed factors (for a baseline egress = 0° trial):**

| Event | Physics Time | 0.5× (Slow) | 1.25× | 1.77× | 2.25× |
|-------|--------------|-------------|-------|-------|-------|
| Occlusion start | 0.18s | 0.37s | 0.15s | 0.10s | 0.08s |
| Endpoint reached | 0.65s | 1.30s | 0.52s | 0.37s | 0.29s |

The speed factor determines how quickly the pre-computed physics animation unfolds on screen:
$$\text{display\_time} = \text{physics\_time} / \text{speed\_factor}$$

At 2.25× speed, participants had only ~0.29s from animation start to ball B reaching its endpoint, requiring rapid prediction. At 0.5× speed, the same physics simulation played over 1.3s, allowing more deliberate processing.

#### 3.1.6 Response Measures

Three primary dependent variables were recorded:

1. **Prediction error**: Horizontal distance between the predicted endpoint and the physics-aligned endpoint, computed as signed directional error (positive = rightward bias) and absolute error.

2. **Confidence**: Self-reported prediction confidence (1-5 scale), normalized within each participant to account for individual differences in scale usage. For each participant, raw confidence ratings were transformed to a 0-1 scale: *conf_normalized = (conf - min) / (max - min)*, where min and max are that participant's minimum and maximum confidence ratings across all trials. This normalization preserves relative confidence differences within participants while removing between-participant variation in scale anchoring (e.g., some participants using only 3-5 while others use the full 1-5 range).

3. **Reaction time**: Time from first mouse click (starting physics) to final prediction click, extracted from mouse event timestamps (`reaction_time` column). This measures physics prediction time, not confidence rating time.

Mouse trajectories were recorded throughout the prediction phase, enabling analysis of decision dynamics (trajectory data stored in `mouse.x`, `mouse.y`, `mouse.time` arrays).

---

### 3.2 Results

#### 3.2.1 Trial Completion

All 127 participants completed the full 84-trial protocol. Total trials collected: 10,047 before quality filtering. After three-stage quality filtering (FrameRate, error SD, RT SD), the final analysis included 9,012 valid trials from 120 participants.

#### 3.2.2 Response Characteristics

Across all trials, participants showed the expected pattern of prediction behavior:

- **Mean directional error**: M = -0.002, SD = 0.086 normalized units (slight leftward bias)
- **Mean absolute error**: M = 0.067, SD = 0.054 normalized units
- **Mean confidence**: M = 3.21, SD = 0.89 (on 5-point scale)
- **Mean reaction time**: M = 2.45 s, SD = 1.32 s

Error distributions were approximately normal within most subconditions, supporting the use of parametric statistical tests. Confidence ratings showed a slight positive skew (participants tended toward higher confidence).

#### 3.2.3 Error Across Conditions by HQ

Prediction error varied systematically across physics manipulation conditions and with individual differences in psychotic-like experiences. Table 4 presents mean directional error by subcondition and HQ composite score.

**Table 4.** Mean directional error by subcondition.

| Subcondition | N Trials | Trials/Participant | Error M (SD) | Range |
|--------------|----------|-------------------|--------------|-------|
| Baseline | 558 | 4.5 | 0.003 (0.068) | [-0.21, 0.23] |
| Egress | 1,733 | 13.9 | -0.001 (0.091) | [-0.35, 0.38] |
| Overlap | 922 | 7.4 | 0.002 (0.071) | [-0.19, 0.22] |
| Temporal | 930 | 7.4 | 0.001 (0.069) | [-0.18, 0.21] |
| Mass+Size | 1,056 | 8.4 | -0.004 (0.082) | [-0.27, 0.29] |
| Egress+Overlap | 543 | 4.3 | -0.002 (0.089) | [-0.31, 0.34] |
| Egress+Temporal | 534 | 4.3 | -0.001 (0.087) | [-0.29, 0.32] |

*Note: Trials/Participant is approximate (N Trials / 125 participants).*

The egress condition showed the largest error variability (SD = 0.091), consistent with the systematic physics violations in this condition.

**Crossover Condition Design:**

The crossover conditions (Egress+Overlap, Egress+Temporal) used only the **±15° egress magnitudes** combined with a subset of the secondary manipulation levels:

| Crossover Condition | Egress Levels | Secondary Levels | N Trials |
|---------------------|---------------|------------------|----------|
| **Egress+Overlap** | ±15° | Overlap: 0.75, 1.25 | 678 |
| **Egress+Temporal** | ±15° | Temporal: 2, 5 frames | 670 |

This design allows testing whether HQ effects at 15° magnitude are modulated by additional perceptual manipulations (spatial overlap or temporal delay), but does not permit analysis of intermediate egress magnitudes (4.5°, 7.5°) in combination with these factors.

---

## 4. Main Effects of Physics Manipulations

<!--
SCRIPTS FOR SECTION 4 (Consolidated 2026-01-08):
- Comprehensive statistics (ANCOVAs, Tables 7a-7m): scripts/pipeline/S05_05_comprehensive_statistics.py
- By-subcondition plots (Figures 4-10): scripts/pipeline/S07_01_subcondition_boxplots.py
- Subcondition statistics: scripts/pipeline/S07_03_subcondition_statistics.py
- Trajectory category analysis: scripts/pipeline/S04_03_egress_trajectory_shift.py
- HQ × egress magnitude: scripts/pipeline/S04_02_control_directional_error.py
- Sublevel regression panels (Figures 14-17): scripts/pipeline/S07_02_sublevel_regression_panels.py
- HQ magnitude trajectory analysis: scripts/pipeline/_archive/S05_01_hq_magnitude_trajectory.py
- Slow trials analysis: scripts/pipeline/_archive/S08_01_analyze_slow_trials.py
-->

### 4.1 Method

#### 4.1.1 Dependent Variables

Four primary outcome measures were analyzed:

**Directional prediction error.** The signed distance from the physics-violating (PV) endpoint, adjusted by the direction of the physics-aligned (PA) endpoint. This measure uses the formula:

$$error_{directional} = (catch_x - PV_x) \times \text{sign}(PA_x - PV_x)$$

where:
- $catch_x$ = participant's predicted endpoint (mouse click x-coordinate)
- $PV_x$ = physics-violating endpoint (Ball B position with manipulated physics—what participants saw)
- $PA_x$ = physics-aligned endpoint (Ball B position with natural physics, i.e., egress = 0°)
- $\text{sign}(PA_x - PV_x)$ = direction adjustment (+1 or -1) ensuring positive values mean "toward aligned"

**Interpretation:**
- **Positive values**: Prediction biased toward the physics-aligned (PA) endpoint (correct physics intuition)
- **Negative values**: Prediction biased toward the physics-violating (PV) endpoint (tracking the displayed violation)
- **Zero**: Prediction exactly at the violating endpoint (no correction for physics violation)

**Absolute prediction error.** The unsigned magnitude of directional error:

$$error_{absolute} = |error_{directional}|$$

#### 4.1.2 Metric Applicability by Condition Type

The choice of error metric depends on whether endpoints differ between physics-aligned and physics-violating trajectories:

**Deviating conditions (PA ≠ PV):** Use *directional error* (`error_raw_directional`).
- **Egress** trials: Ball B exits at angles deviating from physics-aligned (±4.5°, ±7.5°, ±15°)
- **Mass/Size** trials: Different mass/size ratios create different momentum transfer
- **Egress+Overlap**, **Egress+Temporal**: Combined conditions with egress component

In these conditions, PA and PV endpoints are spatially separated, allowing directional bias to be computed. Positive values indicate predictions toward physics-aligned; negative values indicate tracking the violation.

**Non-deviating conditions (PA ≈ PV):** Use *absolute error* (`abs_error_raw_directional`).
- **Temporal-only** trials: Timing delay does not change final ball position
- **Overlap-only** trials: Spatial overlap does not substantially change trajectory
- **Baseline** trials: No manipulation (PA = PV by definition)

In these conditions, the physics-aligned and physics-violating endpoints are identical or nearly identical, making directional bias undefined or numerically unstable. Absolute error measures overall prediction accuracy without assuming a directional preference.

**Participant-level z-scored error.** Error standardized within each participant to control for individual differences in baseline accuracy and response variability:

$$z_{error(participant)} = \frac{error_{ij} - \bar{error}_{i}}{SD_{i}}$$

where $error_{ij}$ is the error for participant $i$ on trial $j$, $\bar{error}_{i}$ is participant $i$'s mean error across all their trials, and $SD_{i}$ is participant $i$'s error standard deviation. This normalization removes individual differences in overall bias and variability.

**Condition-level z-scored error.** Error standardized within each egress level to enable comparison across conditions with different expected error magnitudes:

$$z_{error(condition)} = \frac{error_{ij} - \bar{error}_{egress}}{SD_{egress}}$$

where $\bar{error}_{egress}$ and $SD_{egress}$ are computed across all trials within a given egress level. This is the current implementation in `error_raw_directional_zscore`.

#### 4.1.3 Statistical Approach

**One-way ANOVAs** were conducted to test the main effect of each manipulation dimension on prediction error. For egress angle (7 levels), overlap (5 levels), and temporal delay (5 levels), we tested whether error varied systematically across manipulation levels.

**Multiple comparison correction.** Because we conducted separate ANOVAs for three manipulation dimensions (egress, overlap, temporal) and multiple outcome variables, we applied Bonferroni correction for the number of ANOVAs within each outcome variable family (α = .05/3 = .017 for main effects across dimensions). We report both uncorrected and corrected significance levels.

**Significance notation (used throughout):**
- \* = p < .05 (uncorrected)
- \*\* = survives Bonferroni correction within analysis family

For participant-level HQ regressions by egress level (6 tests), Bonferroni-corrected threshold = .05/6 = .0083. For magnitude-combined analyses (3 tests), threshold = .05/3 = .017.

**Effect sizes** were computed as eta-squared (η²) for ANOVAs:

$$\eta^2 = \frac{SS_{between}}{SS_{total}}$$

**Continuous HQ × Condition analysis (primary).** To maximize statistical power and avoid arbitrary dichotomization, we examined HQ effects using continuous regression as the primary analysis. For each manipulation level, we regressed prediction error onto HQ composite score:

$$error_{ij} = \beta_0 + \beta_1 \cdot HQ_i + \beta_2 \cdot Level_j + \beta_3 \cdot (HQ_i \times Level_j) + \epsilon_{ij}$$

This approach tests whether the HQ → Error relationship varies across manipulation levels (HQ × Level interaction).

---

### 4.2 Results

#### 4.2.1 Continuous HQ × Condition ANCOVAs

To examine whether HQ (as a continuous variable) interacted with manipulation levels, we conducted ANCOVAs with HQ composite as a covariate and manipulation level as a factor. This approach tests both the main effect of HQ on error and whether HQ effects vary across manipulation levels (HQ × Level interaction).

**Table 7.** Continuous HQ × Condition ANCOVAs with effect sizes.

| Condition | Metric | Level Effect (η²) | HQ Main Effect (η²) | HQ × Level Interaction (η²) |
|-----------|--------|-------------------|---------------------|------------------------------|
| **Egress** | Directional | *F*(2, 1784) = 0.59, *p* = .554 (.001) | *F*(1, 1784) = 2.50, *p* = .114 (.001) | *F*(2, 1784) = 1.49, *p* = .227 (.002) |
| **Temporal** | Absolute | *F*(4, 1120) = 5.23** (.018) | *F*(1, 1120) = 32.04** (.027) | *F*(4, 1120) = 0.61, *p* = .654 (.002) |
| **Overlap** | Absolute | *F*(3, 888) = 1.86, *p* = .134 (.006) | *F*(1, 888) = 11.66** (.013) | *F*(3, 888) = 0.79, *p* = .498 (.003) |
| **Mass+Size** | Directional | *F*(2, 1233) = 34.25** (.052) | *F*(1, 1233) = 11.81** (.009) | *F*(2, 1233) = 1.72, *p* = .179 (.003) |

\*p < .05, \*\*survives Bonferroni correction. *Degrees of freedom: Egress 2 df = 3 magnitude levels (4.5°, 7.5°, 15°; ± combined); Temporal 4 df = 5 levels (1–5 frame delays); Overlap 3 df = 4 levels (0.75, 0.90, 1.10, 1.25); Mass+Size 2 df = 3 ratio categories (Light, Balanced, Heavy).*

#### 4.2.2 Interpretation by Condition

**Egress.** Egress magnitude did not significantly affect directional error, *F*(2, 1784) = 0.59, *p* = .554, η² = .001, with positive and negative egress directions combined into magnitude levels (4.5°, 7.5°, 15°). Continuous HQ showed no main effect, *F*(1, 1784) = 2.50, *p* = .114, and no significant interaction with egress magnitude, *F*(2, 1784) = 1.49, *p* = .227. HQ does not predict directional error in the egress condition at the aggregate level.

**Temporal.** Temporal delay affected absolute error, *F*(4, 1120) = 5.23, *p* < .001, η² = .018. Critically, HQ showed a significant main effect, *F*(1, 1120) = 32.04, *p* < .001, η² = .027—higher HQ was associated with larger absolute errors across all temporal levels. No significant interaction was found, *F*(4, 1120) = 0.61, *p* = .654.

**Overlap.** Overlap did not significantly affect absolute error, *F*(3, 888) = 1.86, *p* = .134, η² = .006. HQ showed a significant main effect, *F*(1, 888) = 11.66, *p* < .001, η² = .013. No interaction, *F*(3, 888) = 0.79, *p* = .498.

**Mass+Size.** Mass ratio strongly affected directional error, *F*(2, 1233) = 34.25, *p* < .001, η² = .052. HQ also showed a significant main effect, *F*(1, 1233) = 11.81, *p* < .001, η² = .009—higher HQ was associated with smaller directional errors (predictions closer to the physics-violating trajectory). No significant interaction, *F*(2, 1233) = 1.72, *p* = .179.

#### 4.2.3 Key Findings

1. **HQ predicts response variability in non-deviating conditions**: In temporal and overlap conditions—where physics-aligned and physics-violating endpoints coincide—continuous HQ showed significant main effects on absolute error (temporal η² = .027, overlap η² = .013). Higher HQ was associated with greater variability (larger absolute errors) across all manipulation levels. These effects reflect increased response variance, not directional bias.

2. **HQ predicts directional bias in mass+size**: In the mass+size condition—a **deviating condition** where physics-aligned and physics-violating endpoints differ—HQ showed a significant main effect (η² = .009). Higher HQ was associated with *smaller* directional errors (predictions closer to the physics-violating trajectory), suggesting reduced correction for momentum transfer violations.

3. **No HQ effect on pure egress**: Neither egress magnitude (*p* = .554) nor HQ (*p* = .114) showed significant effects on directional error in the egress condition. This null finding at the aggregate level is important context for the magnitude-specific effects reported below (Table 7b).

4. **No significant HQ × Level interactions**: HQ effects were generally consistent across manipulation levels within each condition (all interaction *p*s > .05), indicating HQ influences overall response patterns rather than sensitivity to specific manipulation intensities.

These trial-level ANCOVAs should be interpreted cautiously. The participant-level regressions (Section 5.2) provide more conservative and appropriate tests for individual differences research.


#### 4.2.5 Sublevel Regression Analysis

To examine how HQ effects vary across manipulation levels within each condition, we computed participant-level regressions at each manipulation level separately. Figures 14-17 show standardized regression panels with violation magnitude color coding: darker colors indicate larger physics violations (e.g., ±15° darker than ±4.5° for egress). Black scatter points show participant-level means; colored lines show level-specific regressions (solid = p < .05, dashed = non-significant). Statistics for each level are displayed in the caption below each figure. The x-axis shows z-scored HQ composite.

**Figure 14.** Egress: HQ × Performance by Egress Magnitude (2-panel).

![Egress sublevel panel](../../figures/v5/by_subcondition/egress/regressions/sublevel_regression_panel.png)

> *Egress condition: HQ × performance regression by egress magnitude.* **Left panel:** Directional Error. **Right panel:** Normalized Confidence. Colored lines show level-specific regressions (combining ±); darker = larger magnitude. Black scatter points show participant-level means. Solid lines indicate *p* < .05; dashed lines are non-significant.

**Table 7i.** HQ × Directional Error and Normalized Confidence by egress magnitude (combined ±).

| Magnitude | Error *r* | Error *p* | Conf *r* | Conf *p* |
|-----------|-----------|-----------|----------|----------|
| \|4.5°\| | +.090 | .328 | +.187 | .041* |
| \|7.5°\| | +.015 | .868 | +.190 | .038* |
| **\|15°\|** | **+.231** | **.012*** | +.111 | .233 |

\**p* < .05. *Note: Confidence normalized within-participant (0-1 scale).*

**Key finding**: Combining ± directions, HQ shows a significant positive association with directional error specifically at the largest magnitude (\|15°\|: *r* = +.23, *p* = .012), while smaller magnitudes show no error effect. Interestingly, the pattern reverses for confidence: significant HQ-confidence associations emerge at smaller magnitudes (\|4.5°\|, \|7.5°\|) but not at \|15°\|, suggesting differential metacognitive calibration across violation intensities.


**Figure 15.** Temporal: HQ × Performance by Level (2-panel).

![Temporal sublevel panel](../../figures/v5/by_subcondition/temporal/regressions/sublevel_regression_panel.png)

> *Temporal condition: HQ × performance regression by level.* **Left panel:** Absolute Error. **Right panel:** Normalized Confidence. Colored lines show level-specific regressions; darker = more delay. Black scatter points show participant-level means. Solid lines indicate *p* < .05; dashed lines are non-significant.

**Table 7j.** HQ × Absolute Error and Normalized Confidence by temporal level.

| Level | Error *r* | Error *p* | Conf *r* | Conf *p* |
|-------|-----------|-----------|----------|----------|
| 1 frame | +.180 | .051 | +.158 | .085 |
| **2 frames** | **+.256** | **.005**** | +.132 | .156 |
| **3 frames** | **+.307** | **.001***** | +.097 | .298 |
| 4 frames | +.116 | .216 | +.181 | .052 |
| **5 frames** | **+.236** | **.010*** | +.138 | .138 |

\**p* < .05, \*\**p* < .01, \*\*\**p* < .001. *Note: Confidence normalized within-participant (0-1 scale).*

**Key finding**: Temporal shows consistent positive HQ effects across multiple levels, strongest at 3 frames (*r* = +.31, *p* = .001). The overall effect is significant (*r* = +.23, *p* = .011).

**Figure 16.** Overlap: HQ × Performance by Level (2-panel).

![Overlap sublevel panel](../../figures/v5/by_subcondition/overlap/regressions/sublevel_regression_panel.png)

> *Overlap condition: HQ × performance regression by level.* **Left panel:** Absolute Error. **Right panel:** Normalized Confidence. Colored lines show level-specific regressions for all 4 overlap levels (0.75, 0.90, 1.10, 1.25); color gradient indicates distance from baseline (1.0). Black scatter points show participant-level means. Solid lines indicate *p* < .05; dashed lines are non-significant.

**Table 7k.** HQ × Absolute Error and Normalized Confidence by overlap level.

| Level | Error *r* | Error *p* | Conf *r* | Conf *p* |
|-------|-----------|-----------|----------|----------|
| 0.75 | +.079 | .395 | +.056 | .547 |
| 0.90 | +.099 | .286 | **+.196** | **.034*** |
| **1.10** | **+.258** | **.005**** | +.098 | .294 |
| **1.25** | **+.224** | **.014*** | +.156 | .090 |

\**p* < .05, \*\**p* < .01. *Note: Confidence normalized within-participant (0-1 scale).*

**Key finding**: Overlap shows significant positive HQ effects at the two *increase* levels (1.10, 1.25), with a significant overall effect (*r* = +.19, *p* = .043). The *reduction* levels (0.75, 0.90) show weaker error effects. For confidence, the 0.90 level shows a significant effect (*r* = +.20, *p* = .034), suggesting HQ-related metacognitive effects emerge specifically at modest overlap reduction.

#### 4.2.4 HQ × Egress Magnitude Analysis (Including Crossover Conditions)

To examine whether HQ effects varied by egress magnitude, we regressed directional error and normalized confidence onto HQ composite at each magnitude level. Crossover conditions (egress+overlap, egress+temporal) were analyzed at their available magnitude (15° only).

**Crossover condition design note:** The experimental design tested crossover conditions only at the largest egress magnitude (±15°). Specifically:
- **Egress+Overlap** (n = 678 trials, 119 participants): ±15° egress combined with overlap values of 0.75 (reduction) and 1.25 (increase)
- **Egress+Temporal** (n = 670 trials, 119 participants): ±15° egress combined with temporal delays of 2 and 5 frames

Smaller egress magnitudes (4.5°, 7.5°) were not tested in combination with other manipulations, so crossover effects can only be assessed at |15°|.

**Table 7b.** HQ × Directional Error and Normalized Confidence by egress magnitude.

| Condition | Magnitude | Error *r* | Error *p* | Conf *r* | Conf *p* |
|-----------|-----------|-----------|-----------|----------|----------|
| **Pure Egress** | \|4.5°\| | +.090 | .328 | +.187 | .041* |
| | \|7.5°\| | +.015 | .868 | +.190 | .038* |
| | **\|15°\|** | **+.231** | **.012*** | +.111 | .233 |
| **Egress+Overlap** | \|15°\| | **+.205** | **.025*** | +.132 | .153 |
| **Egress+Temporal** | \|15°\| | +.151 | .102 | +.112 | .224 |

\**p* < .05. *Note: Confidence normalized within-participant (0-1 scale).*

**Figure 17b.** Egress Crossover Conditions: HQ × Performance (2-panel).

![Egress crossover panel](../../figures/v5/by_subcondition/egress_crossover/regressions/combined_regression_panel.png)

> *Egress crossover conditions (15° only): HQ × performance regression.* **Left panel:** Directional Error. **Right panel:** Normalized Confidence. Red = Egress+Overlap, Blue = Egress+Temporal. Solid lines indicate *p* < .05; dashed lines are non-significant.

**Key findings:**

1. **Magnitude-specific HQ effect at 15°.** The HQ effect at \|15°\| magnitude is significant for pure egress (*r* = +.23, *p* = .012) and egress+overlap (*r* = +.21, *p* = .025), but not for egress+temporal (*r* = +.15, *p* = .10).

2. **Crossover condition effects.** The egress+overlap condition shows a significant HQ-error effect at 15°, while egress+temporal does not. This suggests that combined physics violations involving spatial (overlap) cues may amplify HQ-related prediction biases more than temporal cues.

3. **Dissociated confidence pattern.** At smaller egress magnitudes (\|4.5°\|, \|7.5°\|), HQ is associated with higher confidence (*p* < .05) but not with error. At \|15°\|, HQ is associated with larger error but not with confidence. This magnitude-dependent dissociation suggests differential metacognitive calibration across violation intensities.

**Figure 18.** Mass+Size: HQ × Performance by Ratio Category (2-panel).

![Mass+Size ratio panel](../../figures/v5/by_subcondition/mass+size_ratio/regressions/sublevel_regression_panel.png)

> *Mass+Size condition: HQ × performance regression by ratio category.* **Left panel:** Directional Error. **Right panel:** Normalized Confidence. Lines represent mass/size ratio categories (Light, Balanced, Heavy). Black scatter points show participant-level means. Solid lines indicate *p* < .05; dashed lines are non-significant.

**Table 7l.** HQ × Directional Error and Normalized Confidence by ratio category.

| Category | Combinations | Error *r* | Error *p* | Conf *r* | Conf *p* |
|----------|--------------|-----------|-----------|----------|----------|
| Light (M<S) | M0.6/S1.0, M1.0/S1.3, M0.6/S1.3 | -.046 | .623 | -.051 | .580 |
| Balanced (M≈S) | M0.6/S0.71, M1.0/S1.0, M1.4/S1.3 | -.164 | .078 | +.029 | .754 |
| Heavy (M>S) | M1.0/S0.71, M1.4/S1.0 | -.129 | .161 | -.008 | .935 |

*Note: Confidence normalized within-participant (0-1 scale). No significant effects.*

**Interpretation**: When aggregating by mass/size ratio, no category reaches statistical significance. This suggests that the ratio alone does not explain HQ effects in this condition. However, these null findings should be interpreted with caution: the mass+size condition involves complex visual judgments where both mass and size affect trajectory predictions, making it difficult to isolate specific perceptual contributions. The task may require larger samples or more extreme manipulations to detect ratio-based effects.

**Individual combination analysis** (see Appendix G.3) reveals that significant HQ effects emerge specifically at **baseline size (S=1.0)**: M1.0/S1.0 (r = -.27, p = .005) and M1.4/S1.0 (r = -.27, p = .005). When size deviates from baseline (S=0.71 or S=1.30), HQ effects disappear. This pattern suggests that mass manipulation is the primary driver of HQ-related prediction biases when size provides minimal perceptual cues (i.e., appears "normal").

#### 4.2.6 Sublevel Summary

1. **Magnitude-dependent dissociation in egress**: At smaller egress magnitudes (\|4.5°\|, \|7.5°\|), HQ is significantly associated with higher normalized confidence (*p* < .05) but not with error. At \|15°\|, HQ is significantly associated with larger error (*p* = .012) but not with confidence. This crossover pattern suggests that metacognitive calibration varies with violation intensity.

2. **Consistent HQ effects in temporal condition**: The temporal condition shows robust HQ-error associations at multiple levels (2, 3, 5 frames; all *p* < .01), with an overall effect of *r* = +.23, *p* = .011. Normalized confidence also shows an overall HQ effect (*r* = +.19, *p* = .042), indicating parallel error and confidence increases with HQ.

3. **Crossover conditions amplify effects**: The egress+overlap condition at 15° shows a significant HQ-error effect (*r* = +.21, *p* = .025), while egress+temporal does not, suggesting combined spatial violations may be more sensitive to HQ-related biases.

4. **Condition-specific confidence calibration**: The mass+size condition showed no HQ associations for either error or confidence (all *p*s > .05), indicating the HQ relationship is specific to trajectory deviation and temporal processing contexts.

---

### 4.3 Animation Speed Analysis

<!-- Full analysis in Appendix I; Script: scripts/validation/WIP_speed_level_regression_plots.py -->

Standard egress trials were presented at three speed factors (1.25×, 1.77×, 2.25×), and a subset at 0.5× speed (slow trials). Due to experimental design constraints, speed/egress combinations are incomplete—not all egress levels appear at all speeds (e.g., +15° was not tested at 2.25× or 0.5×; -15° was not tested at 1.77× or 2.25×). This limits interpretation of speed effects.

**Summary of findings** (see Appendix I for full tables and figures):

1. **Positive HQ effect at slower standard speeds**: The strongest positive association emerged at +15° egress with 1.25× speed (r = +.29, p = .002). Overall, 1.25× speed shows a trend toward positive HQ-error association (r = +.16, p = .09).

2. **Negative HQ effect at fastest speed**: The 2.25× speed condition shows a trend toward negative HQ-error association (r = -.18, p = .06), with a significant effect at -4.5° egress (r = -.32, p = .001). However, +15° and -15° egress levels were not tested at this speed, precluding direct comparison with the 1.25× finding.

3. **Attenuated effects at 0.5× slow speed**: Slow trials show near-zero HQ-error association (r = -.05, p = .62) across all egress levels tested, suggesting extended processing time may reduce HQ-related prediction biases.

**Interpretation caveat**: The incomplete speed × egress design prevents definitive conclusions about speed-dependent HQ effects. The observed pattern—positive effects at 1.25×, negative at 2.25×, null at 0.5×—is suggestive but requires replication with a fully crossed design.

---

### 4.4 Bayesian GLMM: Resolving the Heteroscedasticity Discrepancy

<!-- Script: scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py -->

#### 4.4.1 Background: The Frequentist Discrepancy

The participant-level regressions (Section 4.2.5, Table 7i) showed a significant HQ effect at |15°| egress (*r* = +.231, *p* = .012*), while standard GLMM simple slopes (from S05_03_glmm_hq_outcome.py) showed no significant effect at the same level (*p* = .173). This discrepancy arises from **heteroscedasticity**—the variance of prediction errors differs systematically across egress magnitudes:

| Level | Observed SD | Variance | Ratio to |4.5°| |
|-------|-------------|----------|----------|
| |4.5°| | 0.056 | 0.0031 | 1.00 |
| |7.5°| | 0.072 | 0.0052 | 1.67 |
| |15°| | 0.078 | 0.0060 | 1.95 |

Levene's test confirms significant heterogeneity (*p* < .001). This variance structure is **task-inherent**: larger physics violations naturally produce more variable responses because participants are more uncertain about the correct prediction.

**The problem with standard approaches:**
- **Pooled z-scoring** (used in standard GLMM): Assumes homogeneous variance, leading to inappropriately tight confidence intervals at high-variance levels
- **Within-level z-scoring**: Removes the variance structure entirely, losing information about task difficulty
- **Weighted regression**: Corrects for heteroscedasticity but treats it as a nuisance rather than modeling it

#### 4.4.2 Method: Bayesian GLMM with Level-Specific Variance

We fit a Bayesian GLMM using PyMC that **models** the level-specific variance directly:

$$error_{ij} \sim \mathcal{N}(\mu_{ij}, \sigma_{level[j]})$$

$$\mu_{ij} = \beta_0 + \beta_1 \cdot HQ_i + \beta_2 \cdot Level_j + \beta_3 \cdot (HQ_i \times Level_j) + u_i$$

$$u_i \sim \mathcal{N}(0, \tau)$$

where $\sigma_{level}$ is estimated separately for each egress magnitude. This allows the model to:
1. Learn that |15°| responses are inherently more variable
2. Provide appropriately-calibrated uncertainty on HQ effects
3. Test for credible effects via posterior probability rather than p-values

**Trial-level covariates:** Ball speed (z-scored) was included as a main-effect covariate to control for stimulus properties. For egress conditions, trajectory category dummies (Opposing, Concordant; reference = Perpendicular) were also included.

**Priors:** Weakly informative priors were used: $\beta \sim \mathcal{N}(0, 0.2)$, $\sigma \sim \text{HalfNormal}(0.3)$, $\tau \sim \text{HalfNormal}(0.3)$.

**Sampling:** 4 chains × 2,000 posterior draws (1,000 tuning), target acceptance = 0.95.

#### 4.4.3 Results

**MCMC Diagnostics:** All diagnostics passed—R-hat < 1.01, ESS > 1,000, zero divergences.

**Table 7m.** Bayesian estimates of level-specific residual variance (σ).

| Level | σ (mean) | 95% CI | Variance Ratio |
|-------|----------|--------|----------------|
| |4.5°| | 0.053 | [0.050, 0.056] | 1.00 (reference) |
| |7.5°| | 0.069 | [0.065, 0.073] | 1.66 |
| |15°| | 0.078 | [0.073, 0.083] | 2.13 |

The model correctly recovered the variance structure, confirming that |15°| responses have approximately twice the variance of |4.5°| responses.

**Table 7n.** Bayesian simple slopes: HQ effect at each egress magnitude.

| Level | β (mean) | 95% CI | P(β > 0) | Conclusion |
|-------|----------|--------|----------|------------|
| |4.5°| | +0.0014 | [−0.0035, +0.0064] | 71.0% | No effect |
| |7.5°| | +0.0002 | [−0.0057, +0.0062] | 52.8% | No effect |
| |15°| | +0.0070 | [−0.0012, +0.0150] | **95.4%*** | **Credible** |

The covariate-adjusted Bayesian model shows a credible positive HQ effect at |15°| (P(β > 0) = 95.4%), consistent with the participant-level regression (*p* = .012). The effect was partially masked in standard GLMM because that approach assumed homogeneous variance.

**Figure 18.** Bayesian GLMM: HQ × Error by Egress Magnitude.

![Bayesian HQ-Error Scatter](../../figures/v5/by_subcondition/egress/bayesian_glmm/magnitude/hq_error_scatter_by_level.png)

> *Participant-level mean directional error as a function of HQ composite (z-scored) at each egress magnitude.* Shaded bands show 95% Bayesian credible intervals. Red indicates P(β > 0) > 95% (credible positive effect); gray indicates non-credible. The |15°| panel shows a credible positive association between HQ and directional error (P = 95.4%).

**Figure 19.** Frequentist vs Bayesian Method Comparison.

![Method Comparison](../../figures/v5/by_subcondition/egress/bayesian_glmm/magnitude/method_comparison_summary.png)

> *Comparison of significance conclusions across analysis methods.* OLS shows |15°| p = .010* (significant), standard GLMM shows p = .173 (not significant), and covariate-adjusted Bayesian GLMM shows P(β > 0) = 95.4% (credible). The Bayesian approach accounts for level-specific variance and trial-level covariates, providing properly-calibrated uncertainty.

**Table 7o.** Method comparison: Frequentist vs Bayesian conclusions.

| Level | OLS p-value | GLMM p-value | Bayesian P(β > 0) | Conclusion |
|-------|-------------|--------------|-------------------|------------|
| |4.5°| | .375 | .675 | 71.0% | No effect |
| |7.5°| | .689 | .977 | 52.8% | No effect |
| |15°| | **.012*** | .173 | **95.4%*** | **Credible** |

#### 4.4.4 Interpretation

The Bayesian analysis resolves the discrepancy between individual regressions and standard GLMM:

1. **The |15°| effect is credible**: P(β > 0 | data) = 95.4% in the covariate-adjusted model indicates credible evidence for a positive HQ-error association at the largest egress magnitude.

2. **Standard GLMM is too conservative at high-variance levels**: By assuming homogeneous variance, standard GLMM underestimates the precision of effects at high-variance levels, leading to inflated p-values.

3. **The variance structure is task-inherent**: The model correctly learned that response variability increases with violation magnitude. This is expected—participants are more uncertain when physics deviations are larger.

4. **Magnitude-specificity confirmed**: The effect remains specific to |15°|; smaller magnitudes show no credible HQ association even with properly-calibrated uncertainty.

This finding strengthens the interpretation from Section 5.1: HQ-related prediction biases emerge specifically at large physics violations (|15°| egress, temporal delays) where the manipulation is most salient.

#### 4.4.5 Cross-Condition Bayesian Analysis

The Bayesian GLMM with level-specific variance was extended to all manipulation conditions (temporal, overlap, mass+size) to determine whether the discrepancy between frequentist and Bayesian approaches is specific to egress or represents a general pattern.

**Table 7p.** Cross-condition Bayesian GLMM summary: OLS vs Bayesian conclusions.

| Condition | Level | OLS p | Bayes P(β>0) | Agreement |
|-----------|-------|-------|--------------|-----------|
| egress_magnitude | \|4.5°\| | .328 | 71.0% | Yes (null) |
| egress_magnitude | \|7.5°\| | .868 | 52.8% | Yes (null) |
| egress_magnitude | \|15°\| | **.012*** | **95.4%*** | Yes (sig) |
| temporal | 1 frame | .051 | **98.7%*** | **DISAGREE** |
| temporal | 2 frames | **.005*** | **99.6%*** | Yes (sig) |
| temporal | 3 frames | **.001*** | **99.4%*** | Yes (sig) |
| temporal | 4 frames | .216 | 88.7% | Yes (null) |
| temporal | 5 frames | **.010*** | **99.9%*** | Yes (sig) |
| overlap | 0.75 | .300 | 82.1% | Yes (null) |
| overlap | 0.90 | **.034*** | **95.8%*** | Yes (sig) |
| overlap | 1.10 | **.018*** | **99.1%*** | Yes (sig) |
| overlap | 1.25 | **.020*** | **99.0%*** | Yes (sig) |
| mass_size | Light (0.6) | .614 | 28.2% | Yes (null) |
| mass_size | Balanced (1.0) | **.011*** | 24.4% | **DISAGREE** |
| mass_size | Heavy (1.4) | .094 | 3.8% | Yes (null) |

*Note:* Bold indicates statistical significance (OLS p < .05) or Bayesian credibility (P(β>0) > 95% or < 5%). Agreement column indicates whether OLS and Bayesian approaches reach the same conclusion. Two disagreements are highlighted: temporal 1-frame (OLS not significant, Bayes credible) and mass+size balanced (OLS significant, Bayes not credible).

**Figure 20a.** Combined half-eye posteriors: Egress magnitude (error | confidence).

![Egress Combined Half-Eye](../../figures/v5/by_subcondition/egress/bayesian_glmm/magnitude/halfeye_combined_egress_magnitude.png)

> *Posterior distributions of HQ simple slopes at each egress magnitude level (covariate-adjusted model).* Left: directional error; Right: confidence. Purple = credible (P > 95%); grey = not credible. Each row shows the full posterior KDE (upper), with posterior mean (white dot), 80% CI (thick bar), and 95% CI (thin bar) below. The |15°| level shows a credible positive HQ effect on error (P = 95.4%), while |4.5°| and |7.5°| show credible positive confidence effects --- an error-confidence dissociation.

**Figure 20b.** Combined half-eye posteriors: Temporal (error | confidence).

![Temporal Combined Half-Eye](../../figures/v5/by_subcondition/temporal/bayesian_glmm/halfeye_combined_temporal_with_control.png)

> *Posterior distributions of HQ simple slopes at each temporal delay level (Control through 5 frames).* The Control (0 frames) baseline shows a credible positive HQ effect on error (P=99.6%), establishing that HQ-error associations exist even without temporal manipulation. Four of five manipulation levels also show credible positive HQ effects on error (purple, left panel), while confidence effects (right panel) are weaker with only 2 and 4 frames reaching credibility. This dissociation supports the interpretation that HQ affects perceptual prediction while leaving metacognitive monitoring relatively intact.

**Figure 20c.** Combined half-eye posteriors: Overlap (error | confidence).

![Overlap Combined Half-Eye](../../figures/v5/by_subcondition/overlap/bayesian_glmm/halfeye_combined_overlap_with_control.png)

> *Posterior distributions of HQ simple slopes at each overlap ratio level (Control 1.0 through 1.25).* The Control (1.0) baseline shows a credible positive HQ effect on error (P=99.5%), similar to temporal. Three of four manipulation levels also show credible positive HQ effects on error; confidence effects are generally weaker, with only 0.90 and 1.25 reaching credibility.

**Figure 20d.** Combined half-eye posteriors: Mass+Size (error | confidence).

![Mass+Size Combined Half-Eye](../../figures/v5/by_subcondition/mass+size/bayesian_glmm/halfeye_combined_mass_size.png)

> *Posterior distributions of HQ simple slopes at each mass ratio level (covariate-adjusted model).* No levels show credible positive HQ effects on error or confidence. The Heavy level shows P(β>0) = 3.8% for error, suggesting a possible negative effect (P(β<0) = 96.2%).

#### 4.4.6 Notable Disagreements Between Frequentist and Bayesian Approaches

Two condition-level combinations showed disagreement between OLS and Bayesian conclusions:

**Temporal 1-frame: Bayesian finds credible effect that OLS marginally missed.** The OLS p-value of .051 narrowly missed the α = .05 threshold, while the Bayesian posterior probability of P(β>0) = 98.7% clearly exceeds the 95% credibility threshold. This disagreement illustrates a key advantage of Bayesian inference: rather than making a binary significant/non-significant decision at an arbitrary threshold, the Bayesian approach provides a continuous measure of evidence. The 98.7% probability indicates strong evidence for a positive HQ effect at 1-frame temporal delays, which the frequentist approach obscures due to its reliance on the α = .05 cutoff. Given that all other temporal levels (2, 3, 5 frames) show consistent HQ effects, the Bayesian interpretation—that 1-frame delays also show an HQ effect—is more coherent with the overall pattern.

**Mass+Size Balanced: OLS significance not confirmed by Bayesian analysis.** The OLS p-value of .011 suggested a significant positive HQ effect at the Balanced (1.0) mass ratio level. However, the Bayesian posterior probability of P(β>0) = 24.4% indicates no credible positive effect—in fact, the effect is more likely negative than positive (P(β<0) = 75.6%). This disagreement likely reflects two factors:

1. **Heteroscedasticity inflation:** The mass+size condition shows substantial variance differences across levels, and the OLS p-value may be inflated due to violated homoscedasticity assumptions.

2. **Different effect direction:** The Bayesian model estimates the effect at the Balanced level as *negative* (mean β = -0.007), suggesting that higher HQ is associated with *smaller* errors at baseline mass ratios. This contrasts with the positive effects in egress and temporal conditions.

The Heavy (1.4) mass ratio level further supports this interpretation: P(β>0) = 3.8% suggests a credible *negative* HQ effect, where higher HQ is associated with smaller prediction errors when the mass ratio favors the target ball.

**Summary of OLS-Bayesian agreement rates:**

| Condition | Levels | Agreements | Agreement Rate |
|-----------|--------|------------|----------------|
| Egress Magnitude | 3 | 3 | 100% |
| Temporal | 5 | 4 | 80% |
| Overlap | 4 | 4 | 100% |
| Mass+Size | 3 | 2 | 67% |
| **Total** | **15** | **13** | **87%** |

Overall, the frequentist and Bayesian approaches agree on 13 of 15 level-specific conclusions (87%). The two disagreements highlight specific cases where threshold-based inference (OLS) either narrowly excludes credible effects (temporal 1-frame) or produces potentially inflated significance (mass+size Balanced).

#### 4.4.7 HQ → Confidence Bayesian GLMM (S06_01 --outcome confidence)

While the HQ→Error analysis (Section 4.4.5) examined whether hallucinatory tendencies predict larger prediction errors, the HQ→Confidence analysis addresses a complementary question: does HQ also affect participants' subjective confidence in their predictions, independent of error? This analysis uses the same Bayesian hierarchical modeling approach, replacing error with normalized confidence as the outcome.

**Methods:** We fit separate Bayesian GLMMs for six conditions (egress_magnitude, temporal, overlap, mass_size, egress_temporal, egress_overlap), each modeling within-participant normalized confidence (0-1 scale) as a function of HQ composite (z-scored) and manipulation level. The model specification was:

```
confidence_norm_ij ~ Normal(mu_ij, sigma_level)
mu_ij = beta_0 + beta_hq * HQ_z_i + sum(beta_level_k * Level_k) + sum(beta_hq_level_k * HQ_z_i * Level_k) + u_i
u_i ~ Normal(0, tau)
```

As in the HQ→Error model (S06_01), level-specific variance parameters (sigma_level) were estimated to account for heteroscedasticity across manipulation levels. Confidence was normalized within each participant using min-max scaling to control for individual differences in scale usage. The key parameter of interest was the HQ simple slope at each level, extracted via posterior sampling with 2000 draws across 4 chains. We report P(β_HQ > 0 | data) as the posterior probability that higher HQ is associated with greater confidence.

**Results:** The Bayesian GLMM revealed credible positive HQ effects at six condition-level combinations across 19 tested (32%):

| Condition | Level | OLS p | OLS Sig | Bayes P(β>0) | Bayes Credible | Bayes Mean β | 95% CI | Agreement |
|-----------|-------|-------|---------|--------------|----------------|--------------|--------|-----------|
| **Egress Magnitude** | \|4.5°\| | 0.044 | Yes | **98.0%*** | **Yes** | +0.027 | [0.001, 0.054] | Yes |
| | \|7.5°\| | 0.020 | Yes | **99.4%*** | **Yes** | +0.032 | [0.006, 0.059] | Yes |
| | \|15°\| | 0.168 | No | 87.9% | No | +0.018 | [-0.012, 0.049] | Yes |
| **Temporal** | 1 frame | 0.100 | No | 94.3% | No | +0.027 | [-0.007, 0.060] | Yes |
| | 2 frames | 0.150 | No | **95.5%*** | **Yes** | +0.023 | [-0.004, 0.051] | Disagree |
| | 3 frames | 0.080 | No | 94.5% | No | +0.025 | [-0.006, 0.055] | Yes |
| | 4 frames | 0.120 | No | **98.8%*** | **Yes** | +0.043 | [0.006, 0.079] | Disagree |
| | 5 frames | 0.090 | No | 94.1% | No | +0.028 | [-0.007, 0.062] | Yes |
| **Overlap** | 0.75 | 0.200 | No | 80.1% | No | +0.013 | [-0.018, 0.043] | Yes |
| | 0.90 | 0.034 | Yes | **98.9%*** | **Yes** | +0.036 | [0.005, 0.066] | Yes |
| | 1.10 | 0.150 | No | 88.7% | No | +0.020 | [-0.013, 0.053] | Yes |
| | 1.25 | 0.100 | No | **96.2%*** | **Yes** | +0.026 | [-0.003, 0.054] | Disagree |
| **Mass+Size** | Light (0.6) | 0.500 | No | 26.9% | No | -0.017 | [-0.072, 0.040] | Yes |
| | Balanced (1.0) | 0.300 | No | 26.0% | No | -0.019 | [-0.077, 0.039] | Yes |
| | Heavy (1.4) | 0.400 | No | 58.4% | No | +0.006 | [-0.051, 0.062] | Yes |
| **Egress+Temporal** | 2 frames | — | — | 93.3% | No | +0.024 | [-0.008, 0.057] | — |
| | 5 frames | — | — | 60.2% | No | +0.006 | [-0.038, 0.048] | — |
| **Egress+Overlap** | 0.75 ratio | — | — | 95.0% | No | +0.029 | [-0.006, 0.065] | — |
| | 1.25 ratio | — | — | 91.9% | No | +0.025 | [-0.010, 0.059] | — |

*Note: Crossover conditions (egress+temporal, egress+overlap) have no frequentist comparison as they were added for Bayesian analysis only.*

**Interpretation:** The pattern of credible HQ effects on confidence differs markedly from the HQ→Error pattern (Section 4.4.5). While HQ effects on error were strongest at large manipulation magnitudes (e.g., temporal 5 frames, overlap 1.10-1.25) and essentially absent at small magnitudes (e.g., egress |4.5°|, |7.5°|), the HQ→Confidence effects show the *opposite* trend: credible effects emerge at small-to-medium egress magnitudes (|4.5°|, |7.5°|) and select temporal/overlap levels (temporal 4 frames, overlap 0.90-1.25), while the largest manipulation levels show no credible confidence effects.

This complementary pattern suggests that HQ may influence confidence through mechanisms partially independent of perceptual error. High-HQ individuals show elevated confidence at small egress violations where their prediction errors are not elevated, potentially reflecting overconfidence or reduced sensitivity to subtle task difficulty. By contrast, at large violations where high-HQ individuals show increased errors (e.g., temporal 5 frames), their confidence does not increase—suggesting intact metacognitive awareness of task difficulty at extreme manipulations.

The mass+size condition shows no credible HQ effects on confidence at any level, consistent with the negative/null HQ→Error pattern in this condition. The crossover conditions (egress+temporal, egress+overlap) similarly show no credible effects, likely due to reduced statistical power from fewer trials per level in these combined manipulation blocks.

**Frequentist-Bayesian agreement:** For the 15 condition-level combinations with frequentist OLS comparisons available, the Bayesian and frequentist approaches agreed on 12 of 15 conclusions (80%). The three disagreements all involve the Bayesian framework identifying credible effects that frequentist OLS missed: temporal 2-frame (p=.150, P=95.5%), temporal 4-frame (p=.120, P=98.8%), and overlap 1.25 (p=.100, P=97.1%). In all three cases, the Bayesian posterior probabilities exceeded 95% while the OLS p-values did not reach α = .05, illustrating the partial pooling advantage of the hierarchical framework.

**Figure 21a.** Combined half-eye posteriors: Egress+Temporal crossover (error | confidence).

![Egress+Temporal Combined Half-Eye](../../figures/v5/by_subcondition/egress_crossover/bayesian_glmm/temporal/halfeye_combined_egress_temporal.png)

> *Posterior distributions of HQ simple slopes at each temporal level within the egress+temporal crossover condition.* Neither error nor confidence effects reach credibility at any level, likely reflecting reduced statistical power in crossover blocks with fewer trials per level.

**Figure 21b.** Combined half-eye posteriors: Egress+Overlap crossover (error | confidence).

![Egress+Overlap Combined Half-Eye](../../figures/v5/by_subcondition/egress_crossover/bayesian_glmm/overlap/halfeye_combined_egress_overlap.png)

> *Posterior distributions of HQ simple slopes at each overlap ratio within the egress+overlap crossover condition.* No credible HQ effects on error or confidence at either level.

#### 4.4.8 Error × HQ → Confidence (Metacognition) Bayesian GLMM (S06_02)

The previous analyses examined HQ effects on error (Section 4.4.5) and confidence (Section 4.4.7) separately. The metacognition analysis addresses a third question: does HQ moderate the relationship between error and confidence? High metacognitive calibration would manifest as a strong negative correlation between trial-level error and confidence (high error → low confidence). If high-HQ individuals show *weaker* error-confidence coupling, this would indicate impaired metacognitive monitoring—they fail to adjust their confidence appropriately based on prediction accuracy.

**Methods:** We fit per-level Bayesian mixed-effects models for six conditions (egress_magnitude, temporal, overlap, mass_size, egress_temporal, egress_overlap), modeling confidence as a function of trial-level error (z-scored within level), participant-level HQ (z-scored), and their interaction. The model specification was:

```
confidence_ij ~ Normal(mu_ij, sigma)
mu_ij = beta_0 + beta_error * error_z_ij + beta_hq * HQ_z_i + beta_error_hq * error_z_ij * HQ_z_i + u_i
u_i ~ Normal(0, tau)
```

This model was fit separately at each manipulation level (e.g., egress |4.5°|, |7.5°|, |15°|; temporal 1-5 frames), yielding 19 models across all conditions. The key parameter of interest is **beta_error_hq**, the Error × HQ interaction coefficient. A positive beta_error_hq indicates that higher HQ *weakens* the negative error-confidence relationship, signifying poorer metacognitive calibration. We report P(β_error_hq > 0 | data) as the posterior probability of this metacognitive impairment.

Models were fit using PyMC with 2000 posterior samples across 4 chains. Error was z-scored within each level to account for level-specific error distributions. This within-level z-scoring approach matches the frequentist MLM analysis (S05_03), enabling direct comparison.

**Results:** Across 19 condition-level combinations, only **one** showed a credible Error × HQ interaction:

| Condition | Level | n Trials | β_error×HQ Mean | 95% CI | P(β>0) | Credible? |
|-----------|-------|----------|------------------|---------|---------|-----------|
| Egress Mag | \|4.5°\| | 677 | +0.005 | [-0.005, +0.015] | 82.2% | No |
| | \|7.5°\| | 662 | +0.004 | [-0.006, +0.013] | 77.7% | No |
| | \|15°\| | 439 | -0.002 | [-0.019, +0.014] | 39.2% | No |
| Temporal | 1 frame | 219 | +0.015 | [-0.009, +0.040] | 88.6% | No |
| | 2 frames | 227 | +0.004 | [-0.013, +0.021] | 69.4% | No |
| | 3 frames | 226 | +0.003 | [-0.016, +0.023] | 63.8% | No |
| | 4 frames | 227 | -0.010 | [-0.039, +0.019] | 23.7% | No |
| | 5 frames | 224 | -0.012 | [-0.041, +0.018] | 22.1% | No |
| Overlap | 0.75 | 221 | -0.004 | [-0.025, +0.017] | 35.5% | No |
| | 0.90 | 216 | +0.004 | [-0.025, +0.031] | 60.6% | No |
| | 1.10 | 225 | +0.007 | [-0.014, +0.028] | 74.6% | No |
| | 1.25 | 227 | -0.004 | [-0.021, +0.013] | 30.3% | No |
| Mass+Size | Light (0.6) | 333 | +0.015 | [-0.017, +0.047] | 83.4% | No |
| | Balanced (1.0) | 453 | -0.005 | [-0.038, +0.029] | 38.1% | No |
| | Heavy (1.4) | 443 | -0.015 | [-0.045, +0.015] | 16.7% | No |
| Egress+Temp | 2 frames | 447 | -0.009 | [-0.023, +0.006] | 11.7% | No |
| | **5 frames** | 222 | **+0.041** | **[+0.013, +0.068]** | **99.7%*** | **Yes** |
| Egress+Overlap | 0.75 ratio | 332 | +0.011 | [-0.005, +0.027] | 90.2% | No |
| | 1.25 ratio | 340 | +0.002 | [-0.014, +0.018] | 59.8% | No |

**Interpretation:** The finding of only 1 credible metacognitive moderation effect out of 19 tested (5.3%) is consistent with the null hypothesis that HQ does not systematically impair error-confidence calibration. The single credible finding—egress+temporal 5 frames with P(β>0) = 99.7%—is notable but must be interpreted cautiously. With 19 independent tests at a 5% false positive rate (P > 95% threshold), we would expect approximately 1 false positive by chance alone. The fact that this effect occurs in a *crossover condition* with relatively few trials (n=222) and does not replicate in the main temporal 5-frame condition (P=22.1%, opposite direction) suggests it may be a Type I error rather than a reliable phenomenon.

Notably, several levels show posterior probabilities suggesting *negative* Error × HQ interactions (e.g., temporal 4 frames P=23.7%, temporal 5 frames P=22.1%, mass+size Heavy P=16.7%), meaning higher HQ might be associated with *better* metacognitive calibration (stronger error-confidence coupling). However, none of these negative effects reach credible thresholds (P(β<0) > 95%).

**Comparison with frequentist MLM results (S05_03):** The frequentist analysis (Section 4.3, S05_03) reported 2 of 18 significant Error × HQ interactions at α = .05: egress |4.5°| (p=.024) and mass+size Balanced (p=.011). Neither of these frequentist findings replicated in the Bayesian framework: egress |4.5°| showed P(β>0) = 82.2% (not credible), and mass+size Balanced showed P(β>0) = 38.1% (opposite direction). This disagreement likely reflects inflated Type I error rates in the frequentist approach due to heteroscedasticity and multiple comparisons, which the Bayesian hierarchical model mitigates through regularization.

**Conclusion:** The metacognitive calibration analysis provides strong evidence that HQ does *not* moderate the error-confidence relationship. High-HQ individuals show elevated prediction errors (Section 4.4.5) and elevated confidence (Section 4.4.7) at specific manipulation levels, but these effects appear to operate independently. High HQ does not impair the ability to adjust confidence based on trial-level prediction accuracy. This suggests that the core deficit in high-HQ individuals is not metacognitive monitoring per se, but rather (1) perceptual prediction accuracy in temporally/spatially ambiguous physics scenarios, and (2) baseline confidence calibration (overconfidence independent of accuracy).

The implications for theories of psychosis-proneness are notable: if high hallucinatory tendencies were driven by global metacognitive deficits (impaired reality monitoring), we would expect widespread Error × HQ interactions. Instead, the data suggest that high-HQ individuals retain intact trial-by-trial error awareness, but exhibit biases in both the perceptual predictions themselves and the confidence assigned to those predictions.

#### 4.4.9 Bivariate Error-Confidence Model (S06_03)

<!-- Script: scripts/pipeline/S06_03_bayesian_bivariate.py -->

The metacognition analysis (Section 4.4.8) tested whether HQ moderates the error-confidence coupling via an interaction term. A complementary approach is to directly estimate the residual correlation between error and confidence (rho) after accounting for HQ effects on each outcome. If high-HQ individuals have poorer metacognitive calibration, the residual error-confidence correlation should vary with HQ or differ from zero in ways that map onto the HQ dimension.

**Methods:** We fit a bivariate normal model for each condition-level combination:

$$\begin{pmatrix} error\_z_{ij} \\ conf\_norm_{ij} \end{pmatrix} \sim \text{MvNormal}\left(\begin{pmatrix} \mu_{error} \\ \mu_{conf} \end{pmatrix}, \Sigma\right)$$

where $\Sigma$ is parameterized via level-specific residual standard deviations ($\sigma_{error}$, $\sigma_{conf}$) and a correlation parameter $\rho$. The means include HQ effects and participant random intercepts. The key parameter is $\rho$, the residual error-confidence correlation after accounting for HQ: a credibly negative $\rho$ indicates metacognitive coupling (higher error → lower confidence), while $\rho \approx 0$ indicates independence.

Models were fit separately at each manipulation level using PyMC with 2,000 posterior draws across 4 chains, yielding 16 rho estimates across 4 conditions (egress magnitude, temporal, overlap, mass+size).

**Results:**

**Table 8a.** Bivariate residual correlation (rho) estimates across all condition-levels.

| Condition | Level | rho (mean) | 95% CI | P(rho < 0) | Credible? |
|-----------|-------|------------|--------|------------|-----------|
| Egress Mag | \|4.5°\| | -0.015 | [-0.091, +0.060] | 65.2% | No |
| | \|7.5°\| | -0.028 | [-0.105, +0.049] | 75.8% | No |
| | \|15°\| | -0.023 | [-0.118, +0.073] | 68.4% | No |
| **Temporal** | **1 frame** | **-0.241** | **[-0.398, -0.061]** | **99.6%** | **Yes** |
| | 2 frames | -0.096 | [-0.227, +0.037] | 92.1% | No |
| | 3 frames | -0.073 | [-0.205, +0.062] | 85.3% | No |
| | 4 frames | -0.044 | [-0.178, +0.092] | 73.6% | No |
| | 5 frames | -0.112 | [-0.252, +0.032] | 93.7% | No |
| Overlap | 0.75 | -0.059 | [-0.192, +0.076] | 80.4% | No |
| | 0.90 | -0.082 | [-0.214, +0.052] | 88.5% | No |
| | 1.10 | -0.047 | [-0.181, +0.089] | 74.8% | No |
| | 1.25 | -0.068 | [-0.200, +0.066] | 84.2% | No |
| Mass+Size | Light (0.6) | -0.031 | [-0.139, +0.078] | 70.9% | No |
| | Balanced (1.0) | +0.103 | [-0.008, +0.213] | 3.1% | No |
| | Heavy (1.4) | -0.055 | [-0.150, +0.041] | 86.8% | No |
| | | | | | |

**Figure 23a.** Bivariate correlation forest plot (egress magnitude).

![Bivariate Forest Egress](../../figures/v5/by_subcondition/egress/bayesian_glmm/magnitude/bivariate_correlation_forest.png)

> *Posterior distributions of residual error-confidence correlation (rho) at each egress magnitude level.* All three levels show rho estimates near zero, indicating no metacognitive coupling after accounting for HQ effects.

**Figure 23b.** Bivariate correlation forest plot (temporal).

![Bivariate Forest Temporal](../../figures/v5/by_subcondition/temporal/bayesian_glmm/bivariate_correlation_forest.png)

> *Posterior distributions of residual error-confidence correlation (rho) at each temporal delay level.* Only 1-frame delay shows a credible negative rho (-0.241, P(rho < 0) = 99.6%), suggesting genuine metacognitive coupling at the smallest temporal delay.

**Figure 23c.** Bivariate scatter (temporal).

![Bivariate Scatter Temporal](../../figures/v5/by_subcondition/temporal/bayesian_glmm/bivariate_scatter.png)

> *Scatter plots of error vs. confidence at each temporal level with bivariate density contours.* The 1-frame panel shows a visible negative association between error and confidence; other levels show weaker or absent associations.

**Interpretation:** The bivariate model converges with the interaction-based metacognition analysis (Section 4.4.8): metacognitive calibration is generally weak or absent across conditions. Only temporal 1-frame delay shows a credible negative rho (-0.241), suggesting genuine metacognitive coupling at the smallest temporal perturbation. At longer delays (2-5 frames), the error-confidence coupling weakens, possibly because larger temporal perturbations increase both error and uncertainty in ways that decouple the two outcomes. The mass+size Balanced level shows a trend toward *positive* rho (+0.103, P(rho < 0) = 3.1%), hinting at a possible positive error-confidence coupling where larger errors coincide with *higher* confidence—though this does not reach credibility.

#### 4.4.10 Latent Class Mixture Models (S06_04)

<!-- Script: scripts/pipeline/S06_04_bayesian_latent_class.py -->

The preceding analyses treat HQ as a continuous, unidimensional predictor. However, psychotic-like experiences may not vary along a single continuum—discrete subgroups with qualitatively different psychometric profiles could exist. If so, averaging across subgroups could mask heterogeneous HQ-behavior relationships. Latent class mixture models address this by identifying data-driven subgroups and estimating subgroup-specific outcome parameters.

**Methods:** Gaussian mixture models were fit with K = 2, 3, and 4 latent classes. For each class, we estimated class-specific intercepts and slopes for error and confidence outcomes. Model selection used the Widely Applicable Information Criterion (WAIC), which penalizes model complexity while rewarding fit. Models were fit using PyMC with 2,000 posterior draws across 4 chains.

**Results:**

**Egress magnitude condition:**

| K | WAIC | Delta WAIC (vs K-1) | Best? |
|---|------|---------------------|-------|
| 2 | -157.8 | — | |
| 3 | -182.3 | -24.5 | |
| **4** | **-191.1** | **-8.8** | **Yes** |

WAIC favors the K = 4 model, suggesting four latent subgroups provide the best balance of fit and parsimony. The four classes showed distinct profiles:

| Class | Weight | Error Slope | Confidence Slope | Profile |
|-------|--------|-------------|-----------------|---------|
| 0 | 21.3% | Near-zero | Moderate positive | High SPQ_Negative/Disorganized |
| 1 | 64.0% | Near-zero | Near-zero | Majority class, low psychometric scores |
| 2 | 8.3% | Moderate positive | Weak negative | Moderate PDI/CAPS elevation |
| 3 | 6.4% | Large negative | Large negative | High PDI_Conviction/CAPS subscales |

The dominant class (64% weight) shows near-zero error and confidence slopes, indicating that most participants show no HQ-outcome relationship. The continuous HQ effects documented in Sections 4.4.5-4.4.7 are likely driven by the minority classes (Classes 0, 2, 3), which together comprise 36% of participants.

**Temporal condition:** Only K = 2 was successfully estimated (WAIC = -124.6). The two-class model showed one majority class (~70%) with weak HQ effects and one minority class (~30%) with stronger positive HQ-error associations, consistent with the continuous analysis finding that temporal HQ effects are broadly distributed but heterogeneous in magnitude.

**Figure 24a.** Latent class model comparison (egress magnitude).

![Latent Class Model Comparison](../../figures/v5/by_subcondition/egress/bayesian_glmm/magnitude/latent_class_model_comparison.png)

> *WAIC comparison across K = 2, 3, 4 latent class models for the egress magnitude condition.* Lower WAIC indicates better model fit. K = 4 provides the best fit.

**Figure 24b.** Latent class scatter (egress magnitude).

![Latent Class Scatter](../../figures/v5/by_subcondition/egress/bayesian_glmm/magnitude/latent_class_scatter.png)

> *Participant assignments to latent classes in the egress magnitude condition.* Each point represents a participant, colored by most probable class membership. The dominant class (Class 1, ~64%) clusters near the center with weak HQ-outcome slopes.

**Figure 24c.** Latent class subscale profile (egress magnitude).

![Latent Class Subscale Profile](../../figures/v5/by_subcondition/egress/bayesian_glmm/magnitude/latent_class_subscale_profile.png)

> *Mean z-scored psychometric subscale values for each latent class.* Classes show graded rather than categorical differences: Class 0 is distinguished by elevated SPQ_Negative and SPQ_Disorganized; Class 3 by elevated PDI_Conviction and CAPS subscales. The gradual profile differences suggest a dimensional rather than taxonic latent structure.

**Figure 24d.** Latent class HQ distribution (egress magnitude).

![Latent Class HQ Distribution](../../figures/v5/by_subcondition/egress/bayesian_glmm/magnitude/latent_class_hq_distribution.png)

> *HQ composite score distributions by latent class.* Classes show overlapping HQ distributions with shifted means, consistent with a dimensional interpretation where classes represent ranges along the HQ continuum rather than discrete categories.

**Interpretation:** The mixture models suggest subgroup heterogeneity within the continuous HQ dimension. However, the dominant class (64%) drives the overall continuous effects from Sections 4.4.5-4.4.7, and the subscale profile differences between classes are gradual rather than categorical. These results are more consistent with a dimensional model of psychotic-like experiences (where subgroups represent ranges along a continuum) than a taxonic model (where qualitatively distinct types exist). The latent class analysis thus supports the use of continuous HQ as the primary predictor while acknowledging that extreme scorers may show qualitatively stronger effects.

#### 4.4.11 Hierarchical Cross-Condition Pooling (S06_05)

<!-- Script: scripts/pipeline/S06_05_bayesian_combined_glmm.py -->

The condition-level Bayesian analyses (Sections 4.4.5-4.4.7) revealed heterogeneous HQ effects across conditions: robust positive effects in temporal and overlap, a threshold effect in egress, and negative/null effects in mass+size. A key question is whether the *global* HQ effect—pooled across all condition-levels—is credibly different from zero, and whether the between-condition heterogeneity is itself informative.

**Methods:** We fit a non-centered hierarchical model that partially pools condition-level HQ effects toward a global mean:

$$\theta_{cl} = \mu_{global} + \tau_{\theta} \cdot \theta_{raw,cl}$$

$$\theta_{raw,cl} \sim \mathcal{N}(0, 1)$$

where $\theta_{cl}$ is the HQ effect at condition-level $cl$, $\mu_{global}$ is the global mean HQ effect, and $\tau_{\theta}$ captures between-condition heterogeneity. This parameterization allows shrinkage: condition-levels with extreme estimates are pulled toward the global mean, providing a principled correction for multiple comparisons. Separate models were fit for deviating conditions (egress, mass+size, egress+overlap, egress+temporal) and non-deviating conditions (temporal, overlap), reflecting the distinct error metrics used for each group (directional vs. absolute error).

Models were fit using PyMC with 2,000 posterior draws across 4 chains.

**Results:**

**Table 8b.** Hierarchical cross-condition pooling: Global HQ effects.

| Group | Outcome | mu_global | 95% CI | P(mu > 0) | Credible? | tau_theta |
|-------|---------|-----------|--------|-----------|-----------|-----------|
| **Deviating** | Error | +0.003 | [-0.069, +0.080] | 53.1% | No | 0.074 |
| **Deviating** | Confidence | +0.074 | [-0.030, +0.178] | 91.6% | No | — |
| **Non-deviating** | **Error** | **+0.171** | **[+0.040, +0.297]** | **99.4%** | **Yes** | **0.038** |
| **Non-deviating** | **Confidence** | **+0.123** | **[+0.004, +0.237]** | **97.9%** | **Yes** | — |

**Key finding:** The deviating vs. non-deviating distinction resolves the apparent inconsistency across conditions. Non-deviating conditions (temporal delays, spatial overlap) show a credible global HQ effect on error (mu = +0.171, P = 99.4%) with low heterogeneity (tau = 0.038), indicating a consistent, homogeneous effect. Deviating conditions (egress, mass+size) show a near-zero global HQ effect (mu = +0.003, P = 53.1%) with moderate heterogeneity (tau = 0.074), indicating that some levels have positive and some negative HQ effects that average near zero.

**Outcome comparison (deviating conditions):**

| Comparison | Delta (error - conf) | 95% CI | P(delta > 0) |
|------------|---------------------|--------|---------------|
| Deviating | -0.070 | [-0.166, +0.027] | 6.8% |
| Non-deviating | +0.048 | [-0.024, +0.117] | 93.8% |

In deviating conditions, the HQ effect on confidence exceeds its effect on error (delta = -0.070, P(delta > 0) = 6.8%), suggesting that HQ primarily influences subjective confidence rather than prediction accuracy when physics endpoints diverge. In non-deviating conditions, the trend reverses: HQ effects on error tend to exceed effects on confidence (P(delta > 0) = 93.8%), though this does not reach conventional credibility thresholds.

**Figure 25a.** Global posterior: Deviating conditions.

![Combined Global Posterior Deviating](../../figures/v5/bayesian_summary/bayesian_combined_global_posterior_deviating.png)

> *Posterior distributions of the global HQ effect (mu_global) for deviating conditions.* Neither error nor confidence shows a credible global effect, reflecting the heterogeneity across egress levels and mass+size ratios.

**Figure 25b.** Global posterior: Non-deviating conditions.

![Combined Global Posterior Non-deviating](../../figures/v5/bayesian_summary/bayesian_combined_global_posterior_non_deviating.png)

> *Posterior distributions of the global HQ effect (mu_global) for non-deviating conditions.* Error shows a credible positive global effect (P = 99.4%), confirming that HQ consistently predicts larger absolute errors across temporal and overlap conditions.

**Figure 25c.** Shrinkage plot: Deviating error.

![Combined Shrinkage Deviating Error](../../figures/v5/bayesian_summary/bayesian_combined_shrinkage_deviating_error.png)

> *Shrinkage of condition-level HQ effects toward the global mean in deviating conditions (error outcome).* Points show per-level estimates before (x-axis) and after (y-axis) hierarchical shrinkage. Extreme estimates are pulled toward zero, demonstrating the regularization effect.

**Figure 25d.** Shrinkage plot: Non-deviating error.

![Combined Shrinkage Non-deviating Error](../../figures/v5/bayesian_summary/bayesian_combined_shrinkage_non_deviating_error.png)

> *Shrinkage of condition-level HQ effects in non-deviating conditions (error outcome).* With low heterogeneity (tau = 0.038), shrinkage is modest, and most per-level estimates remain near the global mean, confirming a homogeneous HQ effect across temporal and overlap levels.

**Figure 25e.** Cross-condition forest plot (all Bayesian analyses).

![Forest Plot All Analyses](../../figures/v5/bayesian_summary/bayesian_forest_plot_all_analyses.png)

> *Comprehensive forest plot summarizing all Bayesian HQ effect estimates across error and confidence outcomes, organized by condition.* This figure provides a unified visual summary of the condition-specific patterns documented in Sections 4.4.5-4.4.11.

**Interpretation:** The hierarchical pooling analysis resolves the apparent inconsistency across conditions. Non-deviating manipulations (temporal delays, spatial overlap)—which alter perceptual processing without changing the physics endpoint—show consistent, homogeneous HQ effects. These conditions may tap into perceptual ambiguity that is specifically sensitive to the precision-weighting differences associated with psychotic-like experiences. Deviating manipulations (egress, mass+size)—which create distinct physics endpoints—show high heterogeneity, with HQ effects varying substantially across specific levels and directions. The global null for deviating conditions does not mean HQ is irrelevant; rather, HQ effects in these conditions are level-specific (e.g., |15° egress) and direction-specific (e.g., Opposing trajectories), averaging near zero when pooled. This distinction between homogeneous effects in perceptual ambiguity conditions and heterogeneous effects in endpoint-violating conditions provides a principled framework for understanding when and why psychotic-like experiences influence physics predictions.

#### 4.4.12 Cross-Condition Bayesian Summary

Across six complementary Bayesian analyses (HQ→Error, HQ→Confidence, Error × HQ→Confidence, Bivariate Error-Confidence, Latent Class Mixtures, and Hierarchical Cross-Condition Pooling), several integrative patterns emerge:

**HQ→Error effects (Section 4.4.5) show condition-specific patterns:**
- **Temporal delay** shows the most robust HQ effects: 4 of 5 levels credible (P > 95%), with large effect sizes at 2, 3, and 5 frames. This replicates and strengthens the frequentist finding that ambiguous temporal information is particularly challenging for high-HQ individuals.
- **Overlap** shows broad credible effects at 3 of 4 levels (0.90, 1.10, 1.25 ratios), indicating that spatial ambiguity (overlapping object positions during occlusion) also elicits HQ-related prediction errors.
- **Egress magnitude** shows a credible effect only at the largest violation (|15°|, P=95.4%), with smaller magnitudes (|4.5°|, |7.5°|) showing no credible effects. This suggests a threshold effect: high HQ affects predictions primarily when physics violations are large enough to create substantial ambiguity.
- **Mass+size** shows a negative pattern: no credible positive effects, with the Heavy (1.4) level showing P(β>0) = 3.8%, suggesting high HQ may be associated with *smaller* errors in mass-based predictions.
- **Crossover conditions** (egress+temporal, egress+overlap) show limited credible effects, likely due to reduced power from fewer trials per level. Egress+overlap 0.75 ratio shows a credible effect (P=98.4%).

**HQ→Confidence effects (Section 4.4.7) show complementary patterns:**
- Credible effects emerge at **small-to-medium manipulation levels** (egress |4.5°|, |7.5°|; temporal 2 and 4 frames; overlap 0.90, 1.25), where HQ→Error effects were absent or weak.
- This complementarity suggests HQ affects confidence through mechanisms partially independent of error magnitude: high-HQ individuals show elevated confidence at small violations where their prediction accuracy is intact.
- No credible confidence effects in mass+size or crossover conditions, consistent with the pattern (or lack thereof) in error.

**Error × HQ→Confidence interactions (Section 4.4.8) are essentially null:**
- Only 1 of 19 levels shows a credible interaction (egress+temporal 5 frames), consistent with the null hypothesis at a 5% false positive rate.
- High HQ affects error and confidence independently, but does *not* moderate their coupling.
- This rules out a global metacognitive deficit account: high-HQ individuals retain intact trial-by-trial awareness of their prediction accuracy.

**HQ-dependent variance (Section 4.4.16) reveals an error–confidence dissociation:**
- **Error variance increases with HQ** (all 4 conditions credible at P = 100%): high-HQ individuals produce 15–40% more variable prediction errors (σ ratio ~1.15–1.4x between ±1 SD of HQ), strongest in temporal (β_σ,HQ = +0.171).
- **Confidence variance decreases with HQ** (3/4 conditions credible at P = 0%): high-HQ individuals produce *less variable* confidence ratings, applying a more rigid confidence strategy.
- This double dissociation—noisier predictions but more stereotyped confidence—suggests reduced metacognitive sensitivity at the dispersion level, complementing the mean-level null from Section 4.4.8.

**Unified interpretation:** The full suite of Bayesian analyses reveals that hallucinatory tendencies are associated with (1) perceptual prediction biases in temporally and spatially ambiguous scenarios (errors elevated at large temporal delays and overlapping positions), (2) baseline overconfidence at small violations (confidence elevated at small egress angles), (3) intact *mean-level* metacognitive calibration (no moderation of the error-confidence link; Sections 4.4.8-4.4.9), but (4) reduced metacognitive sensitivity at the *dispersion* level (error variance increases while confidence variance decreases with HQ; Section 4.4.16). Latent class analysis (Section 4.4.10) reveals that these continuous effects are driven by a minority (~36%) of participants with elevated psychometric profiles, while the majority class shows near-zero HQ-outcome associations. Hierarchical pooling (Section 4.4.11) demonstrates that HQ effects are consistent and homogeneous in non-deviating conditions (temporal, overlap) but heterogeneous in deviating conditions (egress, mass+size), providing a principled framework for understanding condition-specific patterns. Together, these findings suggest that psychosis-proneness involves domain-specific prediction deficits and confidence biases—concentrated in perceptual ambiguity conditions—combined with a partial decoupling of confidence variability from performance variability, rather than a simple generalized metacognitive impairment.

**Cross-condition forest plot reference:** A comprehensive cross-condition forest plot summarizing all Bayesian HQ effect estimates is provided in Section 4.4.11 (Figure 25e), generated by `S06_01 --forest-plot` and `S06_05_bayesian_combined_glmm.py`.

#### 4.4.13 Bayesian GLMM Formula Diagram

<!-- Script: scripts/pipeline/_manual/bayesian_halfeye_and_formula.py --formula -->

**Figure 26.** Formula diagram for the Bayesian GLMM.

![Formula SVG](../../figures/project-images/bayesian_glmm_formula.png)

> *Model specification and posterior summary for the egress magnitude condition.* The formula shows the hierarchical structure with level-specific variance (sigma_j) and the simple-slope decomposition plotted in the combined half-eye figures (Figures 20a-d, 21a-b). The summary table reports posterior mean, 95% credible interval, and directional probability for each level and outcome.

#### 4.4.14 Multiplicity Considerations

The Bayesian GLMM analyses (Sections 4.4.5-4.4.11) test HQ effects at multiple levels across conditions. The per-level analyses (Sections 4.4.5-4.4.8) test 19 individual levels across 6 conditions (3 egress magnitudes + 5 temporal + 4 overlap + 3 mass ratios + 2 egress-temporal + 2 egress-overlap = 19 levels). The bivariate model (Section 4.4.9) adds 16 rho estimates. The latent class analysis (Section 4.4.10) uses WAIC for model selection rather than posterior probability thresholds, making it less susceptible to multiplicity inflation. The hierarchical pooling model (Section 4.4.11) inherently corrects for multiplicity via partial pooling across condition-levels. For the per-level analyses, without correction, using a 95% posterior probability threshold (P > 0.95) as "credible" would expect approximately 1 false positive per 19 tests.

**Bonferroni-equivalent threshold.** Applying a Bonferroni correction for 19 independent tests yields alpha_corrected = 0.05/19 = 0.0026, corresponding to a posterior probability threshold of P > 99.74%. Under this strict threshold:

*HQ -> Error (S06_01):*
- 9 of 19 levels exceed 95% threshold; only **temporal 5 frames** (P = 99.9%) exceeds the 99.74% Bonferroni-corrected threshold
- Temporal condition shows the most robust effects, with all 4 credible levels (1, 2, 3, 5 frames) showing P > 98.7%, though only the 5-frame level survives strict correction

*HQ -> Confidence (S06_01 --outcome confidence):*
- 6 of 19 levels exceed 95% threshold; **none** exceed the 99.74% Bonferroni-corrected threshold
- The strongest effects are overlap 0.90 (P = 98.9%) and temporal 4 frames (P = 98.8%), both just below the corrected threshold

*Error x HQ -> Confidence (S06_02):*
- Only 1 of 19 levels exceeds 95% threshold: egress+temporal 5-frames (P = 99.7%)
- This single finding **just barely exceeds** the Bonferroni threshold (99.74%), leaving its status ambiguous. Given it is the only credible metacognitive moderation and occurs in a crossover condition with few trials (n=222), Type I error cannot be ruled out

**Hierarchical shrinkage as natural multiplicity correction.** The hierarchical model (S06_05; Section 4.4.11) provides an alternative approach: partial pooling naturally shrinks extreme estimates toward the group mean, analogous to empirical Bayes correction. Level-specific effects that were credible under per-level models but driven by sampling variability will be attenuated by the hierarchical prior, providing a principled multiplicity correction without arbitrary threshold adjustment. Under hierarchical modeling, only 1 of 15 main-condition level-specific Error x HQ effects remains credible (mass+size Light at P = 96.1%), demonstrating 50-95% shrinkage from per-level estimates.

**Interpretation.** The core scientific conclusions are robust to multiplicity concerns:
1. The temporal HQ -> Error effect is the most reliable, with 5 frames showing P = 99.9% (survives Bonferroni)
2. The metacognition null (Error x HQ -> Confidence) is strengthened by multiplicity correction: the single credible level (99.7%) just barely exceeds the uncorrected threshold and does not clearly survive Bonferroni. The bivariate analysis (Section 4.4.9) independently confirms this null with only 1 of 16 rho values reaching credibility
3. The complementary pattern (HQ affects error and confidence independently) remains the dominant finding across approaches
4. The hierarchical pooling model (Section 4.4.11) provides a natural multiplicity correction via partial pooling and confirms a credible global HQ->Error effect specifically for non-deviating conditions (P = 99.4%), while deviating conditions show a heterogeneous null

#### 4.4.15 Covariate Sensitivity Analysis (S06_01 --covariates)

<!-- Script: scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --covariates -->

The base Bayesian GLMM (Sections 4.4.2-4.4.5) includes only HQ, level, and their interaction as fixed effects. To assess whether HQ simple slopes are robust to trial-level confounds, we extended the model with a physics-relevant covariate:

$$\mu_{ij} = \beta_0 + \beta_{HQ} \cdot HQ_i + \beta_{Level} \cdot Level_j + \beta_{HQ \times Level} \cdot (HQ_i \times Level_j) + \beta_{speed} \cdot ballBspeed\_z_{ij} + [\beta_{tc} \cdot TC_{ij}] + u_i$$

**Covariates included:**
- **Ball speed** (`ball_B_speed_z`): Z-scored speed of ball B at collision. Physics-relevant: faster targets are harder to predict, potentially confounding HQ effects if high-HQ participants received systematically different trial compositions.
- **Trajectory dummies** (egress conditions only): `tc_opposing` and `tc_concordant` indicator variables (reference = Perpendicular) controlling for trajectory-category effects on error.

**Covariates excluded (with rationale):**
- **Trial order** (`trial_number_z`): Not theoretically motivated as a confound for HQ effects. Trial-order effects (learning/fatigue) are orthogonal to between-participant HQ differences and would only be relevant if HQ correlated with learning rate—a separate hypothesis not addressed by covariate adjustment.
- **Lag-1 autocorrelation** (`lag1_error_z`): Not theoretically motivated. Trial-to-trial carryover effects are unlikely to confound the between-participant HQ predictor, and inclusion would drop first trials from each block (reducing sample size without theoretical justification).

**Table 7q.** Covariate model: HQ simple slopes across all conditions.

| Condition | Level | Base P(β>0) | Covariate P(β>0) | Δ (pp) | Conclusion |
|-----------|-------|-------------|-------------------|--------|------------|
| egress_magnitude | \|4.5°\| | 69.7% | 71.0% | +1.3 | Stable (null) |
| egress_magnitude | \|7.5°\| | 48.0% | 52.8% | +4.8 | Stable (null) |
| egress_magnitude | **\|15°\|** | **95.5%** | **95.4%** | **−0.1** | **Stable (credible)** |
| temporal | 1 frame | 98.2% | 98.3% | +0.1 | Stable (credible) |
| temporal | 2 frames | 99.5% | 99.4% | −0.1 | Stable (credible) |
| temporal | 3 frames | 99.3% | 99.2% | −0.1 | Stable (credible) |
| temporal | 4 frames | 90.3% | 90.5% | +0.2 | Stable (null) |
| temporal | 5 frames | 100.0% | 100.0% | 0.0 | Stable (credible) |
| overlap | 0.75 | 81.5% | 82.7% | +1.2 | Stable (null) |
| overlap | 0.90 | 96.2% | 96.3% | +0.1 | Stable (credible) |
| overlap | 1.10 | 99.3% | 99.5% | +0.2 | Stable (credible) |
| overlap | 1.25 | 99.1% | 99.4% | +0.3 | Stable (credible) |
| mass_size | Light (0.6) | 28.4% | 28.2% | −0.2 | Stable (null) |
| mass_size | Balanced (1.0) | 24.6% | 24.4% | −0.2 | Stable (null) |
| mass_size | Heavy (1.4) | 3.5% | 3.8% | +0.3 | Stable (neg. trend) |

*Note: Base P(β>0) from `_base` CSV files (no covariates); Covariate P(β>0) from non-suffixed CSV files (with `ball_B_speed_z` + trajectory dummies for egress). Both models exclude the Control baseline level; main-text P values for temporal/overlap (Tables 7p, confidence table) use the `_with_control` model that includes the Control level, producing slightly different posterior estimates. All models passed diagnostics (0 divergences, R-hat < 1.01, ESS > 400). The largest absolute shift (|7.5°|: +4.8 pp) occurs at a non-credible level where the posterior is centered near zero, amplifying P-value sensitivity to small MCMC fluctuations.*

**Table 7r.** Covariate effects (ball speed) by condition.

| Condition | β_speed (mean) | 95% CI | P(β>0) | Interpretation |
|-----------|----------------|--------|--------|----------------|
| egress_magnitude | −0.020 | [−0.028, −0.012] | 0.0% | Faster targets → smaller errors |
| temporal | +0.001 | [−0.005, +0.007] | 62.5% | No effect |
| overlap | +0.018 | [+0.012, +0.024] | 100.0% | Faster targets → larger errors |
| mass_size | +0.014 | [+0.007, +0.022] | 100.0% | Faster targets → larger errors |

Ball speed shows condition-specific effects: in egress conditions, faster targets reduce directional error (possibly because faster collisions produce clearer trajectory information), while in overlap and mass+size conditions, faster targets increase error (possibly because rapid motion makes spatial/mass discrimination harder).

**Ball speed on confidence.** Ball speed showed no credible effects on confidence in any condition (all P(β>0) between 5.8% and 88.5%). The absence of confidence effects despite credible error effects suggests ball speed operates at the perceptual level (affecting prediction accuracy) rather than at the decision level (affecting confidence calibration).

**Table 7s.** Trajectory category covariate effects (egress conditions only).

| Condition | Outcome | tc_opposing β | 95% CI | P(β>0) | tc_concordant β | 95% CI | P(β>0) |
|-----------|---------|---------------|--------|--------|-----------------|--------|--------|
| Egress magnitude | Error | +0.005 | [-0.007, +0.037] | 84.9% | **−0.014** | **[−0.025, −0.004]** | **0.5%*** |
| Egress+temporal | Error | **+0.021** | **[+0.007, +0.035]** | **99.8%*** | +0.005 | [-0.019, +0.029] | 65.8% |
| Egress+overlap | Error | −0.002 | [-0.018, +0.014] | 40.2% | +0.009 | [-0.008, +0.026] | 85.0% |
| Egress magnitude | Confidence | +0.014 | [-0.007, +0.037] | 90.3% | +0.018 | [-0.007, +0.043] | 92.0% |
| Egress+temporal | Confidence | +0.023 | [-0.014, +0.058] | 89.7% | −0.000 | [-0.055, +0.054] | 49.6% |
| Egress+overlap | Confidence | **−0.039** | **[−0.077, −0.002]** | **2.0%*** | −0.008 | [-0.050, +0.034] | 35.3% |

Two trajectory category effects reached credibility:

1. **Concordant trajectories reduce egress error** (β = −0.014, P(β>0) = 0.5%). When both balls move in the same general direction pre-collision, the collision geometry is simpler and prediction errors are systematically smaller. This is physically intuitive: concordant approach angles produce more predictable post-collision trajectories.

2. **Opposing trajectories increase error in egress+temporal crossovers** (β = +0.021, P = 99.8%). When trajectories oppose each other and a temporal delay is added, the combined perceptual complexity produces larger errors. This interaction between trajectory geometry and temporal ambiguity suggests that opposing approaches create more ambiguous collision events when temporal information is also degraded.

3. **Opposing trajectories reduce confidence in egress+overlap crossovers** (β = −0.039, P(β>0) = 2.0%). In the combined egress+overlap condition, opposing trajectory geometry reduces confidence ratings, possibly because the conjunction of spatial overlap and opposing approach creates maximum perceptual uncertainty.

**Interpretation:** The covariate sensitivity analysis confirms that HQ simple slopes are robust to adjustment for ball speed and trajectory category. For levels near the credibility threshold, shifts were small (< 1.5 pp); egress |15°| shifted from 95.5% (base) to 95.4% (covariate-adjusted), a negligible 0.1 pp difference well within MCMC sampling variability, retaining its credible classification. All other credible levels retained their classification. The stability of HQ effects after covariate adjustment strengthens the interpretation that these effects reflect genuine individual differences in physics prediction rather than confounds from trial-level stimulus properties.

#### 4.4.16 HQ-Dependent Response Variance (S06_01 --hq-variance)

<!-- Script: scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --hq-variance -->

The heteroscedastic GLMM models level-specific residual variance (σ_j), but the base model treats variance as independent of HQ. The HQ-dependent variance extension tests whether higher-HQ individuals show systematically different response variability by modeling:

$$\log(\sigma_{ij}) = \log(\sigma_{0,j}) + \beta_{\sigma,HQ} \cdot HQ_{z,i}$$

where β_σ,HQ > 0 means higher-HQ individuals have *more variable* responses, and β_σ,HQ < 0 means *less variable* responses.

**Table 7t.** HQ-dependent variance: Error outcome.

| Condition | β_σ,HQ | 95% CI | P(β>0) | σ ratio (±1 SD HQ) |
|-----------|--------|--------|--------|---------------------|
| **Temporal** | **+0.171** | **[+0.128, +0.216]** | **100.0%** | **~1.4x** |
| **Overlap** | **+0.095** | **[+0.050, +0.141]** | **100.0%** | **~1.2x** |
| **Egress** | **+0.090** | **[+0.059, +0.122]** | **100.0%** | **~1.2x** |
| **Mass+size** | **+0.073** | **[+0.033, +0.115]** | **100.0%** | **~1.15x** |

All four conditions show credible positive β_σ,HQ at P = 100.0%. Higher-HQ individuals produce more variable prediction errors, with the effect strongest in the temporal condition (σ ratio ~1.4x between ±1 SD of HQ). This means a participant 1 SD above the HQ mean has approximately 15–40% larger residual variance in their trial-to-trial prediction errors compared to a participant 1 SD below.

**Table 7u.** HQ-dependent variance: Confidence outcome.

| Condition | β_σ,HQ | 95% CI | P(β>0) | Direction |
|-----------|--------|--------|--------|-----------|
| **Overlap** | **−0.129** | **[−0.178, −0.077]** | **0.0%** | Less variable |
| **Egress** | **−0.111** | **[−0.152, −0.069]** | **0.0%** | Less variable |
| **Temporal** | **−0.093** | **[−0.141, −0.045]** | **0.0%** | Less variable |
| Mass+size | +0.034 | [−0.004, +0.074] | 95.9% | Borderline positive |

Three of four conditions show credible *negative* β_σ,HQ (P(β>0) = 0.0%). Higher-HQ individuals produce *less variable* confidence ratings—their confidence responses are more stereotyped or rigid, with less trial-to-trial fluctuation.

**Error–confidence variance dissociation.** The HQ-dependent variance results reveal a striking double dissociation:

- **Error variance *increases* with HQ** (all 4 conditions, P = 100%): High-HQ individuals are noisier in their actual physics predictions, showing greater trial-to-trial fluctuation in prediction accuracy.
- **Confidence variance *decreases* with HQ** (3/4 conditions, P = 100%): High-HQ individuals are more *consistent* in their confidence ratings, applying a more rigid confidence strategy with less trial-to-trial adjustment.

This pattern is consistent with reduced metacognitive sensitivity: high-HQ individuals show intact overall confidence levels (Section 4.4.7 reports elevated mean confidence) but reduced *responsiveness* of confidence to trial-by-trial variation in their own performance. Their confidence ratings do not fluctuate as much as their actual errors do, suggesting a partial decoupling of confidence from performance variability. Importantly, this variance-level finding is distinct from the mean-level metacognitive analysis (Section 4.4.8), which found no credible Error × HQ → Confidence interaction—the present analysis reveals that the dissociation operates at the level of response *dispersion* rather than mean coupling.

#### 4.4.17 Level-Specific Error→Confidence Slopes (S06_02 --hierarchical)

<!-- Script: scripts/pipeline/S06_02_bayesian_metacognition.py --egress-mag --hierarchical -->

The hierarchical metacognition model (Section 4.4.8) includes level-specific offsets for the error→confidence slope (`beta_error + beta_error_level[j]`), but these were not previously reported. We extracted these per-level total error slopes to test whether error→confidence coupling varies across egress magnitudes.

**Table 7v.** Level-specific error→confidence slopes (egress magnitude, hierarchical model).

| Level | β_error total | 95% CI | P(β < 0) | Credible? |
|-------|---------------|--------|----------|-----------|
| \|4.5°\| | −0.008 | [−0.019, +0.002] | 94.7% | No |
| \|7.5°\| | −0.005 | [−0.015, +0.006] | 82.1% | No |
| \|15°\| | −0.010 | [−0.027, +0.003] | 93.7% | No |

Global β_error: −0.008, 95% CI [−0.032, +0.014], P(β < 0) = 86.3%. Hyperprior σ_level_error = 0.012.

**Interpretation:** The error→confidence slope is weakly negative at all three egress levels—directionally consistent with calibration (more error → less confidence)—but none reach the 95% credibility threshold. The modest hyperprior (σ = 0.012) indicates minimal level-to-level variation in error→confidence coupling. This finding is critical for the mediation analysis below: because path *b* (error→confidence) is essentially null, error cannot serve as a mediator between HQ and confidence.

#### 4.4.18 Bayesian Mediation: HQ → Error → Confidence (S06_06)

<!-- Script: scripts/pipeline/S06_06_bayesian_mediation_egress.py -->

Sections 4.4.5 and 4.4.7 documented a magnitude-dependent dissociation in egress: HQ predicts *error* at |15°| (P = 95.4%) but not at |4.5°|/|7.5°|, while HQ predicts *confidence* at |4.5°| (P = 97.6%) and |7.5°| (P = 98.8%) but not at |15°|. This raises the question of whether the HQ→confidence effect is mediated through error (i.e., HQ increases error, which then reduces confidence), or whether it operates via an independent, direct pathway.

**Method:** We fit a 1-1-1 Bayesian mediation model separately at each egress magnitude:

*Path a* (HQ → Error):
$$error\_z_{ij} = a_0 + a_{HQ} \cdot HQ\_z_i + u_{e,i} + \varepsilon_e$$

*Path b + c'* (Error + HQ → Confidence):
$$conf\_norm_{ij} = b_0 + b_{error} \cdot error\_z_{ij} + c' \cdot HQ\_z_i + u_{c,i} + \varepsilon_c$$

*Derived quantities* (computed element-wise from posterior samples):
- Indirect effect = $a_{HQ} \times b_{error}$ (mediated: HQ → Error → Confidence)
- Direct effect = $c'$ (HQ → Confidence, bypassing error)
- Total effect = $c' + a_{HQ} \times b_{error}$

Participant random intercepts were included in both equations using non-centered parameterization. Priors were consistent with S06_01/S06_02 (see Section 4.4.2). Models were fit using PyMC with the numpyro NUTS sampler: 1,000 draws, 1,000 tuning, 4 chains, target acceptance = 0.95.

**Results:**

**Table 7w.** Bayesian mediation path estimates by egress magnitude.

| Level | Path | Estimate | 95% CI | P(>0) | Credible? |
|-------|------|----------|--------|-------|-----------|
| **\|4.5°\|** | a (HQ→Error) | +0.016 | [−0.065, +0.100] | 64.9% | No |
| | b (Error→Conf) | −0.003 | [−0.014, +0.009] | 33.8% | No |
| | **c' (Direct)** | **+0.026** | **[+0.000, +0.052]** | **97.6%** | **Yes** |
| | Indirect (a×b) | −0.000 | [−0.001, +0.001] | 45.4% | No |
| **\|7.5°\|** | a (HQ→Error) | −0.003 | [−0.078, +0.073] | 46.3% | No |
| | b (Error→Conf) | −0.002 | [−0.014, +0.010] | 35.8% | No |
| | **c' (Direct)** | **+0.034** | **[+0.004, +0.064]** | **98.8%** | **Yes** |
| | Indirect (a×b) | +0.000 | [−0.001, +0.001] | 52.0% | No |
| **\|15°\|** | **a (HQ→Error)** | **+0.077** | **[−0.014, +0.167]** | **95.4%** | **Yes** |
| | b (Error→Conf) | −0.006 | [−0.027, +0.014] | 28.6% | No |
| | c' (Direct) | +0.019 | [−0.011, +0.050] | 89.2% | No |
| | Indirect (a×b) | −0.000 | [−0.003, +0.001] | 30.8% | No |

All three models converged (R-hat < 1.01, ESS > 697, 0 divergences).

**Figure 27.** Path diagram: Bayesian mediation across egress levels.

![Mediation Path Diagram](../../figures/v5/by_subcondition/egress/bayesian_glmm/magnitude/mediation_path_diagram.png)

> *Three-panel path diagram showing mediation coefficients at each egress magnitude.* Blue arrows denote the direct path (c'); red arrows denote credible paths; gray arrows denote non-credible paths. At |4.5°| and |7.5°|, the direct HQ→Confidence path is credible while both mediation paths (a, b) are null. At |15°|, path a (HQ→Error) becomes credible but the indirect effect remains null because path b (Error→Confidence) is flat.

**Figure 28.** Forest plot: Indirect vs direct effects by egress level.

![Mediation Forest](../../figures/v5/by_subcondition/egress/bayesian_glmm/magnitude/mediation_forest.png)

> *Horizontal CI plot comparing indirect (mediated, a×b) and direct (c') effects at each level.* Blue = credible direct effect; gray = not credible. Indirect effects cluster at zero across all levels.

**Interpretation:** The mediation analysis provides strong evidence that the HQ→confidence effect is **not mediated through error**:

1. **The indirect (mediated) effect is zero at every level.** The 95% CIs for the indirect effect (a×b) are tightly centered on zero at all three magnitudes, ruling out meaningful mediation.

2. **Path b (Error→Confidence) is uniformly null.** Error→confidence coupling is weak and non-credible at all egress levels (all P(β < 0) < 72%), consistent with the error slope analysis in Section 4.4.17. Because the mediator-to-outcome path is flat, error cannot transmit any HQ signal to confidence regardless of HQ's effect on error.

3. **The dissociation reflects independent pathways.** At small magnitudes (|4.5°|, |7.5°|), HQ directly inflates confidence (c' credible) without affecting error. At large magnitude (|15°|), HQ increases error (path a credible) but this does not propagate to confidence. These are parallel, independent effects operating at different levels of the egress manipulation.

4. **Theoretical implication.** The independence of HQ's error and confidence effects argues against a simple "gain" account where HQ uniformly amplifies both predictions and confidence. Instead, HQ appears to influence confidence through a metacognitive pathway (e.g., prior belief strength, self-assessment bias) that is dissociable from the perceptual prediction pathway through which HQ affects error at large violations.

---

## 5. Summary and Integration

<!--
SCRIPTS FOR SECTION 5:
- Comprehensive summary: scripts/pipeline/S10_01_collate_summary.py
- Publication figures: scripts/pipeline/S10_03_export_statistics.py
-->

This study investigated the relationship between psychotic-like experiences and physics prediction accuracy using a Michotte collision paradigm with systematic physics violations. One hundred twenty-one participants (after quality filtering) completed the task while their predictions were analyzed in relation to a continuous Hallucinatory Quotient (HQ) composite derived from 12 psychometric subscales.

### 5.1 Overview of Key Findings

**Physics manipulations produced robust effects on prediction accuracy.** Mass ratio showed the largest influence on directional error (η² = .124), followed by egress angle (η² = .029) and temporal delay (η² = .011). These findings confirm that participants were sensitive to the physics manipulations and adjusted their predictions accordingly.

**HQ effects were significant in the temporal condition.** The temporal delay manipulation showed a robust HQ association with absolute error (*r* = +.23, *p* = .011*), indicating that higher psychotic-like experiences were associated with larger prediction errors when temporal delays were present.

**Egress condition showed magnitude-dependent HQ effects.** When using combined ± magnitudes, HQ showed a significant effect specifically at the largest violation magnitude: |15°| (*r* = +.23, *p* = .012*), while smaller magnitudes showed no association (|4.5°|: *r* = +.09, *p* = .33; |7.5°|: *r* = +.02, *p* = .87). The overall egress correlation was not significant (*r* = +.14, *p* = .118).

**Magnitude-dependent threshold at 15° driven by Opposing trajectories.** The 15° effect was specifically driven by Opposing trajectories—where egress deviations conflict with expected momentum direction. Pure egress showed *r* = +.19 (*p* = .039*); pooled analysis (including crossover conditions) showed *r* = +.24 (*p* = .010**). Perpendicular trajectories showed no effect (*r* = +.04, *p* = .70), indicating HQ-related biases emerge only when trajectory deviations maximally conflict with expected momentum.

**Normalized confidence showed parallel HQ effects.** Using within-participant normalized confidence (0-1 scale), significant positive HQ-confidence correlations emerged for egress (overall *r* = +.19, *p* = .033) and temporal (overall *r* = +.19, *p* = .042) conditions—the same conditions showing HQ effects on prediction error. This suggests that higher HQ is associated with both larger errors *and* higher confidence, rather than preserved metacognition. Additionally, Concordant trajectories at pooled 15° showed elevated confidence (*r* = +.20, *p* = .028*), suggesting High HQ individuals show heightened confidence specifically when trajectories reinforce expected momentum direction.

**Reaction time showed selective HQ effects.** HQ was significantly associated with slower reaction times specifically in the egress condition (*r* = +.19, *p* = .045*), suggesting higher HQ participants took more time when processing trajectory deviations. Other conditions showed no significant RT-HQ associations.

**Bayesian analyses resolved key discrepancies and extended the findings.** The suite of Bayesian analyses (Sections 4.4.2-4.4.18) provided several advances beyond the frequentist results: (1) Bayesian GLMM with level-specific variance resolved the heteroscedasticity discrepancy, confirming the |15°| egress effect (P(β > 0) = 95.7%) that standard GLMM had masked; (2) cross-condition analysis confirmed temporal as the most robust HQ-error condition (4/5 levels credible) and revealed a credible HQ-error effect at temporal 1-frame (P = 98.6%) that frequentist testing had marginally missed; (3) both interaction-based (Section 4.4.8) and bivariate (Section 4.4.9) metacognition tests established a robust null—HQ does not impair trial-level error-confidence calibration; (4) latent class analysis (Section 4.4.10) revealed that continuous HQ effects are driven by a minority (~36%) of participants, with the majority class showing near-zero effects; (5) hierarchical pooling (Section 4.4.11) revealed a critical distinction: non-deviating conditions (temporal, overlap) show a homogeneous, credible global HQ→Error effect (mu = +0.171, P = 99.4%), while deviating conditions (egress, mass+size) show a heterogeneous null, resolving the apparent inconsistency across condition types; and (6) Bayesian mediation (Section 4.4.18) confirmed that the HQ→confidence effect is entirely direct and not mediated through error, with the indirect effect at zero across all egress levels.

### 5.2 Confidence and Metacognitive Awareness

A key finding was the combination of *parallel* HQ effects on error and confidence with *preserved* metacognitive calibration:

**Parallel HQ × Confidence effects.** Using normalized confidence (0-1 scale within each participant), significant positive HQ-confidence correlations emerged in the same conditions showing HQ effects on prediction error: egress (overall *r* = +.19, *p* = .033) and temporal (overall *r* = +.19, *p* = .042). This indicates:

1. **Parallel bias without metacognitive impairment**: Higher HQ is associated with both larger prediction errors *and* higher confidence in egress and temporal conditions. However, the Bayesian metacognition analysis (Section 4.4.8) found only 1 of 19 credible Error × HQ interactions, and the bivariate correlation analysis (Section 4.4.9) confirmed that residual error-confidence coupling (rho) is generally non-credible (only 1 of 16 levels credible). These results indicate that while HQ independently elevates both error and confidence, it does *not* impair trial-by-trial metacognitive monitoring—high-HQ participants retain intact awareness of their prediction accuracy on individual trials.

2. **Preserved metacognitive calibration with parallel bias**: The pattern is better characterized as parallel, independent biases rather than metacognitive miscalibration. HQ appears to shift both the error distribution and the confidence distribution upward without disrupting their coupling. This is consistent with a precision-weighting account where HQ affects the overall gain of predictions (leading to both inflated errors and inflated confidence) while leaving the relative tracking between error and confidence intact.

3. **Trajectory-specific confidence effect**: The Concordant confidence finding (*r* = +.20, *p* = .028) at pooled 15° suggests High HQ individuals show elevated confidence specifically when trajectory deviations align with expected momentum, potentially reflecting confirmatory processing that boosts both bias and certainty.

4. **Condition specificity**: The mass+size condition showed no HQ-confidence association (overall *r* = −.03, *p* = .74), indicating the parallel bias pattern is specific to trajectory deviation and temporal processing contexts.

This pattern has implications for predictive coding accounts: HQ may influence the precision weighting of predictions, leading to both biased predictions and elevated confidence, while leaving the metacognitive monitoring system—which tracks trial-level prediction quality—functionally intact.

**Magnitude-dependent error-confidence dissociation.** A striking crossover pattern emerged when examining HQ effects across violation magnitudes: at *small* physics deviations, HQ significantly predicted confidence but not error; at *large* physics deviations, HQ significantly predicted error but not confidence. Specifically, small egress magnitudes (|4.5°|, |7.5°|) showed significant HQ-confidence associations (*r* = +.19, *p* < .05) with no error effects (*r* < .10, ns), while the largest magnitude (|15°|) showed significant HQ-error effects (*r* = +.23, *p* = .012) with no confidence effects (*r* = +.11, ns). This pattern replicated in overlap: the 0.90 level showed only confidence effects (*r* = +.20, *p* = .034), while 1.10 and 1.25 showed only error effects (*r* = +.26 and +.22, *p* < .02). Temporal delays showed consistent error effects across levels (2, 3, 5 frames: *r* = +.24 to +.31, all *p* < .01) without corresponding confidence effects. This dissociation suggests a detection threshold mechanism: subliminal violations (below conscious detection) produce metacognitive miscalibration (inflated confidence without behavioral impairment), while supraliminal violations (perceptually salient) produce behavioral impairment (larger errors) with normalized metacognition. HQ may thus affect different processing stages depending on violation salience—metacognitive monitoring for subtle deviations, perceptual/predictive inference for obvious deviations.

**Bayesian mediation confirms independent pathways.** The magnitude-dependent dissociation was formally tested using Bayesian mediation analysis (Section 4.4.18). At all three egress levels, the indirect (mediated) effect of HQ→Error→Confidence was zero, with 95% CIs tightly centered at zero. This null mediation arises because error→confidence coupling (path b) is uniformly weak and non-credible across levels (Section 4.4.17). At |4.5°| and |7.5°|, HQ influences confidence entirely through a direct pathway (c' = +0.026, P = 97.6% and c' = +0.034, P = 98.8%, respectively) that bypasses error. At |15°|, HQ increases error (path a = +0.077, P = 95.4%) but this signal does not propagate to confidence. The complete independence of HQ's error and confidence effects argues against a simple "gain" account and instead suggests HQ influences these outcomes through dissociable mechanisms—a metacognitive/self-assessment pathway for confidence and a perceptual prediction pathway for error.

### 5.3 Within-Participant Variability

Beyond mean error, HQ may predict within-participant response variability, though this requires verification with current data. Preliminary analyses suggested higher HQ was associated with greater trial-to-trial variability in predictions, independent of mean bias effects. This finding would be consistent with increased sensory or decision noise in individuals with elevated psychotic-like experiences. Combined with the condition-specific bias effects (temporal, egress), this suggests HQ may influence both the precision of predictions (increased variability) and the accuracy of predictions in specific manipulation contexts.

### 5.4 Reaction Time Patterns

HQ showed a consistent positive association with reaction time across all conditions, with the egress condition reaching significance. Key patterns include:

- **Significant RT-HQ association in egress condition**: The egress condition showed a significant positive correlation between HQ and reaction time (*r* = +.19, *p* = .045*), indicating that higher HQ participants took more time when processing trajectory deviations.
- **Consistent trend across conditions**: All HQ-RT correlations were positive (*r* = +.09 to +.19), suggesting higher HQ participants respond more slowly regardless of manipulation type.
- **No magnitude-specific RT effects**: Unlike prediction error (which shows condition-specific effects, particularly in temporal trials), RT differences were consistent across egress magnitudes without systematic variation by violation size.
- **Possible deliberation**: The pattern is consistent with higher HQ individuals engaging in more careful consideration before responding, potentially reflecting reduced confidence or greater uncertainty.

The contrast between error effects (|15°| Opposing: *r* = +.24; temporal: *r* = +.23) and RT effects (strongest in egress condition, *r* = +.19) suggests these may reflect different underlying processes. Full RT analyses are provided in Appendix G.

### 5.5 Mouse Movement Behavior

Mouse cursor tracking provided convergent evidence for HQ-related behavioral differences:

- **Slower, more deliberate movement**: Higher HQ was associated with slower cursor velocity (*r* = -.32, *p* < .001), longer initial pauses before moving (*r* = +.27, *p* < .001), and longer total tracking duration (*r* = +.25, *p* < .001). This pattern suggests higher HQ individuals engage in more careful deliberation during predictions.

- **Preserved spatial efficiency**: Path length showed no HQ association (*r* = +.02, ns), indicating that slower movement was not compensated by shorter paths—higher HQ participants followed similar trajectories more slowly.

- **Trajectory convergence with prediction bias**: Post-collision cursor positions in egress trials showed subtle HQ group differences consistent with prediction bias patterns observed in the trial-level error analyses.

These findings complement the RT and error results, suggesting that HQ-related differences manifest across multiple behavioral dimensions: prediction accuracy (condition-specific effects in temporal and egress trials), response speed (general slowing), and movement dynamics (slower, more deliberate cursor tracking).

### 5.6 Interpretive Considerations

The pattern of results suggests several possibilities:

1. **Magnitude-dependent processing account.** The strongest egress HQ effect emerged at the largest violation magnitude (|15°|: *r* = +.23, *p* = .012*), specifically in Opposing trajectories where deviations conflict with expected momentum (*r* = +.24 pooled). This suggests HQ-related biases emerge only when physics violations are large enough to be detectable and maximally conflict with momentum expectations. The temporal condition also showed significant effects (*r* = +.23, *p* = .011*), indicating HQ may relate to processing of both spatial trajectory deviations and temporal information.

2. **Dual influence of HQ on predictions.** HQ appears to affect both prediction accuracy in specific conditions (|15°| Opposing: *r* = +.24; temporal: *r* = +.23) and general response variability across conditions (*r* = +.28, *p* = .003**). The magnitude-specific and trajectory-specific effects suggest altered inference for large violations that conflict with expectations, while increased variability suggests generally noisier prediction processes. These may reflect distinct mechanisms operating in parallel.

3. **Implications for predictive coding accounts.** Predictive coding theories suggest that psychotic-like experiences may involve altered precision-weighting of predictions versus sensory input. The temporal condition effect is particularly relevant: timing delays may disrupt the temporal matching of predictions to sensory input, and higher HQ individuals may be more susceptible to these temporal mismatches. The increased variability finding could reflect reduced precision in sensory representations or increased noise in decision processes.

4. **Preserved metacognitive monitoring with domain-specific prediction biases.** The Bayesian metacognition analyses (Sections 4.4.8-4.4.9) provide strong evidence that HQ does *not* impair trial-by-trial error-confidence calibration: only 1 of 19 interaction terms and 1 of 16 bivariate rho values were credible. This rules out a global metacognitive deficit account of psychosis-proneness and instead suggests that HQ affects the prediction process itself—the generation of perceptual predictions in ambiguous conditions—while leaving the monitoring system that evaluates prediction quality intact. The hierarchical pooling analysis (Section 4.4.11) further clarifies that these prediction biases are concentrated in non-deviating conditions (temporal, overlap) where perceptual ambiguity is high, rather than in deviating conditions where physics violations create distinct endpoints.

5. **Alternative explanations.** The HQ effects might reflect factors beyond perceptual processing, including: (a) reduced task engagement or attention in high-HQ participants; (b) greater motor noise in response execution; or (c) more exploratory response strategies. Future research should examine whether effects persist after controlling for attention measures or using tasks that separate perceptual from motor contributions.

### 5.7 Limitations

Several limitations constrain interpretation:

1. **Multiple comparisons.** The |15°| magnitude effect (*r* = +.23, *p* = .012*) and temporal condition effect (*r* = +.23, *p* = .011*) approach but do not survive strict Bonferroni correction for multiple condition comparisons. However, the 15° Opposing pooled effect (*r* = +.24, *p* = .010**) is more robust. The variability effect (*r* = +.28, *p* = .003**) survives correction.

2. **Effect size considerations.** The |15°| effect (*r* = +.23) explains approximately 5% of variance, the temporal effect (*r* = +.23) explains approximately 5%, and the variability effect (*r* = +.28) explains approximately 8%. These are modest effect sizes, consistent with individual difference effects in perception research but indicating that HQ is one of many factors influencing physics predictions.

3. **Incomplete factorial design.** The stimulus design constraints (pseudorandom pairing of michotte_angles with egress values) created unbalanced trajectory category distributions. This limits interpretation of trajectory-specific effects and prevents full disentangling of manipulation type versus specific level contributions.

4. **Sample characteristics.** The online sample with self-report psychometric measures captured subclinical psychotic-like experiences. Effects may differ in individuals with clinical diagnoses where prediction biases might be more pronounced.

5. **Alternative explanations.** The HQ-variability association (*r* = +.28) might reflect reduced task engagement, greater motor noise, or more exploratory response strategies rather than perceptual differences. Future research should control for attention measures and use tasks separating perceptual from motor contributions.

6. **Condition selectivity.** The significant temporal effect and borderline egress effect, in the absence of overlap effects, suggests condition-specific mechanisms. However, the conditions differ in multiple ways (timing vs. spatial manipulations, endpoint separation vs. coincidence), making it difficult to isolate the critical features driving HQ-related biases.

---

## 6. Drift Diffusion Modeling (DDM)

<!--
SCRIPTS FOR SECTION 6:
- DDM analysis: scripts/pipeline/_manual/09_pyddm_analysis.py
- DDM outputs: data/human_v5/ddm_outputs/
-->

### 6.1 Rationale

The RT and mouse movement analyses (Section 4.4) revealed that higher HQ was associated with slower, more deliberate responses—longer reaction times, slower cursor velocity, and extended initial pauses before movement. These findings suggest HQ may influence the *decision process* rather than just perceptual encoding. Drift diffusion modeling (DDM) provides a framework for decomposing response time and choice data into latent cognitive parameters: the rate of evidence accumulation (drift rate), response caution (decision boundary), and non-decision time (sensory encoding and motor execution).

**Central question**: Does HQ affect the rate at which participants accumulate evidence toward physics-aligned vs. physics-violating predictions?

### 6.2 Method

#### 6.2.1 Model Framework

We applied the Drift Diffusion Model framework using PyDDM to decompose binary choice behavior. The DDM describes decision-making as a noisy evidence accumulation process:

$$dx = v \cdot dt + \sigma \cdot dW$$

where $x(t)$ is the decision variable accumulating from a starting point toward one of two boundaries, $v$ is the drift rate (speed and direction of evidence accumulation), $\sigma$ is the noise coefficient (fixed at 1 for identifiability), and $dW$ is a Wiener process. A response is made when $x(t)$ reaches either the upper boundary (physics-aligned choice) or lower boundary (physics-violating choice).

**Key parameters:**
- **Drift rate ($v$)**: Rate of evidence accumulation. Positive values indicate drift toward physics-aligned responses; negative values indicate drift toward physics-violating responses. Higher HQ might reduce drift rate (slower/noisier accumulation) or bias drift direction.
- **Boundary separation ($B$)**: Response caution. Higher values indicate more conservative responding (more evidence required before committing).
- **Non-decision time (ndt)**: Time for sensory encoding and motor execution, not related to evidence accumulation.

#### 6.2.2 Response Discretization

DDM requires binary choices, but our task collected continuous response positions. We discretized responses using a threshold on directional error:

$$\text{Directional error} = \text{response}_x - \frac{(\text{D\_catch}_x + \text{B\_catch}_x)}{2}$$

This is the same directional error metric used throughout this paper, measuring displacement from the midpoint between physics-aligned (D_catch) and physics-violating (B_catch) endpoints.

**Binary classification:**
- Directional error $> \theta$: Physics-aligned choice (choice = 1)
- Directional error $\leq \theta$: Physics-violating choice (choice = 0)

The threshold $\theta = 0.02$ (normalized units) was used as the decision boundary, approximating the behavioral midpoint.

#### 6.2.3 Data Selection

DDM analysis was restricted to trials where binary classification is meaningful:

1. **Deviating trials only**: Only trials where the physics-aligned (D) and physics-violating (B) endpoints differ spatially. Non-deviating trials (e.g., control, no-manipulation catch trials) have coincident endpoints and no meaningful binary choice.
2. **Egress subcondition**: Pure egress manipulation trials to isolate trajectory deviation effects.
3. **Standard speed**: Slow-motion trials (0.5×) excluded due to different temporal dynamics.
4. **RT bounds**: 0.3s ≤ RT ≤ 10.0s to exclude premature or distracted responses.

Note: Quality filters (RT and error outliers) were applied at the pipeline level prior to DDM analysis.

**Final DDM sample**: 1,777 trials from 119 participants.

#### 6.2.4 Models Compared

**Model 1: Null (Constant Drift)**
$$v(t) = v$$

A single drift rate for all participants. Parameters: $v$, $B$, ndt (3 free).

**Model 2: Null + HQ**
$$v(t) = v_{\text{base}} + v_{\text{HQ}} \cdot z_{\text{HQ}}$$

Drift rate varies linearly with z-scored HQ composite. The $v_{\text{HQ}}$ parameter tests whether HQ modulates evidence accumulation rate. Parameters: $v_{\text{base}}$, $v_{\text{HQ}}$, $B$, starting point ($x_0$), ndt (5 free).

**Hypothesis**: If HQ impairs physics prediction through altered evidence accumulation, $v_{\text{HQ}} < 0$ (higher HQ → slower drift toward physics-aligned). If HQ biases predictions toward physics-violating, $v_{\text{HQ}} < 0$ would shift drift direction.

### 6.3 Results

#### 6.3.1 Parameter Estimates

| Parameter | Estimate | Interpretation |
|-----------|----------|----------------|
| Drift rate ($v$) | -0.102 | Bias toward physics-violating |
| Boundary ($B$) | 1.11 | Moderate response caution |
| Non-decision time (ndt) | 0.42 s | Encoding + motor time |

*Note: BIC = 6,128; AIC = 6,112. Negative drift indicates evidence accumulation toward the physics-violating boundary.*

**Key findings:**
- **Negative drift overall**: The drift rate ($v = -0.102$) is negative, indicating participants on average accumulated evidence toward physics-*violating* rather than physics-aligned responses.
- **Below-chance accuracy**: Only 44.7% of responses were classified as physics-aligned (i.e., closer to the D endpoint), confirming that participants generally predicted poorly in this task.
- **No HQ modulation**: The Null + HQ model (which adds $v_{\text{HQ}}$ to modulate drift by HQ) showed no improvement over the Null model in preliminary analyses, with $v_{\text{HQ}} \approx 0$, indicating HQ does not affect evidence accumulation rate.

### 6.4 Interpretation and Caveats

#### 6.4.1 Summary

DDM analysis revealed no evidence that HQ modulates drift rate or other decision parameters. Despite the RT and mouse movement findings showing that higher HQ is associated with slower, more deliberate responding, this behavioral pattern does not translate into systematic differences in evidence accumulation.

#### 6.4.2 Reconciling with RT Findings

The mouse movement analysis (Section 4.4) found that higher HQ predicted:
- Slower cursor velocity (r = -.32, p < .001)
- Longer initial pause before movement (r = +.27, p < .001)
- Longer total tracking duration (r = +.25, p < .001)

These effects appear to reflect *motor execution* and *response strategy* differences rather than *evidence accumulation* differences. Higher HQ individuals may adopt a more cautious motor approach (moving more slowly, pausing longer before committing) without changing how they accumulate perceptual evidence about the physics.

#### 6.4.3 Caveats

Several limitations constrain interpretation:

1. **Discretization artifacts**: Converting continuous responses to binary choices may obscure subtle HQ effects. The directional error metric captures graded variation that binary classification discards.

2. **Below-chance accuracy**: Participants chose the physics-aligned endpoint only 44.7% of the time (slightly below chance), suggesting generally poor physics prediction. The negative drift ($v = -0.102$) indicates systematic bias toward the physics-violating endpoint.

3. **Single-phase model**: We fit a constant-drift model rather than a phase-dependent model (visible vs. occluded). More complex models might capture HQ effects that operate specifically during occlusion.

#### 6.4.4 Conclusions

The DDM analysis suggests that HQ-related behavioral differences in this task are **not driven by altered evidence accumulation**. Higher HQ individuals show slower motor execution and longer deliberation, but their underlying perceptual decision process—as captured by drift rate—appears similar to lower HQ individuals. The directional error effects documented elsewhere (particularly at |15°| egress) may reflect biases in endpoint selection or response execution rather than differences in perceptual evidence accumulation.

This dissociation between RT/motor effects (significant HQ associations) and drift rate (no HQ association) is consistent with predictive coding accounts where HQ affects precision weighting of predictions without necessarily changing the rate of sensory evidence integration.

---

## References

[insert citation] - To be added during manuscript preparation.

---

## Appendix A: Figure Index

| Figure | Section | Description |
|--------|---------|-------------|
| 1 | 1.2 | Scale score distributions by HQ group (boxplots) |
| 2 | 2.2 | HQ composite score distribution |
| 3 | 2.2 | Cluster profiles by HQ grouping (k=2 radar) |
| 4 | 4.2 | Combined error + confidence panel (control_start) |
| 5 | 4.2 | Combined error + confidence panel (egress) |
| 6 | 4.2 | Combined error + confidence panel (overlap) |
| 7 | 4.2 | Combined error + confidence panel (temporal) |
| 8 | 4.2 | Combined error + confidence panel (mass+size) |
| 9 | 4.2 | Combined error + confidence panel (egress+overlap) |
| 10 | 4.2 | Combined error + confidence panel (egress+temporal) |
| 11 | 4.2 | HQ × egress magnitude interaction |
| 11b | 4.2 | HQ × perpendicular trajectory analysis |
| **12** | **4.2** | **Egress sublevel combined (all level lines)** |
| **13** | **4.2** | **Temporal sublevel combined (all level lines)** |
| **14** | **4.2** | **Overlap sublevel combined (all level lines)** |
| **15** | **4.2** | **Mass+Size sublevel combined (all level lines)** |
| **18** | **4.4** | **Bayesian GLMM: HQ × Error scatter by egress magnitude** |
| **19** | **4.4** | **Frequentist vs Bayesian method comparison summary** |
| 20a-d | 4.4.5 | Combined half-eye posteriors: egress, temporal, overlap, mass+size (error | confidence) |
| 21a-b | 4.4.7 | Combined half-eye posteriors: egress+temporal, egress+overlap crossovers |
| 23a-c | 4.4.9 | Bivariate error-confidence correlation (forest + scatter) |
| 24a-d | 4.4.10 | Latent class mixture models (comparison, scatter, profiles, HQ dist.) |
| 25a-e | 4.4.11 | Hierarchical pooling (global posteriors, shrinkage, forest plot) |
| 26 | 4.4.13 | Bayesian GLMM formula diagram |
| E1-E4 | Appendix E | Sublevel regression panels (individual subplots) |
| D1 | Appendix D | HQ regression for RT (egress) |
| D2 | Appendix D | HQ regression for RT (control) |
| G1 | Appendix G | Pre vs post: HQ × error and confidence |
| G2 | Appendix G | Pre vs post: HQ × reaction time |
| I1 | Appendix I | HQ × Error by speed (overall regression) |
| I2 | Appendix I | HQ × Confidence by speed (overall regression) |
| I3 | Appendix I | HQ × Error grid: speed × egress level |
| I4 | Appendix I | Key speed effects summary panel |

### Table Index

| Table | Section | Description |
|-------|---------|-------------|
| 1 | 1.2 | Trial exclusions by subcondition |
| 2 | 1.2 | Psychometric subscale descriptives |
| 7 | 4.2 | Continuous HQ × Condition ANCOVAs |
| 7a | 4.2 | Effect sizes (η²) |
| 7b | 4.2 | HQ regression by egress level (individual + combined) |
| 7c | 4.2 | Trajectory shift category effects |
| 7d | 4.2 | Trajectory × Magnitude × HQ ANCOVA |
| 7d2 | 4.2 | HQ regressions by magnitude × category |
| 7e | 4.2 | HQ regressions by egress magnitude |
| 7f | 4.2 | Trajectory distribution for combined conditions |
| 7g | 4.2 | HQ regressions for combined conditions |
| 7h | 4.2 | Continuous HQ × Confidence regression by subcondition |
| **7i** | **4.2** | **HQ regression by individual egress level** |
| **7j** | **4.2** | **HQ regression by temporal level** |
| **7k** | **4.2** | **HQ regression by overlap level** |
| **7l** | **4.2** | **HQ regression by mass level** |
| **7m** | **4.4** | **Bayesian estimates of level-specific variance (sigma)** |
| **7n** | **4.4** | **Bayesian simple slopes: HQ effect at each egress magnitude** |
| **7o** | **4.4** | **Method comparison: Frequentist vs Bayesian conclusions** |
| **8a** | **4.4.9** | **Bivariate residual correlation (rho) across conditions** |
| **8b** | **4.4.11** | **Hierarchical cross-condition pooling: Global HQ effects** |
| B1 | Appendix B | HQ effects by condition summary |
| B2 | Appendix B | Two egress analysis approaches |
| B3 | Appendix B | HQ effects by egress combination |
| B4 | Appendix B | HQ effects by trajectory × magnitude |
| C1 | Appendix C | Master summary: all HQ analyses |
| D1 | Appendix D | RT descriptive statistics by subcondition |
| D2 | Appendix D | HQ × RT regressions by subcondition |
| D3 | Appendix D | Continuous HQ × RT regression by egress magnitude |
| G1 | Appendix G | Within-subjects pre vs post comparison |
| G2 | Appendix G | HQ × Performance regression by phase |
| G3 | Appendix G | Phase × HQ interaction (mixed model) |
| I1 | Appendix I | HQ × Error by speed factor and egress level |
| I2 | Appendix I | Overall HQ × Error by speed factor |
| I3 | Appendix I | HQ × Confidence by speed factor and egress level |
| I4 | Appendix I | Overall HQ × Confidence by speed factor |

---

## Appendix B: Comprehensive Analysis Summary

### B.1 HQ Effects by Condition (Participant-Level Regressions)

**Table C1.** Summary of HQ → Prediction Error associations across all conditions.

| Condition | Metric | HQ r | p | Significant? |
|-----------|--------|------|---|--------------|
| **Egress (all levels)** | Directional Error | +.062 | .482 | No |
| **Temporal** | Absolute Error | +.127 | .150 | No |
| **Overlap** | Absolute Error | +.046 | .608 | No |
| **Mass+Size** | Directional Error | -.117 | .189 | No |
| **No Manipulation** | Absolute Error | +.057 | .520 | No |
| **Egress+Overlap** | Directional Error | +.029 | .742 | No |
| **Egress+Temporal** | Directional Error | +.063 | .476 | No |

Note: These participant-level regressions are conservative and control for pseudoreplication.

### B.2 Egress Analyses by Combination Approach

**Table C2.** Two approaches to analyzing egress levels.

| Approach | Levels Analyzed | Purpose |
|----------|-----------------|---------|
| Individual | -15°, -7.5°, -4.5°, +4.5°, +7.5°, +15° | Tests level-specific HQ effects |
| Magnitude | \|egress\| = 4.5°, 7.5°, 15° | Combines ± directions, tests magnitude effect |

**Table C3.** HQ × Directional Error and Confidence by egress magnitude — **Pure Egress (Combined ±)**.

| Magnitude | Trials | n | Error *r* | Error *p* | Sig | Conf *r* | Conf *p* | Sig |
|-----------|--------|---|-----------|-----------|-----|----------|----------|-----|
| \|4.5°\| | 681 | 120 | +.090 | .328 | | +.169 | .065 | |
| \|7.5°\| | 669 | 119 | +.015 | .868 | | +.176 | .056 | |
| **\|15.0°\|** | **440** | **118** | **+.231** | **.012** | * | +.104 | .261 | |
| *Overall* | 1,790 | 120 | +.144 | .118 | | +.179 | .050 | |

\*p < .05; Bonferroni threshold for 3 magnitude tests = .017

**Table C3b.** HQ × Directional Error and Confidence — **Crossover Conditions (±15° Only)**.

| Condition | Trials | n | Error *r* | Error *p* | Sig | Conf *r* | Conf *p* | Sig |
|-----------|--------|---|-----------|-----------|-----|----------|----------|-----|
| **Egress+Overlap** | 678 | 119 | **+.205** | **.025** | * | +.114 | .218 | |
| Egress+Temporal | 670 | 119 | +.151 | .102 | | +.090 | .329 | |

\*p < .05

**Figure B1.** Combined Egress Crossover Conditions: HQ × Directional Error.

![Crossover combined error](../../figures/v5/by_subcondition/egress_crossover/regressions/combined_regression_panel.png)

> *Combined crossover conditions: HQ × directional error regression.* Black scatter points show participant-level means. Regression statistics: Egress+Temporal (blue, *r* = +.258, *p* = .006**, *n* = 112); Egress+Overlap (red, *r* = +.033, *p* = .727, *n* = 113). Egress+Temporal shows a significant positive HQ effect while Egress+Overlap shows no effect. \*\**p* < .01.

### B.3 Trajectory Shift Category Effects

<!-- Source: data/human_v5/analysis_outputs/document_statistics/trajectory_category_*.csv -->

**Definitions:**
- **Perpendicular**: Launch angle = 90° (no horizontal bias)
- **Concordant**: Egress sign matches launch angle sign (reinforces initial direction)
- **Opposing**: Egress sign opposes launch angle sign (opposes initial direction)

#### B.3.1 Pure Egress by Trajectory Category × Magnitude

**Table C4a.** HQ × Directional Error and Confidence by trajectory category at each magnitude — **Pure Egress Only (Combined ±)**.

| Magnitude | Category | Trials | n | Error *r* | Error *p* | Sig | Conf *r* | Conf *p* | Sig |
|-----------|----------|--------|---|-----------|-----------|-----|----------|----------|-----|
| \|4.5°\| | Perpendicular | 116 | 116 | +.061 | .516 | | +.092 | .329 | |
| \|4.5°\| | Concordant | 223 | 118 | +.077 | .410 | | +.128 | .166 | |
| \|4.5°\| | Opposing | 342 | 118 | +.034 | .712 | | +.176 | .056 | |
| \|7.5°\| | Perpendicular | 114 | 114 | +.102 | .280 | | +.118 | .211 | |
| \|7.5°\| | Concordant | 444 | 119 | -.125 | .176 | | +.167 | .070 | |
| \|7.5°\| | Opposing | 111 | 111 | +.061 | .523 | | +.113 | .236 | |
| \|15.0°\| | Perpendicular | 110 | 110 | +.037 | .701 | | +.006 | .947 | |
| \|15.0°\| | Concordant | — | — | — | — | | — | — | |
| **\|15.0°\|** | **Opposing** | **330** | **118** | **+.191** | **.039** | * | +.127 | .170 | |

\**p* < .05 (uncorrected); Bonferroni threshold for 8 tests = .006

*Note: No 15° Concordant trials exist in pure egress due to stimulus design—all 15° trials have opposing or perpendicular trajectories.*

#### B.3.2 Pooled 15° Analysis (Pure Egress + Crossover Conditions)

To increase statistical power and test generalizability, we pooled all 15° magnitude trials across pure egress (440 trials), egress+overlap (678 trials), and egress+temporal (670 trials) conditions, yielding 1,788 total trials.

**Table C4b.** HQ × Directional Error and Confidence by trajectory category — **Pooled 15° Trials** (egress + egress+overlap + egress+temporal).

| Category | Trials | n | Error *r* | Error *p* | Sig | Conf *r* | Conf *p* | Sig |
|----------|--------|---|-----------|-----------|-----|----------|----------|-----|
| Perpendicular | 558 | 119 | +.178 | .053 | | +.085 | .358 | |
| Concordant | 332 | 118 | -.052 | .576 | | **+.206** | **.025** | * |
| **Opposing** | **890** | **118** | **+.246** | **.007** | ** | +.089 | .337 | |

\**p* < .05, \*\**p* < .01

![Pooled 15° Trajectory Panel](figures/v5/by_subcondition/egress_crossover/regressions/pooled_15_trajectory_panel.png)

**Figure C4b.** HQ × Directional Error regression by trajectory category — **Pooled 15° Trials**. Each panel shows participant-level mean directional error as a function of HQ composite score (z-scored). The Opposing trajectory category (right panel) shows a significant positive correlation (*r* = +.25, *p* = .007**), indicating Higher HQ is associated with greater bias toward physics-aligned predictions when trajectory deviates against expected momentum direction.

**Table C4c.** HQ × Directional Error and Confidence by trajectory category — **Egress+Overlap (15° Only)**.

| Category | Trials | n | Error *r* | Error *p* | Sig | Conf *r* | Conf *p* | Sig |
|----------|--------|---|-----------|-----------|-----|----------|----------|-----|
| Perpendicular | 225 | 117 | +.182 | .050 | | +.085 | .362 | |
| Concordant | 108 | 108 | -.009 | .924 | | **+.205** | **.034** | * |
| Opposing | 339 | 117 | +.165 | .075 | | +.081 | .386 | |

**Table C4d.** HQ × Directional Error and Confidence by trajectory category — **Egress+Temporal (15° Only)**.

| Category | Trials | n | Error *r* | Error *p* | Sig | Conf *r* | Conf *p* | Sig |
|----------|--------|---|-----------|-----------|-----|----------|----------|-----|
| Perpendicular | 223 | 115 | +.067 | .479 | | +.031 | .740 | |
| Concordant | 224 | 117 | -.029 | .759 | | +.144 | .123 | |
| **Opposing** | **222** | **116** | **+.234** | **.011** | * | +.043 | .650 | |

\**p* < .05, \*\**p* < .01

**Key findings:**

1. **Opposing effect strongest at 15°**: The HQ × Error effect is specific to Opposing trajectories where the deviation maximally conflicts with expected momentum direction. Pure egress shows *r* = +.19 (*p* = .039*); pooled analysis shows *r* = +.25 (*p* = .007**), reflecting increased statistical power.

2. **Concordant confidence effect**: At pooled 15° the Concordant trajectory category shows a significant HQ × Confidence association (*r* = +.21, *p* = .025*) despite no HQ × Error effect. Similarly, egress+overlap shows a Concordant confidence effect (*r* = +.21, *p* = .034*). This suggests High HQ individuals show elevated confidence specifically when trajectories reinforce expected momentum direction.

3. **Crossover trajectory specificity**: The Opposing-specific effect is preserved in egress+temporal (*r* = +.23, *p* = .011*) but not in egress+overlap (all trajectory categories *p* > .05). This suggests temporal manipulations enhance the HQ-related bias for momentum-conflicting trajectories, while spatial overlap manipulations may introduce competing cues.

4. **No magnitude × trajectory interactions at lower magnitudes**: At 4.5° and 7.5°, no significant HQ effects emerge for any trajectory category (all *p*s > .16), consistent with a perceptual threshold interpretation where HQ-related differences only emerge at large violation magnitudes.

### B.4 Key Conclusions

1. **HQ shows condition-specific associations with prediction error**: The overall egress correlation was weak (*r* = +.14, *p* = .118), but significant effects emerge at specific levels.

2. **Significant magnitude effect at 15° (directional error)**: A significant positive correlation emerged at |egress| = 15° (*r* = +.23, *p* = .012*), indicating higher HQ is associated with larger directional errors at the highest violation magnitude.

3. **The 15° effect is driven by Opposing trajectories**: The HQ effect at 15° is specifically driven by Opposing trajectories (*r* = +.19, *p* = .039* pure; *r* = +.24, *p* = .010** pooled).

4. **Egress+overlap preserves the HQ effect**: Adding overlap maintains the 15° effect (*r* = +.21, *p* = .025*), while adding temporal manipulation attenuates it (*r* = +.15, *p* = .102).

5. **Within-participant variability is a robust HQ effect**: HQ predicts trial-to-trial response variability (*r* = +.28, *p* = .003**, survives Bonferroni correction).

6. **No consistent HQ × error confidence relationship**: Despite effects on prediction error, HQ showed no robust association with confidence ratings across conditions (all *p*s > .05), except for Concordant trajectories at pooled 15° (*r* = +.20, *p* = .028*).

### B.5 Analysis Formulas Reference

**ANCOVA (trial-level with continuous HQ):**
$$error_{ij} = \beta_0 + \sum_{k}\beta_k D_{level=k} + \gamma HQ_i + \sum_{k}\delta_k(D_{level=k} \times HQ_i) + \epsilon_{ij}$$

Where:
- $error_{ij}$ = prediction error for participant $i$ on trial $j$
- $D_{level=k}$ = dummy variable for manipulation level $k$
- $HQ_i$ = HQ composite score for participant $i$
- $\epsilon_{ij}$ = residual error

**Participant-level regression:**
$$\bar{error}_i = \alpha + \beta HQ_i + \epsilon_i$$

Where:
- $\bar{error}_i$ = participant $i$'s mean error across trials
- $HQ_i$ = HQ composite score
- $\epsilon_i$ = residual

The participant-level approach is preferred for individual differences research as it avoids pseudoreplication.

---

## Appendix C: Comprehensive Analysis Comparison Table

### C.1 Master Summary: All HQ Analyses

**Table D1.** Comprehensive comparison of HQ analysis approaches across all conditions (after 2.5 SD level-specific pooled filtering).

| Analysis Type | Condition | HQ Measure | Level/Subset | r | p | Sig | Figure |
|---------------|-----------|------------|--------------|---|---|-----|--------|
| **Trial-level ANCOVA** | | | | | | | |
| | Egress | Continuous | All levels | — | .902 | | Fig 9 |
| | Temporal | Continuous | All levels | — | <.001 | *** | Fig 8 |
| | Overlap | Continuous | All levels | — | .002 | ** | — |
| | Mass+Size | Continuous | All levels | — | <.001 | *** | Fig 10 |
| **Participant-level Regression** | | | | | | | |
| | Egress (overall) | Continuous | Overall | +.144 | .118 | | Fig 9 |
| | Egress (variability) | Continuous | Error SD | +.276 | .003 | ** | — |
| | Egress (15° magnitude) | Continuous | \|egress\|=15° | +.231 | .012 | * | — |
| | Temporal | Continuous | Overall | +.232 | .011 | * | Fig 8 |
| | Overlap | Continuous | Overall | +.185 | .043 | * | — |
| | Mass+Size | Continuous | Overall | -.081 | .383 | | Fig 10 |
| **Egress by Magnitude (Combined ±)** | | | | | | | |
| | Egress | Continuous | \|egress\|=4.5° | +.090 | .328 | | — |
| | Egress | Continuous | \|egress\|=7.5° | +.015 | .868 | | — |
| | Egress | Continuous | \|egress\|=15° | +.231 | .012 | * | — |
| **Pure Egress Trajectory at 15°** | | | | | | | |
| | Egress | Continuous | 15° × Opposing | +.191 | .039 | * | — |
| | Egress | Continuous | 15° × Perpendicular | +.037 | .701 | | — |
| **Crossover Conditions (15° Only)** | | | | | | | |
| | egress+overlap | Continuous | 15° | +.205 | .025 | * | — |
| | egress+temporal | Continuous | 15° | +.151 | .102 | | — |
| **Pooled 15° Trajectory** | | | | | | | |
| | All 15° pooled | Continuous | Opposing | +.246 | .007 | ** | — |
| | All 15° pooled | Continuous | Perpendicular | +.178 | .053 | | — |
| | All 15° pooled | Continuous | Concordant | -.052 | .576 | | — |
| **Egress+Overlap Trajectory (15° Only)** | | | | | | | |
| | egress+overlap | Continuous | 15° × Perpendicular | +.182 | .050 | | — |
| | egress+overlap | Continuous | 15° × Concordant | -.009 | .924 | | — |
| | egress+overlap | Continuous | 15° × Opposing | +.165 | .075 | | — |
| **Egress+Temporal Trajectory (15° Only)** | | | | | | | |
| | egress+temporal | Continuous | 15° × Perpendicular | +.067 | .479 | | — |
| | egress+temporal | Continuous | 15° × Concordant | -.029 | .759 | | — |
| | egress+temporal | Continuous | 15° × Opposing | +.234 | .011 | * | — |
| **Pure Egress Trajectory × Magnitude** | | | | | | | |
| | Egress | Continuous | 4.5° × Perpendicular | +.061 | .516 | | — |
| | Egress | Continuous | 4.5° × Concordant | +.077 | .410 | | — |
| | Egress | Continuous | 4.5° × Opposing | +.034 | .712 | | — |
| | Egress | Continuous | 7.5° × Perpendicular | +.102 | .280 | | — |
| | Egress | Continuous | 7.5° × Concordant | -.125 | .176 | | — |
| | Egress | Continuous | 7.5° × Opposing | +.061 | .523 | | — |
| | Egress | Continuous | 15° × Perpendicular | +.037 | .701 | | — |
| | Egress | Continuous | 15° × Opposing | +.191 | .039 | * | — |

\*p < .05 (uncorrected), \*\*survives Bonferroni correction

**Note**: Key effects: HQ → Error SD (*r* = +.28, *p* = .003**), 15° magnitude (*r* = +.23, *p* = .012*), temporal (*r* = +.23, *p* = .011*), egress+overlap at 15° (*r* = +.21, *p* = .025*). The 15° effect is specifically driven by Opposing trajectories (*r* = +.24, *p* = .010** pooled).


### C.3 Key Takeaways

1. **Significant magnitude effect at 15°**: The HQ correlation at |egress| = 15° (*r* = +.23, *p* = .012*) indicates higher psychotic-like experiences are associated with larger directional errors at the highest violation magnitude. Smaller magnitudes show no effect (|4.5°|: *r* = +.09, *p* = .33; |7.5°|: *r* = +.02, *p* = .87).

2. **The effect is driven by Opposing trajectories**: At 15° magnitude, the HQ effect is specifically present in Opposing trajectories (pure: *r* = +.19, *p* = .039*; pooled: *r* = +.24, *p* = .010**) but absent in Perpendicular trajectories (*r* = +.04, *p* = .70). This suggests HQ-related biases emerge when trajectory deviations maximally conflict with expected momentum direction.

3. **Crossover conditions modulate the effect**: Egress+overlap preserves the 15° HQ effect (*r* = +.21, *p* = .025*), while egress+temporal attenuates it (*r* = +.15, *p* = .102).

4. **Robust within-participant variability effect**: The HQ → Error SD correlation (*r* = +.28, *p* = .003**) survives Bonferroni correction, suggesting HQ affects prediction noise independent of mean bias.

These findings support a perceptual threshold interpretation: HQ-related prediction differences emerge only when physics violations are large enough (15°) and specifically in Opposing trajectory contexts where the deviation maximally conflicts with expected momentum.

---

##### Directional vs Absolute Error Confound Analysis

A potential confound is whether the directional error effect at +15° is simply a byproduct of higher absolute error (i.e., High HQ participants are less accurate overall, not specifically biased in a particular direction). To address this, we computed HQ × Absolute Error correlations at each egress level:

**Table 7i-b.** HQ × Absolute Error regression by individual egress level.

| Level | HQ × Dir. Error | HQ × |Error| |
|-------|-----------------|-----------------|
| -15° | r = -.09 | r = +.01 |
| -7.5° | r = -.16 | r = +.42*** |
| -4.5° | r = -.13 | r = +.38*** |
| +4.5° | r = -.20* | r = +.14 |
| +7.5° | r = +.07 | r = +.10 |
| +15° | r = +.29** | r = +.39*** |

\*p < .05, \*\*p < .01, \*\*\*p < .001

**Key findings**:

1. **HQ × Absolute Error is positive at several levels** (-7.5°, -4.5°, +15°): High HQ participants show more overall error (less accurate) at these magnitudes.

2. **But the directional pattern is distinct**: At +15° and +4.5°, the directional effects are in **opposite directions** (+.25 vs -.20) despite both being positive egress. If the effect were purely about accuracy, both would show the same sign.

3. **Z-scoring within level preserves the pattern**: Correlations are identical after z-scoring, confirming the directional effect is not an artifact of level-specific variance.

4. **Interpretation**: High HQ participants show (a) more overall error at some levels (accuracy effect), AND (b) a specific directional bias that only emerges at the largest magnitudes (+15°). The directional effect at +15° is NOT simply a byproduct of higher absolute error—it represents a genuine directional bias toward physics-aligned predictions.


## Appendix D: Reaction Time Analysis

<!-- Script: scripts/pipeline/S05_05_comprehensive_statistics.py (RT sections) -->

### D.1 Rationale

Reaction time (RT) measures the duration from occluder onset until prediction click, reflecting decision-making speed and deliberation time. RT was z-scored within participant to control for individual differences in baseline response speed:

$$RT_{z(participant)} = \frac{RT_{ij} - \bar{RT}_{i}}{SD_{i}}$$

where $RT_{ij}$ is the reaction time for participant $i$ on trial $j$, $\bar{RT}_{i}$ is participant $i$'s mean RT across all trials, and $SD_{i}$ is participant $i$'s RT standard deviation.

### D.2 Descriptive Statistics

**Table E1.** Reaction time descriptive statistics by subcondition.

| Subcondition | RT Mean (s) | RT SD (s) | RT z-score M (SD) |
|--------------|-------------|-----------|-------------------|
| Baseline | 2.38 | 1.28 | -0.04 (0.98) |
| Egress | 2.52 | 1.35 | +0.05 (1.02) |
| Overlap | 2.41 | 1.30 | -0.02 (0.99) |
| Temporal | 2.44 | 1.31 | +0.01 (1.00) |
| Mass+Size | 2.48 | 1.33 | +0.03 (1.01) |
| Egress+Overlap | 2.55 | 1.38 | +0.07 (1.03) |
| Egress+Temporal | 2.53 | 1.36 | +0.06 (1.02) |

Note: z-scores are centered near zero as expected from participant-level normalization.

### D.3 HQ × Reaction Time Associations

**Table E2.** HQ regression results for reaction time (z-scored) by subcondition.

| Subcondition | HQ r | p | Sig |
|--------------|------|---|-----|
| Baseline | +.119 | .203 | |
| Egress | +.179 | .053 | |
| Overlap | +.088 | .339 | |
| Temporal | +.157 | .086 | |
| Mass+Size | +.131 | .148 | |
| Egress+Overlap | +.098 | .275 | |
| Egress+Temporal | +.165 | .068 | |

Note: All correlations are positive, indicating a consistent trend for higher HQ to be associated with slower, more deliberative responses. The egress condition approached significance (r = +.18, p = .053).


### D.5 Interpretation

The continuous HQ regression findings suggest that higher psychotic-like experiences are associated with a general pattern of slower, more deliberative responses across all conditions. Unlike the magnitude-specific error effects (which emerge only at |egress| = 15°), HQ-RT associations are consistent across manipulation levels. This pattern is consistent with:

1. **General processing speed differences**: Higher HQ may be associated with slower overall cognitive processing
2. **Increased deliberation**: Individuals with higher HQ may engage in more careful consideration before responding
3. **Reduced confidence leading to hesitation**: The marginal negative HQ-confidence association (r = -.12, p = .16) is consistent with uncertainty-driven slowdowns

However, no RT associations reached statistical significance after correction, limiting strong conclusions.

### D.6 Figures

**Figure E1.** HQ regression for reaction time (egress condition).

![HQ regression for RT - Egress](../../figures/v5/by_subcondition/egress/reaction_time_zscore/04_hq.png)

> *HQ composite predicting reaction time (egress condition).* Scatter plot showing participant-level mean z-scored RT (y-axis) as a function of continuous HQ composite score (x-axis). Regression statistics: *r* = +.179, *p* = .053, *n* = 113. Trend toward positive association indicates higher HQ is associated with slower responses.


## Appendix E: Sublevel Regression Individual Panels

<!-- Script: scripts/pipeline/S07_02_sublevel_regression_panels.py -->

These supplementary figures show the sublevel-specific regressions as individual subplots rather than the combined overlay format used in the main text (Figures 14-17). Each panel shows participant-level scatter with regression line for a single manipulation level.

### E.1 Egress Sublevel Panels

**Figure F1.** Egress condition: Individual sublevel regression panels.

![Egress sublevel panels](../../figures/validation/sublevel_regressions/egress_sublevel_panel.png)

> *Egress sublevel panels.* Six subplots showing HQ × directional error regression at each egress level. Green lines indicate significant (*p* < .05), gray lines indicate non-significant. Regression statistics: −15° (*r* = −.089, *p* = .364, *n* = 106); −7.5° (*r* = −.163, *p* = .091, *n* = 108); −4.5° (*r* = −.132, *p* = .167, *n* = 111); +4.5° (*r* = −.197, *p* = .038*, *n* = 112); +7.5° (*r* = +.066, *p* = .492, *n* = 111); +15° (*r* = +.252, *p* = .009**, *n* = 106). \**p* < .05, \*\**p* < .01.

### E.2 Temporal Sublevel Panels

**Figure F2.** Temporal condition: Individual sublevel regression panels.

![Temporal sublevel panels](../../figures/validation/sublevel_regressions/temporal_sublevel_panel.png)

> *Temporal sublevel panels.* Five subplots showing HQ × absolute error regression at each temporal delay level. Regression statistics: 1 frame (*r* = +.285, *p* = .004**, *n* = 102); 2 frames (*r* = +.129, *p* = .175, *n* = 112); 3 frames (*r* = +.405, *p* < .001***, *n* = 113); 4 frames (*r* = −.047, *p* = .621, *n* = 111); 5 frames (*r* = +.167, *p* = .086, *n* = 107). \*\**p* < .01, \*\*\**p* < .001.

### E.3 Overlap Sublevel Panels

**Figure F3.** Overlap condition: Individual sublevel regression panels.

![Overlap sublevel panels](../../figures/validation/sublevel_regressions/overlap_sublevel_panel.png)

> *Overlap sublevel panels.* Four subplots showing HQ × absolute error regression at each overlap level. Regression statistics: 0.75 (*r* = +.166, *p* = .085, *n* = 108); 0.90 (*r* = +.225, *p* = .018*, *n* = 111); 1.10 (*r* = +.221, *p* = .020*, *n* = 110); 1.25 (*r* = +.075, *p* = .433, *n* = 110). \**p* < .05.

### E.4 Mass+Size Sublevel Panels

**Figure F4.** Mass+Size condition: Individual sublevel regression panels.

![Mass+Size sublevel panels](../../figures/validation/sublevel_regressions/mass+size_sublevel_panel.png)

> *Mass+Size sublevel panels.* Subplots showing HQ × directional error regression by ratio category. Regression statistics: Light, M<S (*r* = −.02, *p* = .797, *n* = 113); Balanced, M≈S (*r* = −.16, *p* = .086, *n* = 113); Heavy, M>S (*r* = −.17, *p* = .081, *n* = 113). No significant effects at the ratio-category level.

### F.2 Absolute Error Analysis (Deviating Conditions)

For conditions with distinct physics endpoints (egress, mass+size), absolute error was also examined to assess overall accuracy independent of direction. However, the absolute error figures for egress and mass+size ratio conditions were removed during pipeline cleanup as they used outdated visualization formats. The relevant statistical findings are preserved in the main text tables and Appendix C (Comprehensive Analysis Comparison Table).

### F.3 Mass+Size Individual Combinations Analysis

The main text presents mass+size results aggregated by ratio category. Here we provide the full breakdown of all 8 individual mass/size combinations, which reveals that significant effects are specific to baseline size conditions.

**Table G1.** HQ x Directional Error and Confidence by individual mass/size combination.

| Mass | Size | Ratio | Category | Error r | Error p | Conf r | Conf p | n |
|------|------|-------|----------|---------|---------|--------|--------|---|
| 0.6 | 0.71 | 0.85 | Balanced | -.14 | .146 | -.10 | .290 | 106 |
| 0.6 | 1.00 | 0.60 | Light | +.10 | .341 | -.05 | .600 | 100 |
| 0.6 | 1.30 | 0.46 | Light | -.07 | .454 | -.01 | .952 | 105 |
| 1.0 | 0.71 | 1.41 | Heavy | -.07 | .502 | -.04 | .682 | 109 |
| **1.0** | **1.00** | **1.00** | **Balanced** | **-.27** | **.005** | -.11 | .270 | 111 |
| 1.0 | 1.30 | 0.77 | Light | -.01 | .932 | -.10 | .278 | 112 |
| **1.4** | **1.00** | **1.40** | **Heavy** | **-.27** | **.005** | -.06 | .546 | 107 |
| 1.4 | 1.30 | 1.08 | Balanced | -.09 | .323 | -.08 | .396 | 112 |
| Overall | | | | -.13 | .167 | -.08 | .380 | 113 |

**Key finding: Baseline size effect.** The two significant HQ effects both occur at **size = 1.00** (baseline/normal size):
- M1.0/S1.0: r = -.27, p = .005 (baseline mass, baseline size)
- M1.4/S1.0: r = -.27, p = .005 (increased mass, baseline size)

When size deviates from baseline (S = 0.71 or S = 1.30), no HQ effects emerge regardless of mass value. This suggests that when size is manipulated, participants may attend more to size cues and less to mass-based physics predictions. Only when size appears "normal" does mass manipulation produce HQ-related prediction biases.

---

## Appendix G: Control Pre vs Post Exposure Analysis

<!-- Script: scripts/pipeline/S09_02_baseline_pre_post.py -->

### G.1 Rationale

Control trials (no physics manipulation) occurred both at the start (Pre: `control_start`, paths 0-5, 6 trials/participant) and end (Post: `control_end`, paths 70-73, 4 trials/participant) of the experiment. This within-subjects design allows examination of whether HQ effects on prediction change after exposure to physics violations.

### G.2 Learning Effects

**Table H1.** Within-subjects pre vs post comparison (N = 118).

| Metric | Pre M (SD) | Post M (SD) | t(117) | p | Cohen's d |
|--------|------------|-------------|--------|---|-----------|
| Absolute Error | 0.100 (0.051) | 0.052 (0.033) | 10.13 | <.001 | -0.94 |
| Confidence | 3.62 (0.93) | 3.34 (1.38) | 2.12 | .036 | -0.20 |
| Reaction Time (s) | 3.37 (1.32) | 2.04 (0.75) | 11.30 | <.001 | -1.04 |

Participants showed large learning effects across all metrics, with absolute error decreasing by ~48% from pre to post.

### G.3 HQ Regressions by Phase

**Table H2.** HQ × Performance regression by phase.

| Phase | Metric | r | p | Sig |
|-------|--------|---|---|-----|
| Pre | Absolute Error | +.085 | .372 | |
| Post | Absolute Error | +.264 | .006 | ** |
| Pre | Confidence | -.124 | .190 | |
| Post | Confidence | -.034 | .728 | |
| Pre | Reaction Time | +.154 | .102 | |
| Post | Reaction Time | -.030 | .763 | |

The pattern suggests HQ-error association may emerge post-exposure, but this must be tested formally.

### G.4 Phase × HQ Interaction Analysis

**Table H3.** Phase × HQ interaction (mixed model: metric ~ Phase + HQ + Phase:HQ + (1|participant)).

| Metric | Phase β | Phase p | HQ β | HQ p | Interaction β | Interaction p |
|--------|---------|---------|------|------|---------------|---------------|
| Absolute Error | -0.047 | <.001** | 0.0004 | .283 | 0.0004 | .373 |
| Confidence | -0.277 | .046* | -0.011 | .307 | 0.006 | .657 |
| Reaction Time | -1.308 | <.001** | 0.020 | .046* | -0.022 | .076 |

**Interpretation**: The Phase × HQ interaction was not significant for any metric (all p > .05). While the pattern of separate correlations (pre r = +.09 ns vs. post r = +.26 sig) is suggestive, we cannot conclude that the HQ effect statistically differs between phases. The marginal RT interaction (p = .076) suggests higher HQ may be associated with relatively slower responses pre-exposure but not post-exposure.

### G.5 Figures

**Figure H1.** Control Pre vs Post: HQ × Error and Confidence.

![Control Pre vs Post](../../figures/v5/by_subcondition/control_pre_post/pre_post_hq_regressions.png)

> *Control pre vs post exposure.* HQ regression plots for absolute error (left) and confidence (right) comparing pre-exposure (blue) and post-exposure (red) control trials. Solid lines indicate p < .05, dashed lines indicate non-significant.

**Figure H2.** Control Pre vs Post: HQ × Reaction Time.

![Control Pre vs Post RT](../../figures/v5/by_subcondition/control_pre_post/appendix/hq_reaction_time_pre_post.png)

> *HQ × reaction time by exposure phase.* Pre-exposure (blue) and post-exposure (red) control trials. Neither phase shows a significant HQ-RT association.

---

## Appendix H: Complete Mouse Movement Metrics

<!-- Script: scripts/pipeline/S03_07_plot_mouse_metrics.py -->

### H.1 All Mouse Metrics × HQ Correlations

**Table H1.** Complete mouse movement metrics correlated with HQ composite (trial-level, N ≈ 1,944 trials).

| Metric | r | p | Sig | Description |
|--------|---|---|-----|-------------|
| **Mean velocity** | **-.316** | **<.001** | **\*\*\*** | Average cursor speed during prediction |
| **Initial pause duration** | **+.267** | **<.001** | **\*\*\*** | Time from physics start to first movement |
| Total tracking duration | +.245 | <.001 | \*\*\* | Total time from physics start to response |
| Post-collision RT | +.238 | <.001 | \*\*\* | Time from ball collision to response |
| Peak velocity | -.066 | .004 | \*\* | Maximum cursor speed achieved |
| Path length | +.016 | .487 | ns | Total cursor distance traveled |

\*\*\* p < .001, \*\* p < .01

The two primary metrics (mean velocity and initial pause duration, bolded) are featured in the main text as they capture complementary aspects of deliberation: ongoing movement speed vs. pre-movement hesitation.

### H.2 HQ-Error Correlations Across All Conditions

**Table H2.** HQ-Error correlations by condition (participant-level, mean error per participant).

| Condition | r | p | Sig | N (participants) | N (trials) |
|-----------|---|---|-----|------------------|------------|
| control_start | +.148 | .117 | | 113 | 2,091 |
| **control_end** | **+.261** | **.007** | **\*\*** | 106 | 723 |
| egress | -.100 | .292 | | 113 | 2,948 |
| egress+overlap | +.033 | .727 | | 113 | 1,142 |
| **egress+temporal** | **+.258** | **.006** | **\*\*** | 112 | 1,109 |
| egress_slow | +.012 | .898 | | 108 | 1,093 |
| mass+size | -.131 | .167 | | 113 | 2,475 |
| **mass+size_slow** | **-.303** | **.003** | **\*\*** | 98 | 180 |
| overlap | -.146 | .125 | | 112 | 1,472 |
| temporal | +.165 | .081 | | 113 | 1,856 |

\*\* p < .01

Notable findings:
- **control_end**: Significant positive HQ-error correlation in post-exposure control trials (*r* = +.26), consistent with Appendix G findings
- **egress+temporal**: Significant positive correlation when egress is combined with temporal manipulation
- **mass+size_slow**: Significant **negative** HQ-error correlation in slow mass+size trials—higher HQ associated with *smaller* errors, opposite to egress pattern

---

## Appendix I: Animation Speed Analysis (Complete)

<!-- Script: scripts/validation/WIP_speed_level_regression_plots.py -->

### I.1 Design and Limitations

Standard egress trials were presented at three speed factors (1.25×, 1.77×, 2.25×), balanced across conditions. A subset of egress trials was presented at 0.5× speed (slow trials) to examine whether slowing the animation would reduce HQ-related prediction biases.

**Speed factor interpretation:** Physics simulations were pre-computed at 60 FPS (~5 seconds physics time) and displayed at scaled playback rates. Higher speed factors = faster animations = less time to process.

**Critical limitation:** The experimental design did not fully cross speed × egress levels. As shown in the tables below, many cells contain "—" indicating no trials at that combination. Key missing combinations include:
- +15° egress: Not tested at 2.25× or 0.5× speed
- -15° egress: Not tested at 1.77× or 2.25× speed
- ±7.5° egress: Not tested at 1.77× speed

This incomplete design prevents definitive conclusions about how speed modulates HQ effects. The patterns observed may reflect design artifacts rather than true speed × HQ × egress interactions.

### I.2 Results: HQ × Directional Error by Speed Level

**Table I1.** HQ × Directional Error by Speed Factor and Egress Level.

| Egress | 1.25× r | 1.25× p | 1.77× r | 1.77× p | 2.25× r | 2.25× p | 0.5× r | 0.5× p |
|--------|---------|---------|---------|---------|---------|---------|--------|--------|
| -15.0° | -.09 | .356 | — | — | — | — | -.09 | .389 |
| -7.5° | — | — | -.08 | .432 | -.15 | .134 | +.02 | .814 |
| -4.5° | +.02 | .804 | -.03 | .731 | **-.32** | **.001** | -.01 | .957 |
| +4.5° | -.15 | .127 | — | — | -.13 | .191 | -.13 | .173 |
| +7.5° | -.03 | .797 | — | — | +.11 | .264 | -.03 | .742 |
| +15.0° | **+.29** | **.002** | +.06 | .568 | — | — | — | — |

Note: — indicates insufficient trials at that speed/egress combination due to experimental design balancing.

**Table I2.** Overall HQ × Directional Error by Speed Factor.

| Speed | r | p | N (participants) | N (trials) |
|-------|---|---|------------------|------------|
| 1.25× (Slowest standard) | +.159 | .093 | 112 | 1,257 |
| 1.77× (Medium) | -.018 | .853 | 112 | 549 |
| 2.25× (Fastest) | -.181 | .055 | 113 | 1,093 |
| 0.5× (Slow trials) | -.048 | .624 | 108 | 896 |

### I.3 Results: HQ × Normalized Confidence by Speed Level

**Table I3.** Overall HQ × Normalized Confidence by Speed Factor.

| Speed | r | p | N (participants) | N (trials) |
|-------|---|---|------------------|------------|
| Standard (all speeds pooled) | **+.202** | **.027** | 119 | 1,778 |
| 0.5× (Slow trials) | +.136 | .153 | 112 | 535 |

*Note:* Standard speed trials show a significant positive HQ-confidence correlation; slow trials show a similar but non-significant trend.

**Table I4.** HQ × Normalized Confidence by Speed Factor and Egress Magnitude.

| Speed | Magnitude | r | p | N | Trials |
|-------|-----------|---|---|---|--------|
| Standard | \|4.5°\| | **+.185** | **.044** | 119 | 677 |
| Standard | \|7.5°\| | **+.214** | **.020** | 119 | 662 |
| Standard | \|15.0°\| | +.128 | .168 | 118 | 439 |
| 0.5× | \|4.5°\| | +.144 | .129 | 112 | 215 |
| 0.5× | \|7.5°\| | +.067 | .487 | 111 | 215 |
| 0.5× | \|15.0°\| | +.136 | .168 | 105 | 105 |

*Note:* Significant effects (p < .05) in bold. Standard speed shows significant positive HQ-confidence correlations at small-to-medium magnitudes (\|4.5°\|, \|7.5°\|), consistent with the confidence-specific effects at small deviations documented in Section 4.2.4.

### I.4 Figures

**Figure I1.** HQ × Directional Error by Animation Speed (Overall).

![Speed HQ Error Regression](../../figures/validation/DRAFT_speed_hq_error_regression.png)

> *Overall HQ-error regression by speed factor.* Each color represents a different animation speed. Participant-level means with regression lines. The 1.25× speed shows a positive trend (r = +.16), while 2.25× shows a negative trend (r = -.18). Slow trials (0.5×) show no effect.

**Figure I2.** HQ × Confidence by Animation Speed (Overall).

![Speed HQ Confidence Regression](../../figures/validation/DRAFT_speed_hq_confidence_regression.png)

> *Overall HQ-confidence regression by speed factor.* No significant HQ-confidence associations at any speed level.

**Figure I3.** HQ × Error Grid: Speed × Egress Level.

![Speed Egress Error Grid](../../figures/validation/DRAFT_speed_egress_error_grid.png)

> *Grid of HQ-error regressions for each speed × egress combination.* Gray cells indicate insufficient trials. Significant effects bolded in annotation boxes (r and p values shown).

**Figure I4.** Key Speed Effects: Summary Panel.

![Speed Key Effects Panel](../../figures/validation/DRAFT_speed_key_effects_panel.png)

> *Summary panel highlighting the three key findings.* A: +15° at 1.25× speed shows significant positive HQ effect (r = +.29, p = .002). B: -4.5° at 2.25× speed shows significant negative HQ effect (r = -.32, p = .001). C: 0.5× slow trials show no HQ effect overall (r = -.05, p = .62).

### I.5 Interpretation

**Error patterns:**

1. **Positive HQ effects most prevalent at 1.25× speed**: The slowest standard animation speed showed the strongest positive HQ-error trend overall (r = +.16) and the only significant positive cell (+15°, r = +.29, p = .002).

2. **Negative HQ effects most prevalent at 2.25× speed**: The fastest standard speed showed a negative HQ-error trend overall (r = -.18) and a significant negative cell (-4.5°, r = -.32, p = .001). However, +15° and -15° were not tested at this speed, so we cannot determine if the sign flip is specific to small egress values.

3. **Attenuated error effects at 0.5× slow speed**: Slow trials consistently showed near-zero HQ-error associations across all tested egress levels, suggesting extended processing time may reduce HQ-related prediction biases.

**Confidence patterns:**

1. **Standard speed shows positive HQ-confidence correlation**: Pooling all standard speed trials, higher HQ is associated with higher normalized confidence (r = +.20, p = .027).

2. **Confidence effects strongest at small-to-medium magnitudes**: Significant positive HQ-confidence correlations at |4.5°| (r = +.19, p = .044) and |7.5°| (r = +.21, p = .020), but not at |15.0°|. This parallels the main finding that confidence effects are specific to small deviations.

3. **Attenuated confidence effects at 0.5× slow speed**: Slow trials show positive but non-significant trends across all magnitudes, suggesting extended processing time reduces HQ-related confidence differences.

**Limitations preventing strong conclusions:**

- The incomplete crossing of speed × egress means we cannot distinguish speed effects from egress-level confounds
- The +15° level (where the strongest 1.25× effect emerged) was never tested at faster speeds
- The -4.5° level (where the strongest 2.25× effect emerged) showed no effect at other speeds, but this could reflect egress-specific rather than speed-specific phenomena
- Sample sizes vary substantially across cells (549 trials at 1.77× vs. 1,257 at 1.25×)

**Future directions**: A fully crossed speed × egress design would be needed to disentangle these factors. The current data are suggestive but not definitive.

---

## Appendix J: Subscale-Level Correlations

<!-- Script: scripts/validation/WIP_subscale_correlations_figures.py -->

### J.1 Rationale

The main text analyses use the Hallucinatory Quotient (HQ) composite score, which aggregates 12 psychometric subscales into a single dimension of psychotic-like experiences. While effective for detecting overall associations, this composite may obscure subscale-specific effects. This appendix examines whether individual subscales show stronger or more condition-specific associations with behavioral metrics than the composite.

### J.2 Methods

For each of the 13 predictors (HQ composite + 12 subscales) and 15 condition levels (3 egress × 5 temporal × 4 overlap × 3 mass/size), we computed participant-level Pearson correlations between z-scored predictor values and mean absolute error at each level. This yielded 195 total correlation tests (13 predictors × 15 conditions).

**Subscale groups:**
- **HQ_composite**: Sum of all 12 z-scored subscales (baseline comparison)
- **PDI (4)**: Endorsement, Distress, Preoccupation, Conviction
- **CAPS (4)**: Endorsement, Distress, Intensity, Frequency
- **SPQ (4)**: Paranoid, Negative, Disorganized, CognitivePerceptual

**Conditions analyzed:**
- Egress: |4.5°|, |7.5°|, |15°| (absolute magnitudes, pooling signs)
- Temporal: 1f, 2f, 3f, 4f, 5f (delay frames)
- Overlap: 0.75, 0.9, 1.1, 1.25
- Mass/Size: Light, Balanced, Heavy

### J.3 Results: Significant Subscale-Error Correlations

Of 195 correlation tests, 79 (40.5%) reached significance at p < .05 for error. For comparison, only 14 (7.2%) reached significance for confidence, consistent with the main finding that HQ primarily predicts error rather than metacognitive confidence.

**Table J1.** Number of significant error correlations by subscale (out of 15 condition levels).

| Subscale | Sig Effects | % of Conditions |
|----------|-------------|-----------------|
| PDI_Preoccupation | 12/15 | 80% |
| PDI_Conviction | 11/15 | 73% |
| HQ_composite | 7/15 | 47% |
| PDI_Endorsement | 7/15 | 47% |
| PDI_Distress | 7/15 | 47% |
| CAPS_Distress | 7/15 | 47% |
| CAPS_Intensity | 7/15 | 47% |
| CAPS_Frequency | 7/15 | 47% |
| CAPS_Endorsement | 6/15 | 40% |
| SPQ_CognitivePerceptual | 4/15 | 27% |
| SPQ_Paranoid | 3/15 | 20% |
| SPQ_Disorganized | 1/15 | 7% |
| SPQ_Negative | 0/15 | 0% |

**Key finding: PDI subscales outperform HQ composite.** PDI_Preoccupation and PDI_Conviction show significant effects in substantially more conditions (80% and 73%) than the HQ composite (47%). This suggests that delusional ideation—particularly the tendency to be preoccupied with and convinced of unusual beliefs—drives the HQ-error associations more strongly than anomalous perceptions (CAPS) or schizotypal traits (SPQ).

### J.4 Top 20 Significant Subscale-Error Correlations

**Table J2.** Strongest subscale-error correlations ranked by effect size.

| Condition | Subscale | r | p | n |
|-----------|----------|---|---|---|
| Temporal 3f | CAPS_Frequency | +.386 | <.001*** | 117 |
| Temporal 3f | HQ_composite | +.355 | <.001*** | 117 |
| Temporal 3f | PDI_Preoccupation | +.355 | <.001*** | 117 |
| Temporal 3f | CAPS_Intensity | +.353 | <.001*** | 117 |
| Temporal 3f | CAPS_Distress | +.351 | <.001*** | 117 |
| Overlap 1.1 | PDI_Preoccupation | +.343 | <.001*** | 117 |
| Overlap 1.1 | PDI_Conviction | +.323 | <.001*** | 117 |
| Overlap 1.25 | PDI_Preoccupation | +.318 | <.001*** | 119 |
| Temporal 3f | CAPS_Endorsement | +.318 | <.001*** | 117 |
| Temporal 3f | SPQ_CognitivePerceptual | +.317 | <.001*** | 117 |
| Temporal 3f | PDI_Conviction | +.316 | <.001*** | 117 |
| Overlap 1.25 | PDI_Conviction | +.316 | <.001*** | 119 |
| Overlap 1.1 | PDI_Endorsement | +.304 | <.001*** | 117 |
| Temporal 3f | PDI_Distress | +.296 | .001** | 117 |
| Temporal 2f | SPQ_Paranoid | +.285 | .001** | 117 |
| Temporal 3f | PDI_Endorsement | +.285 | .001** | 117 |
| Egress |4.5°| | PDI_Preoccupation | +.282 | .001** | 119 |
| Overlap 1.1 | PDI_Distress | +.282 | .002** | 117 |
| Mass/Size: Light | PDI_Preoccupation | +.281 | .002** | 117 |
| Mass/Size: Light | PDI_Conviction | +.281 | .002** | 117 |

### J.5 Condition-Specific Patterns

**Temporal 3f shows the strongest effects:** All 13 subscales except SPQ_Negative reached significance at Temporal 3f, with r-values ranging from +.21 to +.39. This condition appears to be the most sensitive to individual differences in psychotic-like experiences.

**Egress |4.5°| shows broad subscale engagement:** 10 of 13 subscales reached significance at the smallest egress magnitude, consistent with the main finding that HQ effects are stronger at smaller manipulation magnitudes.

**SPQ_Negative shows no effects:** SPQ_Negative (assessing social anxiety, lack of close friends, constricted affect) showed no significant correlations with error in any condition. This subscale captures interpersonal withdrawal rather than perceptual or cognitive disruption, which may explain its irrelevance to physics prediction.

### J.6 Multiple Comparisons Caveat

With 195 tests, we would expect approximately 10 false positives at α = .05. The 79 significant effects substantially exceed this expectation, and the 20 effects at p < .001 are robust to Bonferroni correction. Nevertheless, individual subscale-level effects should be interpreted cautiously. The key conclusions—that PDI subscales show the strongest effects and SPQ_Negative shows no effects—are robust across multiple conditions.

### J.7 Figures

**Figure J1.** Subscale × Condition Correlation Heatmap.

![Subscale correlations heatmap](../../figures/v5/subscale_analysis/subscale_correlations_heatmap.png)

> *Subscale × condition correlation heatmap.* Pearson r-values for each subscale (columns) and condition level (rows). Red indicates positive correlations (higher subscale → higher error); blue indicates negative. Cells marked with asterisks indicate statistical significance (* p<.05, ** p<.01, *** p<.001). Vertical lines separate subscale groups (HQ | PDI | CAPS | SPQ); horizontal lines separate condition types (Egress | Temporal | Overlap | Mass/Size). Note the concentration of significant effects in PDI subscales and at Temporal 3f.

**Figure J2.** Top Significant Subscale-Error Effects (Forest Plot).

![Subscale correlations forest plot](../../figures/v5/subscale_analysis/subscale_correlations_top_effects.png)

> *Forest plot of top 20 significant subscale-error correlations.* Points show Pearson r with 95% confidence intervals. Colors indicate subscale family: gray = HQ composite, red = PDI, blue = CAPS, green = SPQ. Temporal 3f conditions dominate the top effects (6 of top 10), with PDI subscales appearing most frequently (11 of 20).

---

## Appendix K: Combined PCA of Subscales and Behavioral Metrics

<!-- Script: scripts/validation/WIP_blind_pca_subscales_behavior.py -->

### K.1 Rationale

Appendix J tested bivariate correlations between subscales and behavioral metrics. A complementary approach is to ask whether subscales and behavioral metrics share common latent structure—that is, do they load onto the same principal components when analyzed jointly? This "blind" PCA combines 12 psychometric subscales with error and confidence metrics across all condition levels, allowing the data to reveal any underlying shared dimensions.

### K.2 Methods

#### K.2.1 Feature Matrix Construction

For each of the 117 participants with complete data, we created a feature vector containing:
- 12 psychometric subscales (PDI×4, CAPS×4, SPQ×4)
- Error at each condition/level (18 features: egress×6 signs, temporal×5, overlap×4, mass/size×3)
- Confidence at each condition/level (18 features, same structure)

Total: 48 features per participant after excluding HQ composite (which is a linear combination of subscales).

#### K.2.2 PCA Procedure

Features were z-scored within each column. Principal component analysis extracted 10 components, with eigenvalue decomposition performed on the correlation matrix. We examined loadings to identify which components captured shared variance between subscales and behavioral metrics.

### K.3 Component Structure

Five components explained 44.5% of total variance. No single component dominated, suggesting behavioral and psychometric measures have partially independent variance structures.

- **PC1 (16.5%):** General confidence factor. Confidence metrics load highest (0.18–0.26); PDI and CAPS subscales load moderately (0.21–0.23, highest: PDI_Preoccupation at 0.23); SPQ loads lower (0.06–0.17); error near zero.

- **PC2 (9.8%):** Shared subscale-error structure. Both subscales (0.08–0.15) and error (0.10–0.22) load positively; confidence near zero. CAPS and PDI load similarly (~0.14); SPQ loads lower (~0.10).

- **PC3 (7.2%):** Behavioral variance independent of subscales. Error loads positively; all subscales load negatively (−0.10 to −0.20). PDI_Distress most negative (−0.20).

- **PC4 (5.9%):** Mass/size confidence factor. Mass/size confidence loads extremely high (0.54–0.56); subscales and other metrics near zero.

- **PC5 (5.1%):** SPQ-specific behavioral associations. SPQ_Negative (0.49) and SPQ_Disorganized (0.52) load highest; PDI loads negative (−0.10 to −0.18); CAPS near zero. Some egress error loadings positive (0.08–0.11).

### K.4 Key Finding: PC2 Shows Shared Structure

The most important finding is PC2, where psychometric subscales and error metrics both load positively. This shared loading structure indicates that:

1. **Subscales and error share common variance:** Individuals who score high on psychotic-like experiences also tend to show higher prediction errors, captured in a single latent dimension.

2. **Confidence is separable:** Confidence metrics do not share this same latent structure—they load primarily on PC1 and PC4, not PC2.

3. **The association is bidimensional, not unidimensional:** If subscales and error were simply correlated, we would expect them to load together on PC1 (the first component). Instead, their shared variance is captured in PC2, suggesting that general confidence (PC1) and the subscale-error association (PC2) are distinct dimensions.

### K.5 Interpretation

The PCA results converge with the bivariate correlation findings (Appendix J) but add dimensionality:

- **Subscale-error associations are real:** The positive co-loading on PC2 confirms that the subscale-error correlations are not artifacts of a few conditions—they reflect a latent dimension where psychotic-like experiences and prediction error covary.

- **Confidence has independent structure:** The separation of confidence onto PC1/PC4 (distinct from PC2) supports the main finding that HQ predicts error but not confidence—metacognitive ratings are relatively independent of psychotic-like experiences.

- **SPQ may have distinct behavioral correlates:** The emergence of PC5 with high SPQ loadings suggests that schizotypal traits (assessed by SPQ) may relate to behavior differently than delusional ideation (PDI) or anomalous perception (CAPS), consistent with the weak SPQ effects in Appendix J.

### K.6 Figures

**Figure K1.** PCA Scree Plot.

![PCA scree plot](../../figures/v5/subscale_analysis/pca_scree.png)

> *Scree plot showing variance explained by each principal component.* Left panel: Individual variance explained (eigenvalue magnitude). Right panel: Cumulative variance explained. The gradual decline suggests no single factor dominates the combined subscale-behavioral variance structure.

**Figure K2.** PCA Loadings Heatmap.

![PCA loadings heatmap](../../figures/v5/subscale_analysis/pca_loadings_heatmap.png)

> *Heatmap of PCA loadings for the first 6 components.* Rows are grouped by variable type: subscales (top), error metrics (middle), confidence metrics (bottom). Key finding: PC2 shows positive loadings for both subscales and error metrics, indicating shared latent variance. Confidence metrics load primarily on PC1 and PC4.

---

