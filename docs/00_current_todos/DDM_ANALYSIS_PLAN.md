# Drift Diffusion Model (DDM) Analysis Plan

## Overview

This document outlines how to apply drift diffusion modeling to the physics perception task data using **PyDDM's Generalized DDM (GDDM) framework**.

**Last Updated**: 2026-01-11 (Updated to 2-phase model approach)

---

## Methods Summary

### Model Framework

We use the **Generalized Drift Diffusion Model (GDDM)** framework (Shinn et al., 2020) implemented in PyDDM v0.9.0. The GDDM extends classical DDM by allowing time-varying drift rates and condition-dependent parameters.

### Response Discretization (UPDATED: Threshold-Based)

**Previous approach** (deprecated): Softmax discretization with temperature=0.05

**Current approach**: Threshold-based discretization on `error_raw_directional`:

```
error_raw_directional = response_x - midpoint
where midpoint = (D_catch_x + B_catch_x) / 2

Classification (threshold as decision boundary):
- error > threshold: physics-ALIGNED (choice = 1) - response toward D endpoint
- error ≤ threshold: physics-VIOLATING (choice = 0) - response toward B endpoint
```

**Key insight**: The threshold acts as a **decision boundary**, not an exclusion zone. All trials are retained; the threshold simply determines which responses count as physics-aligned vs physics-violating.

**Default threshold**: 0.02

**Why use a threshold instead of zero?**
- Accounts for small motor noise around the midpoint
- Responses slightly above 0 but below threshold are treated as "not clearly aligned"
- Can be adjusted based on sensitivity analysis

**Effect of different thresholds** (on choice=1 proportion in egress trials):
| Threshold | % Choice=1 (Aligned) | Notes |
|-----------|---------------------|-------|
| 0.00 | ~50% | Symmetric around midpoint |
| 0.02 | ~45% | Default - slight bias toward violating |
| 0.05 | ~35% | More conservative aligned criterion |

### Trial Phases (UPDATED: 2-Phase Model)

**Previous approach** (deprecated): 3 phases (pre-collision, post-collision, occlusion)

**Current approach**: 2 phases (visible, occluded)

| Phase | Time Window | Evidence Quality | Description |
|-------|-------------|------------------|-------------|
| Visible | $0 < t < t_{\text{occlusion}}$ | High | Ball visible, tracking possible |
| Occluded | $t \geq t_{\text{occlusion}}$ | Low/None | Ball hidden, reliance on internal model |

**Why 2 phases instead of 3?**
1. **Parameter identifiability**: Most RTs occur after occlusion, making pre-collision and post-collision phases poorly constrained
2. **Cognitive relevance**: The key transition is when visual evidence disappears
3. **Simpler model**: Fewer parameters, better convergence

**Timing** (trial-specific):
- $t_{\text{occlusion}}$ = midpoint between collision and catch frames
- Extracted from `batch_data.npy` for each trial's `path_number`
- Adjusted by `speed_factor` to get display time

### Signal Strength (UPDATED: Endpoint Separation)

**Previous approach** (deprecated): Egress scaling ($s_e = |\text{egress}| / 15°$)

**Current approach**: Endpoint separation normalization

```
endpoint_sep = |D_catch_x - B_catch_x|
endpoint_sep_norm = endpoint_sep / max(endpoint_sep)  # Range [0, 1]
```

**Why endpoint separation instead of egress?**
1. **Direct measure**: Endpoint separation is what participants actually discriminate
2. **Accounts for geometry**: Different paths with same egress can have different separations
3. **Trial-specific**: Varies by path, not just by egress level

**Endpoint separation by egress level**:
| Egress | Mean Separation | Note |
|--------|-----------------|------|
| ±15° | 0.12-0.13 | Largest discrimination signal |
| ±7.5° | 0.07 | Medium signal |
| ±4.5° | 0.04 | Smallest signal |

---

## Model Specifications (2-Phase Models)

### Model 1: Null (Constant Drift)
$$dX = v \cdot dt + \sigma \cdot dW$$

Parameters: drift ($v$), boundary ($B$), non-decision time ($t_0$)

**Purpose**: Baseline model without phase structure

### Model 2: 2-Phase (Basic)
$$v(t) = \begin{cases} v_{\text{visible}} \cdot s_{ep} & t < t_{\text{occlusion}} \\ v_{\text{occ}} \cdot s_{ep} & t \geq t_{\text{occlusion}} \end{cases}$$

where $s_{ep}$ = endpoint_sep_norm (trial-specific signal strength)

**Parameters**: v_visible, v_occ, B, z, ndt (5 free)

**Conditions**: t_occlusion, endpoint_sep_norm

### Model 3: 2-Phase + HQ (Main Hypothesis)
$$v_{\text{eff}} = v_{\text{base}} + v_{\text{HQ}} \cdot z_{\text{HQ}}$$

$$v(t) = \begin{cases} v_{\text{eff}} \cdot s_{ep} & t < t_{\text{occlusion}} \\ v_{\text{eff}} \cdot r_{\text{occ}} \cdot s_{ep} & t \geq t_{\text{occlusion}} \end{cases}$$

**Key parameter**: $v_{\text{HQ}}$
- $v_{\text{HQ}} < 0$: Higher HQ → slower drift toward physics-aligned (impaired physics reasoning)
- $v_{\text{HQ}} > 0$: Higher HQ → faster drift toward physics-aligned

**Parameters**: v_base, v_hq, v_occ_ratio, B, z, ndt (6 free)

**Conditions**: t_occlusion, endpoint_sep_norm, hq_z

### Model 4: 2-Phase + Speed
$$v(t) = \begin{cases} v_{\text{visible}} \cdot s_{ep} \cdot p_{\text{speed}} & t < t_{\text{occlusion}} \\ v_{\text{occ}} \cdot s_{ep} & t \geq t_{\text{occlusion}} \end{cases}$$

where $p_{\text{speed}} = 1 + c_{\text{speed}} \cdot (\text{speed\_factor\_norm} - 1)$

**Hypothesis**: Faster display → harder to track → lower drift during visible phase

**Parameters**: v_visible, v_occ, speed_coef, B, z, ndt (6 free)

**Conditions**: t_occlusion, endpoint_sep_norm, speed_factor_norm

### Model 5: 2-Phase + HQ + Speed (Combined)
Combines HQ effect on drift with speed effect:

$$v_{\text{eff}} = v_{\text{base}} + v_{\text{HQ}} \cdot z_{\text{HQ}}$$
$$p_{\text{speed}} = 1 + c_{\text{speed}} \cdot (\text{speed\_factor\_norm} - 1)$$

$$v(t) = \begin{cases} v_{\text{eff}} \cdot s_{ep} \cdot p_{\text{speed}} & t < t_{\text{occlusion}} \\ v_{\text{eff}} \cdot r_{\text{occ}} \cdot s_{ep} & t \geq t_{\text{occlusion}} \end{cases}$$

**Parameters**: v_base, v_hq, v_occ_ratio, speed_coef, B, z, ndt (7 free)

---

## Trial-Specific Conditions

Both key conditions are **trial-specific**, not just condition-level:

### endpoint_sep_norm (Signal Strength)
- Computed from `|D_catch_x - B_catch_x|` for each trial
- Range: [0.034, 0.135] (before normalization)
- 15 unique values across different paths
- Larger values → clearer discrimination signal

### t_occlusion (Phase Transition)
- Computed from `batch_data.npy` for each trial's `path_number`
- Accounts for trial-specific collision/occlusion frame indices
- Adjusted by `speed_factor` to get display time
- Typical range: 0.3-0.6 seconds (varies by path and speed)

**Computation**:
```python
trial = batch_data[path_number]
cutoff_idx = trial['cutoff_index']      # Collision frame
D_catch_idx = trial['D_catch_idx']      # Catch frame
occ_idx = (cutoff_idx + D_catch_idx) // 2  # Midpoint
physics_time = occ_idx * (5.0 / 300)    # Convert to seconds
t_occlusion = physics_time / speed_factor  # Adjust for speed
```

### speed_factor_norm (Optional)
- Normalized relative to default speed (1.75)
- `speed_factor_norm = speed_factor / 1.75`
- Slow trials (speed_factor=0.5) are excluded by default
- Used only in speed-explicit models

---

## Data Preparation

### Step-by-Step Pipeline

```python
def prepare_ddm_data(subconditions=['egress'], error_threshold=0.02):
    """
    Prepare data for 2-phase DDM fitting.

    Key steps:
    1. Filter to subconditions and deviating trials
    2. Apply RT bounds and outlier filtering
    3. Compute endpoint_sep_norm and t_occlusion
    4. Apply threshold-based discretization
    5. Exclude ambiguous responses
    """

    # 1. Load and filter data
    df = pd.read_csv('data/human_v5/human_data_cleaned.csv')
    df = df[df['subcondition'].isin(subconditions)]
    df = df[df['is_deviating'] == True]

    # 2. Exclude slow trials (different temporal dynamics)
    df = df[df['fixed_speed_factor'] != 0.5]

    # 3. RT filtering
    df = df[(df['reaction_time'] >= 0.3) & (df['reaction_time'] <= 10.0)]

    # 4. Compute endpoint separation
    df['endpoint_sep'] = abs(df['D_catch_x'] - df['B_catch_x'])
    df['endpoint_sep_norm'] = df['endpoint_sep'] / df['endpoint_sep'].max()

    # 5. Compute t_occlusion (trial-specific)
    # [See get_trial_timing() function in script]

    # 6. Threshold discretization
    df = df[abs(df['error_raw_directional']) > error_threshold]
    df['choice'] = (df['error_raw_directional'] < 0).astype(int)
    # choice=1: physics-aligned (error < 0)
    # choice=0: physics-violating (error > 0)

    # 7. Prepare output
    df_ddm = df[['participant', 'reaction_time', 'choice',
                 't_occlusion', 'endpoint_sep_norm', 'hq_z', ...]].copy()
    df_ddm = df_ddm.rename(columns={'reaction_time': 'rt', 'choice': 'correct'})

    return df_ddm
```

### Output Columns (`ddm_prepared_data_v2.csv`)

| Column | Description | Trial-Specific? |
|--------|-------------|-----------------|
| `participant` | Participant ID | No (participant-level) |
| `rt` | Reaction time (seconds) | Yes |
| `correct` | Binary choice (1=aligned, 0=violating) | Yes |
| `t_occlusion` | Phase transition time (display seconds) | **Yes** |
| `endpoint_sep_norm` | Normalized endpoint separation [0,1] | **Yes** |
| `hq_z` | Z-scored HQ composite | No (participant-level) |
| `speed_factor_norm` | Normalized speed factor | Yes |
| `error_raw_directional` | Raw error (for reference) | Yes |

---

## Running the Analysis

### Command Line Interface

```bash
# Default: 2-phase models with threshold=0.02
python scripts/analysis/09_pyddm_analysis.py

# With specific models
python scripts/analysis/09_pyddm_analysis.py --models null,2phase,2phase_hq

# Custom error threshold (more conservative)
python scripts/analysis/09_pyddm_analysis.py --error-threshold 0.03

# Include speed models
python scripts/analysis/09_pyddm_analysis.py --models null,2phase,2phase_hq,2phase_speed

# Use original 3-phase models (deprecated)
python scripts/analysis/09_pyddm_analysis.py --use-3phase

# Data preparation only (no fitting)
python scripts/analysis/09_pyddm_analysis.py --prepare-only
```

### Available Models

| Model | Description | Phases | HQ | Speed | Params |
|-------|-------------|--------|-----|-------|--------|
| `null` | Constant drift | 1 | No | No | 3 |
| `null_hq` | Constant drift + HQ | 1 | Yes | No | 5 |
| `null_hq_speed` | Constant drift + HQ + speed | 1 | Yes | Yes | 6 |
| `2phase` | Visible/occluded | 2 | No | No | 5 |
| `2phase_hq` | With HQ effect | 2 | Yes | No | 6 |
| `2phase_speed` | With speed effect | 2 | No | Yes | 6 |
| `2phase_hq_speed` | Combined | 2 | Yes | Yes | 7 |
| `phase` | 3-phase (deprecated) | 3 | No | No | 6 |
| `phase_hq` | 3-phase + HQ (deprecated) | 3 | Yes | No | 7 |

### What Do Phases Add?

The key question is whether phase structure (visible vs occluded) improves model fit beyond simple HQ effects.

**Key comparisons:**
1. `null` vs `null_hq`: Does HQ affect drift at all? (without phase structure)
2. `2phase` vs `2phase_hq`: Does HQ affect drift given phase structure?
3. `null_hq` vs `2phase_hq`: Does adding phase structure improve fit given HQ effect?

**Phase structure captures:**
- Change in evidence quality when ball becomes occluded
- Different drift rates before vs after occlusion (v_visible ≠ v_occ)
- The 2-phase model allows drift to decrease after occlusion (typical finding: v_occ < v_visible)

**If phase structure matters:** 2phase_hq should beat null_hq by ΔBIC > 6
**If HQ matters:** models with HQ should beat models without by ΔBIC > 6

---

## Expected Outputs

### Data Outputs (`data/human_v5/ddm_outputs/`)

| File | Description |
|------|-------------|
| `ddm_prepared_data_v2.csv` | Prepared trial data (2-phase version) |
| `model_comparison_2phase.csv` | BIC/AIC comparison table |
| `ddm_results_summary.csv` | Full results with parameters |

### Figure Outputs (`figures/v5/ddm/`)

| File | Description |
|------|-------------|
| `model_comparison_2phase.png` | BIC comparison bar plot |
| `hq_drift_2phase.png` | HQ effect on drift visualization |
| `parameter_forest_2phase.png` | Fitted parameters by model |

---

## Success Criteria

### Model Convergence

| Criterion | Check | Action if Failed |
|-----------|-------|------------------|
| Parameters not at boundary | All params within 1% of limits | Widen bounds or simplify model |
| Finite BIC/AIC | Both computable | Check data/model specification |
| Positive v_visible | v_visible > 0 | Expected for physics task |

### Key Interpretations

| Parameter | Expected | Interpretation |
|-----------|----------|----------------|
| v_visible | Positive | Drift toward physics-aligned during visible phase |
| v_occ | Near zero or low positive | Less/no evidence during occlusion |
| v_occ_ratio | 0-1 | Occlusion drift as fraction of visible drift |
| v_hq | Negative | Higher HQ impairs physics reasoning |

### HQ Effect Significance

To claim HQ affects drift rate:
1. Model with HQ should beat model without (ΔBIC > 6)
2. v_hq should be non-zero (expected negative)
3. Direction should be interpretable

---

## Deprecated Methods (for reference)

### Softmax Discretization (DEPRECATED)

Previously used:
```python
p_aligned = softmax(-error/temperature, error/temperature)
choice = 1 if p_aligned > 0.5 else 0
```

**Problems**:
- Ambiguous responses (near midpoint) forced to binary
- 62% of responses had |error| < 0.05
- Temperature=0.05 created artificial certainty

**Replaced by**: Threshold-based discretization with explicit exclusion of ambiguous trials.

### 3-Phase Model (DEPRECATED)

Previously used pre-collision, post-collision, and occlusion phases.

**Problems**:
- Pre-collision phase poorly constrained (short duration, most RTs after occlusion)
- Post-collision vs occlusion drift hard to distinguish
- Too many parameters for available data

**Replaced by**: 2-phase model (visible vs occluded).

### Egress Scaling (DEPRECATED)

Previously used `|egress|/15` as signal strength.

**Problems**:
- Same egress can produce different endpoint separations
- Not a direct measure of discrimination difficulty

**Replaced by**: endpoint_sep_norm (actual geometric separation).

---

## References

- Shinn, M., et al. (2020). A flexible framework for simulating and fitting generalized drift-diffusion models. *eLife*, 9, e56938.
- PyDDM Documentation: [pyddm.readthedocs.io](https://pyddm.readthedocs.io/)
- PyDDM GitHub: [github.com/mwshinn/PyDDM](https://github.com/mwshinn/PyDDM)
