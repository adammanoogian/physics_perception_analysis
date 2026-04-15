# Error Metrics Interpretation Guide

**Last Updated:** December 2025
**Synchronized with:** `scripts/utils/analysis_utils.py` (get_v5_metric_config)

---

## Quick Reference: Which Metric to Use

| Condition Type | Endpoint Separation | Recommended Metric | Column Name |
|----------------|--------------------|--------------------|-------------|
| **Deviating** (egress, mass, size) | PA ≠ PV | Directional Error | `error_raw_directional` |
| **Non-deviating** (temporal, overlap, baseline) | PA ≈ PV | Absolute Error | `abs_error_raw_directional` |

**PA** = Physics-Aligned endpoint (natural physics)
**PV** = Physics-Violating endpoint (manipulated physics)

---

## Endpoint Terminology

### Physics-Aligned (PA) Endpoint
- **Column:** `D_catch_x`
- **Definition:** Ball B position with natural/veridical physics
- **Represents:** Where Ball B would land if physics were correct
- **Used as:** Reference for "correct" physics intuition

### Physics-Violating (PV) Endpoint
- **Column:** `B_catch_x`
- **Definition:** Ball B position with manipulated physics
- **Represents:** Where Ball B actually lands (what participants saw)
- **Used as:** Reference for tracking the displayed violation

---

## Primary Error Metrics

### 1. error_raw_directional (Directional Error)

**Config key:** `error_raw`
**Column:** `error_raw_directional`
**Label:** "Directional Error"

**Formula:**
```
error = (catch_x - PV_x) × sign(PA_x - PV_x)
```

**Range:** Unbounded, in normalized screen units (multiply by 1080 for pixels)

**Interpretation:**
| Value | Meaning |
|-------|---------|
| **Positive** | Prediction biased toward PA (correct physics intuition) |
| **Zero** | Prediction exactly at PV (no correction) |
| **Negative** | Prediction biased away from PA (opposite direction) |

**When to Use:**
- Egress conditions (PA ≠ PV are spatially separated)
- Mass/Size conditions (different momentum transfer)
- Combined conditions with egress component

**When NOT to Use:**
- Temporal-only or overlap-only conditions (PA ≈ PV)
- Baseline trials (PA = PV by definition)

---

### 2. abs_error_raw_directional (Absolute Error)

**Config key:** `abs_error`
**Column:** `abs_error_raw_directional`
**Label:** "Absolute Error"

**Formula:**
```
abs_error = |error_raw_directional|
```

**Range:** Non-negative, in normalized screen units

**Interpretation:**
| Value | Meaning |
|-------|---------|
| **0** | Perfect prediction at PV endpoint |
| **Small** | Prediction close to PV |
| **Large** | Prediction far from PV |

**When to Use:**
- Non-deviating conditions where PA ≈ PV
- When directional bias is undefined or unstable
- Overall accuracy comparisons

---

### 3. error_raw_directional_zscore (Condition-Level Z-Score)

**Config key:** `error_zscore`
**Column:** `error_raw_directional_zscore`
**Label:** "Z-Scored Error (Condition)"

**Formula:**
```
z_error = (error_ij - mean_egress) / SD_egress
```

**Computed:** Separately for each egress level (-15, -7.5, -4.5, 0, 4.5, 7.5, 15)
**Implementation:** `scripts/data_pipeline/11_add_corrected_error_metrics.py`

**Range:** Unbounded (z-scores, mean=0, SD=1 within each egress level)

**When to Use:**
- Comparing individual differences across conditions with different baseline expectations
- Normalizing for condition-level variability

---

### 4. error_raw_directional_zscore_participant (Participant-Level Z-Score)

**Config key:** `error_zscore_participant`
**Column:** `error_raw_directional_zscore_participant`
**Label:** "Z-Scored Error (Participant)"

**Formula:**
```
z_error = (error_ij - mean_i) / SD_i
```

where:
- error_ij = directional error for participant i on trial j
- mean_i = participant i's mean error across all their trials
- SD_i = participant i's error standard deviation

**Implementation:** `scripts/data_pipeline/11_add_corrected_error_metrics.py`

**Range:** Unbounded (z-scores, mean=0, SD=1 within each participant)

**When to Use:**
- Examining within-participant effects while controlling for individual baselines
- Removing between-participant variance in overall bias

---

### Comparison of Z-Score Types

| Z-Score Type | Normalization Level | Controls For | Best Used When |
|--------------|---------------------|--------------|----------------|
| **Condition-level** | Within egress level | Different expected errors by condition | Comparing participants across conditions |
| **Participant-level** | Within participant | Individual baseline differences | Examining within-participant patterns |

---

## Normalized Error Metrics

### error_normalized_catch

**Column:** `error_normalized_catch`
**Label:** "Normalized Error"

**Formula:**
```
normalized_error = error_raw_directional / |PA_x - PV_x|
```

**Range:** Typically [-1, 1] but can extend beyond

**Interpretation:**
| Value | Meaning |
|-------|---------|
| **+1.0** | Prediction at PA endpoint (perfect physics) |
| **0.0** | Prediction at PV endpoint (or equidistant) |
| **-1.0** | Prediction at same distance from PV but opposite direction |

**Caution:** Can be inflated when PA ≈ PV (small denominator)

---

## Condition-Specific Guidance

### Deviating Conditions

| Subcondition | Manipulation | Endpoint Separation | Recommended Metric |
|--------------|--------------|---------------------|-------------------|
| `egress` | Exit angle ±4.5° to ±15° | Large | `error_raw_directional` |
| `mass+size` | Mass/size ratios | Moderate | `error_raw_directional` |
| `egress+overlap` | Combined | Large | `error_raw_directional` |
| `egress+temporal` | Combined | Large | `error_raw_directional` |

### Non-Deviating Conditions

| Subcondition | Manipulation | Endpoint Separation | Recommended Metric |
|--------------|--------------|---------------------|-------------------|
| `temporal` | Timing delay | Minimal | `abs_error_raw_directional` |
| `overlap` | Spatial overlap | Minimal | `abs_error_raw_directional` |
| `baseline` | None | Zero | `abs_error_raw_directional` |

---

## Data Pipeline Reference

### Column Computation Scripts

| Column | Computed In |
|--------|-------------|
| `B_catch_x` | `11_add_corrected_error_metrics.py` |
| `D_catch_x` | `11_add_corrected_error_metrics.py` |
| `error_raw_directional` | `11_add_corrected_error_metrics.py` |
| `error_raw_directional_zscore` | `11_add_corrected_error_metrics.py` |
| `error_raw_directional_zscore_participant` | `11_add_corrected_error_metrics.py` |
| `error_normalized_catch` | `11_add_corrected_error_metrics.py` |
| `abs_error_raw_directional` | `11_add_corrected_error_metrics.py` |

### analysis_utils.py Metric Config Keys

```python
get_v5_metric_config('error_raw')      # error_raw_directional
get_v5_metric_config('abs_error')      # abs_error_raw_directional
get_v5_metric_config('error_zscore')   # error_raw_directional_zscore (condition-level)
get_v5_metric_config('error_zscore_participant')  # error_raw_directional_zscore_participant
get_v5_metric_config('error_normalized')  # error_normalized_catch
```

---

## Deprecated Metrics (DO NOT USE)

### error_from_physics
- **Status:** DEPRECATED (2025-01-18)
- **Issue:** Computed with wrong endpoints (C vs D instead of B vs D)
- **Correlation with corrected:** r = 0.043 (essentially uncorrelated)
- **Replacement:** Use `error_normalized_catch`

### abs_error_from_physics
- **Status:** DEPRECATED
- **Derived from:** Deprecated `error_from_physics`
- **Replacement:** Use `abs_error_raw_directional`

---

## Reference Lines in Plots

From `analysis_utils.py` endpoint reference line configuration:

| Metric | Reference Lines |
|--------|-----------------|
| `error_raw` | y=0 (Violating endpoint) |
| `abs_error` | y=0 (Perfect alignment) |
| `error_zscore` | y=0 (Population mean), y=±1 (±1 SD) |
| `error_zscore_participant` | y=0 (Participant mean), y=±1 (±1 SD) |
