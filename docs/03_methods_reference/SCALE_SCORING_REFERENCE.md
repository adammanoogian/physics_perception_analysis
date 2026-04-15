# Psychometric Scale Scoring Reference

## Overview

This document describes how psychometric scales (PDI, CAPS, SPQ) are scored across different dataset versions. Understanding the differences is crucial for proper analysis and interpretation.

## Theoretical Scoring (Full PDI & CAPS)

### PDI (Peters Delusion Inventory) - Complete Version
According to Peters et al. (2004), the PDI has multiple scoring dimensions:

1. **Yes/No Score** (0-21)
   - Binary response to each of 21 items
   - Score = sum of "yes" responses

2. **Distress Score** (0-105)
   - For each endorsed ("yes") item, rate distress on 1-5 scale
   - "No" items automatically score 0
   - Total = sum of all distress ratings

3. **Conviction Score** (0-105)
   - For each endorsed item, rate conviction on 1-5 scale
   - Total = sum of all conviction ratings

4. **Preoccupation Score** (0-105)
   - For each endorsed item, rate preoccupation on 1-5 scale
   - Total = sum of all preoccupation ratings

5. **Grand Total Score** (0-336)
   - Sum of yes/no + distress + conviction + preoccupation
   - Provides global measure of delusional ideation including phenomenology

### CAPS (Cardiff Anomalous Perceptions Scale) - Complete Version
Similar multi-dimensional structure:

1. **Yes/No Score** (0-32)
   - Binary response to each of 32 items
   - Score = sum of "yes" responses

2. **Distress Score**
   - For endorsed items, rate distress on 1-5 scale

3. **Conviction Score**
   - For endorsed items, rate conviction on 1-5 scale

4. **Preoccupation Score**
   - For endorsed items, rate preoccupation on 1-5 scale

5. **Grand Total Score**
   - Sum of all dimensions

### SPQ (Schizotypal Personality Questionnaire)
- Continuous 0-4 scale per item
- Total score = sum across all items
- Can also calculate subscale scores

---

## Dataset-Specific Scoring

### V2 Data (Pilot Study)

#### PDI
- **Collected:** Yes/No responses ONLY
- **Score range:** 0-21
- **Subscales:** NOT collected
- **N:** 17 participants

#### CAPS
- **Collected:** Yes/No + ALL subscales
- **Scores available:**
  - Yes/No: 0-17 (observed range)
  - Distress: 0-27 (observed range)
  - Conviction: 0-37 (observed range)
  - Preoccupation: 0-40 (observed range)
  - Grand Total: 0-121 (observed range)
- **N:** 26 participants

**v2 Summary:**
```
PDI: Mean=5.06, SD=3.53, Range=1-15 (yes/no only)
CAPS Yes/No: Mean=4.58, SD=4.41, Range=0-17
CAPS Grand Total: Mean=33.12, SD=30.47, Range=0-121
```

### V4 Data

**Status:** TBD - needs verification

### V5 Data (Main Study)

#### PDI - **COMPLETE DATA WITH SUBSCALES**
- **Collected:** Yes/No + ALL subscales
- **Scores available:**
  - Yes/No: Mean=4.11, SD=3.65, Range=0-14 (out of 21)
  - Distress: Mean=8.82, SD=11.63, Range=0-54 (out of 105)
  - Preoccupation: Mean=8.31, SD=11.00, Range=0-52 (out of 105)
  - Conviction: Mean=8.75, SD=11.16, Range=0-51 (out of 105)
  - Grand Total: Mean=41.00, SD=41.79, Range=0-171 (out of 336)
- **N:** 55 participants
- **File:** `data/human_v5/pdi_scale_FULL.csv`

#### CAPS - **COMPLETE DATA WITH SUBSCALES**
- **Collected:** Yes/No + ALL subscales
- **Scores available:**
  - Yes/No: Mean=3.80, SD=4.65, Range=0-18 (out of 32)
  - Distress: Mean=8.25, SD=12.68, Range=0-55
  - Frequency: Mean=9.12, SD=14.73, Range=0-63
  - Intensity: Mean=8.51, SD=11.18, Range=0-41
  - Grand Total: Mean=32.65, SD=44.30, Range=0-164
- **N:** 51 participants
- **File:** `data/human_v5/caps_scale_FULL.csv`

#### SPQ
- **Collected:** Full continuous responses
- **Scale:** 0-4 per item
- **N:** 54 participants
- **Total score:** Mean=57.38, SD=22.51, Range=9-104
- **File:** `data/human_v5/spq_scale_FULL.csv`

**v5 Summary:**
```
PDI Grand Total: Mean=41.00, SD=41.79, Range=0-171 (out of 336)
  - Yes/No component: Mean=4.11, SD=3.65
  - Distress component: Mean=8.82, SD=11.63
  - Preoccupation component: Mean=8.31, SD=11.00
  - Conviction component: Mean=8.75, SD=11.16

CAPS Grand Total: Mean=32.65, SD=44.30, Range=0-164
  - Yes/No component: Mean=3.80, SD=4.65
  - Distress component: Mean=8.25, SD=12.68
  - Frequency component: Mean=9.12, SD=14.73
  - Intensity component: Mean=8.51, SD=11.18

SPQ Total: Mean=57.38, SD=22.51, Range=9-104
```

**IMPORTANT NOTE:** The original v5 extracted scale files (`pdi_scale.csv`, `caps_scale.csv`) were **incomplete** - they only contained the binary yes/no responses and missed all the subscale data. The complete data with subscales is now in `*_FULL.csv` files.

---

## Implementation in Code

### V5 Integrated Data Approach

**ALL scale data is now integrated into the main data files!** No separate scale CSV files needed.

#### Simple Loading Pattern (Trial-Level)

```python
# Load trial-level data with scale scores already included
df = pd.read_csv('data/human_v5/human_data_cleaned.csv')

# Scale columns available for every trial (repeated per participant):
# - pdi_yesno_score, pdi_distress_score, pdi_preoccupation_score,
#   pdi_conviction_score, pdi_grand_total
# - caps_yesno_score, caps_distress_score, caps_frequency_score,
#   caps_intensity_score, caps_grand_total
# - spq_total_score

# Example: Group trials by PDI score
df.groupby('pdi_grand_total')['abs_error_from_physics'].mean()
```

#### Participant-Level Loading Pattern

```python
# Load participant summary (one row per participant)
df_part = pd.read_csv('data/human_v5/participant_summary.csv')

# Contains:
# - All scale scores (PDI, CAPS, SPQ with subscales)
# - Aggregated behavioral metrics (mean_error, mean_confidence, etc.)
# - Trial counts

# Example: Correlate PDI with average error
correlation = df_part[['pdi_grand_total', 'mean_abs_error']].corr()
```

### Data Extraction Pipeline

**Single script** extracts and integrates all scale data:

```bash
python scripts/data_pipeline/01.3_extract_and_integrate_scales.py
```

This script:
1. Extracts complete scale data WITH subscales from raw Prolific CSVs
2. Calculates all summary scores
3. Integrates into `human_data_cleaned.csv` (trial-level)
4. Creates `participant_summary.csv` (participant-level)

**No separate scale files created!** Everything is integrated.

---

## Important Notes

1. **v5 Limitation:** Only binary yes/no responses were collected for PDI and CAPS
   - Cannot calculate distress/conviction/preoccupation subscales
   - Cannot calculate grand total scores
   - This is a DESIGN DECISION, not a data loss issue

2. **Comparison Across Versions:**
   - When comparing v2 to v5, only use yes/no scores for consistency
   - v2 CAPS subscales cannot be compared to v5 (not collected)

3. **v5 Data Files:**
   - Use `*_FULL.csv` files for complete data with subscales
   - Use `*_summary.csv` files for summary scores only
   - Old `pdi_scale.csv` and `caps_scale.csv` files are INCOMPLETE (yes/no only)

4. **Publication Data:**
   - Check `data/human_v5/publication_data.csv` for finalized scale scores
   - This file may have additional derived measures (e.g., combined psychometric PC1)

5. **Hallucinatory Quotient:**
   - Custom derived measure combining multiple behavioral metrics
   - See `scripts/analysis/04.5_hallucinatory_quotient_pca_clustering.py`
   - Stored in `figures/v5/hallucinatory_quotient/hallucinatory_quotient_scores.csv`

---

## Validation Checklist

When adding new analysis or modifying scale scoring:

- [ ] Verify which subscales are available in your dataset version
- [ ] Use consistent scoring method across all scripts
- [ ] Document any assumptions about missing subscales
- [ ] Check that yes/no score ranges are sensible (PDI: 0-21, CAPS: 0-32)
- [ ] Verify participant counts match across scale files
- [ ] Add version-specific notes to script docstrings

---

## References

Peters, E., Joseph, S., Day, S., & Garety, P. (2004). Measuring delusional ideation: The 21-item Peters et al. Delusions Inventory (PDI). *Schizophrenia Bulletin, 30*(4), 1005-1022.

Bell, V., Halligan, P. W., & Ellis, H. D. (2006). The Cardiff Anomalous Perceptions Scale (CAPS): A new validated measure of anomalous perceptual experience. *Schizophrenia Bulletin, 32*(2), 366-377.

---

**Last Updated:** 2025-01-13
**Author:** AM
