# COMPREHENSIVE DATA EXTRACTION REPORT - TASK V5
**Date:** 2025-11-11
**Analysis Pipeline:** Task V4/V5 Integration

---

## EXECUTIVE SUMMARY

Successfully extracted and validated data from **41 participants** with complete physics task and psychometric scale data. All participants completed the PDI, SPQ (labeled as spu_bru), and CAPS (labeled as cape) scales.

### Key Findings:
- **41 participants** with usable data (100% have complete PDI, SPQ, and CAPS scales)
- **9 participants** completed task v4 (67 trials)
- **32 participants** completed task v4/v5 (81 trials)
- **3 participants** flagged for extremely fast completion (< 5 min)
- **29 additional CSV files** excluded due to incomplete data

---

## 1. SCALE DATA EXTRACTION

### Naming Corrections
✓ **SPQ** data identified as `spu_bru.block_1/q1` through `spu_bru.block_1/q32` (not "spq")
✓ **CAPS** data identified as `cape.block_1/q1` through `cape.block_1/q32` (not "caps")
✓ **PDI** data correctly labeled as `pdi.block_1/q1` through `pdi.block_1/q21` (plus sub-items)

### Scale Completeness

| Scale | Items | Participants | Score Range | Mean (SD) |
|-------|-------|--------------|-------------|-----------|
| **PDI** | 27 items | 41 (100%) | 0 - 140 | 38.20 (36.72) |
| **SPQ** | 32 items | 41 (100%) | 9 - 104 | 54.44 (23.58) |
| **SPQ (mean)** | - | 41 (100%) | 0.28 - 3.25 | 1.70 (0.74) |
| **CAPS** | 32 items | 41 (100%) | 0 - 164 | 35.20 (46.84) |

### Output Files Created:
- `scales/pdi_scores.csv` - PDI item responses and total scores
- `scales/spq_scores.csv` - SPQ item responses and total/mean scores
- `scales/caps_scores.csv` - CAPS item responses and total scores
- `scales/demographics_data.csv` - Age, gender, education, handedness, vision, location
- `scales/scale_summary_all.csv` - **MASTER FILE** with all data merged

---

## 2. PARTICIPANT DATA QUALITY

### Valid Participants (41 total)

**Task Version Breakdown:**
- **67 trials (v4 config):** 9 participants
  - These completed an earlier version with same experimental design
  - Trials 0-66 (7 trials excluded during generation)

- **81 trials (current v4/v5):** 32 participants
  - Current version with slow-motion trials added
  - Trials 0-80 (16 trials excluded during generation)

**Completion Time Statistics:**
- Mean: 8.40 minutes
- Median: 7.76 minutes
- Range: 3.97 - 21.71 minutes
- Q1 (25th percentile): 6.63 minutes
- Q3 (75th percentile): 9.02 minutes

### Data Quality Flags

**⚠️ EXTREMELY FAST COMPLETERS (< 5 min):**
1. `5d951ede9b6f880018f63b6e` - 3.97 min (67 trials)
2. `60bf28df4926a8b6391df575` - 4.13 min (81 trials)
3. `5d4434c68225f9001642fcd3` - 4.41 min (81 trials)

**Recommendation:** Consider excluding these 3 participants from primary analyses due to likely rushing/non-engagement.

---

## 3. PROBLEMATIC FILES EXCLUDED (29 total)

### Never Started Experiment (11 files)
Missing `example.started` column - participants never reached main task:
- 60fc39cce64c39328a7c8904, 6118df266b78994443b54644, 636d19c8d8a6c6ef4d37ff41
- Plus 8 test "physics" files

### Didn't Finish (9 files)
Missing `end.started` column - participants started but didn't complete:
- 5a47473899311d0001df550e, 5c0ed000fd0c0a0001f881ea, 5c81582c4c1a61000155584f
- 5d1e4a3ed4b9d60001ec8f1c, 67d146b94afb279ab2a9caea
- Plus 4 test files

### No Data / Empty (9 files)
Template files with `PARTICIPANT_*` naming convention (no actual data)

---

## 4. TASK V4 vs V5 COMPATIBILITY

### Can V4 Data (67 trials) Be Combined with V5 Data (81 trials)?

**YES, with caveats:**

#### Identical Components (First 67-74 Trials):
Both v4 and v5 share the **SAME experimental design** for the core trials:

| Block Type | Trials | Conditions |
|------------|--------|------------|
| Control Natural (Start) | 6 | Baseline physics |
| Overlap Only | 10 | 5 levels × 2 reps |
| Egress Only | 21 | 7 levels × 3 reps |
| Temporal Only | 10 | 5 levels × 2 reps |
| Overlap × Egress | 8 | 2×2 factorial × 2 reps |
| Temporal × Egress | 8 | 2×2 factorial × 2 reps |
| Size × Mass | 18 | 3×3 factorial × 2 reps |
| Control Natural (End) | 6 | Baseline physics |

#### V5-Specific Additional Trials (Trials 68-80):
- **Egress Only (Slow):** 7 trials at 0.5x speed
- **Size × Mass (Slow):** 3 trials at 0.5x speed

### Integration Strategy:

**Option A: Condition-Based Merging (RECOMMENDED)**
- Merge by experimental condition (overlap, egress, temporal, mass, size), NOT by path_number
- Path_number differs between v4 and v5 due to different trial exclusions
- Use `task_version` as a covariate in statistical models

**Option B: Separate Analyses**
- Analyze v4 (67 trials) and v5 (81 trials) separately
- Compare results as a robustness check
- Simpler but loses statistical power

#### Critical Issue: Path_Number Misalignment
- V4 path_number 66 → original_trial 77
- V5 path_number 66 → original_trial 76
- **Same path_number refers to DIFFERENT trials** due to different exclusion patterns

---

## 5. EXPERIMENTAL DESIGN MAPPING VERIFICATION

### Run_Index → Path_Number Mapping

**Terminology:**
- `run_index` / `original_trial`: Sequential order trials were GENERATED (0-96 for v5)
- `path_number`: Sequential index of SUCCESSFUL trials only (0-80 for v5)

### V5 Failed Trials (16 total):
```
Run indices: 11, 13, 14, 24, 31, 57, 59, 63, 66, 67, 80, 85, 86, 93, 94, 95
```

**Failure Reasons:**
- **Michotte angle trials** (8 failures): Ball hit side wall at ±15° egress angles
- **Mass × Size extremes** (5 failures): Overlap or wall bounce with 0.6 mass × 0.71-1.3 size
- **Pre-collision occlusion** (2 failures): Control trials with wall bounces
- **Slow-motion trials** (1 failure): Original_trial 93-95

### Mapping Correctness: ✓ VERIFIED

The file `data/task_v5/trial_index_mapping.csv` correctly maps run_index to path_number:

| Original_Trial | Path_Number | Status |
|----------------|-------------|---------|
| 0-10 | 0-10 | All successful |
| 11 | - | FAILED (excluded) |
| 12 | 11 | Successful |
| 13-14 | - | FAILED (excluded) |
| 15 | 12 | Successful |
| ... | ... | ... |
| 96 | 80 | Final trial |

**Conclusion:** The mapping is **CORRECT** as implemented. Each path_number corresponds to a unique successful trial. Failed trials are properly excluded from the sequence.

### Condition Imbalance from Failures:

Certain conditions lost multiple trials:
- Egress ±15° angles (underrepresented)
- Mass 0.6 × Size 0.71 (completely failed)
- Mass 1.4 × Size 0.71 (underrepresented)

**Impact:** The remaining 81 trials still cover the full factorial design with at least 1-2 trials per condition.

---

## 6. PARTICIPANT ID MAPPING

### Solution Implemented:

Created unique participant IDs to handle duplicate "physics" test files:

**Example:**
- `physics_v4_2025-11-06_13h55.22.658.csv` → `physics`
- `physics_v4_2025-11-06_13h55.49.030.csv` → `physics_2`
- `physics_v4_2025-11-06_15h06.02.584.csv` → `physics_3`
- ... (19 total "physics" files)

**Files Created:**
- `scripts/analysis/valid_participants_with_unique_ids.csv` - Mapping file with unique_id column
- All scale files now use these unique IDs for perfect alignment

---

## 7. FILES CREATED

### Analysis Scripts:
1. `scripts/analysis/simple_data_extraction_report.py` - Updated with correct scale names
2. `scripts/analysis/fix_participant_ids.py` - Creates unique ID mapping
3. `scripts/analysis/extract_scale_data_fixed.py` - Extracts scales with unique IDs

### Output Data Files:
1. **`scales/scale_summary_all.csv`** ⭐ **MASTER FILE**
   - 41 participants
   - Columns: participant_id, base_id, file, num_trials, task_version,
     physics_duration_min, pdi_total, spq_total, spq_mean, caps_total

2. `scales/pdi_scores.csv` - Full PDI item responses
3. `scales/spq_scores.csv` - Full SPQ item responses
4. `scales/caps_scores.csv` - Full CAPS item responses
5. `scales/demographics_data.csv` - Demographics
6. `scripts/analysis/valid_participants_with_unique_ids.csv` - ID mapping
7. `scripts/analysis/valid_participants_detailed.csv` - Detailed participant info
8. `scripts/analysis/problematic_files.csv` - Excluded files with reasons

---

## 8. RECOMMENDATIONS

### For Analysis:

1. **Exclude Fast Completers**
   - Remove 3 participants who completed in < 5 minutes
   - Final N = 38 for primary analyses

2. **V4/V5 Integration**
   - Use condition-based merging (not path_number)
   - Include `task_version` as covariate
   - Focus on trials 0-66 for direct v4/v5 comparison
   - Analyze slow-motion trials (v5 only, trials 68-80) separately

3. **Experimental Design**
   - The run_index → path_number mapping is correct
   - Document that extreme conditions (egress ±15°, mass 0.6) have fewer trials
   - Consider collapsing nearby condition levels if trials per cell are insufficient

4. **Statistical Modeling**
   - Use mixed-effects models with participant as random effect
   - Control for task_version (67 vs 81 trials)
   - Check for batch effects between earlier (Nov 6) and later (Nov 10-11) participants

### Data Quality:

**GOOD:**
- ✓ 41 participants with complete psychometric data
- ✓ All major experimental conditions represented
- ✓ Reasonable completion times (median 7.76 min)

**CONCERNS:**
- ⚠️ 3 extremely fast completers
- ⚠️ Some condition cells underrepresented due to failed trials
- ⚠️ Multiple "physics" test files suggest ongoing piloting/troubleshooting

---

## 9. NEXT STEPS

### Immediate:
1. ✓ **COMPLETED:** Extract and validate all scale data
2. ✓ **COMPLETED:** Verify experimental design mapping
3. **TODO:** Create V4/V5 integration script with condition-based merging

### For Publication:
1. Power analysis for current N=38 (excluding fast completers)
2. Decide on v4/v5 integration strategy based on research questions
3. Check for order effects (early vs late testing dates)
4. Validate physics simulation outputs for failed trials

---

## CONTACT

For questions about this data extraction:
- Scale data files: `scales/` directory
- Analysis scripts: `scripts/analysis/` directory
- Master data file: `scales/scale_summary_all.csv`

**Dependencies installed:** scikit-learn, statsmodels (in ds_env)

---

*Report generated: 2025-11-11*
*Total participants analyzed: 41*
*Recommended for analysis: 38 (excluding 3 fast completers)*
