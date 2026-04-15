# Codebase Concerns

**Analysis Date:** 2026-01-28

## Tech Debt

### Bare Exception Handlers
- **Files**: 32+ occurrences across `scripts/analysis/`, `scripts/data_pipeline/`
- **Issue**: Bare `except:` clauses without exception type specification catch all exceptions (KeyboardInterrupt, SystemExit, etc.), masking real errors
- **Examples**:
  - `scripts/analysis/01.7_plot_hq_visualizations.py` - bare except in radar plot generation
  - `scripts/analysis/02.2_extract_mouse_trajectories.py` - multiple bare excepts
  - `scripts/analysis/02.5_analyze_decision_style.py` - catches all exceptions
- **Impact**: Makes debugging difficult; unhandled keyboard interrupts can leave data corrupted
- **Fix approach**: Replace all `except:` with `except Exception as e:` and log the error; handle specific exceptions appropriately

### Deprecated/Marked-For-Deletion Code
- **Files**: `scripts/data_pipeline/11_add_corrected_error_metrics.py` (line 13)
- **Issue**: Column comment indicates `C_catch_x` and `D_catch_x` need fixing or removal ("supposed to be b/d not c/d")
- **Impact**: Old columns exist alongside new ones; risk of using wrong endpoint data
- **Fix approach**: Complete migration to correct endpoint naming scheme; remove deprecated columns from pipeline

### Deprecated Error Metrics Still in Use
- **Files**: `scripts/data_pipeline/11_add_corrected_error_metrics.py` (lines 6-7, 222-226)
- **Issue**: Old `error_from_physics` and `abs_error_from_physics` kept for backward compatibility but marked DEPRECATED
- **Impact**: Risk of accidentally using wrong metrics; clutters analysis namespace
- **Fix approach**: Migrate all analysis to `error_raw_directional` variants; remove deprecated columns in next major version

### Version Config Mismatch
- **Files**:
  - `scripts/utils/analysis_config.py` (v5 configuration)
  - `scripts/utils/analysis_config_v4.py` (v4 configuration)
- **Issue**: Two config files for different versions; easy to import wrong one
- **Impact**: Analyses may silently use wrong configuration; v4 paths vs v5 paths confusion
- **Fix approach**: Implement version detection; consolidate into single config with version parameter

### Magic Numbers and Hardcoded Values
- **Files**: `scripts/analysis/`, `scripts/utils/analysis_config.py`
- **Issue**: Color codes (#4292c6, #ef3b2c, #fd8d3c), thresholds (2.5 SD, 3.0 SD), frame rate (30 Hz) scattered throughout
- **Impact**: Inconsistent if values change; difficult to maintain
- **Fix approach**: Centralize all constants in `analysis_config.py` with clear documentation

---

## Known Bugs

### Physics Endpoint Mapping Bug
- **File**: `scripts/data_pipeline/02.1_compute_metrics.py`, `scripts/analysis/02_scale_regressions.py`
- **Symptoms**: Confusion between catch-triggered endpoints vs pre-collision occlusion endpoints
- **Issue**: Legacy code computed error metrics with unknown endpoints; corrected version uses catch-triggered endpoints but old columns still exist
- **Trigger**: Using deprecated `error_from_physics` instead of `error_raw_directional`
- **Workaround**: Always use `error_raw_directional` variants; check CLAUDE.md "Critical Data Notes"
- **Status**: Documented in CLAUDE.md but not fully cleaned from codebase

### Column Name Case Sensitivity
- **File**: `scripts/analysis/04.5_hallucinatory_quotient_pca_clustering.py` (lines 95-100)
- **Issue**: CAPS subscale column named `CAPS_Intensity` NOT `CAPS_Intrusiveness` (CRITICAL per CLAUDE.md)
- **Trigger**: Any analysis looking for CAPS_Intrusiveness will fail silently or break
- **Impact**: Historical code may reference wrong column name
- **Fix approach**: Grep codebase for `CAPS_Intrusiveness`; update any occurrences

### Subcondition Filtering Antipattern
- **Files**: Multiple analysis scripts
- **Issue**: Some code filters by `df['overlap'] != 0` instead of `df['subcondition'] == 'overlap'`
- **Problem**: Baseline values are non-zero (overlap=1.0, mass=1.0, size=1.0); incorrect filtering includes baseline trials from other conditions
- **Example**: `df[df['overlap'] != 0]` includes overlap=1.0 trials from mass+size condition
- **Impact**: Contaminated condition comparisons; false positive findings
- **Status**: Documented in CLAUDE.md but not systematically fixed

---

## Data Quality Issues

### Participant Sample Size Volatility
- **Issue**: Sample sizes vary depending on which quality filters are applied
  - Raw: 121 participants, 9,077 trials
  - After HQ filtering: 111 participants, 8,547 trials (~1% loss)
  - After level-specific error filtering: Unknown final count
- **Files**: `scripts/data_pipeline/03_apply_quality_filters.py`
- **Impact**: Different analyses may use different sample sizes without clear tracking
- **Fix approach**: Document exact filter sequence and resulting N per analysis

### Framerate Quality Filter Rationale Undocumented
- **File**: `scripts/data_pipeline/03_apply_quality_filters.py` (threshold: ≤30 Hz)
- **Issue**: Excludes ~5 participants with choppy animations, but justification not obvious without reading CLAUDE.md
- **Impact**: New analysts may not understand why specific participants excluded
- **Fix approach**: Add detailed comment in quality filter script explaining 30 Hz threshold

### RT Outlier Filtering May Remove Valid Trials
- **File**: `scripts/data_pipeline/03_apply_quality_filters.py`
- **Issue**: Uses 3.0 SD threshold for reaction_time at level-specific granularity
- **Risk**: May flag valid slow-motion trials (egress_slow) as outliers
- **Impact**: ~1% trial loss documented, but distribution by condition unclear
- **Fix approach**: Stratify RT filtering by condition type (normal vs slow); document per-condition impact

---

## Performance Bottlenecks

### Drift Diffusion Model Analysis Runtime
- **File**: `scripts/analysis/09_pyddm_analysis.py`
- **Problem**: Long runtime (~30+ minutes) excludes it from automated pipeline
- **Impact**: Not part of `00_run_full_pipeline_v5.py`; requires manual execution
- **Scaling**: PyDDM implementation unclear; may not scale well with larger datasets
- **Fix approach**: Profile code; consider vectorization or C extension for speed-critical sections

### Scale Regression Analysis Data Sufficiency
- **File**: `scripts/analysis/02_scale_regressions.py` (lines 25-26, 49-69)
- **Problem**: Some condition/scale combinations have insufficient data for meaningful regression (n < 3 per cell)
- **Impact**: Excluded from automated pipeline; requires manual review before running
- **Workaround**: `safe_linregress()` wrapper handles insufficient data gracefully but skips silently
- **Fix approach**: Pre-compute data sufficiency checks; warn when combinations have low power

### Mouse Trajectory Analysis File I/O
- **Files**: `scripts/analysis/02.2_extract_mouse_trajectories.py`, `scripts/analysis/08d_mouse_trajectory_pipeline.py`
- **Issue**: Iterates over 121 participants × 75+ trials; potential for slow disk I/O
- **Impact**: Pipeline stage timing unpredictable
- **Fix approach**: Batch load trajectories; use HDF5 or parquet for faster I/O than CSV

---

## Fragile Areas

### HQ Score Computation Pipeline Chain
- **Files**:
  - `scripts/analysis/04.5_hallucinatory_quotient_pca_clustering.py` → outputs `hallucinatory_quotient_scores.csv`
  - `scripts/analysis/01.7_plot_hq_visualizations.py` → consumes from file
  - `scripts/analysis/02_subcondition_boxplots.py` → requires HQ merge
- **Why fragile**: Strict ordering required in pipeline (Stage 01); if 04.5 doesn't run or fails, downstream visualizations use stale HQ scores
- **Safe modification**: Always run `04.5` before `01.7` and `02_subcondition_*`; add validation to detect missing HQ columns
- **Test coverage**: No integration test verifying HQ scores updated consistently

### Subscale Column Name Convention
- **Files**: 12+ analysis scripts reference subscale columns
- **Why fragile**: Column names must match exactly (case-sensitive): `PDI_Distress`, not `PDI_distress` or `pdi_distress`
- **Safe modification**: Create `get_subscale_columns()` helper that returns authoritative list; use in all analyses
- **Test coverage**: No test verifying column names present before use

### Endpoint Reference Line Computation
- **File**: `scripts/utils/analysis_utils.py` - `add_endpoint_reference_lines()` and `compute_endpoint_position_for_metric()`
- **Why fragile**: Depends on `get_endpoint_separation_lookup()` reading batch_data.npy correctly
- **Issue**: For egress, only includes PURE egress paths (mass=1, size=1, temporal=0, overlap=1); easy to forget this constraint
- **Safe modification**: Add assertion checking path filters; document in detail
- **Test coverage**: No unit tests for endpoint computation

---

## Test Coverage Gaps

### Data Pipeline Validation
- **What's not tested**:
  - Output columns exist and are correct type after each stage
  - Sample sizes as expected after filtering
  - No NaN leakage into critical columns
- **Files affected**: `scripts/data_pipeline/0*.py`
- **Risk**: Silent data corruption propagates through entire pipeline
- **Priority**: High - affects all downstream analyses

### Analysis Script Reproducibility
- **What's not tested**:
  - Same input data → same figures (bit-for-bit reproducibility)
  - Figures have correct titles, axes, legends
  - Statistical values match between CSV and figure annotations
- **Files affected**: `scripts/analysis/` (all visualization scripts)
- **Risk**: Published figures may have subtle errors or inconsistencies
- **Priority**: High - affects published outputs

### Error Metric Computation Correctness
- **What's not tested**:
  - `error_raw_directional` formula correctness
  - Endpoint reference lines at correct positions
  - Z-scoring applied consistently across conditions
- **Files affected**: `scripts/data_pipeline/11_add_corrected_error_metrics.py`, `scripts/utils/analysis_utils.py`
- **Risk**: Core metrics wrong, all findings invalid
- **Priority**: Critical

### HQ Grouping Consistency
- **What's not tested**:
  - Median split vs k-means clustering agreement
  - HQ grouping merge completeness (no participants dropped)
  - z-scoring of HQ_composite consistent before plotting
- **Files affected**: `scripts/utils/analysis_utils.py` - `create_hq_group_column()`
- **Risk**: Figures show incorrect HQ grouping; comparisons invalid
- **Priority**: High

### Mouse Trajectory Data Quality
- **What's not tested**:
  - Trajectory extraction completeness (all trials extracted)
  - X/Y coordinate systems match experiment geometry
  - Time synchronization with behavioral event logs
- **Files affected**: `scripts/analysis/02.2_extract_mouse_trajectories.py`, `scripts/data_pipeline/02.3_compute_mouse_metrics.py`
- **Risk**: Subtle coordinate system errors invalidate all trajectory analyses
- **Priority**: Medium

---

## Missing Critical Features

### Data Provenance Tracking
- **Problem**: No automated logging of which versions/revisions of data files were used
- **Blocks**: Reproducibility; hard to diagnose if analysis run with stale data
- **Recommended approach**:
  1. Record file hash (SHA256) of input data at start of each script
  2. Store in output CSV metadata
  3. Check hash at start of dependent scripts

### Automated Pipeline Validation
- **Problem**: `00_run_full_pipeline_v5.py` continues on error without clear flagging of failures
- **Blocks**: Knowing which stages succeeded vs failed without reading full console log
- **Recommended approach**:
  1. Generate summary report after each stage
  2. Halt on critical stage failures (Stage 01)
  3. Flag warnings for non-critical stages (e.g., manual-run scripts)

### Data Dictionary / Schema Definition
- **Problem**: No centralized, authoritative schema for `human_data_cleaned.csv` columns
- **Blocks**: New analysts unsure what each column means; risk of misuse
- **Recommended approach**:
  1. Create `DATA_SCHEMA.md` with all columns, types, ranges, sources
  2. Auto-validate against schema in data pipeline
  3. Use in documentation and code generation

### Condition Coverage Matrix
- **Problem**: No automated check that all condition combinations analyzed
- **Blocks**: Easy to miss analyzing an egress magnitude or HQ subgroup
- **Recommended approach**: Generate matrix of (condition × metric × grouping) showing which analyses exist

---

## Security Considerations

### Hardcoded Paths Windows-Specific
- **Risk**: Scripts use Path objects but some paths may have Windows-specific assumptions
- **Files**: `scripts/analysis/00_run_full_pipeline_v5.py` uses Python 3.12 style subprocess
- **Impact**: May fail on Linux/Mac (low risk for academic project)
- **Recommendation**: Test on non-Windows OS before major release

### No Input Validation on User Arguments
- **File**: `scripts/data_pipeline/03_apply_quality_filters.py` accepts `--threshold` argument
- **Risk**: Invalid values (negative, zero) not validated
- **Impact**: Silent failure or corrupted data
- **Recommendation**: Add argument validation; check thresholds > 0 and sensible

---

## Dependencies at Risk

### Deprecated PyDDM Library
- **Package**: `pyddm` (used in `09_pyddm_analysis.py`)
- **Risk**: Library may not be actively maintained; scikit-learn alternatives available
- **Impact**: May break on Python version updates
- **Migration path**: Consider switching to `scikit-learn` or `hddm` for drift diffusion models

### Heavy SciPy Dependency on Stats Module
- **Files**: `scripts/utils/statistical_tests.py` (1312 lines)
- **Risk**: Custom wrapper around scipy.stats; if scipy API changes, breaks
- **Impact**: Many analyses depend on this utility
- **Mitigation**: Add comprehensive tests for statistical_tests.py functions

---

## Scaling Limits

### Current Data Capacity
- **Current**: 121 participants, 9,077 trials
- **Memory**: Entire CSV fits in memory (~200-300 MB)
- **Processing**: Full pipeline runs in ~60-90 minutes (including DDM)
- **Limit**: Approaches memory constraints above 1M trials
- **Scaling path**: Move to HDF5 or parquet for trial data; keep CSV for metadata

### Figure Generation Memory
- **Problem**: Some visualization scripts create 10+ matplotlib figures in memory
- **Impact**: Peak memory usage during stage 06 (subcondition analysis)
- **Scaling**: Add `plt.close()` calls; save and close figures incrementally

### Mouse Trajectory Storage
- **Current**: 121 participants × 75 trials × ~100 time samples = 907,500 position records
- **Files**: Stored as separate CSV or numpy arrays
- **Scaling**: Above 10M records, consider compressed storage or database

---

## Documentation Gaps

### CLAUDE.md Contains Critical Authoritative Information
- **Issue**: Critical business logic documented in CLAUDE.md instead of inline code comments
- **Examples**:
  - Subcondition filtering correct approach (lines 113-141)
  - Trial type classification rules (lines 88-110)
  - HQ grouping definitions (lines 145-178)
- **Impact**: Developers may not read CLAUDE.md; code violates documented requirements silently
- **Fix approach**: Replicate key sections as code comments; add assertions checking rules

### Pipeline Ordering Not Enforced
- **File**: `00_run_full_pipeline_v5.py` documents ordering but doesn't enforce it
- **Issue**: Could manually run stages out of order
- **Impact**: Downstream scripts fail with confusing "column not found" errors
- **Fix approach**: Add dependency graph; skip if dependency output not found

---

## Code Quality Issues

### Inconsistent Error Handling Patterns
- **Issue**: Mix of `except:`, `except Exception:`, `except SpecificError:`, and no try/except
- **Impact**: Unpredictable behavior on errors; hard to debug
- **Fix approach**: Establish error handling standard; document in CONVENTIONS.md

### Duplicate Code Across Analysis Scripts
- **Examples**:
  - Plotting setup code repeated in 10+ scripts
  - HQ grouping logic in both `analysis_utils.py` and individual scripts
  - Statistics computation duplicated in regression modules
- **Impact**: Bug fixes require changes in multiple places
- **Fix approach**: Extract shared code to utility modules; import consistently

### Missing Type Hints
- **Files**: Most analysis scripts lack type hints on function signatures
- **Impact**: Harder to catch bugs; poor IDE autocomplete support
- **Fix approach**: Add type hints to analysis_utils.py and statistical_tests.py; gradually migrate others

### No Logging Framework
- **Issue**: Most scripts use `print()` for diagnostics
- **Impact**: Hard to redirect logs; no severity levels; console spam
- **Fix approach**: Implement logging with `logging` module; configure per stage

---

## Archive and Cleanup Issues

### Large Archive Directories
- **Location**: `scripts/analysis/_archive/consolidated_2026-01-08/` (multiple archived versions)
- **Location**: `scripts/data_pipeline/_archive/` (old pipeline versions)
- **Location**: `figures/v5/_archive_2026-01-13/` (~230 MB, 619 files)
- **Impact**: Makes codebase harder to navigate; unclear which versions are safe to delete
- **Recommendation**: Document archive policy; consider moving to separate branch or removing old v2/v3/v4 archives

### Validation Script Proliferation
- **Count**: 31+ WIP_* scripts in `scripts/validation/`
- **Issue**: Unclear which are actively used vs abandoned prototypes
- **Impact**: Maintenance burden; confusion about official analyses
- **Fix approach**: Archive completed/merged WIP scripts; document purpose of remaining ones

---

## Summary of Priorities

**Critical (Fix before next analysis):**
1. Bare exception handlers → specify exception types
2. Test error metric computation (error_raw_directional correctness)
3. Test HQ grouping pipeline chain integrity
4. Verify no `CAPS_Intrusiveness` references exist (should be CAPS_Intensity)

**High (Fix before publication):**
1. Implement data pipeline validation (schema checking)
2. Migrate deprecated error metrics; remove from datasets
3. Test data provenance (input file verification)
4. Create data dictionary / schema documentation

**Medium (Technical debt cleanup):**
1. Consolidate configuration files (v4 vs v5)
2. Extract duplicate code to utilities
3. Implement proper logging framework
4. Add type hints to core modules

**Low (Refactoring/optimization):**
1. Profile and optimize drift diffusion analysis runtime
2. Switch to HDF5 for large datasets
3. Archive/remove old v2/v3 code

---

*Concerns audit: 2026-01-28*
