# Testing Patterns

**Analysis Date:** 2026-01-28

## Test Framework

**Runner:**
- No formal test runner (pytest, unittest) configured
- Tests run as standalone scripts using direct print-based assertions

**Assertion Library:**
- Manual assertions via conditional `if` statements
- Print statements report results
- No framework library used

**Run Commands:**
```bash
# Validation scripts (in scripts/validation/)
python scripts/validation/WIP_test_3sd_level_filtering.py
python scripts/validation/WIP_ddm_quick_test.py
python scripts/validation/WIP_hq_log_transform_test.py

# Data pipeline step-by-step
python scripts/data_pipeline/01_extract_raw_data.py
python scripts/data_pipeline/02_prepare_cleaned_data.py
python scripts/data_pipeline/03_apply_quality_filters.py

# Full analysis pipeline
python scripts/analysis/00_run_full_pipeline_v5.py

# Individual analysis modules
python scripts/analysis/02_subcondition_analysis.py --dry-run
python scripts/analysis/04.5_hallucinatory_quotient_pca_clustering.py
```

## Test File Organization

**Location:**
- Validation tests: `scripts/validation/` (experimental analyses, WIP scripts)
- Legacy tests: `docs/legacy/validation/` (archived validation scripts)
- Inline testing: Some scripts include `if __name__ == '__main__'` blocks with test code

**Naming:**
- Pattern: `WIP_{description}_{date}.py` in validation directory
- Examples: `WIP_test_3sd_level_filtering.py`, `WIP_ddm_quick_test.py`
- No standard test file suffix (not `_test.py` or `_spec.py`)

**Structure:**
```
scripts/validation/
├── WIP_test_3sd_level_filtering.py     # Filtering approach comparison
├── WIP_ddm_quick_test.py               # DDM model testing
├── WIP_hq_log_transform_test.py        # HQ transformation validation
└── WIP_egress_analysis_*.py            # Exploratory analyses
```

## Test Structure

**Suite Organization:**
Tests are not organized in suites. Each script is standalone and self-contained.

**Example from `WIP_test_3sd_level_filtering.py`:**
```python
# -*- coding: utf-8 -*-
"""
Test 3SD Level-Specific Filtering
=================================

Compares filtering approaches:
1. Current: 2.5 SD at subcondition level (pooled across all egress values)
2. Proposed: 3 SD at level-specific (within each egress value)

Author: AM
Date: 2025-12-30
"""

print("=" * 80)
print("3SD LEVEL-SPECIFIC FILTERING TEST")
print("=" * 80)

# Load data
df = pd.read_csv(DATA_PATH)

# Define test functions
def apply_subcondition_filter(df, threshold=2.5):
    """Filter by z-score across entire subcondition."""
    ...

def apply_level_filter(df, threshold=3.0):
    """Filter by z-score within each egress level separately."""
    ...

# Run comparisons
df_subcond_25, excl_subcond_25 = apply_subcondition_filter(df_egress, threshold=2.5)
print(f"Method 1: {excl_subcond_25} excluded, {len(df_subcond_25)} remaining")
```

**Patterns:**
- **Setup:** Load data at script start
- **Execution:** Define functions and call them sequentially
- **Assertion:** Print results and visual inspection
- **No teardown:** Files not cleaned up; scripts are read-only

## Mocking

**Framework:** No mocking framework used (not unittest.mock or pytest-mock)

**Patterns:**
- Conditional data loading: Check if file exists, load alternative or return None
- Dry-run mode: `--dry-run` CLI flag skips actual file writes, only prints preview

**Example from `02_subcondition_analysis.py` (dry-run pattern):**
```python
def run_boxplots(data, dry_run=False):
    print("\n" + "=" * 80)
    print("BOXPLOTS BY SUBCONDITION")
    print("=" * 80)

    if dry_run:
        print("[DRY RUN] Would generate boxplots for:")
        for subcond in SUBCONDITIONS:
            for metric in METRIC_NAMES:
                print(f"  - {subcond}/{metric}/ (4 scale plots)")
        print("(not actually generating files)")
        return

    # Real execution
    for subcond in SUBCONDITIONS:
        for metric in METRIC_NAMES:
            try:
                # Generate plot
                print(f"  [OK] {metric_name}/{scale_info['prefix']}.png")
            except Exception as e:
                print(f"  [ERROR] {metric_name}/{scale_info['prefix']}: {e}")
```

**What to Mock (if formal testing added):**
- File I/O: Paths to data files
- External computations: Slow sklearn operations (PCA, KMeans)
- Configuration: AnalysisConfig instances with test values

**What NOT to Mock:**
- Data loading: Real CSV reading to verify format
- DataFrame operations: Core analysis logic depends on actual data shape
- Statistical computations: Must validate on real data

## Fixtures and Factories

**Test Data:**
No dedicated test fixtures. Real data used directly.

**Data validation approach from `04.5_hallucinatory_quotient_pca_clustering.py`:**
```python
# Verify subscale values are correct (not all zeros)
for col in available_pdi + available_caps:
    nonzero = (df_participant[col] > 0).sum()
    if nonzero == 0:
        print(f"  WARNING: {col} has all zeros - subscales may not be extracted correctly")
```

**Location:**
- No fixtures directory
- Test data embedded in scripts or loaded from actual data files
- Sample data statistics documented in docstrings

## Coverage

**Requirements:** No coverage tool enforced

**View Coverage:**
Not applicable - no coverage tracking in place

## Test Types

**Unit Tests:**
- Scope: Individual functions in utils (`analysis_utils.py`, `statistical_tests.py`)
- Approach: Manual testing via `if __name__ == '__main__'` blocks
- Example from `analysis_config.py`:
  ```python
  if __name__ == '__main__':
      print("=" * 80)
      print("V4 ANALYSIS CONFIGURATION TEST")
      print("=" * 80)

      config = AnalysisConfigV4()
      print("File Paths:")
      print(f"  Task config: {config.TASK_CONFIG_FILE}")

      print("Loading task configuration...")
      task_config = config.load_task_config()
  ```

**Integration Tests:**
- Scope: Full pipeline stage-by-stage
- Approach: Run data pipeline scripts sequentially, verify outputs exist
- Example stages:
  1. `01_extract_raw_data.py` → produces `human_data_raw.csv`
  2. `02_prepare_cleaned_data.py` → produces `human_data_cleaned.csv`
  3. `03_apply_quality_filters.py` → produces filtered data with logs
- Verification: Check file existence and row counts between stages

**E2E Tests:**
- Framework: Not automated; manual pipeline run
- Script: `00_run_full_pipeline_v5.py` orchestrates complete analysis
- Verification: Check all output directories populated with correct number of figures
- Duration: ~30+ minutes for full pipeline (DDM analysis is slow)

## Common Patterns

**Data validation pattern (from `01_extract_raw_data.py`):**
```python
# Check for required columns
behavioral_cols = [
    'participant', 'date', 'frameRate',
    'PhysicsBlock.thisTrialN', 'PhysicsBlock.thisN',
    ...
]

for csv_file in csv_files:
    try:
        df = pd.read_csv(csv_file)

        # Check for valid physics trials
        if 'PhysicsBlock.thisTrialN' not in df.columns:
            continue

        # Filter to physics block trials
        df_physics = df[df['PhysicsBlock.thisTrialN'].notna()].copy()

        if len(df_physics) == 0:
            continue

    except Exception as e:
        if verbose:
            print(f"Error processing {csv_file.name}: {e}")
```

**Conditional testing pattern (from `04.5_hallucinatory_quotient_pca_clustering.py`):**
```python
def load_subscales_from_cleaned_data():
    """Load pre-computed subscales from human_data_cleaned.csv."""
    if not cleaned_path.exists():
        print(f"  ERROR: {cleaned_path} not found")
        return None

    df = pd.read_csv(cleaned_path)

    # Verify subscale values
    for col in available_pdi + available_caps:
        nonzero = (df_participant[col] > 0).sum()
        if nonzero == 0:
            print(f"  WARNING: {col} has all zeros")

    return df_participant
```

**Filtering comparison test (from `WIP_test_3sd_level_filtering.py`):**
```python
def apply_subcondition_filter(df, threshold=2.5):
    """Filter by z-score across entire subcondition (pooled egress levels)."""
    df_out = df.copy()
    mean_val = df_out['error_raw_directional'].mean()
    std_val = df_out['error_raw_directional'].std()
    df_out['zscore'] = (df_out['error_raw_directional'] - mean_val) / std_val

    mask = df_out['zscore'].abs() <= threshold
    excluded = (~mask).sum()
    return df_out[mask].copy(), excluded

# Compare methods
df_subcond_25, excl_subcond_25 = apply_subcondition_filter(df_egress, threshold=2.5)
print(f"Subcondition 2.5 SD (current): {excl_subcond_25} excluded, {len(df_subcond_25)} remaining")

df_level_30, excl_level_30, _ = apply_level_filter(df_egress, threshold=3.0)
print(f"Level-specific 3.0 SD (proposed): {excl_level_30} excluded, {len(df_level_30)} remaining")
```

## Known Testing Gaps

**Not tested:**
- Visualization correctness (plots generated but not validated)
- Statistical output accuracy (relies on scipy/statsmodels correctness)
- End-to-end pipeline reproducibility (depends on data immutability)
- Memory efficiency at scale (no profiling done)

**Manual verification required:**
- Figure appearance (inspect PNG output visually)
- Data summary statistics match expectations
- CSV outputs match manual calculations
- Pipeline completion within expected time (~30-40 minutes)

## Testing Recommendations

If adding formal testing framework:

1. **Use pytest** for test discovery and assertion clarity
2. **Add fixtures** for:
   - Sample DataFrames with known structure
   - Configuration objects with test values
   - Mock data paths pointing to test CSVs
3. **Test data** should live in `tests/fixtures/` with small sample datasets
4. **Test organization:**
   - `tests/test_data_pipeline.py` - Data loading and cleaning
   - `tests/test_analysis_utils.py` - Utility functions
   - `tests/test_analysis_scripts.py` - Full module integration
   - `tests/test_statistical_functions.py` - Stats computation
5. **Skip markers** for slow tests: `@pytest.mark.slow` for DDM analysis
6. **Parametrized tests** for multiple condition combinations
7. **Coverage goal:** Aim for 70%+ coverage of utils; lower for scripts (visualization is hard to test)

---

*Testing analysis: 2026-01-28*
