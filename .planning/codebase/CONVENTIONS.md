# Coding Conventions

**Analysis Date:** 2026-01-28

## Naming Patterns

**Files:**
- **Analysis scripts:** Numbered with phase prefix: `02_subcondition_analysis.py`, `05_comprehensive_statistics_annotated.py`
  - Format: `{stage}_{description}.py` where stage is numeric (01-14+)
  - Multi-step analyses use decimal notation: `02.7_plot_mouse_metrics.py`, `04.5_hallucinatory_quotient_pca_clustering.py`
- **Validation scripts:** `WIP_{description}_{date}.py` (e.g., `WIP_test_3sd_level_filtering.py`)
  - Work-in-progress scripts stored in `scripts/validation/`
- **Utils/Config:** Descriptive names: `analysis_config.py`, `analysis_utils.py`, `statistical_tests.py`
- **Data files:** Snake_case with clear purpose: `human_data_cleaned.csv`, `hallucinatory_quotient_scores.csv`

**Functions:**
- **snake_case** throughout codebase
- Descriptive: `add_endpoint_reference_lines()`, `compute_spq_subscales()`, `apply_subcondition_filter()`
- Private functions prefixed with underscore: `_compute_derived_columns()`, `_add_endpoint_positions()`
- Verb-first for action functions: `load_scale_data()`, `extract_behavioral_data()`, `compute_pdi_subscales()`

**Variables:**
- **snake_case** for all variables
- Meaningful names: `high_hq`, `low_hq`, `df_egress`, `excluded_total`
- Boolean flags as questions: `is_deviating`, `is_prolific_id()`, `include_test_participants`
- Column references quoted with backticks in comments: `` `HQ_composite`, `CAPS_Intensity` ``
- Configuration constants: `UPPERCASE_WITH_UNDERSCORES`
  - Examples: `HQ_COLORS`, `SUBCONDITIONS`, `V5_DATA_DIR`, `BATCH_FILE`

**Types and Classes:**
- **PascalCase** for classes: `AnalysisConfigV4`, `SubconditionData`
- Configuration classes inherit from no base (or explicit inheritance if needed)
- Singleton pattern used: `config = AnalysisConfigV4()` exported module-level

**Directory structure:**
- `scripts/analysis/` - Analysis scripts (numbered pipeline)
- `scripts/data_pipeline/` - Data processing and quality control
- `scripts/utils/` - Shared utilities and configurations
- `scripts/validation/` - Experimental/validation scripts
- `figures/v5/` - Output figures organized by analysis type
- `data/human_v5/` - Main data and outputs
- `data/hallucinatory_quotient_scores.csv` - HQ clustering output (authoritative source)

## Code Style

**Formatting:**
- No formal linter enforced (no `.pylintrc`, `.flake8`, or `pyproject.toml` detected)
- **UTF-8 encoding** explicit: `# -*- coding: utf-8 -*-` at file start (when present)
- **Line length:** Appears to follow ~80-100 character soft limit based on docstrings
- **Indentation:** 4 spaces (Python standard)

**Linting:**
- **No automated linting** detected in repository
- Code follows PEP 8 conventions implicitly through author discipline

**Module docstrings:**
- Comprehensive docstrings at top of every script
- Format: Triple-quoted multiline string with descriptive header
- Include sections: Purpose, Approach/Steps, Outputs, Usage, Author, Date
- Example from `02_subcondition_analysis.py`:

```python
"""
Subcondition Analysis - Consolidated Pipeline
==============================================

Consolidated script for generating all subcondition-based analyses:
1. Boxplots: HQ-grouped boxplots at each manipulation level
2. Regressions: Scale vs metric continuous regressions
...

Author: AM
Created: 2026-01-08
"""
```

## Import Organization

**Order:**
1. Future imports (if any)
2. Standard library (pathlib, datetime, sys, json, ast, etc.)
3. Third-party libraries (pandas, numpy, matplotlib, scipy, sklearn, etc.)
4. Local imports (from project scripts/utils)
5. Matplotlib backend selection (matplotlib.use('Agg') for batch scripts)

**Path aliases:**
- `PROJECT_ROOT = Path(__file__).parent.parent.parent` - Standard project root definition
- `sys.path.insert(0, str(PROJECT_ROOT))` - Add project to path
- `sys.path.insert(0, str(PROJECT_ROOT / 'scripts' / 'utils'))` - Add utils to path for local imports

**Example from `02_subcondition_analysis.py`:**
```python
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import argparse
import gc
import warnings
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings('ignore', category=FutureWarning)

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts' / 'utils'))
```

**Local imports:**
- Relative imports avoided; use absolute imports with PROJECT_ROOT
- Conditional imports rare but used for optional dependencies

## Error Handling

**Patterns:**
- **Try-except blocks** used at file I/O level and external data processing
- Error messages printed to stdout with context
- Validation checks before processing (e.g., `if not cls.TASK_CONFIG_FILE.exists()`)
- Path existence checks: `if path.exists()` before `open()` or `pd.read_csv()`

**Example from `04.5_hallucinatory_quotient_pca_clustering.py`:**
```python
def load_subscales_from_cleaned_data():
    """Load pre-computed subscales from human_data_cleaned.csv."""
    V5_DATA_DIR = PROJECT_ROOT / 'data' / 'human_v5'
    cleaned_path = V5_DATA_DIR / 'human_data_cleaned.csv'

    if not cleaned_path.exists():
        print(f"  ERROR: {cleaned_path} not found")
        return None

    try:
        df = pd.read_csv(cleaned_path)
    except Exception as e:
        if verbose:
            print(f"Error processing {csv_file.name}: {e}")
```

**Data validation:**
- Check for required columns before operations: `if metric not in subset.columns: continue`
- Minimum sample size checks: `if len(subset) < 10: print(f"Skipping (insufficient data: n={len(subset)})")`
- Non-zero assertions for critical fields: `if nonzero == 0: print(f"WARNING: {col} has all zeros")`

## Logging

**Framework:** `print()` statements only - no `logging` module used

**Patterns:**
- Progress markers with separator lines: `print("=" * 80)`
- Section headers: `print("LOADING DATA")`, `print("STATISTICAL ANALYSIS")`
- Status updates: `print(f"Loaded {len(df)} trials from {df['participant'].nunique()} participants")`
- Error prefixes: `print(f"  ERROR: {message}")`, `print(f"  WARNING: {message}")`
- Hierarchical indentation with `  ` (2 spaces) for sub-messages

**Example from `02_subcondition_analysis.py`:**
```python
print("=" * 80)
print("LOADING DATA")
print("=" * 80)
print(f"Loaded {len(self.df)} trials from {self.df['participant'].nunique()} participants")
```

## Comments

**When to Comment:**
- Configuration sections: `# ==================== FILE PATHS ====================`
- Complex logic requiring explanation
- Non-obvious data transformations
- References to external documentation

**Style:**
- Inline comments after code: `df['HQ_group'] = ...  # z-score HQ composite`
- Section separators use consistent marker: `# ==================== SECTION NAME ====================`
- Minimal comments for self-documenting code (function names are descriptive)

**Documentation comments:**
- No TODOs in production code; use `WIP_` prefix scripts in validation directory
- Historical notes in docstrings: "Consolidated from: 01.1_*.py, 01.2_*.py"

## JSDoc/TSDoc

**Not used.** Python uses docstrings instead:

**Docstring format:**
- Triple quotes (multiline): `"""...description..."""`
- One-liner functions: Single line in triple quotes
- Parameters documented in "Parameters:" section with type and description
- Returns documented in "Returns:" section with type and description

**Example from `01_extract_raw_data.py`:**
```python
def is_prolific_id(participant_id: str) -> bool:
    """
    Check if participant ID looks like a Prolific ID (24-char hex string).

    Excludes test participants with prefixes like 'physics', 'PARTICIPANT', 'Essam', etc.
    """

def extract_behavioral_data(raw_data_dir: Path, include_test_participants: bool = False,
                            verbose: bool = True) -> pd.DataFrame:
    """
    Extract behavioral data from all valid participant CSV files.

    Parameters:
    -----------
    raw_data_dir : Path
        Directory containing raw participant CSV files
    include_test_participants : bool
        If True, include all participants. If False (default), only Prolific IDs.
    verbose : bool
        Print progress messages

    Returns:
    --------
    pd.DataFrame : Combined behavioral data from all participants
    """
```

## Function Design

**Size:** Functions range 50-300 lines depending on purpose
- Data loading functions: 50-150 lines
- Analysis/computation functions: 20-80 lines
- Plotting functions: 100-300 lines (matplotlib complex)

**Parameters:**
- Type hints used: `def func(df: pd.DataFrame, threshold: float = 2.5) -> bool:`
- Optional parameters have defaults: `verbose: bool = True`
- Required parameters first, optional parameters after
- Large parameter sets documented in docstring "Parameters:" section

**Return Values:**
- Explicit return types: `-> pd.DataFrame`, `-> Dict[str, float]`, `-> None`
- Multiple returns as tuple: `return df_out, excluded_total, excluded_by_level`
- None returned implicitly or explicitly when no return needed

## Module Design

**Exports:**
- Configuration class instantiated at module level: `config = AnalysisConfigV4()`
- Convenience function wrapper: `AnalysisConfig = AnalysisConfigV4` (backwards compatibility)
- Helper function exported: `get_config() -> AnalysisConfigV4`

**Barrel Files:**
- `scripts/utils/__init__.py` exists but minimal exports
- Direct imports preferred: `from analysis_utils import add_endpoint_reference_lines`

**File organization:**
- One main class per file for configuration (`analysis_config.py` contains `AnalysisConfigV4`)
- Utility functions grouped by purpose in `analysis_utils.py`
- Test/validation functions self-contained in script

**Example `scripts/utils/__init__.py`:**
Mostly empty; imports happen explicitly in scripts.

## Data Processing Conventions

**DataFrame operations:**
- Explicit copy when modifying: `df_out = df.copy()`
- Clear column access: ``df['HQ_composite']`` or ``df[['col1', 'col2']]``
- Conditions use boolean masks: `df[df['column'] > threshold]`
- String filters on categorical: `df[df['subcondition'] == 'egress']`

**Column naming (CRITICAL for HQ analysis):**
- **AUTHORITATIVE** subscale columns (UPPERCASE): `PDI_Distress`, `CAPS_Intensity`, `SPQ_Paranoid`
- **NOT** `CAPS_Intrusiveness` (use `CAPS_Intensity` instead)
- Composite scores: `HQ_composite` (z-scored in some contexts)
- Grouping columns: `HQ_group` ('Low HQ', 'High HQ'), `caps_group`, `pdi_group`, `spq_group`

**Data quality:**
- Filtering done explicitly with comments on thresholds
- Exclusion counts tracked and reported
- Missing values checked: `df[col].dropna()` when necessary

## Configuration Management

**AnalysisConfig class pattern (`analysis_config.py`):**
- Single configuration class with all constants as class variables
- Path configuration at top (PROJECT_ROOT calculated automatically)
- Metric configurations as nested dictionaries
- Color palettes and preset configurations as constants
- Helper methods for dynamic access: `get_figure_preset()`, `get_violation_color()`

**Environment-specific config:**
- Hard-coded paths used (Windows and Unix paths both present)
- Example: `DEFAULT_RAW_DATA_DIR = Path(r'C:\Users\aman0087\Documents\Github\physics_v4\data')`
- Environment variables NOT used for critical paths

**Configuration loading:**
- JSON task config loaded if available: `load_task_config()`
- Fallback defaults provided if files missing
- Paths verified at initialization: `ensure_directories()`

## Plotting Conventions

**Figure setup:**
- Consistent font sizes from config presets: `font_size_title=24`, `font_size_label=20`
- DPI set to 300 for publication: `dpi = 300`
- Format: PNG exclusively
- Matplotlib backend: `matplotlib.use('Agg')` for batch scripts

**Color coding (CRITICAL for HQ grouping):**
- **Low HQ:** `'#4292c6'` (Blue) - consistent across all figures
- **High HQ:** `'#ef3b2c'` (Red) - consistent across all figures
- **Medium HQ (k=3):** `'#fd8d3c'` (Orange) - only when k=3 clustering used

**Reference lines:**
- Violating endpoint: Dashed black line at y=0
- Physics-aligned endpoint: Solid blue line at computed position
- Function: `add_endpoint_reference_lines()` from `analysis_utils.py`

**Axis labels:**
- Clear y-axis labels from metric config
- X-axis labeled with condition or scale name
- Significance markers (*, **, ***, ns) appended to labels

---

*Convention analysis: 2026-01-28*
