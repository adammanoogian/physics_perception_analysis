"""
Unified Metrics Computation Module
===================================

Computes behavioral metrics using the corrected formulas from actinf-py-scripts/metrics.py.
Works for BOTH human behavioral data and active inference model predictions.

This ensures metric consistency across all analyses (human-only, model-only, human vs model).

Key Metrics:
------------
1. error_from_physics: Normalized bias toward physics-aligned endpoint (CORRECTED for bidirectional motion)
2. preference_strength: Signed preference for physics-aligned over physics-violating
3. endpoint_error: Absolute distance from physics-violating
4. dist_to_aligned: Euclidean distance to physics-aligned endpoint
5. dist_to_violating: Euclidean distance to physics-violating endpoint

Usage:
------
For human data:
    df_human = add_behavioral_metrics(
        df_human,
        prediction_col='mouse_physics.x',
        aligned_col='physics_aligned',
        violating_col='physics_violating'
    )

For model data:
    df_model = add_behavioral_metrics(
        df_model,
        prediction_col='belief_x_final',
        aligned_col='D_final_x',  # Ball B with natural physics (aligned)
        violating_col='B_final_x'  # Ball B with manipulated physics (violating)
    )
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.utils.analysis_utils import compute_error_from_physics_improved

# Add actinf-py-scripts to path
ACTINF_SCRIPTS_DIR = Path(
    r"C:\Users\aman0087\Documents\Introspection Draft\scripts\py_scripts"
)

# Import corrected metrics from actinf-py-scripts
from scripts.functions.metrics import (
    add_metrics_to_dataframe as add_actinf_metrics,
)
from scripts.functions.metrics import (
    compute_endpoint_metrics as compute_actinf_metrics,
)


def compute_behavioral_metrics(
    prediction_x: float | np.ndarray | pd.Series,
    physics_aligned_x: float | np.ndarray | pd.Series,
    physics_violating_x: float | np.ndarray | pd.Series,
    use_improved_error: bool = True,
) -> dict[str, float | np.ndarray]:
    """
    Compute behavioral metrics using corrected formulas from actinf-py-scripts.

    This is a wrapper around compute_endpoint_metrics() with behavioral-friendly naming.

    Args:
        prediction_x: Predicted x-coordinate (mouse click or model belief)
        physics_aligned_x: Physics-consistent (correct) endpoint x-coordinate
        physics_violating_x: Physics-violating (incorrect) endpoint x-coordinate
        use_improved_error: If True, use improved error_from_physics that handles near-zero denominators

    Returns
    -------
        Dictionary containing:
        - error_from_physics: Normalized bias (positive = correct, negative = incorrect)
        - preference_strength: Signed preference (aligned - violating)
        - endpoint_error: Absolute error from physics-violating
        - dist_to_aligned: Distance to physics-aligned endpoint
        - dist_to_violating: Distance to physics-violating endpoint
        - signed_deviation_from_aligned: Signed distance from aligned
        - signed_deviation_from_violating: Signed distance from violating
        - deviation_ratio: Ratio of deviations (systematic bias detector)

    Note:
        Uses CORRECTED bidirectional formula for error_from_physics that handles
        both leftward and rightward ball motion correctly.
    """
    # Get base metrics from original function
    metrics = compute_actinf_metrics(
        prediction_x=prediction_x,
        physics_aligned_x=physics_aligned_x,
        physics_violating_x=physics_violating_x,
    )

    # Override with improved error calculation if requested
    if use_improved_error:
        metrics["error_from_physics"] = compute_error_from_physics_improved(
            prediction_x, physics_aligned_x, physics_violating_x
        )

    return metrics


def add_behavioral_metrics(
    df: pd.DataFrame,
    prediction_col: str,
    aligned_col: str,
    violating_col: str,
    prefix: str = "",
    use_improved_error: bool = True,
) -> pd.DataFrame:
    """
    Add behavioral metrics as new columns to a DataFrame.

    Wrapper around add_metrics_to_dataframe() from actinf-py-scripts.

    Args:
        df: DataFrame containing prediction and ground truth endpoints
        prediction_col: Column name for predictions (e.g., 'mouse_physics.x', 'belief_x_final')
        aligned_col: Column name for physics-aligned endpoint
        violating_col: Column name for physics-violating endpoint
        prefix: Optional prefix for new column names (e.g., 'human_', 'model_')
        use_improved_error: If True, use improved error_from_physics that handles near-zero denominators

    Returns
    -------
        DataFrame with added metric columns:
        - {prefix}error_from_physics
        - {prefix}preference_strength
        - {prefix}endpoint_error
        - {prefix}dist_to_aligned
        - {prefix}dist_to_violating
        - {prefix}signed_deviation_from_aligned
        - {prefix}signed_deviation_from_violating
        - {prefix}deviation_ratio

    Example:
        >>> df = add_behavioral_metrics(df, 'mouse_physics.x', 'physics_aligned', 'physics_violating')
        >>> df[['error_from_physics', 'preference_strength']].head()
    """
    # First add metrics using the original function
    df = add_actinf_metrics(
        df=df,
        prediction_col=prediction_col,
        aligned_col=aligned_col,
        violating_col=violating_col,
        prefix=prefix,
    )

    # Override error_from_physics with improved calculation if requested
    if use_improved_error:
        improved_error = compute_error_from_physics_improved(
            df[prediction_col].values, df[aligned_col].values, df[violating_col].values
        )
        df[f"{prefix}error_from_physics"] = improved_error

        # Add absolute error from physics (prevents cancellation in averaging)
        df[f"{prefix}abs_error_from_physics"] = np.abs(improved_error)

        # Add a column to track which metric type was used
        endpoint_separation = np.abs(df[aligned_col].values - df[violating_col].values)
        df[f"{prefix}metric_type"] = np.where(
            endpoint_separation < 0.01,
            "signed_midpoint_error",  # Near-identical endpoints - signed error from midpoint
            "directional_error",  # Well-separated endpoints - directional physics error
        )

        # Also add endpoint separation for reference
        df[f"{prefix}endpoint_separation"] = endpoint_separation

    return df


def compute_absolute_error(
    df: pd.DataFrame,
    prediction_col: str,
    ground_truth_col: str,
    output_col: str = "error",
) -> pd.DataFrame:
    """
    Compute simple absolute error between prediction and ground truth.

    Args:
        df: DataFrame
        prediction_col: Column with predictions
        ground_truth_col: Column with ground truth values
        output_col: Name for output column

    Returns
    -------
        DataFrame with added error column
    """
    df[output_col] = (df[prediction_col] - df[ground_truth_col]).abs()
    return df


def compute_mass_size_diff(
    df: pd.DataFrame,
    mass_col: str = "mass",
    size_col: str = "size",
    output_col: str = "mass / size diff",
) -> pd.DataFrame:
    """
    Compute mass-to-size ratio (useful for physics condition analysis).

    Args:
        df: DataFrame
        mass_col: Column with mass values
        size_col: Column with size values
        output_col: Name for output column

    Returns
    -------
        DataFrame with added mass/size ratio column
    """
    df[output_col] = df[mass_col] / df[size_col]
    return df


def aggregate_error_by_condition(
    df: pd.DataFrame,
    participant_col: str = "participant",
    condition_col: str = "subcondition",
    error_col: str = "error_from_physics",
    abs_error_col: str = "abs_error_from_physics",
) -> pd.DataFrame:
    """
    Aggregate error metrics by participant and condition.

    This creates participant-level summary statistics per condition, which prevents
    cancellation of positive/negative errors when using absolute error.

    Args:
        df: DataFrame with trial-level data
        participant_col: Column name for participant ID
        condition_col: Column name for experimental condition
        error_col: Column name for signed error metric
        abs_error_col: Column name for absolute error metric

    Returns
    -------
        DataFrame with one row per participant per condition containing:
        - mean_error_from_physics: Mean signed error (can cancel out)
        - mean_abs_error_from_physics: Mean absolute error (magnitude only)
        - std_error_from_physics: Standard deviation of signed error
        - n_trials: Number of trials
    """
    aggregated = (
        df.groupby([participant_col, condition_col])
        .agg({error_col: ["mean", "std", "count"], abs_error_col: "mean"})
        .reset_index()
    )

    # Flatten column names
    aggregated.columns = [
        participant_col,
        condition_col,
        "mean_error_from_physics",
        "std_error_from_physics",
        "n_trials",
        "mean_abs_error_from_physics",
    ]

    return aggregated


def add_control_trial_markers(
    df: pd.DataFrame,
    overlap_col: str = "overlap",
    temporal_col: str = "temporal",
    egress_col: str = "egress",
    control_overlap: float = 1.00,
    control_temporal: float = 0.00,
) -> pd.DataFrame:
    """
    Add values for control trials (0 egress trials).

    Control trials have no physics manipulation, so we set:
    - overlap = 1.00 (no collision radius manipulation)
    - temporal = 0.00 (no delay)

    Args:
        df: DataFrame
        overlap_col: Column name for overlap
        temporal_col: Column name for temporal
        egress_col: Column name for egress
        control_overlap: Value to assign for control overlap
        control_temporal: Value to assign for control temporal

    Returns
    -------
        DataFrame with control trial markers added
    """
    # Add 1 overlap to 0 egress trials (control trials)
    df.loc[df[egress_col] == 0, overlap_col] = control_overlap
    df.loc[df[egress_col] == 0, temporal_col] = control_temporal

    # Convert overlap to categorical for plotting
    df[overlap_col] = pd.Categorical(df[overlap_col])

    return df


def compute_caps_score(df_caps: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate CAPS score for each participant.

    CAPS score components:
    - n_y: Count of 'y' responses (yes to belief statement)
    - distress_sum: Sum of distress slider ratings
    - preoccupation_sum: Sum of preoccupation slider ratings
    - conviction_sum: Sum of conviction slider ratings
    - total_caps_score: Sum of all components

    Args:
        df_caps: DataFrame with CAPS scale responses

    Returns
    -------
        DataFrame with CAPS scores per participant
    """
    results = []
    for pid, group in df_caps.groupby("participant"):
        n_y = (group["Caps_Response.keys"].str.lower() == "y").sum()

        # Compute individual slider sums
        distress_sum = group["Caps_distress_slider.response"].sum()
        preoccupation_sum = group["Caps_preoccupation_slider.response"].sum()
        conviction_sum = group["Caps_conviction_slider.response"].sum()

        total = n_y + distress_sum + preoccupation_sum + conviction_sum

        results.append(
            {
                "participant": pid,
                "n_y": n_y,
                "distress_sum": distress_sum,
                "preoccupation_sum": preoccupation_sum,
                "conviction_sum": conviction_sum,
                "total_caps_score": total,
            }
        )

    return pd.DataFrame(results)


def split_caps_groups(
    df_behav_scales: pd.DataFrame,
    method: str = "quartile",
    score_col: str = "total_caps_score",
) -> pd.DataFrame:
    """
    Split participants into CAPS groups (High, Medium, Low).

    Args:
        df_behav_scales: DataFrame with CAPS scores
        method: 'median' (top/bottom 50%), 'quartile' (top/bottom 25%), or 'tertile' (thirds: 33%/33%/33%)
        score_col: Column name for CAPS score

    Returns
    -------
        DataFrame with added 'caps_group' column
    """
    if method == "median":
        caps_median = df_behav_scales[score_col].median()
        df_behav_scales["caps_group"] = np.where(
            df_behav_scales[score_col] >= caps_median, "High CAPS", "Low CAPS"
        )
    elif method == "quartile":
        caps_q1 = df_behav_scales[score_col].quantile(0.25)
        caps_q3 = df_behav_scales[score_col].quantile(0.75)
        df_behav_scales["caps_group"] = np.where(
            df_behav_scales[score_col] <= caps_q1,
            "Low CAPS",
            np.where(df_behav_scales[score_col] >= caps_q3, "High CAPS", "Medium CAPS"),
        )
    elif method == "tertile":
        caps_t1 = df_behav_scales[score_col].quantile(0.33)
        caps_t2 = df_behav_scales[score_col].quantile(0.67)
        df_behav_scales["caps_group"] = np.where(
            df_behav_scales[score_col] <= caps_t1,
            "Low CAPS",
            np.where(df_behav_scales[score_col] >= caps_t2, "High CAPS", "Medium CAPS"),
        )
    else:
        raise ValueError(f"Unknown CAPS split method: {method}")

    return df_behav_scales


def compute_pdi_score(df_pdi: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate PDI score for each participant.

    PDI score components:
    - n_y: Count of 'y' responses (yes to delusion statement)
    - distress_sum: Sum of distress slider ratings
    - preoccupation_sum: Sum of preoccupation slider ratings
    - conviction_sum: Sum of conviction slider ratings
    - total_pdi_score: Sum of all components

    Args:
        df_pdi: DataFrame with PDI scale responses

    Returns
    -------
        DataFrame with PDI scores per participant
    """
    results = []
    for pid, group in df_pdi.groupby("participant"):
        n_y = (group["PDI_Response.keys"].str.lower() == "y").sum()

        # Compute individual slider sums (handling NaN values)
        distress_sum = group["PDI_distress_slider.response"].fillna(0).sum()
        preoccupation_sum = group["PDI_preoccupation_slider.response"].fillna(0).sum()
        conviction_sum = group["PDI_conviction_slider.response"].fillna(0).sum()

        total = n_y + distress_sum + preoccupation_sum + conviction_sum

        results.append(
            {
                "participant": pid,
                "n_y": n_y,
                "distress_sum": distress_sum,
                "preoccupation_sum": preoccupation_sum,
                "conviction_sum": conviction_sum,
                "total_pdi_score": total,
            }
        )

    return pd.DataFrame(results)


def split_pdi_groups(
    df_behav_scales: pd.DataFrame,
    method: str = "tertile",
    score_col: str = "total_pdi_score",
) -> pd.DataFrame:
    """
    Split participants into PDI groups (High, Medium, Low).

    Args:
        df_behav_scales: DataFrame with PDI scores
        method: 'median' (top/bottom 50%), 'quartile' (top/bottom 25%), or 'tertile' (thirds: 33%/33%/33%)
        score_col: Column name for PDI score

    Returns
    -------
        DataFrame with added 'pdi_group' column
    """
    if method == "median":
        pdi_median = df_behav_scales[score_col].median()
        df_behav_scales["pdi_group"] = np.where(
            df_behav_scales[score_col] >= pdi_median, "High PDI", "Low PDI"
        )
    elif method == "quartile":
        pdi_q1 = df_behav_scales[score_col].quantile(0.25)
        pdi_q3 = df_behav_scales[score_col].quantile(0.75)
        df_behav_scales["pdi_group"] = np.where(
            df_behav_scales[score_col] <= pdi_q1,
            "Low PDI",
            np.where(df_behav_scales[score_col] >= pdi_q3, "High PDI", "Medium PDI"),
        )
    elif method == "tertile":
        pdi_t1 = df_behav_scales[score_col].quantile(0.33)
        pdi_t2 = df_behav_scales[score_col].quantile(0.67)
        df_behav_scales["pdi_group"] = np.where(
            df_behav_scales[score_col] <= pdi_t1,
            "Low PDI",
            np.where(df_behav_scales[score_col] >= pdi_t2, "High PDI", "Medium PDI"),
        )
    else:
        raise ValueError(f"Unknown PDI split method: {method}")

    return df_behav_scales


def summarize_individual_performance(
    df: pd.DataFrame,
    group_col: str = "participant",
    measure_cols: list | None = None,
) -> pd.DataFrame:
    """
    Quantify individual performance by calculating mean and std for each participant.

    Args:
        df: DataFrame with behavioral data
        group_col: Column to group by (usually 'participant')
        measure_cols: List of columns to summarize (defaults to main metrics)

    Returns
    -------
        DataFrame with per-participant summary statistics
    """
    if measure_cols is None:
        # Default measures
        measure_cols = ["error_from_physics", "preference_strength", "endpoint_error"]

    # Filter to only existing columns
    measure_cols = [col for col in measure_cols if col in df.columns]

    results = []
    for group_val, group_data in df.groupby(group_col):
        summary = {"participant": group_val}

        for col in measure_cols:
            summary[f"{col}_mean"] = group_data[col].mean()
            summary[f"{col}_std"] = group_data[col].std()
            summary[f"{col}_median"] = group_data[col].median()

        results.append(summary)

    return pd.DataFrame(results)


def validate_metrics_consistency(
    df_human: pd.DataFrame,
    df_model: pd.DataFrame,
    human_prefix: str = "",
    model_prefix: str = "model_",
) -> dict[str, bool]:
    """
    Validate that metrics are computed consistently across human and model data.

    Checks:
    - Same metric columns exist in both datasets
    - Metric distributions are reasonable
    - No unexpected NaN patterns

    Args:
        df_human: Human behavioral data
        df_model: Model prediction data
        human_prefix: Prefix for human metric columns
        model_prefix: Prefix for model metric columns

    Returns
    -------
        Dictionary of validation checks and results
    """
    checks = {}

    # Check metric columns exist
    expected_metrics = ["error_from_physics", "preference_strength", "endpoint_error"]

    for metric in expected_metrics:
        human_col = f"{human_prefix}{metric}"
        model_col = f"{model_prefix}{metric}"

        checks[f"{metric}_in_human"] = human_col in df_human.columns
        checks[f"{metric}_in_model"] = model_col in df_model.columns

        if checks[f"{metric}_in_human"] and checks[f"{metric}_in_model"]:
            # Check for NaN consistency
            human_nans = df_human[human_col].isna().sum()
            model_nans = df_model[model_col].isna().sum()

            checks[f"{metric}_nan_count_human"] = human_nans
            checks[f"{metric}_nan_count_model"] = model_nans

    return checks


if __name__ == "__main__":
    print("=" * 80)
    print("UNIFIED BEHAVIORAL METRICS MODULE")
    print("=" * 80)
    print()

    # Test with dummy data
    print("Testing with dummy data...")

    # Simulate human data
    df_human = pd.DataFrame(
        {
            "mouse_physics.x": [0.3, 0.7, 0.5, 0.2],
            "physics_aligned": [0.2, 0.6, 0.4, 0.1],
            "physics_violating": [0.8, 0.2, 0.6, 0.9],
        }
    )

    print("\nHuman data before metrics:")
    print(df_human)

    # Add metrics
    df_human = add_behavioral_metrics(
        df_human,
        prediction_col="mouse_physics.x",
        aligned_col="physics_aligned",
        violating_col="physics_violating",
        prefix="human_",
    )

    print("\nHuman data after metrics:")
    print(
        df_human[
            ["mouse_physics.x", "human_error_from_physics", "human_preference_strength"]
        ]
    )

    # Simulate model data
    df_model = pd.DataFrame(
        {
            "belief_x_final": [0.35, 0.65, 0.45, 0.25],
            "D_final_x": [0.2, 0.6, 0.4, 0.1],  # Ball B with natural physics (aligned)
            "B_final_x": [
                0.8,
                0.2,
                0.6,
                0.9,
            ],  # Ball B with manipulated physics (violating)
        }
    )

    print("\nModel data before metrics:")
    print(df_model)

    # Add metrics
    df_model = add_behavioral_metrics(
        df_model,
        prediction_col="belief_x_final",
        aligned_col="D_final_x",  # Ball B with natural physics (aligned)
        violating_col="B_final_x",  # Ball B with manipulated physics (violating)
        prefix="model_",
    )

    print("\nModel data after metrics:")
    print(
        df_model[
            ["belief_x_final", "model_error_from_physics", "model_preference_strength"]
        ]
    )

    # Validate consistency
    print("\nValidating consistency...")
    checks = validate_metrics_consistency(
        df_human, df_model, human_prefix="human_", model_prefix="model_"
    )

    for check_name, result in checks.items():
        print(f"  {check_name}: {result}")

    print("\n" + "=" * 80)
    print("Unified metrics module ready!")
    print("=" * 80)
