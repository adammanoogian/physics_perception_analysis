"""
PyDDM Analysis for Physics Perception Task
===========================================

Implements drift diffusion modeling with:
- Phase-dependent drift (pre-collision, post-collision, occlusion)
- HQ composite as continuous covariate
- Softmax discretization of continuous responses
- Collapsing bounds (urgency) model

Key design choices:
1. Time-varying drift: Evidence quality changes across trial phases
2. Softmax discretization: Converts continuous endpoint to binary choice
3. HQ regression: HQ_composite modulates drift rate directly

Author: AM
Created: 2025-01-30
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# Output directories
OUTPUT_DIR = PROJECT_ROOT / "figures" / "v5" / "ddm"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_OUTPUT_DIR = PROJECT_ROOT / "data" / "human_v5" / "ddm_outputs"
DATA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Physics simulation parameters
PHYSICS_TOTAL_FRAMES = 300
PHYSICS_DURATION = 5.0  # seconds


# DATA PREPARATION


def load_batch_data():
    """Load batch data for trial timing information."""
    batch_data_path = PROJECT_ROOT / "data" / "task_v5" / "batch_data.npy"
    batch_data = np.load(batch_data_path, allow_pickle=True)
    print(f"Loaded batch data: {len(batch_data)} trials")
    return batch_data


def get_trial_timing(path_number, speed_factor, batch_data):
    """
    Extract trial timing information from batch_data.

    Returns timing in display seconds (accounting for speed_factor).

    Args:
        path_number: Trial path number (index into batch_data)
        speed_factor: Display speed factor (typically 1.25, 1.77, or 2.25)
                      If NaN, defaults to 1.75 (midpoint of typical range)
        batch_data: Loaded batch_data array

    Returns
    -------
        dict with t_collision, t_occlusion, t_catch in display seconds
    """
    import math

    # Use default speed factor if NaN
    if speed_factor is None or (
        isinstance(speed_factor, float) and math.isnan(speed_factor)
    ):
        speed_factor = 1.75  # Default: midpoint of typical range (1.25 - 2.25)

    trial = batch_data[int(path_number)]

    cutoff_idx = trial["cutoff_index"]
    D_catch_idx = trial["D_catch_idx"]

    # Occlusion starts midway between collision and catch (approximation)
    occlusion_idx = (cutoff_idx + D_catch_idx) // 2

    def frame_to_display_time(frame_idx):
        physics_time = frame_idx * (PHYSICS_DURATION / PHYSICS_TOTAL_FRAMES)
        return physics_time / speed_factor

    return {
        "t_collision": frame_to_display_time(cutoff_idx),
        "t_occlusion": frame_to_display_time(occlusion_idx),
        "t_catch": frame_to_display_time(D_catch_idx),
    }


def softmax_choice(error_from_physics, temperature=0.05):
    """
    DEPRECATED: Convert continuous error_from_physics to binary choice using softmax.

    Use threshold-based discretization instead (see prepare_ddm_data).

    error_from_physics (error_raw_directional):
        > 0: Response closer to physics-ALIGNED (D) endpoint
        < 0: Response closer to physics-VIOLATING (B) endpoint

    Returns
    -------
        choice: 1 = aligned (correct physics), 0 = violating
        p_aligned: Probability assigned to aligned choice
    """
    # Distance-like measure: |error| represents distance from physics-aligned
    # Smaller |error| when negative = closer to aligned
    # We want p_aligned to be high when error < 0

    # Softmax over "closeness" to each endpoint
    # aligned_score: higher when error is more negative
    # violating_score: higher when error is more positive

    aligned_score = -error_from_physics / temperature
    violating_score = error_from_physics / temperature

    # Softmax
    max_score = max(aligned_score, violating_score)
    exp_aligned = np.exp(aligned_score - max_score)
    exp_violating = np.exp(violating_score - max_score)

    p_aligned = exp_aligned / (exp_aligned + exp_violating)
    choice = 1 if p_aligned > 0.5 else 0

    return choice, p_aligned


def prepare_ddm_data(
    subconditions=["egress"],
    error_threshold=0.02,
    require_deviating=True,
    rt_ceiling=10.0,
    rt_floor=0.3,
    exclude_slow_trials=True,
):
    """
    Prepare data for PyDDM fitting (2-phase model version).

    Key changes from v1:
    - Uses threshold-based discretization (not softmax)
    - Adds endpoint_sep_norm as signal strength condition
    - Adds speed_factor_norm for optional speed modeling
    - 2-phase model uses t_occlusion as phase boundary

    NOTE: Quality filters (RT outliers, error outliers) are already applied to
    human_data_cleaned.csv by 03_apply_quality_filters.py. This function only
    applies DDM-specific filtering (RT bounds, deviating trials, subcondition).

    Args:
        subconditions: List of subconditions to include. Options:
            - 'egress': Pure egress manipulation
            - 'egress+temporal': Combined egress + temporal
            - 'egress+overlap': Combined egress + overlap
        error_threshold: Decision boundary for binary choice. Options:
                        - 'auto' or None: Compute from data mean (recommended)
                        - float (e.g., 0.006): Use specified value
                        error > threshold → physics-aligned (choice=1)
                        error ≤ threshold → physics-violating (choice=0)
        require_deviating: If True (default), only include deviating trials where
                          physics-aligned and physics-violating endpoints differ.
                          DDM requires binary choice which needs distinct endpoints.
        rt_ceiling: Maximum RT in seconds (default 10.0). Removes AFK/distracted trials.
        rt_floor: Minimum RT in seconds (default 0.3). Removes premature responses.
        exclude_slow_trials: If True (default), exclude slow-motion trials (speed_factor=0.5)
                            which have different temporal dynamics.

    Returns
    -------
        DataFrame ready for PyDDM fitting with columns:
        - rt: reaction time
        - correct: binary choice (1=physics-aligned, 0=physics-violating)
        - t_occlusion: phase transition time (display seconds)
        - endpoint_sep_norm: normalized endpoint separation [0, 1]
        - hq_z: z-scored HQ composite
        - speed_factor_norm: normalized speed factor (relative to 1.75)
    """
    print("=" * 80)
    print("PREPARING DDM DATA")
    print("=" * 80)

    df = pd.read_csv(PROJECT_ROOT / "data" / "human_v5" / "human_data_cleaned.csv")
    batch_data = load_batch_data()

    print(f"Loaded {len(df)} trials, {df['participant'].nunique()} participants")

    # Exclude slow trials if requested (they have different temporal dynamics)
    if exclude_slow_trials:
        n_before = len(df)
        # Slow trials have fixed_speed_factor = 0.5
        df = df[
            df["fixed_speed_factor"].isna() | (df["fixed_speed_factor"] != 0.5)
        ].copy()
        n_slow_removed = n_before - len(df)
        if n_slow_removed > 0:
            print(f"Excluded slow-motion trials: {n_slow_removed} trials removed")

    # Filter to deviating trials only (DDM requires binary endpoint choice)
    if require_deviating:
        if "is_deviating" in df.columns:
            n_before = len(df)
            df = df[df["is_deviating"] == True].copy()
            print(
                f"Filtered to deviating trials: {n_before} -> {len(df)} ({100 * len(df) / n_before:.1f}%)"
            )
        else:
            print(
                "WARNING: is_deviating column not found. Add it via 01.3b_merge_experiment_design.py"
            )
            # Fallback: use subcondition list of deviating conditions
            deviating_subconds = [
                "egress",
                "mass",
                "size",
                "egress+overlap",
                "egress+temporal",
                "mass+size",
            ]
            df = df[df["subcondition"].isin(deviating_subconds)].copy()
            print(f"  Fallback: filtered to deviating subconditions: {len(df)} trials")

    # Filter to requested subconditions
    df = df[df["subcondition"].isin(subconditions)].copy()
    print(f"Filtered to subconditions {subconditions}: {len(df)} trials")

    # NOTE: Quality filters (RT outliers, error outliers) are already applied in
    # human_data_cleaned.csv by 03_apply_quality_filters.py. Do NOT re-apply here.
    # Only apply DDM-specific bounds that weren't in the main pipeline.

    print("\n--- Applying DDM-specific filtering ---")

    # Apply RT ceiling/floor (DDM-specific absolute bounds)
    # These are stricter bounds for DDM fitting, not duplicating the SD-based filtering
    rt_col = "reaction_time" if "reaction_time" in df.columns else "slider.rt"
    n_before = len(df)
    df = df[(df[rt_col] >= rt_floor) & (df[rt_col] <= rt_ceiling)].copy()
    n_rt_bounds = n_before - len(df)
    print(
        f"  RT bounds filter ({rt_floor}s <= RT <= {rt_ceiling}s): {n_rt_bounds} trials removed"
    )

    print(
        f"  After DDM filtering: {len(df)} trials ({df['participant'].nunique()} participants)"
    )

    # Z-score HQ_composite (already in data)
    hq_mean = df["HQ_composite"].mean()
    hq_std = df["HQ_composite"].std()
    df["hq_z"] = (df["HQ_composite"] - hq_mean) / hq_std
    print(f"HQ_composite: mean={hq_mean:.3f}, std={hq_std:.3f}")

    # Add trial timing
    print("Extracting trial timing from batch_data...")
    timing_data = []
    for idx, row in df.iterrows():
        timing = get_trial_timing(
            row["path_number"], row["fixed_speed_factor"], batch_data
        )
        timing_data.append(timing)

    timing_df = pd.DataFrame(timing_data, index=df.index)
    df = pd.concat([df, timing_df], axis=1)

    # 1. Endpoint separation (signal strength) - 1D slider task, x-axis only
    df["endpoint_sep"] = abs(df["D_catch_x"] - df["B_catch_x"])
    df["endpoint_sep_norm"] = df["endpoint_sep"] / df["endpoint_sep"].max()
    print(
        f"Endpoint separation: range [{df['endpoint_sep'].min():.4f}, {df['endpoint_sep'].max():.4f}]"
    )
    print(
        f"  normalized range: [{df['endpoint_sep_norm'].min():.4f}, {df['endpoint_sep_norm'].max():.4f}]"
    )

    # 2. Speed factor normalization (relative to default 1.75)
    df["speed_factor_filled"] = df["fixed_speed_factor"].fillna(1.75)
    df["speed_factor_norm"] = df["speed_factor_filled"] / 1.75
    print(
        f"Speed factor norm: range [{df['speed_factor_norm'].min():.3f}, {df['speed_factor_norm'].max():.3f}]"
    )

    # 3. Threshold-based discretization
    # The threshold is a DECISION BOUNDARY derived from the behavioral data
    # error > threshold: physics-ALIGNED (choice=1) - response toward D endpoint
    # error < threshold: physics-VIOLATING (choice=0) - response toward B endpoint

    # Compute threshold from data if not specified (use mean error as natural midpoint)
    if error_threshold is None or error_threshold == "auto":
        error_threshold = df["error_raw_directional"].mean()
        print(f"\nAuto-computed threshold from data mean: {error_threshold:.4f}")
    else:
        print(f"\nUsing specified threshold: {error_threshold}")

    # choice=1: physics-aligned (error > threshold)
    # choice=0: physics-violating (error <= threshold)
    df["choice"] = (df["error_raw_directional"] > error_threshold).astype(int)

    # Compute absolute egress strength (for backwards compatibility)
    df["egress_strength"] = df["egress"].abs()

    # Summary statistics
    print("\nChoice distribution:")
    print(
        f"  Aligned (choice=1): {(df['choice'] == 1).sum()} ({100 * (df['choice'] == 1).mean():.1f}%)"
    )
    print(
        f"  Violating (choice=0): {(df['choice'] == 0).sum()} ({100 * (df['choice'] == 0).mean():.1f}%)"
    )

    print("\nTiming summary:")
    print(
        f"  t_collision: {df['t_collision'].mean():.3f} ± {df['t_collision'].std():.3f} s"
    )
    print(
        f"  t_occlusion: {df['t_occlusion'].mean():.3f} ± {df['t_occlusion'].std():.3f} s"
    )
    print(f"  t_catch: {df['t_catch'].mean():.3f} ± {df['t_catch'].std():.3f} s")
    print(f"  RT ({rt_col}): {df[rt_col].mean():.3f} ± {df[rt_col].std():.3f} s")
    print(f"  RT range: [{df[rt_col].min():.3f}, {df[rt_col].max():.3f}] s")

    # Prepare final DDM dataframe
    # NOTE: Use reaction_time (physics prediction time), NOT slider.rt (confidence rating time)
    df_ddm = df[
        [
            "participant",
            rt_col,
            "choice",
            "t_collision",
            "t_occlusion",
            "t_catch",
            "endpoint_sep",
            "endpoint_sep_norm",
            "egress",
            "egress_strength",
            "hq_z",
            "HQ_composite",
            "speed_factor_norm",
            "error_raw_directional",
            "subcondition",
            "path_number",
            "fixed_speed_factor",
        ]
    ].copy()

    df_ddm = df_ddm.rename(columns={rt_col: "rt", "choice": "correct"})

    # Remove any rows with missing data
    n_before = len(df_ddm)
    df_ddm = df_ddm.dropna(
        subset=["rt", "correct", "t_occlusion", "endpoint_sep_norm", "hq_z"]
    )
    n_after = len(df_ddm)
    if n_before > n_after:
        print(f"\nDropped {n_before - n_after} rows with missing data")

    print(f"\nFinal DDM dataset: {len(df_ddm)} trials")
    print(f"  Participants: {df_ddm['participant'].nunique()}")

    # Save prepared data (v2 for 2-phase model)
    output_path = DATA_OUTPUT_DIR / "ddm_prepared_data_v2.csv"
    df_ddm.to_csv(output_path, index=False)
    print(f"Saved prepared data to: {output_path}")

    return df_ddm


# PYDDM MODEL DEFINITIONS


def check_pyddm_installed():
    """Check if PyDDM is installed."""
    try:
        import pyddm

        print(f"PyDDM version: {pyddm.__version__}")
        return True
    except ImportError:
        print("WARNING: PyDDM not installed. Install with: pip install pyddm")
        return False


def define_models(T_dur=10.0):
    """
    Define the DDM models to fit.

    ============================================================================
    MODEL SPECIFICATIONS - MATHEMATICAL FORMULATIONS
    ============================================================================

    Standard DDM equation (Wiener diffusion process):
        dx = v(t) * dt + σ * dW

    Where:
        x(t) = evidence accumulator (decision variable)
        v(t) = drift rate (evidence accumulation rate)
        σ = noise coefficient (fixed at 1 for identifiability)
        dW = Wiener process (Gaussian white noise)

    Decision: x(t) hits upper bound (+B) → "aligned" choice
              x(t) hits lower bound (-B) → "violating" choice

    Response time = decision time + non-decision time (ndt)

    ============================================================================
    PARAMETER BOUNDS MOTIVATION
    ============================================================================

    | Parameter      | Bounds      | Motivation                                    |
    |----------------|-------------|-----------------------------------------------|
    | v (drift)      | [-2, 4]     | Negative = toward violating; Positive =      |
    |                |             | toward aligned. Asymmetric range allows for   |
    |                |             | expected positive drift (physics-aligned).    |
    | B (boundary)   | [0.5, 3]    | Lower bound (0.5) prevents instant decisions; |
    |                |             | upper bound (3) ensures decisions within T_dur|
    |                |             | Units: arbitrary (noise σ=1 sets scale).      |
    | ndt            | [0.1, 1.0]  | Non-decision time includes stimulus encoding  |
    |                |             | (~100ms minimum) and motor response (~200ms). |
    |                |             | Upper bound allows for slow encoding.         |
    | v_hq           | [-2, 2]     | HQ effect on drift. Symmetric range allows    |
    |                |             | HQ to either impair (negative) or enhance     |
    |                |             | (positive) evidence accumulation.             |
    | collapse_rate  | [0, 3]      | Urgency parameter. 0 = no collapse (fixed     |
    |                |             | bounds); 3 = fast collapse (bounds halve in   |
    |                |             | ~0.23s after occlusion).                      |
    | z (start point)| [-0.4, 0.4] | Starting bias relative to boundary. Bounded   |
    |                |             | to prevent starting too close to threshold.   |
    | v_post_ratio   | [0.2, 1.0]  | Post-collision drift as fraction of pre-      |
    |                |             | collision. Expected < 1 (less evidence).      |
    | v_occ_ratio    | [0, 0.8]    | Occlusion drift as fraction. Can be 0 (no     |
    |                |             | evidence) or slightly negative (decay).       |

    ============================================================================
    EGRESS SCALING
    ============================================================================

    All drift rates are scaled by |egress| / 15.0, where:
    - egress ∈ {-15, -7.5, -4.5, 4.5, 7.5, 15} degrees
    - Larger |egress| → greater endpoint separation → stronger perceptual signal
    - Normalized to [0.3, 1.0] range (no egress=0 in pure egress subcondition)

    Note: For egress=0 trials (not in this analysis), drift would be 0,
    predicting 50/50 choices, which is appropriate since endpoints coincide.

    ============================================================================

    Args:
        T_dur: Maximum simulation time (should be > max RT in data)

    Returns dict of model specifications (not instantiated yet).
    """
    import pyddm

    print(f"Defining models with T_dur={T_dur:.1f}s")

    # MODEL 1: NULL MODEL (Constant Drift)
    # Mathematical form:
    #   v(t) = v (constant)
    #   B(t) = B (constant)
    #   x(0) = 0
    #
    # Parameters: v, B, ndt
    # Free parameters: 3
    model_null = pyddm.gddm(
        drift="v",
        bound="B",
        nondecision="ndt",
        parameters={"v": (-2, 4), "B": (0.5, 3), "ndt": (0.1, 1.0)},
        T_dur=T_dur,
    )

    # MODEL 1b: NULL + HQ (Constant Drift with HQ Effect)
    # Mathematical form:
    #   v(t) = v_base + v_hq * hq_z (constant, but HQ-modulated)
    #   B(t) = B (constant)
    #   x(0) = z
    #
    # This tests whether HQ affects drift rate WITHOUT phase structure.
    # Comparison: null_hq vs 2phase_hq tells us if phases add value given HQ.
    #
    # Parameters: v_base, v_hq, B, z, ndt
    # Free parameters: 5
    def null_drift_hq(v_base, v_hq, hq_z):
        """Constant drift modulated by HQ."""
        return v_base + v_hq * hq_z

    model_null_hq = pyddm.gddm(
        drift=null_drift_hq,
        bound="B",
        starting_position="z",
        nondecision="ndt",
        parameters={
            "v_base": (-1, 4),
            "v_hq": (-2, 2),
            "B": (0.5, 3),
            "z": (-0.4, 0.4),
            "ndt": (0.1, 1.0),
        },
        conditions=["hq_z"],
        T_dur=T_dur,
    )

    # MODEL 1c: NULL + HQ + SPEED (Constant Drift with HQ and Speed Effects)
    # Mathematical form:
    #   v_eff = v_base + v_hq * hq_z
    #   speed_penalty = 1 + speed_coef * (speed_factor_norm - 1)
    #   v(t) = v_eff * speed_penalty (constant)
    #
    # Parameters: v_base, v_hq, speed_coef, B, z, ndt
    # Free parameters: 6
    def null_drift_hq_speed(v_base, v_hq, speed_coef, hq_z, speed_factor_norm):
        """Constant drift modulated by HQ and speed."""
        v_eff = v_base + v_hq * hq_z
        speed_penalty = 1 + speed_coef * (speed_factor_norm - 1)
        return v_eff * speed_penalty

    model_null_hq_speed = pyddm.gddm(
        drift=null_drift_hq_speed,
        bound="B",
        starting_position="z",
        nondecision="ndt",
        parameters={
            "v_base": (-1, 4),
            "v_hq": (-2, 2),
            "speed_coef": (-2, 2),
            "B": (0.5, 3),
            "z": (-0.4, 0.4),
            "ndt": (0.1, 1.0),
        },
        conditions=["hq_z", "speed_factor_norm"],
        T_dur=T_dur,
    )

    # MODEL 2: PHASE-DEPENDENT DRIFT
    # Mathematical form:
    #   v(t) = v_pre * |egress|/15     if t < t_collision
    #        = v_post * |egress|/15    if t_collision ≤ t < t_occlusion
    #        = v_occ * |egress|/15     if t ≥ t_occlusion
    #
    # Rationale: Drift rate changes as visual information changes:
    #   - Pre-collision: tracking ball A (high certainty)
    #   - Post-collision: target D visible but diverging
    #   - Occlusion: target hidden, relying on internal model
    #
    # Parameters: v_pre, v_post, v_occ, B, z, ndt
    # Free parameters: 6
    # Conditions: t_collision, t_occlusion, egress_strength
    def phase_drift(
        t, v_pre, v_post, v_occluded, t_collision, t_occlusion, egress_strength
    ):
        """Drift that varies by trial phase."""
        egress_scale = egress_strength / 15.0  # Normalize to ~[0, 1]

        if t < t_collision:
            return v_pre * egress_scale
        elif t < t_occlusion:
            return v_post * egress_scale
        else:
            return v_occluded * egress_scale

    model_phase = pyddm.gddm(
        drift=phase_drift,
        bound="B",
        starting_position="z",
        nondecision="ndt",
        parameters={
            "v_pre": (0, 5),
            "v_post": (0, 4),
            "v_occluded": (-1, 3),
            "B": (0.5, 3),
            "z": (-0.4, 0.4),
            "ndt": (0.1, 0.8),
        },
        conditions=["t_collision", "t_occlusion", "egress_strength"],
        T_dur=T_dur,
    )

    # MODEL 3: PHASE + HQ MODULATION (Single HQ effect)
    # Mathematical form:
    #   v_eff = v_base + v_hq * HQ_z
    #
    #   v(t) = v_eff * |egress|/15            if t < t_collision
    #        = v_eff * r_post * |egress|/15   if t_collision ≤ t < t_occlusion
    #        = v_eff * r_occ * |egress|/15    if t ≥ t_occlusion
    #
    # Key parameter: v_hq
    #   v_hq < 0: Higher HQ → slower accumulation toward physics-aligned
    #             (impaired physics reasoning)
    #   v_hq > 0: Higher HQ → faster accumulation toward physics-aligned
    #             (enhanced physics reasoning)
    #
    # Parameters: v_base, v_hq, v_post_ratio, v_occ_ratio, B, z, ndt
    # Free parameters: 7
    def phase_drift_hq(
        t,
        v_base,
        v_hq,
        v_post_ratio,
        v_occ_ratio,
        t_collision,
        t_occlusion,
        egress_strength,
        hq_z,
    ):
        """Drift with HQ modulation."""
        # Effective drift based on HQ
        v_eff = v_base + v_hq * hq_z

        # Scale by egress
        egress_scale = egress_strength / 15.0

        if t < t_collision:
            return v_eff * egress_scale
        elif t < t_occlusion:
            return v_eff * v_post_ratio * egress_scale
        else:
            return v_eff * v_occ_ratio * egress_scale

    model_hq = pyddm.gddm(
        drift=phase_drift_hq,
        bound="B",
        starting_position="z",
        nondecision="ndt",
        parameters={
            "v_base": (0, 4),
            "v_hq": (-2, 2),
            "v_post_ratio": (0.2, 1.0),
            "v_occ_ratio": (0, 0.8),
            "B": (0.5, 3),
            "z": (-0.3, 0.3),
            "ndt": (0.1, 0.8),
        },
        conditions=["t_collision", "t_occlusion", "egress_strength", "hq_z"],
        T_dur=T_dur,
    )

    # MODEL 4: PHASE + HQ + COLLAPSING BOUNDS (Urgency)
    # Mathematical form (drift same as Model 3):
    #   v(t) = [v_base + v_hq * HQ_z] * phase_ratio * |egress|/15
    #
    # Boundary (collapsing after occlusion):
    #   B(t) = B_init                              if t < t_occlusion
    #        = B_init * exp(-λ * (t - t_occ))     if t ≥ t_occlusion
    #
    # Rationale: After target becomes occluded, urgency to respond
    # increases, implemented as collapsing bounds. This captures
    # time pressure and uncertainty during the prediction phase.
    #
    # λ > 0: Bounds collapse → faster, less accurate decisions
    # λ = 0: No collapse → equivalent to fixed bounds
    #
    # Parameters: v_base, v_hq, v_post_ratio, v_occ_ratio, B_init, λ, z, ndt
    # Free parameters: 8
    def collapsing_bound(t, B_init, collapse_rate, t_occlusion):
        """Bounds collapse after occlusion."""
        if t < t_occlusion:
            return B_init
        else:
            return B_init * np.exp(-collapse_rate * (t - t_occlusion))

    model_urgency = pyddm.gddm(
        drift=phase_drift_hq,
        bound=collapsing_bound,
        starting_position="z",
        nondecision="ndt",
        parameters={
            "v_base": (0, 4),
            "v_hq": (-2, 2),
            "v_post_ratio": (0.2, 1.0),
            "v_occ_ratio": (0, 0.8),
            "B_init": (0.5, 3),
            "collapse_rate": (0, 3),
            "z": (-0.3, 0.3),
            "ndt": (0.1, 0.8),
        },
        conditions=["t_collision", "t_occlusion", "egress_strength", "hq_z"],
        T_dur=T_dur,
    )

    # MODEL 5: HQ AFFECTS STARTING POINT (Bias Model)
    # Mathematical form:
    #   v(t) = v_base * phase_ratio * |egress|/15  (no HQ on drift)
    #
    #   x(0) = z_base + z_hq * HQ_z  (HQ affects initial bias)
    #
    # Rationale: HQ might reflect a pre-existing bias toward one endpoint
    # rather than affecting evidence accumulation rate. High HQ individuals
    # might start the trial already biased toward the violating endpoint.
    #
    # z_hq < 0: Higher HQ → start biased toward violating (lower bound)
    # z_hq > 0: Higher HQ → start biased toward aligned (upper bound)
    #
    # Parameters: v_base, v_post_ratio, v_occ_ratio, B, z_base, z_hq, ndt
    # Free parameters: 7
    def phase_drift_no_hq(
        t,
        v_base,
        v_post_ratio,
        v_occ_ratio,
        t_collision,
        t_occlusion,
        egress_strength,
        hq_z,
    ):
        """Drift without HQ modulation (HQ only affects starting point)."""
        egress_scale = egress_strength / 15.0

        if t < t_collision:
            return v_base * egress_scale
        elif t < t_occlusion:
            return v_base * v_post_ratio * egress_scale
        else:
            return v_base * v_occ_ratio * egress_scale

    def starting_point_hq(z_base, z_hq, hq_z):
        """Starting point modulated by HQ."""
        return z_base + z_hq * hq_z

    model_bias = pyddm.gddm(
        drift=phase_drift_no_hq,
        bound="B",
        starting_position=starting_point_hq,
        nondecision="ndt",
        parameters={
            "v_base": (0, 4),
            "v_post_ratio": (0.2, 1.0),
            "v_occ_ratio": (0, 0.8),
            "B": (0.5, 3),
            "z_base": (-0.2, 0.2),
            "z_hq": (-0.3, 0.3),
            "ndt": (0.1, 0.8),
        },
        conditions=["t_collision", "t_occlusion", "egress_strength", "hq_z"],
        T_dur=T_dur,
    )

    # MODEL 6: PHASE-SPECIFIC HQ EFFECTS
    # Mathematical form:
    #   v(t) = [v_pre + v_hq_pre * HQ_z] * |egress|/15     if t < t_collision
    #        = [v_post + v_hq_post * HQ_z] * |egress|/15   if t_collision ≤ t < t_occ
    #        = [v_occ + v_hq_occ * HQ_z] * |egress|/15     if t ≥ t_occlusion
    #
    # Rationale: HQ might differentially affect processing at each phase:
    #   - Pre-collision: perceptual tracking (v_hq_pre)
    #   - Post-collision: physics inference from visible trajectory (v_hq_post)
    #   - Occlusion: internal model / prediction (v_hq_occ)
    #
    # Hypothesis: High HQ individuals may have:
    #   - Normal pre-collision tracking (v_hq_pre ≈ 0)
    #   - Impaired physics inference (v_hq_post < 0)
    #   - Greater reliance on prior expectations during occlusion (v_hq_occ ?)
    #
    # Parameters: v_pre, v_post, v_occ, v_hq_pre, v_hq_post, v_hq_occ, B, z, ndt
    # Free parameters: 9
    def phase_drift_hq_separate(
        t,
        v_pre,
        v_post,
        v_occ,
        v_hq_pre,
        v_hq_post,
        v_hq_occ,
        t_collision,
        t_occlusion,
        egress_strength,
        hq_z,
    ):
        """Drift with separate HQ effects at each phase."""
        egress_scale = egress_strength / 15.0

        if t < t_collision:
            v_eff = v_pre + v_hq_pre * hq_z
            return v_eff * egress_scale
        elif t < t_occlusion:
            v_eff = v_post + v_hq_post * hq_z
            return v_eff * egress_scale
        else:
            v_eff = v_occ + v_hq_occ * hq_z
            return v_eff * egress_scale

    model_hq_phases = pyddm.gddm(
        drift=phase_drift_hq_separate,
        bound="B",
        starting_position="z",
        nondecision="ndt",
        parameters={
            "v_pre": (0, 5),
            "v_post": (0, 4),
            "v_occ": (-1, 3),
            "v_hq_pre": (-1, 1),
            "v_hq_post": (-2, 2),
            "v_hq_occ": (-2, 2),
            "B": (0.5, 3),
            "z": (-0.3, 0.3),
            "ndt": (0.1, 0.8),
        },
        conditions=["t_collision", "t_occlusion", "egress_strength", "hq_z"],
        T_dur=T_dur,
    )

    # MODEL 7: FULL MODEL (HQ on drift + bias + urgency)
    # Mathematical form:
    #   v(t) = [v_base + v_hq * HQ_z] * phase_ratio * |egress|/15
    #   x(0) = z_base + z_hq * HQ_z
    #   B(t) = B_init * exp(-λ * max(0, t - t_occ))
    #
    # This is the most comprehensive model, allowing HQ to affect:
    #   1. Drift rate (evidence accumulation speed)
    #   2. Starting point (initial bias)
    #   3. Urgency (bound collapse rate)
    #
    # Parameters: v_base, v_hq, v_post_ratio, v_occ_ratio,
    #            B_init, collapse_rate, z_base, z_hq, ndt
    # Free parameters: 9
    def starting_point_hq_full(z_base, z_hq, hq_z):
        """Starting point modulated by HQ."""
        return z_base + z_hq * hq_z

    model_full = pyddm.gddm(
        drift=phase_drift_hq,
        bound=collapsing_bound,
        starting_position=starting_point_hq_full,
        nondecision="ndt",
        parameters={
            "v_base": (0, 4),
            "v_hq": (-2, 2),
            "v_post_ratio": (0.2, 1.0),
            "v_occ_ratio": (0, 0.8),
            "B_init": (0.5, 3),
            "collapse_rate": (0, 2),
            "z_base": (-0.2, 0.2),
            "z_hq": (-0.2, 0.2),
            "ndt": (0.1, 0.8),
        },
        conditions=["t_collision", "t_occlusion", "egress_strength", "hq_z"],
        T_dur=T_dur,
    )

    # NEW 2-PHASE MODELS (using endpoint_sep instead of egress)
    # These models use:
    # - t_occlusion as single phase boundary (not t_collision)
    # - endpoint_sep_norm as signal strength (not egress/15)
    # - Simpler structure for better identifiability

    # MODEL 8: 2-PHASE (Basic)
    # v(t) = v_visible * endpoint_sep_norm  if t < t_occlusion
    #      = v_occ * endpoint_sep_norm      if t >= t_occlusion
    #
    # Parameters: v_visible, v_occ, B, z, ndt
    # Free parameters: 5
    def two_phase_drift(t, v_visible, v_occ, t_occlusion, endpoint_sep_norm):
        """2-phase drift: visible (before occlusion) and occluded (after)."""
        if t < t_occlusion:
            return v_visible * endpoint_sep_norm
        else:
            return v_occ * endpoint_sep_norm

    model_2phase = pyddm.gddm(
        drift=two_phase_drift,
        bound="B",
        starting_position="z",
        nondecision="ndt",
        parameters={
            "v_visible": (0, 5),  # Drift during visible phase
            "v_occ": (-1, 3),  # Drift during occlusion
            "B": (0.5, 3),
            "z": (-0.4, 0.4),
            "ndt": (0.1, 0.8),
        },
        conditions=["t_occlusion", "endpoint_sep_norm"],
        T_dur=T_dur,
    )

    # MODEL 9: 2-PHASE + HQ
    # v_eff = v_base + v_hq * hq_z
    # v(t) = v_eff * endpoint_sep_norm              if t < t_occlusion
    #      = v_eff * v_occ_ratio * endpoint_sep_norm if t >= t_occlusion
    #
    # Key parameter: v_hq
    #   v_hq < 0: Higher HQ → slower drift toward physics-aligned
    #   v_hq > 0: Higher HQ → faster drift toward physics-aligned
    #
    # Parameters: v_base, v_hq, v_occ_ratio, B, z, ndt
    # Free parameters: 6
    def two_phase_drift_hq(
        t, v_base, v_hq, v_occ_ratio, t_occlusion, endpoint_sep_norm, hq_z
    ):
        """2-phase drift with HQ modulation."""
        v_eff = v_base + v_hq * hq_z
        if t < t_occlusion:
            return v_eff * endpoint_sep_norm
        else:
            return v_eff * v_occ_ratio * endpoint_sep_norm

    model_2phase_hq = pyddm.gddm(
        drift=two_phase_drift_hq,
        bound="B",
        starting_position="z",
        nondecision="ndt",
        parameters={
            "v_base": (0, 4),
            "v_hq": (-2, 2),
            "v_occ_ratio": (0, 1.0),
            "B": (0.5, 3),
            "z": (-0.3, 0.3),
            "ndt": (0.1, 0.8),
        },
        conditions=["t_occlusion", "endpoint_sep_norm", "hq_z"],
        T_dur=T_dur,
    )

    # MODEL 10: 2-PHASE + SPEED
    # Hypothesis: Faster display → harder to track → lower drift
    # speed_penalty = 1 + speed_coef * (speed_factor_norm - 1)
    #
    # v(t) = v_visible * endpoint_sep_norm * speed_penalty  if t < t_occlusion
    #      = v_occ * endpoint_sep_norm                      if t >= t_occlusion
    #
    # speed_coef < 0: faster trials have lower drift (harder)
    # speed_coef = 0: speed doesn't affect drift (all in timing)
    # speed_coef > 0: faster trials have higher drift (easier)
    #
    # Parameters: v_visible, v_occ, speed_coef, B, z, ndt
    # Free parameters: 6
    def two_phase_drift_speed(
        t,
        v_visible,
        v_occ,
        speed_coef,
        t_occlusion,
        endpoint_sep_norm,
        speed_factor_norm,
    ):
        """2-phase drift with explicit speed effect."""
        speed_penalty = 1 + speed_coef * (speed_factor_norm - 1)
        if t < t_occlusion:
            return v_visible * endpoint_sep_norm * speed_penalty
        else:
            return v_occ * endpoint_sep_norm  # Speed doesn't affect occlusion

    model_2phase_speed = pyddm.gddm(
        drift=two_phase_drift_speed,
        bound="B",
        starting_position="z",
        nondecision="ndt",
        parameters={
            "v_visible": (0, 5),
            "v_occ": (-1, 3),
            "speed_coef": (-2, 2),
            "B": (0.5, 3),
            "z": (-0.4, 0.4),
            "ndt": (0.1, 0.8),
        },
        conditions=["t_occlusion", "endpoint_sep_norm", "speed_factor_norm"],
        T_dur=T_dur,
    )

    # MODEL 11: 2-PHASE + HQ + SPEED (Combined)
    # v_eff = v_base + v_hq * hq_z
    # speed_penalty = 1 + speed_coef * (speed_factor_norm - 1)
    #
    # v(t) = v_eff * endpoint_sep_norm * speed_penalty  if t < t_occlusion
    #      = v_eff * v_occ_ratio * endpoint_sep_norm    if t >= t_occlusion
    #
    # Parameters: v_base, v_hq, v_occ_ratio, speed_coef, B, z, ndt
    # Free parameters: 7
    def two_phase_drift_hq_speed(
        t,
        v_base,
        v_hq,
        v_occ_ratio,
        speed_coef,
        t_occlusion,
        endpoint_sep_norm,
        hq_z,
        speed_factor_norm,
    ):
        """2-phase drift with HQ and speed effects."""
        v_eff = v_base + v_hq * hq_z
        speed_penalty = 1 + speed_coef * (speed_factor_norm - 1)
        if t < t_occlusion:
            return v_eff * endpoint_sep_norm * speed_penalty
        else:
            return v_eff * v_occ_ratio * endpoint_sep_norm

    model_2phase_hq_speed = pyddm.gddm(
        drift=two_phase_drift_hq_speed,
        bound="B",
        starting_position="z",
        nondecision="ndt",
        parameters={
            "v_base": (0, 4),
            "v_hq": (-2, 2),
            "v_occ_ratio": (0, 1.0),
            "speed_coef": (-2, 2),
            "B": (0.5, 3),
            "z": (-0.3, 0.3),
            "ndt": (0.1, 0.8),
        },
        conditions=["t_occlusion", "endpoint_sep_norm", "hq_z", "speed_factor_norm"],
        T_dur=T_dur,
    )

    return {
        # Null models (no phase structure)
        "null": model_null,
        "null_hq": model_null_hq,
        "null_hq_speed": model_null_hq_speed,
        # Original 3-phase models (for backwards compatibility)
        "phase": model_phase,
        "phase_hq": model_hq,
        "phase_hq_urgency": model_urgency,
        "hq_bias": model_bias,
        "hq_phases": model_hq_phases,
        "full": model_full,
        # New 2-phase models (recommended)
        "2phase": model_2phase,
        "2phase_hq": model_2phase_hq,
        "2phase_speed": model_2phase_speed,
        "2phase_hq_speed": model_2phase_hq_speed,
    }


def fit_models(df_ddm, models_to_fit=["null", "phase", "phase_hq"], n_cpus=1):
    """
    Fit DDM models to data.

    Args:
        df_ddm: Prepared DDM dataframe
        models_to_fit: List of model names to fit
        n_cpus: Number of CPUs for parallelization

    Returns
    -------
        dict of fitted models with BIC/AIC
    """
    import pyddm

    print("=" * 80)
    print("FITTING DDM MODELS")
    print("=" * 80)

    # Note: RT outliers already filtered in prepare_ddm_data() using 2.5 SD threshold
    # Compute T_dur from data (max RT + buffer)
    max_rt = df_ddm["rt"].max()
    T_dur = np.ceil(max_rt) + 2.0
    print(f"Max RT in data: {max_rt:.2f}s -> Setting T_dur={T_dur:.1f}s")
    print("Note: Using simplex optimization for faster fitting (~5-15 min per model)")

    # Set parallel processing (requires pathos package)
    if n_cpus > 1:
        try:
            pyddm.set_N_cpus(n_cpus)
            print(f"Using {n_cpus} CPUs for fitting")
        except ImportError:
            print("Pathos not installed, using single CPU")
            n_cpus = 1
    else:
        print("Using single CPU for fitting")

    # Determine conditions based on model
    all_conditions = ["t_collision", "t_occlusion", "egress_strength", "hq_z"]

    # Create sample - need to handle conditions properly
    # For null model, we don't need conditions
    # For other models, we do

    models = define_models(T_dur=T_dur)
    results = {}

    for model_name in models_to_fit:
        print(f"\n{'=' * 60}")
        print(f"Fitting model: {model_name}")
        print(f"{'=' * 60}")

        model = models[model_name]

        # Determine which conditions this model needs
        # New 2-phase models use endpoint_sep_norm instead of egress_strength
        if model_name == "null":
            condition_cols = []
        elif model_name == "null_hq":
            condition_cols = ["hq_z"]
        elif model_name == "null_hq_speed":
            condition_cols = ["hq_z", "speed_factor_norm"]
        elif model_name == "phase":
            condition_cols = ["t_collision", "t_occlusion", "egress_strength"]
        elif model_name == "2phase":
            condition_cols = ["t_occlusion", "endpoint_sep_norm"]
        elif model_name == "2phase_hq":
            condition_cols = ["t_occlusion", "endpoint_sep_norm", "hq_z"]
        elif model_name == "2phase_speed":
            condition_cols = ["t_occlusion", "endpoint_sep_norm", "speed_factor_norm"]
        elif model_name == "2phase_hq_speed":
            condition_cols = [
                "t_occlusion",
                "endpoint_sep_norm",
                "hq_z",
                "speed_factor_norm",
            ]
        else:
            # Original 3-phase models
            condition_cols = ["t_collision", "t_occlusion", "egress_strength", "hq_z"]

        # Create sample - PyDDM infers conditions from all columns besides rt and choice
        # So we need to create a subset dataframe with only the columns we need
        required_cols = ["rt", "correct"] + condition_cols
        df_subset = df_ddm[required_cols].copy()

        sample = pyddm.Sample.from_pandas_dataframe(
            df_subset, rt_column_name="rt", choice_column_name="correct"
        )

        print(f"Sample: {len(sample)} trials")
        print(f"Conditions: {condition_cols}")

        # Fit model
        # Note: differential_evolution is thorough but slow (can take 30+ min per model)
        # Use "simplex" for faster fitting (1-5 min per model) with less optimization
        try:
            fitted = pyddm.fit_adjust_model(
                model=model,
                sample=sample,
                fitting_method="simplex",  # Changed from differential_evolution for speed
                verbose=False,  # Reduce output verbosity
            )

            # Extract fitted parameters using PyDDM 0.9.0 API
            param_names = fitted.get_model_parameter_names()
            param_values = fitted.get_model_parameters()
            n_params = len(param_values)

            # Create parameter dict
            param_dict = {}
            for name, val in zip(param_names, param_values):
                # Extract float value from Fitted object
                param_dict[name] = float(val)

            # Compute fit statistics using PyDDM 0.9.0 API
            # BIC = -2*LL + k*ln(n) where k = number of params, n = sample size
            bic = pyddm.get_model_loss(fitted, sample, lossfunction=pyddm.LossBIC)
            # AIC = -2*LL + 2*k (compute from likelihood)
            neg_ll = pyddm.get_model_loss(
                fitted, sample, lossfunction=pyddm.LossLikelihood
            )
            aic = 2 * neg_ll + 2 * n_params  # AIC = 2*(-LL) + 2k = 2*neg_ll + 2k

            print("\nFitted parameters:")
            for name, value in param_dict.items():
                print(f"  {name}: {value:.4f}")

            print("\nFit statistics:")
            print(f"  BIC: {bic:.2f}")
            print(f"  AIC: {aic:.2f}")
            print(f"  -LL: {neg_ll:.2f}")

            results[model_name] = {
                "model": fitted,
                "sample": sample,
                "bic": bic,
                "aic": aic,
                "neg_ll": neg_ll,
                "parameters": param_dict,
            }

        except Exception as e:
            print(f"ERROR fitting {model_name}: {e}")
            results[model_name] = {"error": str(e)}

    return results


def validate_fit_results(results, param_bounds=None):
    """
    Validate model fitting results against success criteria.

    Args:
        results: Dict of model results from fit_models()
        param_bounds: Optional dict of {param: (lower, upper)} bounds

    Returns
    -------
        validation_report: Dict with validation status for each model
    """
    print("\n" + "=" * 80)
    print("VALIDATING FIT RESULTS")
    print("=" * 80)

    # Default parameter bounds (from model definitions)
    if param_bounds is None:
        param_bounds = {
            "v": (-2, 4),
            "v_base": (0, 4),
            "v_pre": (0, 5),
            "v_post": (0, 4),
            "v_occ": (-1, 3),
            "v_occluded": (-1, 3),
            "v_hq": (-2, 2),
            "v_post_ratio": (0.2, 1.0),
            "v_occ_ratio": (0, 0.8),
            "B": (0.5, 3),
            "B_init": (0.5, 3),
            "z": (-0.4, 0.4),
            "z_base": (-0.3, 0.3),
            "z_hq": (-0.3, 0.3),
            "ndt": (0.1, 1.0),
            "nondectime": (0.1, 1.0),
            "collapse_rate": (0, 3),
        }

    validation_report = {}

    for model_name, result in results.items():
        print(f"\n--- {model_name} ---")
        checks = {}

        # Check 1: No fitting error
        if "error" in result:
            print(f"  FAIL: Fitting error - {result['error']}")
            checks["no_error"] = False
            validation_report[model_name] = {"passed": False, "checks": checks}
            continue
        checks["no_error"] = True

        # Check 2: Finite BIC/AIC/LL
        checks["finite_bic"] = np.isfinite(result["bic"])
        checks["finite_aic"] = np.isfinite(result["aic"])
        checks["finite_ll"] = np.isfinite(result["neg_ll"])

        if not all([checks["finite_bic"], checks["finite_aic"], checks["finite_ll"]]):
            print("  WARN: Non-finite fit statistics")

        # Check 3: Parameters within bounds (not at boundary)
        params_at_boundary = []
        for param, value in result["parameters"].items():
            if param in param_bounds:
                lower, upper = param_bounds[param]
                tolerance = 0.01 * (upper - lower)  # 1% of range
                if abs(value - lower) < tolerance or abs(value - upper) < tolerance:
                    params_at_boundary.append(param)

        checks["params_not_at_boundary"] = len(params_at_boundary) == 0
        if params_at_boundary:
            print(f"  WARN: Parameters at boundary: {params_at_boundary}")

        # Check 4: Interpretable drift rates (for phase models)
        params = result["parameters"]
        if "v_pre" in params and "v_post" in params:
            checks["v_pre_positive"] = params["v_pre"] > 0
            checks["v_pre_geq_v_post"] = params["v_pre"] >= params.get("v_post", 0)
            if not checks["v_pre_positive"]:
                print(f"  WARN: v_pre is negative ({params['v_pre']:.3f})")

        # Check 5: Reasonable non-decision time
        ndt_key = "ndt" if "ndt" in params else "nondectime"
        if ndt_key in params:
            ndt_val = params[ndt_key]
            checks["ndt_reasonable"] = 0.1 <= ndt_val <= 1.0
            if not checks["ndt_reasonable"]:
                print(f"  WARN: ndt outside typical range ({ndt_val:.3f}s)")

        # Overall pass
        critical_checks = ["no_error", "finite_bic", "finite_ll"]
        passed = all(checks.get(c, True) for c in critical_checks)

        validation_report[model_name] = {
            "passed": passed,
            "checks": checks,
            "warnings": [k for k, v in checks.items() if not v],
        }

        status = "PASS" if passed else "FAIL"
        n_warnings = len(validation_report[model_name]["warnings"])
        print(f"  Status: {status} ({n_warnings} warnings)")

    # Summary
    n_passed = sum(1 for r in validation_report.values() if r["passed"])
    n_total = len(validation_report)
    print(f"\n{'=' * 40}")
    print(f"VALIDATION SUMMARY: {n_passed}/{n_total} models passed")

    return validation_report


def compare_models(results):
    """Compare fitted models using BIC/AIC."""
    print("\n" + "=" * 80)
    print("MODEL COMPARISON")
    print("=" * 80)

    comparison = []
    for name, result in results.items():
        if "error" in result:
            continue
        comparison.append(
            {
                "model": name,
                "bic": result["bic"],
                "aic": result["aic"],
                "n_params": len(result["parameters"]),
            }
        )

    df_comparison = pd.DataFrame(comparison)
    df_comparison = df_comparison.sort_values("bic")

    # Add delta BIC
    best_bic = df_comparison["bic"].min()
    df_comparison["delta_bic"] = df_comparison["bic"] - best_bic

    print("\nModel comparison (sorted by BIC):")
    print(df_comparison.to_string(index=False))

    best_model = df_comparison.iloc[0]["model"]
    print(f"\nBest model: {best_model}")

    # Save comparison
    output_path = DATA_OUTPUT_DIR / "model_comparison.csv"
    df_comparison.to_csv(output_path, index=False)
    print(f"Saved comparison to: {output_path}")

    return df_comparison


# VISUALIZATION


def plot_parameter_forest(results, output_dir=OUTPUT_DIR):
    """
    Create forest plot showing fitted parameters with confidence intervals.

    Shows all fitted parameters across models for comparison.
    """
    fig, ax = plt.subplots(figsize=(12, 8))

    # Collect parameters from all models
    all_params = []
    y_positions = []
    y_labels = []
    colors = {
        "null": "gray",
        "phase": "blue",
        "phase_hq": "green",
        "phase_hq_urgency": "orange",
    }

    y_pos = 0
    for model_name, result in results.items():
        if "error" in result:
            continue

        params = result["parameters"]
        color = colors.get(model_name, "black")

        for param_name, value in params.items():
            all_params.append(
                {
                    "model": model_name,
                    "param": param_name,
                    "value": value,
                    "y_pos": y_pos,
                    "color": color,
                }
            )
            y_labels.append(f"{model_name}: {param_name}")
            y_positions.append(y_pos)
            y_pos += 1

        y_pos += 0.5  # Gap between models

    # Plot parameters
    for p in all_params:
        ax.barh(p["y_pos"], p["value"], color=p["color"], alpha=0.7, height=0.8)
        ax.text(
            p["value"] + 0.05, p["y_pos"], f"{p['value']:.3f}", va="center", fontsize=9
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=10)
    ax.set_xlabel("Parameter Value", fontsize=12)
    ax.set_title("DDM Fitted Parameters by Model", fontsize=14)
    ax.axvline(0, color="gray", linestyle="--", alpha=0.5)
    ax.invert_yaxis()

    plt.tight_layout()
    output_path = output_dir / "parameter_forest.png"
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"Saved: {output_path}")
    plt.close()

    return all_params


def plot_hq_drift_regression(results, df_ddm, output_dir=OUTPUT_DIR):
    """
    Plot regression of drift rate against HQ composite.

    Shows how the v_hq parameter predicts drift rate changes across HQ values.
    """
    # Check if phase_hq model was fit
    if "phase_hq" not in results or "error" in results["phase_hq"]:
        print("phase_hq model not available for HQ drift regression plot")
        return None

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    params = results["phase_hq"]["parameters"]
    v_base = params.get("v_base", 0)
    v_hq = params.get("v_hq", 0)

    # Plot 1: Predicted drift vs HQ
    ax = axes[0]
    hq_range = np.linspace(-2.5, 2.5, 100)
    drift_pred = v_base + v_hq * hq_range

    ax.plot(hq_range, drift_pred, "b-", linewidth=3, label="Predicted drift")
    ax.fill_between(
        hq_range, drift_pred - 0.3, drift_pred + 0.3, alpha=0.2, color="blue"
    )  # Placeholder uncertainty

    ax.axhline(
        v_base, color="gray", linestyle=":", alpha=0.7, label=f"v_base = {v_base:.3f}"
    )
    ax.axhline(0, color="red", linestyle="--", alpha=0.5, label="Zero drift")
    ax.axvline(0, color="gray", linestyle="-", alpha=0.3)

    ax.set_xlabel("HQ Composite (z-scored)", fontsize=12)
    ax.set_ylabel("Predicted Drift Rate (v)", fontsize=12)
    ax.set_title(f"HQ Effect on Drift Rate\nv_hq = {v_hq:.3f}", fontsize=14)
    ax.legend(loc="best")
    ax.grid(alpha=0.3)

    # Interpretation text
    if v_hq < 0:
        interpretation = "Higher HQ → Slower drift toward physics-aligned"
    else:
        interpretation = "Higher HQ → Faster drift toward physics-aligned"
    ax.text(
        0.05,
        0.95,
        interpretation,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    # Plot 2: Participant-level observed vs predicted
    ax = axes[1]

    # Get participant-level data
    participant_stats = (
        df_ddm.groupby("participant")
        .agg({"correct": "mean", "hq_z": "first", "HQ_composite": "first"})
        .reset_index()
    )

    # Predicted choice probability based on drift (simplified sigmoid approximation)
    # Higher drift → higher P(correct)
    predicted_drift = v_base + v_hq * participant_stats["hq_z"]

    ax.scatter(
        participant_stats["hq_z"],
        participant_stats["correct"],
        s=80,
        alpha=0.7,
        c="blue",
        label="Observed",
    )

    # Add trend line for observed
    from scipy import stats as sp_stats

    slope, intercept, r, p, se = sp_stats.linregress(
        participant_stats["hq_z"], participant_stats["correct"]
    )
    x_line = np.linspace(
        participant_stats["hq_z"].min(), participant_stats["hq_z"].max(), 100
    )
    ax.plot(
        x_line,
        intercept + slope * x_line,
        "b--",
        alpha=0.7,
        label=f"Observed trend (r={r:.3f})",
    )

    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5, label="Chance")
    ax.set_xlabel("HQ (z-scored)", fontsize=12)
    ax.set_ylabel("P(Aligned Choice)", fontsize=12)
    ax.set_title("Participant Choice Probability by HQ", fontsize=14)
    ax.legend(loc="best")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / "hq_drift_regression.png"
    plt.savefig(output_path, dpi=200)
    print(f"Saved: {output_path}")
    plt.close()

    return params


def plot_model_comparison_bic(results, output_dir=OUTPUT_DIR):
    """
    Create bar plot comparing models by BIC.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    model_names = []
    bic_values = []
    aic_values = []

    for name, result in results.items():
        if "error" in result:
            continue
        model_names.append(name)
        bic_values.append(result["bic"])
        aic_values.append(result["aic"])

    x = np.arange(len(model_names))
    width = 0.35

    bars1 = ax.bar(x - width / 2, bic_values, width, label="BIC", color="steelblue")
    bars2 = ax.bar(x + width / 2, aic_values, width, label="AIC", color="coral")

    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{height:.0f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    for bar in bars2:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{height:.0f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=11)
    ax.set_ylabel("Information Criterion Value", fontsize=12)
    ax.set_title("Model Comparison (Lower is Better)", fontsize=14)
    ax.legend()

    # Mark best model
    best_idx = np.argmin(bic_values)
    ax.annotate(
        "Best",
        xy=(x[best_idx] - width / 2, bic_values[best_idx]),
        xytext=(x[best_idx] - width / 2, bic_values[best_idx] - 200),
        ha="center",
        fontsize=10,
        color="green",
        arrowprops=dict(arrowstyle="->", color="green"),
    )

    plt.tight_layout()
    output_path = output_dir / "model_comparison_bic.png"
    plt.savefig(output_path, dpi=200)
    print(f"Saved: {output_path}")
    plt.close()


def plot_model_fit(results, model_name, df_ddm):
    """Plot model fit diagnostics."""
    if model_name not in results or "error" in results[model_name]:
        print(f"Cannot plot {model_name}: model not fitted")
        return

    import pyddm

    result = results[model_name]
    model = result["model"]
    sample = result["sample"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Use PyDDM's built-in plotting if available
    try:
        # RT distribution comparison
        ax = axes[0, 0]
        pyddm.plot.plot_fit_diagnostics(model, sample, fig=fig)
    except Exception as e:
        print(f"Could not use PyDDM plotting: {e}")
        # Manual plotting
        ax = axes[0, 0]
        ax.text(0.5, 0.5, "See RT distributions plot", ha="center", va="center")

    # Parameter values
    ax = axes[0, 1]
    params = result["parameters"]
    param_names = list(params.keys())
    param_values = list(params.values())

    y_pos = np.arange(len(param_names))
    ax.barh(y_pos, param_values, align="center")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(param_names)
    ax.set_xlabel("Parameter Value")
    ax.set_title(f"{model_name} Parameters")

    # Model comparison
    ax = axes[1, 0]
    ax.text(
        0.5,
        0.5,
        f"BIC: {result['bic']:.2f}\nAIC: {result['aic']:.2f}",
        ha="center",
        va="center",
        fontsize=14,
        transform=ax.transAxes,
    )
    ax.set_title(f"{model_name} Fit Statistics")
    ax.axis("off")

    # HQ effect (if applicable)
    ax = axes[1, 1]
    if "v_hq" in params:
        v_hq = params["v_hq"]
        v_base = params["v_base"]

        hq_range = np.linspace(-2, 2, 50)
        drift_pred = v_base + v_hq * hq_range

        ax.plot(hq_range, drift_pred, "b-", linewidth=2)
        ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
        ax.axhline(
            v_base,
            color="green",
            linestyle=":",
            alpha=0.7,
            label=f"v_base={v_base:.3f}",
        )
        ax.set_xlabel("HQ (z-scored)")
        ax.set_ylabel("Predicted Drift Rate")
        ax.set_title(f"HQ Effect on Drift (v_hq={v_hq:.3f})")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No HQ effect in this model", ha="center", va="center")
        ax.axis("off")

    plt.tight_layout()
    output_path = OUTPUT_DIR / f"model_fit_{model_name}.png"
    plt.savefig(output_path, dpi=200)
    print(f"Saved: {output_path}")
    plt.close()


def main(
    subconditions=None,
    models_to_fit=None,
    n_cpus=1,
    prepare_only=False,
    error_threshold=0.02,
    use_2phase=True,
):
    """
    Main analysis pipeline.

    Args:
        subconditions: List of subconditions to analyze. Default: ['egress']
                      Options: 'egress', 'egress+temporal', 'egress+overlap'
        models_to_fit: List of model names to fit. Default depends on use_2phase:
                      - 2-phase: ['null', '2phase', '2phase_hq']
                      - 3-phase: ['null', 'phase', 'phase_hq']
                      All options: 'null', 'phase', 'phase_hq', 'phase_hq_urgency',
                               'hq_bias', 'hq_phases', 'full',
                               '2phase', '2phase_hq', '2phase_speed', '2phase_hq_speed'
        n_cpus: Number of CPUs for parallel fitting (default 1)
        prepare_only: If True, only prepare data without fitting models
        error_threshold: Minimum |error| to include trial (default 0.02)
        use_2phase: If True (default), use new 2-phase models with endpoint_sep
    """
    # Set defaults
    if subconditions is None:
        subconditions = ["egress"]
    if models_to_fit is None:
        if use_2phase:
            models_to_fit = ["null", "2phase", "2phase_hq"]
        else:
            models_to_fit = ["null", "phase", "phase_hq"]

    print("\n" + "=" * 80)
    print("PYDDM ANALYSIS FOR PHYSICS PERCEPTION TASK")
    print("=" * 80)
    print(f"Subconditions: {subconditions}")
    print(f"Models to fit: {models_to_fit}")
    print(f"CPUs: {n_cpus}")
    print(f"Error threshold: {error_threshold}")
    print(f"Using 2-phase models: {use_2phase}")

    # Step 1: Prepare data
    print("\n[Step 1] Preparing data...")
    df_ddm = prepare_ddm_data(
        subconditions=subconditions,
        error_threshold=error_threshold,
        rt_ceiling=10.0,
        rt_floor=0.3,
        exclude_slow_trials=True,
    )

    if prepare_only:
        print("\n[prepare_only=True] Stopping after data preparation.")
        return df_ddm, None

    # Step 2: Check if PyDDM is installed
    print("\n[Step 2] Checking PyDDM installation...")
    if not check_pyddm_installed():
        print("\nPyDDM not installed. Skipping model fitting.")
        print("To install: pip install pyddm")
        print("\nData preparation complete.")
        return df_ddm, None

    # Step 3: Fit models
    print("\n[Step 3] Fitting DDM models...")
    results = fit_models(df_ddm, models_to_fit=models_to_fit, n_cpus=n_cpus)

    # Step 4: Validate fits
    print("\n[Step 4] Validating fit results...")
    validation = validate_fit_results(results)

    # Step 5: Compare models
    print("\n[Step 5] Comparing models...")
    comparison = compare_models(results)

    # Step 6: Create visualization plots
    print("\n[Step 6] Creating visualization plots...")

    # Parameter forest plot
    print("  Creating parameter forest plot...")
    plot_parameter_forest(results)

    # Model comparison BIC plot
    print("  Creating model comparison BIC plot...")
    plot_model_comparison_bic(results)

    # HQ drift regression plot (if phase_hq model available)
    print("  Creating HQ drift regression plot...")
    plot_hq_drift_regression(results, df_ddm)

    # Individual model fit diagnostics
    print("  Creating individual model fit plots...")
    for model_name in results:
        if "error" not in results[model_name]:
            plot_model_fit(results, model_name, df_ddm)

    # Step 7: Save results summary
    print("\n[Step 7] Saving results summary...")
    summary = {
        "n_trials": len(df_ddm),
        "n_participants": df_ddm["participant"].nunique(),
        "p_aligned": df_ddm["correct"].mean(),
        "mean_rt": df_ddm["rt"].mean(),
    }

    for model_name, result in results.items():
        if "error" not in result:
            summary[f"{model_name}_bic"] = result["bic"]
            summary[f"{model_name}_aic"] = result["aic"]
            for param, value in result["parameters"].items():
                summary[f"{model_name}_{param}"] = value

    summary_df = pd.DataFrame([summary])
    summary_path = DATA_OUTPUT_DIR / "ddm_results_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved summary to: {summary_path}")

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Data outputs: {DATA_OUTPUT_DIR}")

    return df_ddm, results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="PyDDM Analysis for Physics Perception Task"
    )
    parser.add_argument(
        "--subconditions",
        type=str,
        default="egress",
        help="Comma-separated subconditions (default: egress). "
        "Options: egress, egress+temporal, egress+overlap",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated model names. Default depends on --use-3phase. "
        "2-phase models: null, 2phase, 2phase_hq, 2phase_speed, 2phase_hq_speed. "
        "3-phase models: null, phase, phase_hq, phase_hq_urgency, hq_bias, hq_phases, full",
    )
    parser.add_argument(
        "--n-cpus",
        type=int,
        default=1,
        help="Number of CPUs for parallel fitting (default: 1)",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only prepare data, skip model fitting",
    )
    parser.add_argument(
        "--all-egress",
        action="store_true",
        help="Shortcut to run all egress-based subconditions: egress, egress+temporal, egress+overlap",
    )
    parser.add_argument(
        "--error-threshold",
        type=str,
        default="auto",
        help="Decision boundary for binary choice (default: auto). "
        'Options: "auto" (compute from data mean) or a float value.',
    )
    parser.add_argument(
        "--use-3phase",
        action="store_true",
        help="Use original 3-phase models instead of 2-phase (default: 2-phase)",
    )

    args = parser.parse_args()

    # Parse subconditions
    if args.all_egress:
        subconditions = ["egress", "egress+temporal", "egress+overlap"]
    else:
        subconditions = [s.strip() for s in args.subconditions.split(",")]

    # Parse models
    use_2phase = not args.use_3phase
    if args.models is not None:
        models_to_fit = [m.strip() for m in args.models.split(",")]
    else:
        models_to_fit = None  # Let main() choose defaults based on use_2phase

    # Parse error threshold
    if args.error_threshold.lower() == "auto":
        error_threshold = "auto"
    else:
        error_threshold = float(args.error_threshold)

    df_ddm, results = main(
        subconditions=subconditions,
        models_to_fit=models_to_fit,
        n_cpus=args.n_cpus,
        prepare_only=args.prepare_only,
        error_threshold=error_threshold,
        use_2phase=use_2phase,
    )
