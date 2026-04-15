from __future__ import annotations

import numpy as np


# Convert the vector in 'mouse_physics.x' into two floats and take the last one
def extract_last_float(vec):
    try:
        # Assume the vector is in the format "[float1, float2]"
        vec = vec.strip("[]")
        numbers = [float(num.strip()) for num in vec.split(",")]
        return numbers[-1] if numbers else np.nan
    except Exception:
        return np.nan


def mouse_time_diff(vec):
    try:
        # Assume the vector is in the format "[float1, float2]"
        vec = vec.strip("[]")
        numbers = [float(num.strip()) for num in vec.split(",")]
        return numbers[-1] - numbers[0] if len(numbers) > 1 else np.nan
    except Exception:
        return np.nan


def remove_outliers(df, column, threshold=3):
    """
    Remove outliers from a DataFrame based on the Z-score method.
    """
    mean = df[column].mean()
    std = df[column].std()
    z_scores = (df[column] - mean) / std
    initial_count = len(df)
    filtered_df = df[abs(z_scores) < threshold]
    final_count = len(filtered_df)
    percentage_removed = ((initial_count - final_count) / initial_count) * 100
    print(
        f"Removed {percentage_removed:.2f}% of rows from '{column}' based on outlier removal."
    )
    return df[abs(z_scores) < threshold]


def compute_error_from_physics_improved(
    prediction_x, physics_aligned_x, physics_violating_x, epsilon_threshold=0.01
):
    """
    Improved calculation of error_from_physics metric that handles near-zero denominators.

    When physics_aligned and physics_violating endpoints are very close (< epsilon_threshold),
    returns the ABSOLUTE ERROR from the midpoint instead of directional error.

    When endpoints are well-separated, allows values beyond [-1, 1] to capture overshooting.

    Args:
        prediction_x: Predicted x-coordinate (mouse click or model belief)
        physics_aligned_x: Physics-consistent (correct) endpoint x-coordinate
        physics_violating_x: Physics-violating (incorrect) endpoint x-coordinate
        epsilon_threshold: Threshold below which endpoints are considered identical (default 0.01)

    Returns
    -------
        error_from_physics: When endpoints separated: directional bias (can exceed [-1,1] for overshooting)
                           When endpoints near-identical: signed error from midpoint (preserves directionality)
    """
    # Convert to numpy arrays for vectorized operations
    pred = np.asarray(prediction_x)
    aligned = np.asarray(physics_aligned_x)
    violating = np.asarray(physics_violating_x)

    # Denominator: distance between aligned and violating endpoints
    denominator = np.abs(aligned - violating)

    # Calculate midpoint for signed error when endpoints are near-identical
    midpoint = (aligned + violating) / 2

    # For near-identical endpoints: use signed error from midpoint
    # Positive = predicted to the right, Negative = predicted to the left
    # This preserves directionality to see if errors are normally distributed
    signed_error_from_midpoint = pred - midpoint

    # For separated endpoints: use directional error (allows overshooting)
    # Vector from violating to aligned endpoint
    direction_D_to_C = aligned - violating
    # Distance from violating to prediction
    distance_from_D = pred - violating
    # Directional error - NO clamping, allows values beyond [-1, 1]
    directional_error = (distance_from_D * np.sign(direction_D_to_C)) / denominator

    # Choose which metric to use based on endpoint separation
    error_from_physics = np.where(
        denominator < epsilon_threshold,
        signed_error_from_midpoint,  # Use signed error from midpoint when endpoints near-identical
        directional_error,  # Use directional error when endpoints separated
    )

    return error_from_physics


def compute_normalized_preference_strength(
    pref_strength, c_final_x, d_final_x, c_final_y, d_final_y, epsilon=0.01
):
    """
    Compute normalized preference strength with proper division protection.

    Args:
        pref_strength: Raw preference strength value
        c_final_x, d_final_x: X coordinates of C and D endpoints
        c_final_y, d_final_y: Y coordinates of C and D endpoints
        epsilon: Minimum separation threshold (default 0.01)

    Returns
    -------
        Normalized preference strength (or 0 when endpoints are too close)
    """
    # Calculate Euclidean distance between C and D endpoints
    cd_separation = np.sqrt((d_final_x - c_final_x) ** 2 + (d_final_y - c_final_y) ** 2)

    # When separation is below threshold, return 0 (undefined preference)
    # Otherwise, compute normalized strength with epsilon protection
    pref_strength_normalized = np.where(
        cd_separation < epsilon,
        0.0,  # Set to 0 when endpoints are nearly identical
        pref_strength / (cd_separation + epsilon),
    )

    return pref_strength_normalized
