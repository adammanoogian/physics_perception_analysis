# -*- coding: utf-8 -*-
"""
Compare Trajectory Classification Systems
==========================================

Verifies that both trajectory classification approaches produce consistent results:
1. WIP_egress_trajectory_category_analysis.py (Jarring/Additive/Neutral)
2. 04.2_analyze_egress_trajectory_shift.py (Opposing/Concordant/Perpendicular)

After fix: Both should use strict 90° for perpendicular/neutral classification.

Author: AM
Date: 2025-12-30
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'scripts' / 'utils'))

# ============================================================================
# Classification Function 1: From WIP_egress_trajectory_category_analysis.py
# ============================================================================
def classify_trajectory_category_v1(michotte_angle, egress):
    """
    Original classification: Jarring/Additive/Neutral
    Uses michotte_angle (collision angle) directly.
    Neutral = exactly 90°
    """
    if pd.isna(michotte_angle) or pd.isna(egress):
        return 'Unknown'

    if egress == 0:
        return 'No Egress'

    # Neutral: Only michotte_angle = 90° (strictly vertical, no horizontal bias)
    if michotte_angle == 90.0:
        return 'Neutral'

    # For non-vertical launches, use sign of michotte_angle
    # Positive angles (60°, 75°): Ball has rightward horizontal momentum
    # Negative angles (-60°, -75°): Ball has leftward horizontal momentum
    if michotte_angle > 0:
        if egress > 0:
            return 'Additive'  # Same direction
        else:
            return 'Jarring'   # Opposes momentum
    else:
        if egress < 0:
            return 'Additive'  # Same direction
        else:
            return 'Jarring'   # Opposes momentum


# ============================================================================
# Classification Function 2: From 04.2_analyze_egress_trajectory_shift.py
# (Updated to use strict 90°)
# ============================================================================
def normalize_angle_to_180(angle):
    """Normalize angle to [-180, 180] range."""
    while angle > 180:
        angle -= 360
    while angle < -180:
        angle += 360
    return angle


def classify_egress_direction_v2(launch_angle, egress):
    """
    Updated classification: Opposing/Concordant/Perpendicular
    Uses sign matching between launch_angle and egress.
    Strict 90 deg for perpendicular.
    """
    if np.isnan(launch_angle) or np.isnan(egress):
        return 'Unknown'

    # Check if launch angle is exactly perpendicular (90 deg or -90 deg)
    if launch_angle == 90.0 or launch_angle == -90.0:
        return 'Perpendicular'

    # Classification based on sign matching:
    # Same sign = egress reinforces horizontal bias (Concordant)
    # Opposite sign = egress opposes horizontal bias (Opposing)

    if launch_angle > 0:
        # Positive launch (60 deg, 75 deg) = rightward bias
        if egress > 0:
            return 'Concordant'   # Egress also shifts right
        else:
            return 'Opposing'     # Egress shifts left (opposes rightward bias)
    else:
        # Negative launch (-60 deg, -75 deg) = leftward bias
        if egress < 0:
            return 'Concordant'   # Egress also shifts left
        else:
            return 'Opposing'     # Egress shifts right (opposes leftward bias)


# ============================================================================
# Mapping between classification systems
# ============================================================================
CATEGORY_MAPPING = {
    'Neutral': 'Perpendicular',
    'Additive': 'Concordant',
    'Jarring': 'Opposing',
    'No Egress': 'No Egress',
    'Unknown': 'Unknown'
}


def main():
    print("=" * 80)
    print("COMPARING TRAJECTORY CLASSIFICATION SYSTEMS")
    print("=" * 80)

    # Load data
    data_path = PROJECT_ROOT / 'data' / 'human_v5' / 'human_data_cleaned.csv'
    df = pd.read_csv(data_path)

    # Filter to egress subconditions
    egress_subconditions = ['egress', 'egress+overlap', 'egress+temporal']
    df_egress = df[df['subcondition'].isin(egress_subconditions)].copy()

    print(f"\nLoaded {len(df_egress)} egress-related trials")

    # Apply both classifications
    print("\n1. Applying classifications...")

    # V1: Uses michotte_angle directly
    df_egress['category_v1'] = df_egress.apply(
        lambda row: classify_trajectory_category_v1(row['michotte_angle'], row['egress']),
        axis=1
    )

    # V2: Uses michotte_angle as launch_angle (they should be equivalent for our data)
    df_egress['category_v2'] = df_egress.apply(
        lambda row: classify_egress_direction_v2(row['michotte_angle'], row['egress']),
        axis=1
    )

    # Map V1 to V2 terminology for comparison
    df_egress['category_v1_mapped'] = df_egress['category_v1'].map(CATEGORY_MAPPING)

    # Compare results
    print("\n2. Comparison Results:")
    print("-" * 80)

    # Check agreement
    agreement = (df_egress['category_v1_mapped'] == df_egress['category_v2']).sum()
    total = len(df_egress)
    pct = agreement / total * 100

    print(f"\nAgreement: {agreement}/{total} ({pct:.1f}%)")

    # Show crosstab
    print("\n3. Cross-tabulation (V1 mapped -> V2):")
    crosstab = pd.crosstab(df_egress['category_v1_mapped'], df_egress['category_v2'], margins=True)
    print(crosstab)

    # Show distribution by classification
    print("\n4. Category distributions:")
    print("\nV1 (Jarring/Additive/Neutral):")
    print(df_egress['category_v1'].value_counts())

    print("\nV2 (Opposing/Concordant/Perpendicular):")
    print(df_egress['category_v2'].value_counts())

    # Show any mismatches
    mismatches = df_egress[df_egress['category_v1_mapped'] != df_egress['category_v2']]
    if len(mismatches) > 0:
        print(f"\n5. MISMATCHES FOUND: {len(mismatches)}")
        print(mismatches[['michotte_angle', 'egress', 'category_v1', 'category_v1_mapped', 'category_v2']].head(20))
    else:
        print("\n5. NO MISMATCHES - Classifications are equivalent!")

    # Show distribution by michotte_angle and egress
    print("\n6. Category distribution by michotte_angle (V2 classification):")
    print(pd.crosstab(df_egress['michotte_angle'], df_egress['category_v2']))

    print("\n7. Category distribution by egress level (V2 classification):")
    print(pd.crosstab(df_egress['egress'], df_egress['category_v2']))

    # Summary table matching report format
    print("\n8. Summary Table (matching report Table 7c format):")
    summary = df_egress.groupby(['egress', 'category_v2']).size().unstack(fill_value=0)
    print(summary)

    print("\n" + "=" * 80)
    print("COMPARISON COMPLETE")
    print("=" * 80)

    return df_egress


if __name__ == '__main__':
    df_result = main()
