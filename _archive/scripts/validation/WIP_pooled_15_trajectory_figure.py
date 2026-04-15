# -*- coding: utf-8 -*-
"""
WIP: Pooled 15° Trajectory Category Figure
==========================================

Generates a 3-panel figure showing HQ × Error regression for each trajectory
category (Perpendicular, Concordant, Opposing) at pooled 15° magnitude.

Output: figures/v5/by_subcondition/egress_crossover/regressions/pooled_15_trajectory_panel.png

Author: AM
Created: 2026-01-16
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Paths
DATA_FILE = PROJECT_ROOT / 'data' / 'human_v5' / 'human_data_cleaned.csv'
HQ_FILE = PROJECT_ROOT / 'data' / 'hallucinatory_quotient_scores.csv'
OUTPUT_DIR = PROJECT_ROOT / 'figures' / 'v5' / 'by_subcondition' / 'egress_crossover' / 'regressions'


def load_data():
    """Load and prepare data with HQ scores."""
    df = pd.read_csv(DATA_FILE)
    df['participant'] = df['participant'].astype(str)

    df_hq = pd.read_csv(HQ_FILE)
    df_hq['participant'] = df_hq['participant'].astype(str)

    if 'HQ_composite' not in df.columns:
        df = df.merge(df_hq[['participant', 'HQ_composite']], on='participant', how='left')

    return df


def main():
    print("=" * 80)
    print("POOLED 15° TRAJECTORY CATEGORY FIGURE")
    print("=" * 80)

    # Load data
    df = load_data()

    # Filter to pooled 15° trials (pure egress + crossover conditions)
    df_pooled_15 = df[
        ((df['subcondition'] == 'egress') & (df['egress'].abs() == 15.0)) |
        ((df['subcondition'] == 'egress+overlap') & (df['egress'].abs() == 15.0)) |
        ((df['subcondition'] == 'egress+temporal') & (df['egress'].abs() == 15.0))
    ].copy()

    print(f"Pooled 15° trials: {len(df_pooled_15)}")

    if 'trajectory_category' not in df_pooled_15.columns:
        print("ERROR: trajectory_category column not found")
        return

    # Z-score HQ
    hq_mean = df_pooled_15['HQ_composite'].mean()
    hq_std = df_pooled_15['HQ_composite'].std()
    df_pooled_15['HQ_z'] = (df_pooled_15['HQ_composite'] - hq_mean) / hq_std

    # Create 3-panel figure
    categories = ['Perpendicular', 'Concordant', 'Opposing']
    colors = {'Perpendicular': '#4292c6', 'Concordant': '#41ab5d', 'Opposing': '#ef3b2c'}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for idx, cat in enumerate(categories):
        ax = axes[idx]
        df_cat = df_pooled_15[df_pooled_15['trajectory_category'] == cat]

        if len(df_cat) == 0:
            ax.text(0.5, 0.5, f'No {cat} trials', ha='center', va='center',
                   transform=ax.transAxes, fontsize=12)
            ax.set_title(f'{cat}', fontsize=12, fontweight='bold')
            continue

        # Aggregate to participant level
        agg = df_cat.groupby('participant').agg({
            'error_raw_directional': 'mean',
            'HQ_z': 'first',
            'HQ_composite': 'first'
        }).reset_index().dropna()

        # Scatter plot
        ax.scatter(agg['HQ_z'], agg['error_raw_directional'],
                  alpha=0.6, s=60, c=colors[cat], edgecolors='white', linewidth=0.5)

        # Regression line
        if len(agg) > 2:
            slope, intercept, r, p, se = stats.linregress(agg['HQ_z'], agg['error_raw_directional'])
            x_line = np.linspace(agg['HQ_z'].min(), agg['HQ_z'].max(), 100)
            y_line = slope * x_line + intercept

            linewidth = 2.5 if p < 0.05 else 1.5
            linestyle = '-' if p < 0.05 else '--'
            ax.plot(x_line, y_line, color=colors[cat], linewidth=linewidth, linestyle=linestyle)

            # Stats annotation
            sig = '**' if p < 0.01 else ('*' if p < 0.05 else '')
            text_color = 'red' if p < 0.05 else 'black'
            ax.annotate(f'r = {r:+.3f}\np = {p:.3f}{sig}\nn = {len(agg)}',
                       xy=(0.95, 0.95), xycoords='axes fraction',
                       ha='right', va='top', fontsize=11,
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'),
                       color=text_color, fontweight='bold' if p < 0.05 else 'normal')

        # Reference line at 0
        ax.axhline(0, color='gray', linestyle='--', alpha=0.5, linewidth=1)

        ax.set_xlabel('HQ Composite (z-scored)', fontsize=11)
        ax.set_ylabel('Directional Error', fontsize=11)
        ax.set_title(f'{cat}\n(n = {len(df_cat)} trials)', fontsize=12, fontweight='bold')

    plt.suptitle('HQ × Directional Error by Trajectory Category\nPooled 15° (Pure Egress + Egress+Overlap + Egress+Temporal)',
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    # Save figure
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / 'pooled_15_trajectory_panel.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"\nSaved: {output_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()
