# -*- coding: utf-8 -*-
"""
Egress Trajectory Category Analysis (Jarring/Additive/Neutral)
==============================================================

Analyzes how egress manipulations interact with initial ball trajectory to create
"jarring" vs "additive" vs "neutral" physics changes.

Categories:
- Jarring: Egress pushes against the ball's initial horizontal momentum
- Additive: Egress pushes with the ball's initial horizontal momentum
- Neutral: Ball has no initial horizontal component (perpendicular launch, ~90°)

Author: AM
Date: 2025-12-17
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
import sys

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'scripts' / 'utils'))

# HQ color definitions (consistent with project standards)
HQ_COLORS = {
    'Low HQ': '#3498DB',   # Blue
    'High HQ': '#E74C3C',  # Red
    'Medium HQ': '#fd8d3c' # Orange (for k=3)
}

# Output directories
OUTPUT_DIR = PROJECT_ROOT / 'figures' / 'validation'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def classify_trajectory_category(michotte_angle, egress):
    """
    Classify the egress effect as jarring, additive, or neutral.

    Classification logic:
    - Neutral: michotte_angle = 90° (ball moving straight up, no horizontal bias)
    - For all other angles, the SIGN of michotte_angle indicates horizontal direction:
      - Positive angles (60°, 75°): Ball has rightward horizontal momentum
      - Negative angles (-60°, -75°): Ball has leftward horizontal momentum

    - Additive: Egress pushes in the same direction as horizontal momentum
      - Positive angle + Positive egress = Additive (both rightward)
      - Negative angle + Negative egress = Additive (both leftward)

    - Jarring: Egress opposes the horizontal momentum
      - Positive angle + Negative egress = Jarring (momentum right, egress left)
      - Negative angle + Positive egress = Jarring (momentum left, egress right)

    Parameters:
    -----------
    michotte_angle : float
        Initial trajectory angle in degrees. Sign indicates horizontal direction:
        - 90° = vertical (neutral)
        - Positive (60°, 75°) = rightward horizontal component
        - Negative (-60°, -75°) = leftward horizontal component
    egress : float
        Egress manipulation value (degrees)
        - Positive = rightward shift
        - Negative = leftward shift

    Returns:
    --------
    str : 'Jarring', 'Additive', or 'Neutral'
    """
    if pd.isna(michotte_angle) or pd.isna(egress):
        return 'Unknown'

    # If egress is 0, there's no manipulation
    if egress == 0:
        return 'No Egress'

    # Neutral: Only michotte_angle = 90° (strictly vertical, no horizontal bias)
    if michotte_angle == 90.0:
        return 'Neutral'

    # For non-vertical launches, use sign of michotte_angle to determine horizontal direction
    # Positive angles (60°, 75°): Ball has rightward horizontal momentum
    # Negative angles (-60°, -75°): Ball has leftward horizontal momentum

    if michotte_angle > 0:
        # Ball has rightward horizontal momentum (angles 60°, 75°)
        if egress > 0:
            return 'Additive'  # Egress pushes more right (same direction)
        else:
            return 'Jarring'   # Egress pushes left (opposes momentum)
    else:
        # Ball has leftward horizontal momentum (angles -60°, -75°)
        if egress < 0:
            return 'Additive'  # Egress pushes more left (same direction)
        else:
            return 'Jarring'   # Egress pushes right (opposes momentum)


def load_and_prepare_data():
    """Load and prepare data for analysis."""
    data_path = PROJECT_ROOT / 'data' / 'human_v5' / 'human_data_cleaned.csv'
    df = pd.read_csv(data_path)

    # Filter to egress-related subconditions
    egress_subconditions = ['egress', 'egress+overlap', 'egress+temporal']
    df_egress = df[df['subcondition'].isin(egress_subconditions)].copy()

    print(f"Loaded {len(df_egress)} egress-related trials")
    print(f"Subconditions: {df_egress['subcondition'].value_counts().to_dict()}")

    # Compute trajectory category
    df_egress['trajectory_category'] = df_egress.apply(
        lambda row: classify_trajectory_category(row['michotte_angle'], row['egress']),
        axis=1
    )

    # Compute absolute egress for grouping
    df_egress['abs_egress'] = df_egress['egress'].abs()

    # Print category distribution
    print(f"\nTrajectory category distribution:")
    print(df_egress['trajectory_category'].value_counts())

    # Print cross-tabulation
    print(f"\nCategory by michotte_angle:")
    print(pd.crosstab(df_egress['michotte_angle'], df_egress['trajectory_category']))

    return df_egress


def create_category_distribution_plot(df, output_path):
    """Create distribution plot showing category breakdown by egress level."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Filter out 'No Egress' and 'Unknown'
    df_valid = df[df['trajectory_category'].isin(['Jarring', 'Additive', 'Neutral'])]

    # Plot 1: Count by category and absolute egress
    ax = axes[0]
    category_order = ['Jarring', 'Neutral', 'Additive']
    colors = {'Jarring': '#e74c3c', 'Neutral': '#95a5a6', 'Additive': '#2ecc71'}

    pivot_counts = df_valid.pivot_table(
        index='abs_egress',
        columns='trajectory_category',
        values='participant',
        aggfunc='count'
    )[category_order]

    pivot_counts.plot(kind='bar', ax=ax, color=[colors[c] for c in category_order],
                     edgecolor='black', linewidth=1)
    ax.set_xlabel('Absolute Egress (°)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Trials', fontsize=12, fontweight='bold')
    ax.set_title('Trial Distribution by Egress Level and Category', fontsize=13, fontweight='bold')
    ax.legend(title='Category', fontsize=10)
    ax.set_xticklabels([f'{x:.1f}' for x in pivot_counts.index], rotation=0)
    ax.grid(axis='y', alpha=0.3)

    # Plot 2: Error by category and egress
    ax = axes[1]
    category_stats = df_valid.groupby(['abs_egress', 'trajectory_category'])['error_raw_directional'].agg(['mean', 'sem']).reset_index()

    for cat in category_order:
        cat_data = category_stats[category_stats['trajectory_category'] == cat]
        ax.errorbar(cat_data['abs_egress'], cat_data['mean'], yerr=cat_data['sem'],
                   marker='o', capsize=5, linewidth=2, markersize=8, color=colors[cat],
                   label=cat)

    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Absolute Egress (°)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Directional Error (normalized)', fontsize=12, fontweight='bold')
    ax.set_title('Directional Error by Category and Egress', fontsize=13, fontweight='bold')
    ax.legend(title='Category', fontsize=10)
    ax.grid(axis='y', alpha=0.3)

    plt.suptitle('Egress Trajectory Category Analysis', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def create_category_by_scale_plot(df, scale_col, scale_name, output_path):
    """Create plot showing category effects by scale group."""
    # Filter to valid categories
    df_valid = df[df['trajectory_category'].isin(['Jarring', 'Additive', 'Neutral'])].copy()

    # Determine scale groups
    if 'group' in scale_col.lower():
        group_col = scale_col
    else:
        # Try to find corresponding group column
        group_col = f'{scale_col}_group' if f'{scale_col}_group' in df.columns else None
        if group_col is None and scale_col.upper() == 'HQ':
            group_col = 'HQ_group'

    if group_col is None or group_col not in df.columns:
        print(f"Warning: Could not find group column for {scale_name}")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    category_order = ['Jarring', 'Neutral', 'Additive']
    cat_colors = {'Jarring': '#e74c3c', 'Neutral': '#95a5a6', 'Additive': '#2ecc71'}

    # Get unique groups
    groups = df_valid[group_col].dropna().unique()
    groups = sorted([g for g in groups if pd.notna(g)])

    # Plot 1: Error by category for each scale group
    ax = axes[0, 0]
    x = np.arange(len(category_order))
    width = 0.25

    for i, group in enumerate(groups):
        group_data = df_valid[df_valid[group_col] == group]
        means = [group_data[group_data['trajectory_category'] == cat]['error_raw_directional'].mean()
                for cat in category_order]
        sems = [group_data[group_data['trajectory_category'] == cat]['error_raw_directional'].sem()
               for cat in category_order]

        offset = (i - len(groups)/2 + 0.5) * width
        bars = ax.bar(x + offset, means, width, yerr=sems, label=group,
                     capsize=4, edgecolor='black', linewidth=1)

    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Trajectory Category', fontsize=11, fontweight='bold')
    ax.set_ylabel('Directional Error', fontsize=11, fontweight='bold')
    ax.set_title(f'Error by Category and {scale_name} Group', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(category_order)
    ax.legend(title=f'{scale_name} Group', fontsize=9)
    ax.grid(axis='y', alpha=0.3)

    # Plot 2: Error by absolute egress, separated by category, for each scale group
    ax = axes[0, 1]
    abs_egress_vals = sorted(df_valid['abs_egress'].unique())

    for cat in ['Jarring', 'Additive']:  # Skip neutral for clarity
        cat_data = df_valid[df_valid['trajectory_category'] == cat]
        for group in groups:
            group_cat_data = cat_data[cat_data[group_col] == group]
            means = [group_cat_data[group_cat_data['abs_egress'] == eg]['error_raw_directional'].mean()
                    for eg in abs_egress_vals]

            linestyle = '--' if cat == 'Jarring' else '-'
            marker = 'o' if 'High' in str(group) else 's'
            ax.plot(abs_egress_vals, means, marker=marker, linestyle=linestyle,
                   label=f'{group} ({cat})', linewidth=2, markersize=7)

    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Absolute Egress (°)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Directional Error', fontsize=11, fontweight='bold')
    ax.set_title(f'Error by Egress Level: {scale_name} × Category', fontsize=12, fontweight='bold')
    ax.legend(fontsize=8, loc='best')
    ax.grid(axis='y', alpha=0.3)

    # Plot 3: Confidence by category and scale group
    ax = axes[1, 0]
    x = np.arange(len(category_order))

    for i, group in enumerate(groups):
        group_data = df_valid[df_valid[group_col] == group]
        means = [group_data[group_data['trajectory_category'] == cat]['slider.response'].mean()
                for cat in category_order]
        sems = [group_data[group_data['trajectory_category'] == cat]['slider.response'].sem()
               for cat in category_order]

        offset = (i - len(groups)/2 + 0.5) * width
        bars = ax.bar(x + offset, means, width, yerr=sems, label=group,
                     capsize=4, edgecolor='black', linewidth=1)

    ax.set_xlabel('Trajectory Category', fontsize=11, fontweight='bold')
    ax.set_ylabel('Confidence Rating', fontsize=11, fontweight='bold')
    ax.set_title(f'Confidence by Category and {scale_name} Group', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(category_order)
    ax.legend(title=f'{scale_name} Group', fontsize=9)
    ax.grid(axis='y', alpha=0.3)

    # Plot 4: Heatmap of error by category × egress × scale
    ax = axes[1, 1]

    # Create combined label for heatmap
    df_valid['cat_group'] = df_valid['trajectory_category'] + ' (' + df_valid[group_col].astype(str) + ')'

    pivot_error = df_valid.pivot_table(
        values='error_raw_directional',
        index='cat_group',
        columns='abs_egress',
        aggfunc='mean'
    )

    sns.heatmap(pivot_error, annot=True, fmt='.3f', cmap='RdBu_r', center=0,
               ax=ax, cbar_kws={'label': 'Mean Error'}, linewidths=0.5)
    ax.set_title(f'Error: Category × Egress × {scale_name}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Absolute Egress (°)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Category (Group)', fontsize=11, fontweight='bold')

    plt.suptitle(f'Trajectory Category Analysis by {scale_name}', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def create_signed_egress_category_plot(df, output_path):
    """Create plot showing signed egress effects by category."""
    # Filter to valid categories
    df_valid = df[df['trajectory_category'].isin(['Jarring', 'Additive', 'Neutral'])].copy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    category_order = ['Jarring', 'Neutral', 'Additive']
    cat_colors = {'Jarring': '#e74c3c', 'Neutral': '#95a5a6', 'Additive': '#2ecc71'}

    # Plot 1: Error by signed egress, colored by category
    ax = axes[0]
    egress_vals = sorted(df_valid['egress'].unique())

    for cat in category_order:
        cat_data = df_valid[df_valid['trajectory_category'] == cat]
        cat_egress_vals = sorted(cat_data['egress'].unique())
        means = [cat_data[cat_data['egress'] == eg]['error_raw_directional'].mean()
                for eg in cat_egress_vals]
        sems = [cat_data[cat_data['egress'] == eg]['error_raw_directional'].sem()
               for eg in cat_egress_vals]

        ax.errorbar(cat_egress_vals, means, yerr=sems, marker='o', capsize=4,
                   linewidth=2, markersize=8, color=cat_colors[cat], label=cat)

    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Signed Egress (°)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Directional Error', fontsize=12, fontweight='bold')
    ax.set_title('Error by Signed Egress and Category', fontsize=13, fontweight='bold')
    ax.legend(title='Category', fontsize=10)
    ax.grid(alpha=0.3)

    # Plot 2: Category × Michotte angle crosstab
    ax = axes[1]
    crosstab = pd.crosstab(df_valid['michotte_angle'], df_valid['trajectory_category'],
                          normalize='index')[category_order] * 100

    crosstab.plot(kind='bar', ax=ax, color=[cat_colors[c] for c in category_order],
                 edgecolor='black', linewidth=1, width=0.8)
    ax.set_xlabel('Michotte Angle (°)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage of Trials (%)', fontsize=12, fontweight='bold')
    ax.set_title('Category Distribution by Launch Angle', fontsize=13, fontweight='bold')
    ax.legend(title='Category', fontsize=10)
    ax.set_xticklabels([f'{x:.0f}' for x in crosstab.index], rotation=0)
    ax.grid(axis='y', alpha=0.3)

    plt.suptitle('Egress × Launch Angle Category Analysis', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def create_hq_category_boxplot(df, output_path):
    """Create boxplot showing error distribution by HQ group and category."""
    # Filter to valid categories
    df_valid = df[df['trajectory_category'].isin(['Jarring', 'Additive', 'Neutral'])].copy()

    # Check HQ group column
    hq_col = 'HQ_group'
    if hq_col not in df_valid.columns:
        print(f"Warning: {hq_col} not found")
        return

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    category_order = ['Jarring', 'Neutral', 'Additive']
    abs_egress_vals = sorted(df_valid['abs_egress'].unique())

    for i, abs_eg in enumerate(abs_egress_vals):
        row = i // 3
        col = i % 3
        ax = axes[row, col]

        data_eg = df_valid[df_valid['abs_egress'] == abs_eg]

        # Create boxplot data
        bp_data = []
        bp_labels = []
        bp_colors = []

        for cat in category_order:
            for hq in ['Low HQ', 'High HQ']:
                subset = data_eg[(data_eg['trajectory_category'] == cat) &
                                (data_eg[hq_col] == hq)]['error_raw_directional']
                if len(subset) > 0:
                    bp_data.append(subset)
                    bp_labels.append(f'{cat[:3]}\n{hq[:4]}')
                    bp_colors.append(HQ_COLORS.get(hq, 'gray'))

        if bp_data:
            bp = ax.boxplot(bp_data, labels=bp_labels, patch_artist=True, showfliers=False)
            for patch, color in zip(bp['boxes'], bp_colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

        ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax.set_title(f'Egress = ±{abs_eg:.1f}°', fontsize=11, fontweight='bold')
        ax.set_ylabel('Directional Error' if col == 0 else '')
        ax.grid(axis='y', alpha=0.3)
        ax.tick_params(axis='x', labelsize=8)

    # Hide unused subplot if only 3 egress levels
    if len(abs_egress_vals) < 6:
        for i in range(len(abs_egress_vals), 6):
            axes.flatten()[i].set_visible(False)

    plt.suptitle('Error Distribution: Category × HQ Group × Egress Level',
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def run_statistical_tests(df):
    """Run statistical tests on category effects."""
    # Filter to valid categories
    df_valid = df[df['trajectory_category'].isin(['Jarring', 'Additive', 'Neutral'])].copy()

    print("\n" + "="*80)
    print("STATISTICAL ANALYSIS")
    print("="*80)

    # 1. Category main effect
    print("\n1. Category Main Effect (Kruskal-Wallis):")
    categories = ['Jarring', 'Additive', 'Neutral']
    category_data = [df_valid[df_valid['trajectory_category'] == cat]['error_raw_directional']
                    for cat in categories]
    h_stat, p_val = stats.kruskal(*category_data)
    print(f"   H = {h_stat:.3f}, p = {p_val:.4f}")

    # 2. Pairwise comparisons
    print("\n2. Pairwise Comparisons (Mann-Whitney U):")
    for i, cat1 in enumerate(categories):
        for cat2 in categories[i+1:]:
            data1 = df_valid[df_valid['trajectory_category'] == cat1]['error_raw_directional']
            data2 = df_valid[df_valid['trajectory_category'] == cat2]['error_raw_directional']
            u_stat, p_val = stats.mannwhitneyu(data1, data2, alternative='two-sided')
            print(f"   {cat1} vs {cat2}: U = {u_stat:.1f}, p = {p_val:.4f}")

    # 3. Category × HQ interaction
    print("\n3. Category × HQ Group Interaction:")
    for cat in categories:
        cat_data = df_valid[df_valid['trajectory_category'] == cat]
        low_hq = cat_data[cat_data['HQ_group'] == 'Low HQ']['error_raw_directional']
        high_hq = cat_data[cat_data['HQ_group'] == 'High HQ']['error_raw_directional']
        if len(low_hq) > 0 and len(high_hq) > 0:
            u_stat, p_val = stats.mannwhitneyu(low_hq, high_hq, alternative='two-sided')
            print(f"   {cat}: Low vs High HQ: U = {u_stat:.1f}, p = {p_val:.4f}")
            print(f"      Low HQ mean = {low_hq.mean():.4f}, High HQ mean = {high_hq.mean():.4f}")

    # 4. Descriptive statistics by category
    print("\n4. Descriptive Statistics by Category:")
    desc_stats = df_valid.groupby('trajectory_category').agg({
        'error_raw_directional': ['mean', 'std', 'count'],
        'slider.response': ['mean', 'std']
    }).round(4)
    print(desc_stats)

    return desc_stats


def main():
    """Main analysis pipeline."""
    print("="*80)
    print("EGRESS TRAJECTORY CATEGORY ANALYSIS")
    print("Jarring / Additive / Neutral Classification")
    print("="*80)

    # Load and prepare data
    print("\n1. Loading and preparing data...")
    df = load_and_prepare_data()

    # Create plots
    print("\n2. Creating visualizations...")

    # Main distribution plot
    create_category_distribution_plot(
        df,
        OUTPUT_DIR / 'DRAFT_egress_trajectory_category_distribution.png'
    )

    # Signed egress plot
    create_signed_egress_category_plot(
        df,
        OUTPUT_DIR / 'DRAFT_egress_category_signed.png'
    )

    # HQ boxplot
    create_hq_category_boxplot(
        df,
        OUTPUT_DIR / 'DRAFT_egress_category_hq_boxplot.png'
    )

    # Scale-specific plots
    scales = [
        ('HQ', 'HQ_group'),
        ('CAPS', 'caps_group'),
        ('PDI', 'pdi_group'),
        ('SPQ', 'spq_group'),
    ]

    for scale_name, scale_col in scales:
        if scale_col in df.columns:
            create_category_by_scale_plot(
                df,
                scale_col,
                scale_name,
                OUTPUT_DIR / f'DRAFT_egress_category_by_{scale_name.lower()}.png'
            )

    # Run statistical tests
    print("\n3. Running statistical tests...")
    stats_results = run_statistical_tests(df)

    # Save processed data
    output_csv = OUTPUT_DIR / 'egress_trajectory_category_data.csv'
    df.to_csv(output_csv, index=False)
    print(f"\nSaved processed data: {output_csv}")

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"\nOutput files saved to: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()
