"""
Validation Analysis: HQ Quartile Effects on Egress Error

Purpose:
    Analyze whether HQ effects on egress error are driven by extreme scorers
    or show linear trends across the full HQ distribution.

Approach:
    - Split HQ into quartiles (Q1-Q4)
    - Compare error patterns across quartiles for each egress level
    - Test for linear trends and extreme group effects

Output:
    - figures/validation/DRAFT_hq_quartile_egress_analysis.png
    - data/human_v5/analysis_outputs/validation/hq_quartile_egress_stats.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from scipy.stats import f_oneway, kruskal
import warnings
warnings.filterwarnings('ignore')

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT
FIGURE_DIR = PROJECT_ROOT / "figures" / "v5"


def load_data():
    """Load trial data (HQ scores already merged in cleaned data)"""
    data_path = BASE_DIR / "data" / "human_v5" / "human_data_cleaned.csv"
    df = pd.read_csv(data_path)
    return df


def create_hq_quartiles(df):
    """Create HQ quartile groups"""
    # Get unique participants with their HQ scores
    participant_hq = df.groupby('participant')['HQ_composite'].first()

    # Calculate quartile cutoffs
    q1_cutoff = participant_hq.quantile(0.25)
    q2_cutoff = participant_hq.quantile(0.50)
    q3_cutoff = participant_hq.quantile(0.75)

    print(f"\nHQ Quartile Cutoffs:")
    print(f"  Q1 (0-25%):  HQ <= {q1_cutoff:.2f}")
    print(f"  Q2 (25-50%): {q1_cutoff:.2f} < HQ <= {q2_cutoff:.2f}")
    print(f"  Q3 (50-75%): {q2_cutoff:.2f} < HQ <= {q3_cutoff:.2f}")
    print(f"  Q4 (75-100%): HQ > {q3_cutoff:.2f}")

    # Assign quartiles
    def assign_quartile(hq):
        if hq <= q1_cutoff:
            return 'Q1'
        elif hq <= q2_cutoff:
            return 'Q2'
        elif hq <= q3_cutoff:
            return 'Q3'
        else:
            return 'Q4'

    df['HQ_quartile'] = df['HQ_composite'].apply(assign_quartile)

    # Print sample sizes
    print("\nParticipant counts by quartile:")
    quartile_counts = df.groupby(['participant', 'HQ_quartile']).size().reset_index().groupby('HQ_quartile').size()
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        print(f"  {q}: n={quartile_counts.get(q, 0)}")

    return df


def compute_cohens_d(group1, group2):
    """Calculate Cohen's d effect size"""
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    return (np.mean(group1) - np.mean(group2)) / pooled_std


def run_quartile_analysis(df):
    """Run statistical analysis across quartiles for each egress level"""
    egress_levels = [-15, -7.5, -4.5, 4.5, 7.5, 15]

    results = []

    for egress_val in egress_levels:
        df_level = df[df['egress'] == egress_val].copy()

        if len(df_level) == 0:
            continue

        # Get error by quartile
        q1_error = df_level[df_level['HQ_quartile'] == 'Q1']['error_raw_directional']
        q2_error = df_level[df_level['HQ_quartile'] == 'Q2']['error_raw_directional']
        q3_error = df_level[df_level['HQ_quartile'] == 'Q3']['error_raw_directional']
        q4_error = df_level[df_level['HQ_quartile'] == 'Q4']['error_raw_directional']

        # ANOVA across all quartiles
        f_stat, p_anova = f_oneway(q1_error, q2_error, q3_error, q4_error)

        # Kruskal-Wallis (non-parametric alternative)
        h_stat, p_kruskal = kruskal(q1_error, q2_error, q3_error, q4_error)

        # Q1 vs Q4 comparison
        t_stat, p_q1_q4 = stats.ttest_ind(q1_error, q4_error)
        cohens_d_q1_q4 = compute_cohens_d(q1_error, q4_error)

        # Q4 vs others
        q_others = pd.concat([q1_error, q2_error, q3_error])
        t_stat_q4_others, p_q4_others = stats.ttest_ind(q4_error, q_others)
        cohens_d_q4_others = compute_cohens_d(q4_error, q_others)

        # Linear trend test (treat quartiles as ordinal)
        quartile_map = {'Q1': 1, 'Q2': 2, 'Q3': 3, 'Q4': 4}
        df_level_copy = df_level.copy()
        df_level_copy['quartile_numeric'] = df_level_copy['HQ_quartile'].map(quartile_map)
        r_trend, p_trend = stats.pearsonr(
            df_level_copy['quartile_numeric'],
            df_level_copy['error_raw_directional']
        )

        results.append({
            'egress': egress_val,
            'Q1_mean': q1_error.mean(),
            'Q1_sem': q1_error.sem(),
            'Q1_n': len(q1_error),
            'Q2_mean': q2_error.mean(),
            'Q2_sem': q2_error.sem(),
            'Q2_n': len(q2_error),
            'Q3_mean': q3_error.mean(),
            'Q3_sem': q3_error.sem(),
            'Q3_n': len(q3_error),
            'Q4_mean': q4_error.mean(),
            'Q4_sem': q4_error.sem(),
            'Q4_n': len(q4_error),
            'anova_f': f_stat,
            'anova_p': p_anova,
            'kruskal_h': h_stat,
            'kruskal_p': p_kruskal,
            'q1_vs_q4_t': t_stat,
            'q1_vs_q4_p': p_q1_q4,
            'q1_vs_q4_d': cohens_d_q1_q4,
            'q4_vs_others_t': t_stat_q4_others,
            'q4_vs_others_p': p_q4_others,
            'q4_vs_others_d': cohens_d_q4_others,
            'linear_trend_r': r_trend,
            'linear_trend_p': p_trend
        })

    return pd.DataFrame(results)


def create_visualization(df, stats_df):
    """Create 4-panel figure showing quartile effects"""
    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    egress_levels = [-15, -7.5, -4.5, 4.5, 7.5, 15]
    quartile_colors = {
        'Q1': '#4292c6',  # Blue (low HQ)
        'Q2': '#6baed6',  # Light blue
        'Q3': '#fc9272',  # Light red
        'Q4': '#ef3b2c'   # Red (high HQ)
    }

    # Panel 1: Mean error by quartile for each egress level (grouped bar chart)
    ax1 = fig.add_subplot(gs[0, 0])

    x_pos = np.arange(len(egress_levels))
    width = 0.2

    for i, q in enumerate(['Q1', 'Q2', 'Q3', 'Q4']):
        means = [stats_df[stats_df['egress'] == e][f'{q}_mean'].values[0] for e in egress_levels]
        sems = [stats_df[stats_df['egress'] == e][f'{q}_sem'].values[0] for e in egress_levels]

        ax1.bar(x_pos + i * width, means, width,
                yerr=sems, label=q, color=quartile_colors[q],
                capsize=5, alpha=0.8)

    ax1.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax1.set_xlabel('Egress Level (degrees)', fontsize=18, fontweight='bold')
    ax1.set_ylabel('Mean Error (degrees)', fontsize=18, fontweight='bold')
    ax1.set_title('Panel A: Mean Error by HQ Quartile', fontsize=21, fontweight='bold', pad=20)
    ax1.set_xticks(x_pos + 1.5 * width)
    ax1.set_xticklabels([str(e) for e in egress_levels], fontsize=15)
    ax1.tick_params(axis='y', labelsize=15)
    ax1.legend(title='HQ Quartile', fontsize=14, title_fontsize=16, frameon=True)
    ax1.grid(axis='y', alpha=0.3)

    # Panel 2: Q1 vs Q4 comparison with effect sizes
    ax2 = fig.add_subplot(gs[0, 1])

    x_pos = np.arange(len(egress_levels))
    width = 0.35

    q1_means = [stats_df[stats_df['egress'] == e]['Q1_mean'].values[0] for e in egress_levels]
    q1_sems = [stats_df[stats_df['egress'] == e]['Q1_sem'].values[0] for e in egress_levels]
    q4_means = [stats_df[stats_df['egress'] == e]['Q4_mean'].values[0] for e in egress_levels]
    q4_sems = [stats_df[stats_df['egress'] == e]['Q4_sem'].values[0] for e in egress_levels]

    ax2.bar(x_pos - width/2, q1_means, width, yerr=q1_sems,
            label='Q1 (Low HQ)', color=quartile_colors['Q1'], capsize=5, alpha=0.8)
    ax2.bar(x_pos + width/2, q4_means, width, yerr=q4_sems,
            label='Q4 (High HQ)', color=quartile_colors['Q4'], capsize=5, alpha=0.8)

    # Add effect sizes as text
    for i, e in enumerate(egress_levels):
        d = stats_df[stats_df['egress'] == e]['q1_vs_q4_d'].values[0]
        p = stats_df[stats_df['egress'] == e]['q1_vs_q4_p'].values[0]
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'

        y_pos = max(q1_means[i], q4_means[i]) + max(q1_sems[i], q4_sems[i]) + 1
        ax2.text(i, y_pos, f'd={d:.2f}\n{sig}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax2.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax2.set_xlabel('Egress Level (degrees)', fontsize=18, fontweight='bold')
    ax2.set_ylabel('Mean Error (degrees)', fontsize=18, fontweight='bold')
    ax2.set_title('Panel B: Q1 vs Q4 with Effect Sizes', fontsize=21, fontweight='bold', pad=20)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([str(e) for e in egress_levels], fontsize=15)
    ax2.tick_params(axis='y', labelsize=15)
    ax2.legend(fontsize=14, frameon=True)
    ax2.grid(axis='y', alpha=0.3)

    # Panel 3: Regression lines for Q1 and Q4
    ax3 = fig.add_subplot(gs[1, 0])

    for q, color in [('Q1', quartile_colors['Q1']), ('Q4', quartile_colors['Q4'])]:
        df_q = df[df['HQ_quartile'] == q].copy()

        # Plot scatter
        ax3.scatter(df_q['egress'], df_q['error_raw_directional'],
                   alpha=0.15, s=20, color=color, label=f'{q} data')

        # Calculate and plot regression line
        slope, intercept, r, p, se = stats.linregress(df_q['egress'], df_q['error_raw_directional'])
        x_line = np.array(egress_levels)
        y_line = slope * x_line + intercept

        linestyle = '-' if p < 0.05 else '--'
        ax3.plot(x_line, y_line, color=color, linewidth=3, linestyle=linestyle,
                label=f'{q}: r={r:.3f}, p={p:.4f}')

    ax3.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax3.set_xlabel('Egress Level (degrees)', fontsize=18, fontweight='bold')
    ax3.set_ylabel('Error (degrees)', fontsize=18, fontweight='bold')
    ax3.set_title('Panel C: Q1 vs Q4 Regression Slopes', fontsize=21, fontweight='bold', pad=20)
    ax3.tick_params(labelsize=15)
    ax3.legend(fontsize=12, frameon=True, loc='best')
    ax3.grid(alpha=0.3)

    # Panel 4: Box plots for key egress levels
    ax4 = fig.add_subplot(gs[1, 1])

    key_levels = [-15, -7.5, 7.5, 15]
    plot_data = []
    positions = []
    colors_list = []

    for i, e in enumerate(key_levels):
        for j, q in enumerate(['Q1', 'Q2', 'Q3', 'Q4']):
            df_subset = df[(df['egress'] == e) & (df['HQ_quartile'] == q)]
            if len(df_subset) > 0:
                plot_data.append(df_subset['error_raw_directional'].values)
                positions.append(i * 5 + j)
                colors_list.append(quartile_colors[q])

    bp = ax4.boxplot(plot_data, positions=positions, widths=0.6,
                     patch_artist=True, showfliers=False)

    for patch, color in zip(bp['boxes'], colors_list):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax4.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax4.set_xlabel('Egress Level (degrees)', fontsize=18, fontweight='bold')
    ax4.set_ylabel('Error Distribution (degrees)', fontsize=18, fontweight='bold')
    ax4.set_title('Panel D: Error Distributions by Quartile', fontsize=21, fontweight='bold', pad=20)
    ax4.set_xticks([i * 5 + 1.5 for i in range(len(key_levels))])
    ax4.set_xticklabels([str(e) for e in key_levels], fontsize=15)
    ax4.tick_params(axis='y', labelsize=15)
    ax4.grid(axis='y', alpha=0.3)

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=quartile_colors[q], label=q, alpha=0.7)
                      for q in ['Q1', 'Q2', 'Q3', 'Q4']]
    ax4.legend(handles=legend_elements, title='Quartile',
              fontsize=12, title_fontsize=14, frameon=True)

    plt.suptitle('HQ Quartile Effects on Egress Error',
                fontsize=24, fontweight='bold', y=0.995)

    return fig


def print_key_findings(stats_df):
    """Print summary of key statistical findings"""
    print("\n" + "="*80)
    print("KEY FINDINGS: HQ QUARTILE EFFECTS ON EGRESS ERROR")
    print("="*80)

    print("\n1. ANOVA RESULTS (testing differences across all 4 quartiles):")
    print("-" * 80)
    for _, row in stats_df.iterrows():
        sig = '***' if row['anova_p'] < 0.001 else '**' if row['anova_p'] < 0.01 else '*' if row['anova_p'] < 0.05 else 'ns'
        print(f"  Egress {row['egress']:>5.1f}°: F={row['anova_f']:6.2f}, p={row['anova_p']:.4f} {sig}")

    print("\n2. Q1 vs Q4 COMPARISONS (extreme groups):")
    print("-" * 80)
    for _, row in stats_df.iterrows():
        sig = '***' if row['q1_vs_q4_p'] < 0.001 else '**' if row['q1_vs_q4_p'] < 0.01 else '*' if row['q1_vs_q4_p'] < 0.05 else 'ns'
        print(f"  Egress {row['egress']:>5.1f}°: t={row['q1_vs_q4_t']:6.2f}, p={row['q1_vs_q4_p']:.4f}, d={row['q1_vs_q4_d']:5.2f} {sig}")

    print("\n3. Q4 vs ALL OTHERS (is Q4 driving the effect?):")
    print("-" * 80)
    for _, row in stats_df.iterrows():
        sig = '***' if row['q4_vs_others_p'] < 0.001 else '**' if row['q4_vs_others_p'] < 0.01 else '*' if row['q4_vs_others_p'] < 0.05 else 'ns'
        print(f"  Egress {row['egress']:>5.1f}°: t={row['q4_vs_others_t']:6.2f}, p={row['q4_vs_others_p']:.4f}, d={row['q4_vs_others_d']:5.2f} {sig}")

    print("\n4. LINEAR TREND ACROSS QUARTILES:")
    print("-" * 80)
    for _, row in stats_df.iterrows():
        sig = '***' if row['linear_trend_p'] < 0.001 else '**' if row['linear_trend_p'] < 0.01 else '*' if row['linear_trend_p'] < 0.05 else 'ns'
        print(f"  Egress {row['egress']:>5.1f}°: r={row['linear_trend_r']:6.3f}, p={row['linear_trend_p']:.4f} {sig}")

    print("\n5. MEAN ERROR BY QUARTILE:")
    print("-" * 80)
    for _, row in stats_df.iterrows():
        print(f"  Egress {row['egress']:>5.1f}°:")
        print(f"    Q1: {row['Q1_mean']:6.2f} ± {row['Q1_sem']:.2f}  (n={row['Q1_n']})")
        print(f"    Q2: {row['Q2_mean']:6.2f} ± {row['Q2_sem']:.2f}  (n={row['Q2_n']})")
        print(f"    Q3: {row['Q3_mean']:6.2f} ± {row['Q3_sem']:.2f}  (n={row['Q3_n']})")
        print(f"    Q4: {row['Q4_mean']:6.2f} ± {row['Q4_sem']:.2f}  (n={row['Q4_n']})")

    print("\n" + "="*80)
    print("INTERPRETATION GUIDE:")
    print("="*80)
    print("- ANOVA p < .05: Significant differences exist among quartiles")
    print("- Q1 vs Q4: Direct comparison of extreme groups (low vs high HQ)")
    print("- Q4 vs others: Tests if high HQ group alone drives the effect")
    print("- Linear trend: Tests for monotonic increase from Q1->Q2->Q3->Q4")
    print("- Cohen's d: |d| > 0.2 small, > 0.5 medium, > 0.8 large effect")
    print("="*80 + "\n")


def main():
    print("="*80)
    print("HQ QUARTILE ANALYSIS: EGRESS ERROR EFFECTS")
    print("="*80)

    # Load data
    print("\n[1/5] Loading data...")
    df = load_data()

    # Filter to egress subcondition
    df = df[df['subcondition'] == 'egress'].copy()
    print(f"  Loaded {len(df)} egress trials from {df['participant'].nunique()} participants")

    # Create quartile groups
    print("\n[2/5] Creating HQ quartile groups...")
    df = create_hq_quartiles(df)

    # Run statistical analysis
    print("\n[3/5] Running quartile analysis...")
    stats_df = run_quartile_analysis(df)

    # Create visualization
    print("\n[4/5] Creating visualization...")
    fig = create_visualization(df, stats_df)

    # Save outputs
    print("\n[5/5] Saving outputs...")

    # Save figure
    output_dir = FIGURE_DIR / "validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_path = output_dir / "DRAFT_hq_quartile_egress_analysis.png"
    fig.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"  Figure saved: {fig_path}")

    # Save statistics
    stats_dir = BASE_DIR / "data" / "human_v5" / "analysis_outputs" / "validation"
    stats_dir.mkdir(parents=True, exist_ok=True)
    stats_path = stats_dir / "hq_quartile_egress_stats.csv"
    stats_df.to_csv(stats_path, index=False)
    print(f"  Statistics saved: {stats_path}")

    # Print key findings
    print_key_findings(stats_df)

    print("\nAnalysis complete!")
    print("="*80)


if __name__ == "__main__":
    main()
