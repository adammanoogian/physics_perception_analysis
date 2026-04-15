# -*- coding: utf-8 -*-
"""
Compute Decision Styles from Full V5 Data
==========================================

Computes mouse movement metrics from raw mouse position data and performs
k-means clustering to identify decision-making styles.

Output:
- decision_style_clusters.csv: Trial-level decision style labels
- mouse_movement_metrics.csv: Computed metrics per trial
- decision_style_summary.csv: Participant-level summary

Author: AM
Created: 2026-01-03
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import sys

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Output directories
OUTPUT_DIR = PROJECT_ROOT / 'figures' / 'validation'
DATA_OUTPUT_DIR = PROJECT_ROOT / 'data' / 'human_v5' / 'analysis_outputs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Physics timing constants
PHYSICS_TOTAL_FRAMES = 300
PHYSICS_DURATION = 5.0
COLLISION_FRAME = 180  # Default collision frame

print("=" * 80)
print("DECISION STYLE ANALYSIS - FULL V5 DATA")
print("=" * 80)
print()

# ============================================================================
# LOAD DATA
# ============================================================================

print("Loading data...")

# Load cleaned behavioral data (already includes HQ_composite)
df = pd.read_csv(PROJECT_ROOT / 'data' / 'human_v5' / 'human_data_cleaned.csv')
print(f"  Loaded: {len(df)} trials, {df['participant'].nunique()} participants")
print(f"  Trials with HQ: {df['HQ_composite'].notna().sum()}")

# Load HQ scores for reference
df_hq = pd.read_csv(PROJECT_ROOT / 'data' / 'hallucinatory_quotient_scores.csv')
print(f"  HQ scores file: {len(df_hq)} participants")

# Load batch data for physics timing
batch_path = PROJECT_ROOT / 'data' / 'task_v4' / 'batch_data.npy'
batch_data = np.load(batch_path, allow_pickle=True)
print(f"  Batch data: {len(batch_data)} paths")


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def parse_array(arr_str):
    """Parse array string to numpy array."""
    if pd.isna(arr_str):
        return np.array([])
    try:
        if isinstance(arr_str, str):
            arr_str = arr_str.replace('[', '').replace(']', '').replace('\n', ' ')
            if ',' in arr_str:
                vals = [float(x.strip()) for x in arr_str.split(',') if x.strip()]
            else:
                vals = [float(x) for x in arr_str.split() if x.strip()]
            return np.array(vals)
        return np.array([])
    except:
        return np.array([])


def get_collision_time(path_num):
    """Get collision time for a given path."""
    try:
        if path_num >= len(batch_data):
            return None
        path_data = batch_data[int(path_num)]
        collision_frame = path_data.get('collision_frame', COLLISION_FRAME)
        return collision_frame / PHYSICS_TOTAL_FRAMES * PHYSICS_DURATION
    except:
        return None


def compute_trial_metrics(row):
    """Compute mouse movement metrics for a single trial."""
    try:
        mouse_x = parse_array(row['mouse.x'])
        mouse_time = parse_array(row['mouse.time'])

        if len(mouse_x) < 10 or len(mouse_time) < 10:
            return None

        # Align times to trial start
        time_aligned = mouse_time - mouse_time[0]

        # Get collision time for this trial
        path_num = row.get('path_number', 0)
        collision_time = get_collision_time(path_num)
        if collision_time is None:
            collision_time = 0.6  # Default estimate

        # Find collision index
        collision_idx = np.searchsorted(time_aligned, collision_time)
        if collision_idx >= len(mouse_x):
            collision_idx = len(mouse_x) - 1

        # Pre-collision phase
        pre_x = mouse_x[:collision_idx]
        pre_t = time_aligned[:collision_idx]

        # Post-collision phase
        post_x = mouse_x[collision_idx:]
        post_t = time_aligned[collision_idx:]

        if len(post_x) < 3 or len(pre_x) < 3:
            return None

        # ---- Compute Metrics ----

        # 1. Total tracking duration
        total_duration = time_aligned[-1] - time_aligned[0]

        # 2. Post-collision reaction time (time to start moving after collision)
        if len(post_x) > 1:
            # Find first significant movement (> 1% of screen width)
            movement_threshold = 0.01
            post_displacement = np.abs(post_x - post_x[0])
            move_indices = np.where(post_displacement > movement_threshold)[0]

            if len(move_indices) > 0:
                post_collision_rt = post_t[move_indices[0]] - post_t[0]
            else:
                post_collision_rt = post_t[-1] - post_t[0]  # No significant movement
        else:
            post_collision_rt = np.nan

        # 3. Initial pause duration (dwell at start)
        if len(mouse_x) > 1:
            movement_threshold = 0.01
            displacement_from_start = np.abs(mouse_x - mouse_x[0])
            move_indices = np.where(displacement_from_start > movement_threshold)[0]

            if len(move_indices) > 0:
                initial_pause = time_aligned[move_indices[0]]
            else:
                initial_pause = time_aligned[-1]
        else:
            initial_pause = np.nan

        # 4. Mean velocity (pixels per second)
        if len(mouse_x) > 1:
            dx = np.diff(mouse_x)
            dt = np.diff(time_aligned)
            dt[dt == 0] = 0.001  # Avoid division by zero
            velocities = np.abs(dx / dt)
            mean_velocity = np.mean(velocities)
            peak_velocity = np.max(velocities)
        else:
            mean_velocity = np.nan
            peak_velocity = np.nan

        # 5. Mean velocity post-dwell (after initial pause)
        pause_idx = int(initial_pause / (time_aligned[-1] / len(time_aligned))) if initial_pause > 0 else 0
        if pause_idx < len(mouse_x) - 1:
            post_dwell_x = mouse_x[pause_idx:]
            post_dwell_t = time_aligned[pause_idx:]

            if len(post_dwell_x) > 1:
                dx_pd = np.diff(post_dwell_x)
                dt_pd = np.diff(post_dwell_t)
                dt_pd[dt_pd == 0] = 0.001
                velocities_pd = np.abs(dx_pd / dt_pd)
                mean_velocity_post_dwell = np.mean(velocities_pd)
            else:
                mean_velocity_post_dwell = np.nan
        else:
            mean_velocity_post_dwell = np.nan

        # 6. Path length and efficiency
        path_length = np.sum(np.abs(np.diff(mouse_x)))
        direct_distance = np.abs(mouse_x[-1] - mouse_x[0])
        path_efficiency = direct_distance / path_length if path_length > 0 else 1.0

        return {
            'total_tracking_duration': total_duration,
            'post_collision_rt': post_collision_rt,
            'initial_pause_duration': initial_pause,
            'mean_velocity': mean_velocity,
            'mean_velocity_post_dwell': mean_velocity_post_dwell,
            'peak_velocity': peak_velocity,
            'path_length': path_length,
            'path_efficiency': path_efficiency,
        }
    except Exception as e:
        return None


# ============================================================================
# COMPUTE METRICS FOR ALL TRIALS
# ============================================================================

print("\n" + "=" * 80)
print("COMPUTING MOUSE MOVEMENT METRICS")
print("=" * 80)

metrics_list = []
skipped = 0

for idx, row in df.iterrows():
    metrics = compute_trial_metrics(row)

    if metrics is not None:
        metrics['trial_idx'] = idx
        metrics['participant'] = row['participant']
        metrics['path_number'] = row.get('path_number', np.nan)
        metrics['subcondition'] = row.get('subcondition', 'unknown')
        metrics['egress'] = row.get('egress', 0)
        metrics['HQ_composite'] = row.get('HQ_composite', np.nan)
        metrics['error_raw_directional'] = row.get('error_raw_directional', np.nan)
        metrics_list.append(metrics)
    else:
        skipped += 1

    if (idx + 1) % 2000 == 0:
        print(f"  Processed {idx + 1}/{len(df)} trials...")

df_metrics = pd.DataFrame(metrics_list)
print(f"\n  Total metrics computed: {len(df_metrics)} trials")
print(f"  Skipped: {skipped} trials (insufficient mouse data)")

# ============================================================================
# K-MEANS CLUSTERING FOR DECISION STYLES
# ============================================================================

print("\n" + "=" * 80)
print("CLUSTERING: IDENTIFYING DECISION STYLES")
print("=" * 80)

# Select features for clustering
feature_cols = ['post_collision_rt', 'initial_pause_duration', 'mean_velocity_post_dwell']
print(f"\nClustering features: {feature_cols}")

# Prepare data - exclude rows with NaN in clustering features
df_cluster = df_metrics.dropna(subset=feature_cols).copy()
print(f"  Valid samples for clustering: {len(df_cluster)} / {len(df_metrics)}")

if len(df_cluster) < 50:
    print("\n[ERROR] Insufficient data for clustering!")
else:
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_cluster[feature_cols])

    # Test k=2 and k=3
    print("\n  Testing different k values:")
    best_k = 2
    best_score = -1

    for k in [2, 3]:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        print(f"    k={k}: silhouette={score:.4f}")

        if score > best_score:
            best_score = score
            best_k = k

    print(f"\n  Selected k={best_k} (silhouette={best_score:.4f})")

    # Run final clustering
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    cluster_labels_numeric = kmeans.fit_predict(X_scaled)

    # Get cluster centers in original scale
    cluster_centers = scaler.inverse_transform(kmeans.cluster_centers_)

    # Assign interpretable labels (high velocity = tracker, low velocity = waiter)
    velocity_idx = feature_cols.index('mean_velocity_post_dwell')
    sorted_indices = np.argsort(cluster_centers[:, velocity_idx])[::-1]  # High to low

    if best_k == 2:
        label_names = ['tracker', 'waiter']
    else:
        label_names = ['tracker', 'mixed', 'waiter']

    label_map = {sorted_indices[i]: label_names[i] for i in range(best_k)}
    cluster_labels_interp = [label_map[l] for l in cluster_labels_numeric]

    # Add to dataframe
    df_cluster['decision_style'] = cluster_labels_interp

    # Merge back to full metrics
    df_metrics = df_metrics.merge(
        df_cluster[['trial_idx', 'decision_style']],
        on='trial_idx',
        how='left'
    )

    # Print cluster characteristics
    print("\n  Cluster Characteristics:")
    print(f"  {'Style':<12s} {'Post-Coll RT':>12s} {'Pause Dur':>12s} {'Velocity':>12s} {'N':>8s}")
    print("  " + "-" * 60)

    for i, label in enumerate(label_names):
        idx = sorted_indices[i]
        n_trials = sum([1 for l in cluster_labels_interp if l == label])
        print(f"  {label:<12s} {cluster_centers[idx, 0]:>12.3f} "
              f"{cluster_centers[idx, 1]:>12.3f} {cluster_centers[idx, 2]:>12.3f} "
              f"{n_trials:>8d}")

    # ========================================================================
    # VISUALIZATIONS
    # ========================================================================

    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)

    # Color scheme
    style_colors = {'tracker': '#2ecc71', 'waiter': '#e74c3c', 'mixed': '#f39c12'}

    # Figure 1: Decision Style Distribution
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Panel A: 2D scatter (RT vs Velocity)
    ax = axes[0, 0]
    for style in df_cluster['decision_style'].unique():
        data = df_cluster[df_cluster['decision_style'] == style]
        ax.scatter(data['post_collision_rt'], data['mean_velocity_post_dwell'],
                   c=style_colors.get(style, 'gray'), label=style.capitalize(),
                   alpha=0.3, s=20)
    ax.set_xlabel('Post-Collision RT (s)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Velocity Post-Dwell', fontsize=12, fontweight='bold')
    ax.set_title('A. Decision Styles: RT vs Velocity', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    # Panel B: Style counts
    ax = axes[0, 1]
    style_counts = df_cluster['decision_style'].value_counts()
    bars = ax.bar(style_counts.index, style_counts.values,
                  color=[style_colors.get(s, 'gray') for s in style_counts.index],
                  edgecolor='black', alpha=0.8)
    ax.set_xlabel('Decision Style', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Trials', fontsize=12, fontweight='bold')
    ax.set_title('B. Decision Style Distribution', fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    # Add counts on bars
    for bar, count in zip(bars, style_counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                f'{count:,}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    # Panel C: Participant-level dominant style
    ax = axes[1, 0]

    # Compute dominant style per participant
    participant_style = df_cluster.groupby('participant')['decision_style'].agg(
        lambda x: x.value_counts().index[0] if len(x) > 0 else None
    ).reset_index()
    participant_style.columns = ['participant', 'dominant_style']

    p_style_counts = participant_style['dominant_style'].value_counts()
    ax.pie(p_style_counts.values, labels=p_style_counts.index,
           colors=[style_colors.get(s, 'gray') for s in p_style_counts.index],
           autopct='%1.1f%%', startangle=90, textprops={'fontsize': 11})
    ax.set_title(f'C. Participant Dominant Styles (N={len(participant_style)})',
                 fontsize=13, fontweight='bold')

    # Panel D: HQ by decision style (if HQ available)
    ax = axes[1, 1]

    df_hq_style = df_cluster[df_cluster['HQ_composite'].notna()].copy()
    if len(df_hq_style) > 50:
        # Aggregate to participant level
        p_hq_style = df_hq_style.groupby('participant').agg({
            'HQ_composite': 'first',
            'decision_style': lambda x: x.value_counts().index[0]
        }).reset_index()

        # Boxplot
        style_order = [s for s in ['tracker', 'mixed', 'waiter'] if s in p_hq_style['decision_style'].unique()]
        sns.boxplot(data=p_hq_style, x='decision_style', y='HQ_composite',
                    order=style_order, palette=style_colors, ax=ax)
        sns.stripplot(data=p_hq_style, x='decision_style', y='HQ_composite',
                      order=style_order, color='black', alpha=0.4, size=5, ax=ax)

        # Statistical test
        groups = [p_hq_style[p_hq_style['decision_style'] == s]['HQ_composite'].values
                  for s in style_order]
        groups = [g for g in groups if len(g) > 0]

        if len(groups) >= 2:
            h_stat, p_val = stats.kruskal(*groups)
            ax.text(0.5, 0.98, f'Kruskal-Wallis: H={h_stat:.1f}, p={p_val:.3f}',
                    transform=ax.transAxes, ha='center', va='top', fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        ax.set_xlabel('Decision Style', fontsize=12, fontweight='bold')
        ax.set_ylabel('HQ Composite', fontsize=12, fontweight='bold')
        ax.set_title('D. HQ by Decision Style (Participant-Level)', fontsize=13, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'Insufficient HQ Data', ha='center', va='center',
                fontsize=14, transform=ax.transAxes)
        ax.axis('off')

    plt.tight_layout()
    fig_path = OUTPUT_DIR / 'DRAFT_decision_style_full_analysis.png'
    plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {fig_path.name}")

    # ========================================================================
    # SAVE RESULTS
    # ========================================================================

    print("\n" + "=" * 80)
    print("SAVING RESULTS")
    print("=" * 80)

    # Save metrics
    metrics_path = DATA_OUTPUT_DIR / 'mouse_movement_metrics.csv'
    df_metrics.to_csv(metrics_path, index=False)
    print(f"  Mouse metrics: {metrics_path}")

    # Save decision style clusters
    cluster_path = DATA_OUTPUT_DIR / 'decision_style_clusters.csv'
    df_cluster[['trial_idx', 'participant', 'path_number', 'subcondition',
                'decision_style']].to_csv(cluster_path, index=False)
    print(f"  Decision styles: {cluster_path}")

    # Save participant-level summary
    # Merge with HQ for complete summary
    participant_style = participant_style.merge(
        df_hq[['participant', 'HQ_composite', 'cluster_label']],
        on='participant',
        how='left'
    )
    summary_path = DATA_OUTPUT_DIR / 'decision_style_summary.csv'
    participant_style.to_csv(summary_path, index=False)
    print(f"  Participant summary: {summary_path}")

    # Print summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    print(f"\n  Total trials with metrics: {len(df_metrics)}")
    print(f"  Trials with decision style: {df_metrics['decision_style'].notna().sum()}")
    print(f"  Participants: {df_metrics['participant'].nunique()}")

    print(f"\n  Decision style distribution:")
    style_dist = df_metrics['decision_style'].value_counts()
    for style, count in style_dist.items():
        print(f"    {style}: {count} ({100*count/len(df_metrics):.1f}%)")

    print(f"\n  Participant dominant styles:")
    p_dist = participant_style['dominant_style'].value_counts()
    for style, count in p_dist.items():
        print(f"    {style}: {count} ({100*count/len(participant_style):.1f}%)")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
