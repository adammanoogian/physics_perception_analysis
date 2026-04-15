# -*- coding: utf-8 -*-
"""
Mouse Waiting Behavior Analysis
================================

Analyzes waiting behavior as a continuous metric rather than discrete clustering.

Key metrics:
- Initial wait time: Time from physics start to first cursor movement
- Wait-until-occlusion: Binary flag for trials where participant waits until ball occludes
- Immediate mover: Binary flag for trials where participant moves right after click

Correlates waiting behavior with HQ composite.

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

print("=" * 80)
print("MOUSE WAITING BEHAVIOR ANALYSIS")
print("=" * 80)
print()

# ============================================================================
# LOAD DATA
# ============================================================================

print("Loading data...")

# Load cleaned behavioral data
df = pd.read_csv(PROJECT_ROOT / 'data' / 'human_v5' / 'human_data_cleaned.csv')
print(f"  Loaded: {len(df)} trials, {df['participant'].nunique()} participants")

# Load batch data for physics timing
batch_path = PROJECT_ROOT / 'data' / 'task_v4' / 'batch_data.npy'
batch_data = np.load(batch_path, allow_pickle=True)
print(f"  Batch data: {len(batch_data)} paths")

# ============================================================================
# HELPER FUNCTION (needed for reaction_time extraction)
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

# ============================================================================
# EXTRACT REACTION TIME (if not present)
# ============================================================================

def extract_reaction_time(row):
    """Extract reaction_time = time from first click (start) to last click (catch)."""
    try:
        mouse_time = parse_array(row['mouse.time'])
        mouse_left = parse_array(row['mouse.leftButton'])

        if len(mouse_time) < 2 or len(mouse_left) < 2:
            return np.nan

        # Find click events (button transitions from 0 to 1)
        click_times = []
        for i in range(1, len(mouse_left)):
            if mouse_left[i] == 1 and mouse_left[i-1] == 0:
                click_times.append(mouse_time[i])

        if len(click_times) >= 2:
            start_time = click_times[0]   # First click = start physics
            catch_time = click_times[-1]  # Last click = catch prediction
            if catch_time > start_time:
                return catch_time - start_time
        return np.nan
    except:
        return np.nan

if 'reaction_time' not in df.columns:
    print("\nExtracting reaction_time from mouse data...")
    df['reaction_time'] = df.apply(extract_reaction_time, axis=1)
    valid_rt = df['reaction_time'].notna().sum()
    print(f"  Extracted for {valid_rt}/{len(df)} trials ({100*valid_rt/len(df):.1f}%)")

# ============================================================================
# FILTER EXTREME OUTLIERS
# ============================================================================

print("\n" + "=" * 80)
print("FILTERING EXTREME OUTLIERS")
print("=" * 80)

# Use reaction_time (physics prediction time), NOT slider.rt (confidence rating)
# Reaction time > 10s indicates distraction/AFK during physics
rt_threshold = 10.0
n_before = len(df)
df = df[df['reaction_time'].notna() & (df['reaction_time'] <= rt_threshold)].copy()
n_after = len(df)
print(f"  Removed {n_before - n_after} trials with reaction_time > {rt_threshold}s or missing")
print(f"  Remaining: {n_after} trials")

# Also ensure HQ is available
df = df[df['HQ_composite'].notna()].copy()
print(f"  After HQ filter: {len(df)} trials with valid HQ")

# ============================================================================
# HELPER FUNCTIONS (continued)
# ============================================================================

def parse_string_array(arr_str):
    """Parse string array (like mouse.clicked_name) to list."""
    if pd.isna(arr_str):
        return []
    try:
        arr_str = arr_str.replace('[', '').replace(']', '').replace('"', '').replace("'", '')
        items = [x.strip() for x in arr_str.split(',') if x.strip()]
        return items
    except:
        return []


def find_physics_start_idx(clicked_names):
    """Find the index where physics starts (first objA click)."""
    for i, name in enumerate(clicked_names):
        if name == 'objA':
            return i
    return 0  # Fallback to start if no objA found


def get_physics_timing(path_num, physics_total_duration=1.5):
    """
    Get physics timing info for a path.

    Since exact frame data isn't available, use proportional estimates:
    - Collision: ~30% through visible physics (~0.45s at 1.5s total)
    - Occlusion: ~60% through visible physics (~0.9s at 1.5s total)
    - Catch: ~90% through visible physics (~1.35s at 1.5s total)

    These are approximate - the actual physics runs for 5s (300 frames at 60fps)
    but participants typically respond within 1-2.5s after physics starts.
    """
    # Use fixed empirical estimates based on typical physics timing
    # These are proportional to the visible animation, not the full 5s simulation
    collision_time = 0.45   # ~0.4-0.5s after physics start
    occlusion_time = 0.90   # ~0.8-1.0s after physics start
    catch_time = 1.35       # ~1.2-1.5s after physics start

    return {
        'collision_time': collision_time,
        'occlusion_time': occlusion_time,
        'catch_time': catch_time
    }


def compute_waiting_metrics(row):
    """Compute waiting behavior metrics for a single trial."""
    try:
        mouse_x = parse_array(row['mouse.x'])
        mouse_time = parse_array(row['mouse.time'])
        clicked_names = parse_string_array(row.get('mouse.clicked_name', ''))

        if len(mouse_x) < 10 or len(mouse_time) < 10:
            return None

        # Find physics start (when objA is clicked)
        physics_start_idx = find_physics_start_idx(clicked_names)

        if physics_start_idx >= len(mouse_time):
            physics_start_idx = 0  # Fallback

        physics_start_time = mouse_time[physics_start_idx]

        # Align times to physics start (not mouse recording start)
        time_aligned = mouse_time - physics_start_time

        # Trim to only post-physics-start data
        post_physics_mask = time_aligned >= 0
        mouse_x = mouse_x[post_physics_mask]
        time_aligned = time_aligned[post_physics_mask]

        if len(mouse_x) < 5:
            return None

        # Get physics timing for this specific path
        path_num = row.get('path_number', 0)
        timing = get_physics_timing(path_num)
        if timing is None:
            timing = {'collision_time': 0.6, 'occlusion_time': 0.8, 'catch_time': 0.95}

        # ---- Compute Waiting Metrics ----

        # 1. Initial wait time: time until first substantial movement
        movement_threshold = 0.01  # 1% of screen height
        displacement_from_start = np.abs(mouse_x - mouse_x[0])
        move_indices = np.where(displacement_from_start > movement_threshold)[0]

        if len(move_indices) > 0:
            initial_wait_time = time_aligned[move_indices[0]]
        else:
            initial_wait_time = time_aligned[-1]  # Never moved substantially

        # 2. Wait-until-occlusion: did they wait until ball occluded before moving?
        wait_until_occlusion = initial_wait_time >= timing['occlusion_time']

        # 3. Wait-until-catch: did they wait until catch time before moving?
        wait_until_catch = initial_wait_time >= timing['catch_time']

        # 4. Immediate mover: moved within 200ms of physics start
        immediate_mover = initial_wait_time < 0.2

        # 5. Early mover: moved before collision
        early_mover = initial_wait_time < timing['collision_time']

        # 6. Post-collision wait: time from collision to first movement
        post_collision_wait = max(0, initial_wait_time - timing['collision_time'])

        # 7. Mean velocity (for context)
        if len(mouse_x) > 1:
            dx = np.diff(mouse_x)
            dt = np.diff(time_aligned)
            dt[dt == 0] = 0.001
            velocities = np.abs(dx / dt)
            mean_velocity = np.mean(velocities)
        else:
            mean_velocity = np.nan

        return {
            'initial_wait_time': initial_wait_time,
            'post_collision_wait': post_collision_wait,
            'wait_until_occlusion': wait_until_occlusion,
            'wait_until_catch': wait_until_catch,
            'immediate_mover': immediate_mover,
            'early_mover': early_mover,
            'mean_velocity': mean_velocity,
            'collision_time': timing['collision_time'],
            'occlusion_time': timing['occlusion_time'],
            'catch_time': timing['catch_time']
        }
    except Exception as e:
        return None


# ============================================================================
# COMPUTE WAITING METRICS
# ============================================================================

print("\n" + "=" * 80)
print("COMPUTING WAITING METRICS")
print("=" * 80)

metrics_list = []
skipped = 0

for idx, row in df.iterrows():
    metrics = compute_waiting_metrics(row)

    if metrics is not None:
        metrics['trial_idx'] = idx
        metrics['participant'] = row['participant']
        metrics['path_number'] = row.get('path_number', np.nan)
        metrics['subcondition'] = row.get('subcondition', 'unknown')
        metrics['egress'] = row.get('egress', 0)
        metrics['HQ_composite'] = row.get('HQ_composite', np.nan)
        metrics['slider_rt'] = row.get('slider.rt', np.nan)
        metrics['error_raw_directional'] = row.get('error_raw_directional', np.nan)
        metrics_list.append(metrics)
    else:
        skipped += 1

    if (idx + 1) % 2000 == 0:
        print(f"  Processed {idx + 1} trials...")

df_metrics = pd.DataFrame(metrics_list)
print(f"\n  Total metrics computed: {len(df_metrics)} trials")
print(f"  Skipped: {skipped} trials")

# Z-score HQ for analysis
hq_mean = df_metrics['HQ_composite'].mean()
hq_std = df_metrics['HQ_composite'].std()
df_metrics['HQ_z'] = (df_metrics['HQ_composite'] - hq_mean) / hq_std

# ============================================================================
# FILTER WAIT TIME OUTLIERS
# ============================================================================

print("\n" + "=" * 80)
print("FILTERING WAIT TIME OUTLIERS")
print("=" * 80)

# Physics simulation is ~1.5s total (catch at ~1.35s)
# Wait times > 2s indicate the participant wasn't engaged or AFK
wait_time_threshold = 2.0
n_before_wait = len(df_metrics)
df_metrics = df_metrics[df_metrics['initial_wait_time'] <= wait_time_threshold].copy()
n_after_wait = len(df_metrics)
print(f"  Removed {n_before_wait - n_after_wait} trials with wait time > {wait_time_threshold}s")
print(f"  Remaining: {n_after_wait} trials")

# ============================================================================
# ANALYZE WAITING BEHAVIOR
# ============================================================================

print("\n" + "=" * 80)
print("WAITING BEHAVIOR STATISTICS")
print("=" * 80)

print("\n  Initial Wait Time Distribution:")
print(f"    Mean: {df_metrics['initial_wait_time'].mean():.3f}s")
print(f"    Median: {df_metrics['initial_wait_time'].median():.3f}s")
print(f"    SD: {df_metrics['initial_wait_time'].std():.3f}s")
print(f"    Min: {df_metrics['initial_wait_time'].min():.3f}s")
print(f"    Max: {df_metrics['initial_wait_time'].max():.3f}s")

print("\n  Waiting Behavior Categories:")
n_total = len(df_metrics)
n_immediate = df_metrics['immediate_mover'].sum()
n_early = df_metrics['early_mover'].sum()
n_wait_occlusion = df_metrics['wait_until_occlusion'].sum()
n_wait_catch = df_metrics['wait_until_catch'].sum()

print(f"    Immediate movers (<200ms): {n_immediate} ({100*n_immediate/n_total:.1f}%)")
print(f"    Early movers (before collision): {n_early} ({100*n_early/n_total:.1f}%)")
print(f"    Wait until occlusion: {n_wait_occlusion} ({100*n_wait_occlusion/n_total:.1f}%)")
print(f"    Wait until catch: {n_wait_catch} ({100*n_wait_catch/n_total:.1f}%)")

# ============================================================================
# HQ CORRELATIONS
# ============================================================================

print("\n" + "=" * 80)
print("HQ CORRELATIONS WITH WAITING BEHAVIOR")
print("=" * 80)

correlations = []

# Continuous metrics
for metric in ['initial_wait_time', 'post_collision_wait', 'mean_velocity']:
    valid = df_metrics[['HQ_composite', metric]].dropna()
    if len(valid) > 30:
        r, p = stats.pearsonr(valid['HQ_composite'], valid[metric])
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        print(f"\n  HQ × {metric}:")
        print(f"    r = {r:+.3f}, p = {p:.4f} {sig}")
        correlations.append({'metric': metric, 'r': r, 'p': p, 'n': len(valid)})

# Binary metrics (point-biserial)
for metric in ['immediate_mover', 'early_mover', 'wait_until_occlusion', 'wait_until_catch']:
    valid = df_metrics[['HQ_composite', metric]].dropna()
    if len(valid) > 30 and valid[metric].sum() > 5:
        r, p = stats.pointbiserialr(valid[metric], valid['HQ_composite'])
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        print(f"\n  HQ × {metric} (point-biserial):")
        print(f"    r = {r:+.3f}, p = {p:.4f} {sig}")
        print(f"    N with behavior: {valid[metric].sum()}, N without: {(~valid[metric]).sum()}")
        correlations.append({'metric': metric, 'r': r, 'p': p, 'n': len(valid)})

# ============================================================================
# PARTICIPANT-LEVEL ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("PARTICIPANT-LEVEL WAITING BEHAVIOR")
print("=" * 80)

# Aggregate to participant level
df_participant = df_metrics.groupby('participant').agg({
    'HQ_composite': 'first',
    'HQ_z': 'first',
    'initial_wait_time': 'mean',
    'post_collision_wait': 'mean',
    'mean_velocity': 'mean',
    'immediate_mover': 'mean',  # Proportion of immediate trials
    'early_mover': 'mean',
    'wait_until_occlusion': 'mean',
    'wait_until_catch': 'mean'
}).reset_index()

print(f"\n  N participants: {len(df_participant)}")

print("\n  Participant-level HQ correlations:")
for metric in ['initial_wait_time', 'post_collision_wait', 'mean_velocity',
               'immediate_mover', 'early_mover', 'wait_until_occlusion']:
    valid = df_participant[['HQ_composite', metric]].dropna()
    if len(valid) > 20:
        r, p = stats.pearsonr(valid['HQ_composite'], valid[metric])
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        print(f"    HQ × {metric}: r = {r:+.3f}, p = {p:.4f} {sig}")

# ============================================================================
# VISUALIZATIONS
# ============================================================================

print("\n" + "=" * 80)
print("GENERATING VISUALIZATIONS")
print("=" * 80)

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

# Panel A: Distribution of initial wait times
ax = axes[0, 0]
ax.hist(df_metrics['initial_wait_time'], bins=50, edgecolor='black', alpha=0.7, color='steelblue')
ax.axvline(df_metrics['initial_wait_time'].median(), color='red', linestyle='--',
           linewidth=2, label=f'Median: {df_metrics["initial_wait_time"].median():.2f}s')
ax.axvline(df_metrics['collision_time'].median(), color='purple', linestyle=':',
           linewidth=2, label=f'Collision: {df_metrics["collision_time"].median():.2f}s')
ax.axvline(df_metrics['occlusion_time'].median(), color='orange', linestyle=':',
           linewidth=2, label=f'Occlusion: {df_metrics["occlusion_time"].median():.2f}s')
ax.set_xlabel('Initial Wait Time (s)', fontsize=12, fontweight='bold')
ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
ax.set_title('A. Distribution of Initial Wait Times', fontsize=13, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

# Panel B: HQ vs Initial Wait Time (trial-level)
ax = axes[0, 1]
# Sample for visibility
sample_idx = np.random.choice(len(df_metrics), min(2000, len(df_metrics)), replace=False)
df_sample = df_metrics.iloc[sample_idx]
ax.scatter(df_sample['HQ_z'], df_sample['initial_wait_time'], alpha=0.3, s=10, c='steelblue')

# Add regression line
valid = df_metrics[['HQ_z', 'initial_wait_time']].dropna()
slope, intercept = np.polyfit(valid['HQ_z'], valid['initial_wait_time'], 1)
x_line = np.array([valid['HQ_z'].min(), valid['HQ_z'].max()])
ax.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2)

r, p = stats.pearsonr(valid['HQ_z'], valid['initial_wait_time'])
ax.text(0.05, 0.95, f'r = {r:+.3f}\np = {p:.4f}', transform=ax.transAxes, fontsize=11,
        va='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

ax.set_xlabel('HQ Composite (z-scored)', fontsize=12, fontweight='bold')
ax.set_ylabel('Initial Wait Time (s)', fontsize=12, fontweight='bold')
ax.set_title('B. HQ vs Initial Wait Time', fontsize=13, fontweight='bold')
ax.grid(alpha=0.3)

# Panel C: HQ vs Mean Velocity (trial-level)
ax = axes[0, 2]
ax.scatter(df_sample['HQ_z'], df_sample['mean_velocity'], alpha=0.3, s=10, c='steelblue')

valid = df_metrics[['HQ_z', 'mean_velocity']].dropna()
slope, intercept = np.polyfit(valid['HQ_z'], valid['mean_velocity'], 1)
x_line = np.array([valid['HQ_z'].min(), valid['HQ_z'].max()])
ax.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2)

r, p = stats.pearsonr(valid['HQ_z'], valid['mean_velocity'])
ax.text(0.05, 0.95, f'r = {r:+.3f}\np = {p:.4f}', transform=ax.transAxes, fontsize=11,
        va='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

ax.set_xlabel('HQ Composite (z-scored)', fontsize=12, fontweight='bold')
ax.set_ylabel('Mean Velocity (units/s)', fontsize=12, fontweight='bold')
ax.set_title('C. HQ vs Mean Velocity', fontsize=13, fontweight='bold')
ax.grid(alpha=0.3)

# Panel D: Waiting behavior categories pie chart
ax = axes[1, 0]
categories = ['Immediate\n(<200ms)', 'Early\n(pre-collision)', 'Normal', 'Wait for\nocclusion']
n_normal = n_total - n_immediate - n_wait_occlusion
# Avoid double counting
n_early_only = n_early - n_immediate
n_normal_only = n_total - n_immediate - n_early_only - n_wait_occlusion

sizes = [n_immediate, n_early_only, n_normal_only, n_wait_occlusion]
colors = ['#2ecc71', '#f39c12', '#3498db', '#e74c3c']
explode = (0.05, 0, 0, 0.05)

ax.pie(sizes, labels=categories, colors=colors, autopct='%1.1f%%', startangle=90,
       explode=explode, textprops={'fontsize': 10})
ax.set_title('D. Waiting Behavior Categories', fontsize=13, fontweight='bold')

# Panel E: Participant-level - Mean Wait Time vs HQ
ax = axes[1, 1]
ax.scatter(df_participant['HQ_z'], df_participant['initial_wait_time'],
           alpha=0.6, s=50, c='steelblue', edgecolors='black', linewidth=0.5)

valid = df_participant[['HQ_z', 'initial_wait_time']].dropna()
if len(valid) > 10:
    slope, intercept = np.polyfit(valid['HQ_z'], valid['initial_wait_time'], 1)
    x_line = np.array([valid['HQ_z'].min(), valid['HQ_z'].max()])
    ax.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2)

    r, p = stats.pearsonr(valid['HQ_z'], valid['initial_wait_time'])
    ax.text(0.05, 0.95, f'r = {r:+.3f}\np = {p:.4f}', transform=ax.transAxes, fontsize=11,
            va='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

ax.set_xlabel('HQ Composite (z-scored)', fontsize=12, fontweight='bold')
ax.set_ylabel('Mean Initial Wait Time (s)', fontsize=12, fontweight='bold')
ax.set_title('E. Participant-Level: HQ vs Wait Time', fontsize=13, fontweight='bold')
ax.grid(alpha=0.3)

# Panel F: Proportion of immediate trials by HQ tercile
ax = axes[1, 2]
df_participant['HQ_tercile'] = pd.qcut(df_participant['HQ_composite'], q=3, labels=['Low', 'Medium', 'High'])

tercile_stats = df_participant.groupby('HQ_tercile').agg({
    'immediate_mover': ['mean', 'sem'],
    'wait_until_occlusion': ['mean', 'sem']
}).reset_index()

x = np.arange(3)
width = 0.35

immediate_means = [df_participant[df_participant['HQ_tercile'] == t]['immediate_mover'].mean()
                   for t in ['Low', 'Medium', 'High']]
immediate_sems = [df_participant[df_participant['HQ_tercile'] == t]['immediate_mover'].sem()
                  for t in ['Low', 'Medium', 'High']]

wait_means = [df_participant[df_participant['HQ_tercile'] == t]['wait_until_occlusion'].mean()
              for t in ['Low', 'Medium', 'High']]
wait_sems = [df_participant[df_participant['HQ_tercile'] == t]['wait_until_occlusion'].sem()
             for t in ['Low', 'Medium', 'High']]

bars1 = ax.bar(x - width/2, immediate_means, width, yerr=immediate_sems,
               label='Immediate (<200ms)', color='#2ecc71', capsize=5)
bars2 = ax.bar(x + width/2, wait_means, width, yerr=wait_sems,
               label='Wait for occlusion', color='#e74c3c', capsize=5)

ax.set_xlabel('HQ Tercile', fontsize=12, fontweight='bold')
ax.set_ylabel('Proportion of Trials', fontsize=12, fontweight='bold')
ax.set_title('F. Waiting Behavior by HQ Tercile', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(['Low', 'Medium', 'High'])
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
fig_path = OUTPUT_DIR / 'DRAFT_waiting_behavior_analysis.png'
plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved: {fig_path.name}")

# ============================================================================
# SAVE RESULTS
# ============================================================================

print("\n" + "=" * 80)
print("SAVING RESULTS")
print("=" * 80)

# Save trial-level metrics
metrics_path = DATA_OUTPUT_DIR / 'waiting_behavior_metrics.csv'
df_metrics.to_csv(metrics_path, index=False)
print(f"  Trial-level metrics: {metrics_path}")

# Save participant-level summary
summary_path = DATA_OUTPUT_DIR / 'waiting_behavior_participant_summary.csv'
df_participant.to_csv(summary_path, index=False)
print(f"  Participant summary: {summary_path}")

# Save correlations
corr_df = pd.DataFrame(correlations)
corr_path = DATA_OUTPUT_DIR / 'waiting_behavior_correlations.csv'
corr_df.to_csv(corr_path, index=False)
print(f"  Correlations: {corr_path}")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
