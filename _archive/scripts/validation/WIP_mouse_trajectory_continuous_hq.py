# -*- coding: utf-8 -*-
"""
Mouse Trajectory Analysis with Continuous HQ Coloring
======================================================

Creates mouse X-position time-series plots with trajectories colored by
continuous HQ composite (gradient from blue to red).

Author: AM
Created: 2025-01-03
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from pathlib import Path
import sys
import json
from scipy import stats

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Output directory
OUTPUT_DIR = PROJECT_ROOT / 'figures' / 'validation'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Physics simulation parameters
PHYSICS_TOTAL_FRAMES = 300
PHYSICS_DURATION = 5.0

print("=" * 80)
print("MOUSE TRAJECTORY ANALYSIS WITH CONTINUOUS HQ COLORING")
print("=" * 80)
print()

# ============================================================================
# LOAD DATA
# ============================================================================

print("Loading data...")

# Load cleaned data (which already has mouse trajectory columns)
df_clean = pd.read_csv(PROJECT_ROOT / 'data' / 'human_v5' / 'human_data_cleaned.csv')
print(f"  Loaded: {len(df_clean)} trials")

# Load batch data for physics timing
batch_path = PROJECT_ROOT / 'data' / 'task_v4' / 'batch_data.npy'
batch_data = np.load(batch_path, allow_pickle=True)
print(f"  Batch data: {len(batch_data)} paths")

# Filter to trials with valid HQ data
df_clean = df_clean[df_clean['HQ_composite'].notna()].copy()
print(f"  After HQ filter: {len(df_clean)} trials with valid HQ")

# Z-score HQ
hq_mean = df_clean['HQ_composite'].mean()
hq_std = df_clean['HQ_composite'].std()
df_clean['HQ_z'] = (df_clean['HQ_composite'] - hq_mean) / hq_std
print(f"  HQ z-scored: mean={hq_mean:.3f}, SD={hq_std:.3f}")


def parse_array(arr_str):
    """Parse array string to numpy array."""
    if pd.isna(arr_str):
        return np.array([])
    try:
        if isinstance(arr_str, str):
            # Remove brackets and split by comma (data is comma-separated)
            arr_str = arr_str.replace('[', '').replace(']', '').replace('\n', ' ')
            # Try comma separation first, then space
            if ',' in arr_str:
                vals = [float(x.strip()) for x in arr_str.split(',') if x.strip()]
            else:
                vals = [float(x) for x in arr_str.split() if x.strip()]
            return np.array(vals)
        return np.array([])
    except:
        return np.array([])


def get_path_physics_info(path_num):
    """Get physics timing and endpoint info from batch data."""
    try:
        if path_num >= len(batch_data):
            return None

        path_data = batch_data[path_num]

        # Get timing
        collision_frame = path_data.get('collision_frame', 180)
        catch_frame = path_data.get('catch_frame', 280)
        occlusion_frame = path_data.get('occlusion_start_frame', 230)

        collision_time = collision_frame / PHYSICS_TOTAL_FRAMES * PHYSICS_DURATION
        catch_time = catch_frame / PHYSICS_TOTAL_FRAMES * PHYSICS_DURATION
        occlusion_time = occlusion_frame / PHYSICS_TOTAL_FRAMES * PHYSICS_DURATION

        # Get endpoints
        obj1_traj = np.array(path_data.get('obj1_trajectory', []))
        obj2_traj = np.array(path_data.get('obj2_trajectory', []))
        B_catch_x = path_data.get('B_catch_x', 0)
        D_catch_x = path_data.get('D_catch_x', 0)

        return {
            'collision_time': collision_time,
            'catch_time': catch_time,
            'occlusion_time': occlusion_time,
            'obj1_traj': obj1_traj,
            'obj2_traj': obj2_traj,
            'B_catch_x': B_catch_x,
            'D_catch_x': D_catch_x
        }
    except:
        return None


def create_continuous_hq_trajectory_plot(df_subset, egress_val, output_path):
    """Create trajectory plot with continuous HQ coloring."""

    # Get physics info from any trial at this egress
    sample_row = df_subset.iloc[0]
    path_num = sample_row['path_number']
    physics_info = get_path_physics_info(int(path_num))

    if physics_info is None:
        print(f"  [SKIP] Could not get physics info for path {path_num}")
        return False

    # Setup figure
    fig, ax = plt.subplots(figsize=(12, 8))

    # Color normalization for HQ
    hq_min = df_subset['HQ_z'].min()
    hq_max = df_subset['HQ_z'].max()
    norm = Normalize(vmin=hq_min, vmax=hq_max)
    cmap = cm.coolwarm  # Blue (low HQ) to Red (high HQ)

    # Store trajectories for mean calculation
    all_trajectories = []
    all_times = []
    all_hq = []

    # Plot individual trajectories
    for _, row in df_subset.iterrows():
        mouse_x = parse_array(row['mouse.x'])
        mouse_time = parse_array(row['mouse.time'])
        hq_z = row['HQ_z']

        if len(mouse_x) < 10 or len(mouse_time) < 10:
            continue

        # Align to physics start
        if len(mouse_time) > 0:
            time_aligned = mouse_time - mouse_time[0]

            # Plot with HQ-based color
            color = cmap(norm(hq_z))
            ax.plot(time_aligned, mouse_x, color=color, alpha=0.15, linewidth=0.5)

            all_trajectories.append(mouse_x)
            all_times.append(time_aligned)
            all_hq.append(hq_z)

    if len(all_trajectories) == 0:
        plt.close()
        return False

    # Interpolate to common time grid for mean trajectories by HQ tercile
    common_time = np.linspace(0, 1.8, 200)  # 0 to 1.8 seconds

    # Split by HQ tercile for mean trajectories
    hq_array = np.array(all_hq)
    tercile_33 = np.percentile(hq_array, 33)
    tercile_67 = np.percentile(hq_array, 67)

    for tercile_name, tercile_mask, color, label in [
        ('Low', hq_array <= tercile_33, '#4292c6', 'Low HQ (bottom tercile)'),
        ('High', hq_array >= tercile_67, '#ef3b2c', 'High HQ (top tercile)')
    ]:
        tercile_trajs = []
        for i, (traj, times) in enumerate(zip(all_trajectories, all_times)):
            if tercile_mask[i]:
                # Interpolate to common time
                if len(times) > 2 and times[-1] > 0:
                    interp_traj = np.interp(common_time, times, traj, left=np.nan, right=np.nan)
                    tercile_trajs.append(interp_traj)

        if len(tercile_trajs) > 3:
            tercile_array = np.array(tercile_trajs)
            mean_traj = np.nanmean(tercile_array, axis=0)
            sem_traj = np.nanstd(tercile_array, axis=0) / np.sqrt(np.sum(~np.isnan(tercile_array), axis=0))

            ax.plot(common_time, mean_traj, color=color, linewidth=3, label=label)
            ax.fill_between(common_time, mean_traj - sem_traj, mean_traj + sem_traj,
                           color=color, alpha=0.3)

    # Add physics reference lines
    collision_time = physics_info['collision_time']
    catch_time = physics_info['catch_time']
    B_catch_x = physics_info['B_catch_x']
    D_catch_x = physics_info['D_catch_x']

    ax.axvline(collision_time, color='purple', linestyle='--', linewidth=2, label=f'Collision ({collision_time:.2f}s)')
    ax.axvline(catch_time, color='green', linestyle='--', linewidth=2, label=f'Catch ({catch_time:.2f}s)')

    # Endpoint reference lines (post-catch only)
    if not np.isnan(D_catch_x):
        ax.hlines(D_catch_x, catch_time, common_time[-1], colors='green', linewidth=3, label='Physics-aligned endpoint')
    if not np.isnan(B_catch_x):
        ax.hlines(B_catch_x, catch_time, common_time[-1], colors='orange', linewidth=3, label='Violating endpoint')

    # Styling
    ax.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mouse X Position (PsychoPy coords)', fontsize=12, fontweight='bold')
    ax.set_title(f'Mouse Trajectory - Egress = {egress_val:.1f}°\n'
                 f'Color: Continuous HQ (blue=low, red=high), N = {len(all_trajectories)} trials',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1.8)

    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, label='HQ Composite (z-scored)')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    return True


# ============================================================================
# GENERATE TRAJECTORY PLOTS FOR KEY EGRESS LEVELS
# ============================================================================

print()
print("Generating continuous HQ trajectory plots...")
print("-" * 80)

# Focus on egress subcondition
df_egress = df_clean[df_clean['subcondition'] == 'egress']

# Key egress levels (focusing on ±15° where we see the HQ effect)
for egress_val in [15.0, -15.0, 7.5, -7.5]:
    df_level = df_egress[df_egress['egress'] == egress_val]

    if len(df_level) < 20:
        print(f"  [SKIP] Egress {egress_val:+.1f}: insufficient trials ({len(df_level)})")
        continue

    egress_str = f"{egress_val:+.1f}".replace('+', 'pos').replace('-', 'neg').replace('.', '_')
    output_path = OUTPUT_DIR / f'DRAFT_trajectory_continuous_hq_egress_{egress_str}.png'

    success = create_continuous_hq_trajectory_plot(df_level, egress_val, output_path)

    if success:
        print(f"  [OK] Egress {egress_val:+.1f}: {output_path.name}")
    else:
        print(f"  [FAIL] Egress {egress_val:+.1f}")


# ============================================================================
# CREATE SUMMARY PANEL: POST-COLLISION DIVERGENCE EXPLAINED
# ============================================================================

print()
print("Creating post-collision divergence explanation figure...")

# Focus on +15° egress where effect is clearest
df_15 = df_egress[df_egress['egress'] == 15.0]

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Get physics info
sample_row = df_15.iloc[0]
path_num = sample_row['path_number']
physics_info = get_path_physics_info(int(path_num))

# Panel A: Schematic of post-collision divergence
ax = axes[0]

# Draw timeline
times = np.linspace(0, 1.8, 100)

# Pre-collision: both groups similar
pre_coll = physics_info['collision_time']
post_coll = physics_info['catch_time']

# Simulated trajectories
np.random.seed(42)
low_hq_pre = np.sin(times[times < pre_coll] * 5) * 0.02
low_hq_post = low_hq_pre[-1] + (times[times >= pre_coll] - pre_coll) * 0.02 + np.random.randn(len(times[times >= pre_coll])) * 0.01

high_hq_pre = np.sin(times[times < pre_coll] * 5) * 0.02
high_hq_post = high_hq_pre[-1] + (times[times >= pre_coll] - pre_coll) * 0.08 + np.random.randn(len(times[times >= pre_coll])) * 0.01

ax.plot(times[times < pre_coll], low_hq_pre, 'b-', linewidth=3, label='Low HQ')
ax.plot(times[times >= pre_coll], low_hq_post, 'b-', linewidth=3)

ax.plot(times[times < pre_coll], high_hq_pre, 'r-', linewidth=3, label='High HQ')
ax.plot(times[times >= pre_coll], high_hq_post, 'r-', linewidth=3)

ax.axvline(pre_coll, color='purple', linestyle='--', linewidth=2)
ax.axvline(post_coll, color='green', linestyle='--', linewidth=2)

ax.axhline(0.12, color='green', linewidth=3, xmin=0.6, xmax=1.0, label='Physics-aligned endpoint')
ax.axhline(0.0, color='orange', linewidth=3, xmin=0.6, xmax=1.0, label='Violating endpoint')

# Annotations
ax.annotate('Collision', xy=(pre_coll, 0.15), fontsize=11, ha='center')
ax.annotate('Catch', xy=(post_coll, 0.15), fontsize=11, ha='center')
ax.annotate('Pre-collision:\nBoth groups track\nsimilarly', xy=(0.3, -0.08), fontsize=10,
            ha='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
ax.annotate('Post-collision divergence:\nHigh HQ trends toward\nphysics-aligned endpoint',
            xy=(1.3, 0.08), fontsize=10, ha='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

ax.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
ax.set_ylabel('Cursor X Position', fontsize=12, fontweight='bold')
ax.set_title('A. Post-Collision Divergence Schematic', fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.set_xlim(0, 1.8)
ax.set_ylim(-0.15, 0.2)
ax.grid(alpha=0.3)

# Panel B: Actual data at 15° with tercile means
ax = axes[1]

# Collect real trajectories
all_trajectories = []
all_times = []
all_hq = []

for _, row in df_15.iterrows():
    mouse_x = parse_array(row['mouse.x'])
    mouse_time = parse_array(row['mouse.time'])
    hq_z = row['HQ_z']

    if len(mouse_x) < 10 or len(mouse_time) < 10:
        continue

    time_aligned = mouse_time - mouse_time[0]
    all_trajectories.append(mouse_x)
    all_times.append(time_aligned)
    all_hq.append(hq_z)

# Plot tercile means
common_time = np.linspace(0, 1.8, 200)
hq_array = np.array(all_hq)
tercile_33 = np.percentile(hq_array, 33)
tercile_67 = np.percentile(hq_array, 67)

for tercile_name, tercile_mask, color, label in [
    ('Low', hq_array <= tercile_33, '#4292c6', f'Low HQ tercile (n={np.sum(hq_array <= tercile_33)})'),
    ('High', hq_array >= tercile_67, '#ef3b2c', f'High HQ tercile (n={np.sum(hq_array >= tercile_67)})')
]:
    tercile_trajs = []
    for i, (traj, times) in enumerate(zip(all_trajectories, all_times)):
        if tercile_mask[i] and len(times) > 2 and times[-1] > 0:
            interp_traj = np.interp(common_time, times, traj, left=np.nan, right=np.nan)
            tercile_trajs.append(interp_traj)

    if len(tercile_trajs) > 3:
        tercile_array = np.array(tercile_trajs)
        mean_traj = np.nanmean(tercile_array, axis=0)
        sem_traj = np.nanstd(tercile_array, axis=0) / np.sqrt(np.sum(~np.isnan(tercile_array), axis=0))

        ax.plot(common_time, mean_traj, color=color, linewidth=3, label=label)
        ax.fill_between(common_time, mean_traj - sem_traj, mean_traj + sem_traj,
                       color=color, alpha=0.3)

# Add reference lines
if physics_info:
    ax.axvline(physics_info['collision_time'], color='purple', linestyle='--', linewidth=2, label='Collision')
    ax.axvline(physics_info['catch_time'], color='green', linestyle='--', linewidth=2, label='Catch')

    if not np.isnan(physics_info['D_catch_x']):
        ax.hlines(physics_info['D_catch_x'], physics_info['catch_time'], 1.8,
                  colors='green', linewidth=3, linestyle='-', label='Physics-aligned')
    if not np.isnan(physics_info['B_catch_x']):
        ax.hlines(physics_info['B_catch_x'], physics_info['catch_time'], 1.8,
                  colors='orange', linewidth=3, linestyle='-', label='Violating')

ax.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
ax.set_ylabel('Cursor X Position (PsychoPy coords)', fontsize=12, fontweight='bold')
ax.set_title('B. Actual Data: Egress = +15°', fontsize=13, fontweight='bold')
ax.legend(loc='upper right', fontsize=9)
ax.set_xlim(0, 1.8)
ax.grid(alpha=0.3)

plt.suptitle('Post-Collision Divergence: HQ Groups Separate After Ball Collision',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()

output_path = OUTPUT_DIR / 'DRAFT_post_collision_divergence_explained.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  [OK] {output_path.name}")


print()
print("=" * 80)
print("CONTINUOUS HQ TRAJECTORY PLOTS COMPLETE")
print("=" * 80)
print(f"Output directory: {OUTPUT_DIR}")
