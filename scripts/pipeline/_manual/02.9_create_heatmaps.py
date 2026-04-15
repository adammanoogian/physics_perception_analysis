"""
Create Prediction Phase Heat maps
==================================

Generate heatmaps showing mouse occupancy during prediction phase only
(from objA release to catch zone entry).

Outputs:
- Aggregate heatmap across all trials
- Per-participant heatmaps
- Sample trajectories

Note: This script is NOT included in the automated pipeline.
Run manually with: python scripts/pipeline/_manual/02.9_create_heatmaps.py
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter


# Paths (using absolute paths)
DATA_DIR = PROJECT_ROOT / "validation/outputs/data"
OUTPUT_DIR = PROJECT_ROOT / "figures/v5/mouse_metrics/heatmaps"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load prediction trajectories
traj_path = DATA_DIR / "prediction_trajectories.npy"
print(f"Loading prediction trajectories from: {traj_path}")

if not traj_path.exists():
    print(f"ERROR: Trajectory file not found: {traj_path}")
    print("Run 02.2_extract_mouse_trajectories.py first to generate this file.")
    sys.exit(1)

try:
    trajectories = np.load(traj_path, allow_pickle=True)
except Exception as e:
    print(f"ERROR: Failed to load trajectories: {e}")
    sys.exit(1)

if len(trajectories) == 0:
    print("ERROR: No trajectories found in file.")
    sys.exit(1)

# Validate trajectory format
sample_traj = trajectories[0]
required_keys = ["pred_x", "pred_y", "participant"]
if not isinstance(sample_traj, dict):
    print(
        f"ERROR: Unexpected trajectory format. Expected dict, got {type(sample_traj)}"
    )
    print(
        "Trajectory data may need regeneration with 02.2_extract_mouse_trajectories.py"
    )
    sys.exit(1)

missing_keys = [k for k in required_keys if k not in sample_traj]
if missing_keys:
    print(f"ERROR: Missing required keys in trajectories: {missing_keys}")
    print(f"Available keys: {list(sample_traj.keys())}")
    sys.exit(1)

print(f"Loaded {len(trajectories)} trajectories\n")

# 1. AGGREGATE HEATMAP

print("=" * 80)
print("CREATING AGGREGATE HEATMAP")
print("=" * 80)

# Create 2D histogram
x_bins = np.linspace(-0.7, 0.7, 100)
y_bins = np.linspace(-0.6, 0.6, 100)
heatmap = np.zeros((len(y_bins) - 1, len(x_bins) - 1))

for traj in trajectories:
    H, _, _ = np.histogram2d(traj["pred_y"], traj["pred_x"], bins=[y_bins, x_bins])
    heatmap += H

# Normalize by number of trajectories
heatmap = heatmap / len(trajectories)

# Smooth
heatmap_smooth = gaussian_filter(heatmap, sigma=2)

# Plot
fig, ax = plt.subplots(figsize=(8, 8))
im = ax.imshow(
    heatmap_smooth,
    extent=[-0.7, 0.7, -0.6, 0.6],
    origin="lower",
    cmap="YlOrRd",
    aspect="auto",
)

# Canvas boundaries (from previous analysis)
canvas_x = [-0.66, 0.50]
canvas_y = [-0.50, 0.50]
ax.plot(
    [canvas_x[0], canvas_x[1], canvas_x[1], canvas_x[0], canvas_x[0]],
    [canvas_y[0], canvas_y[0], canvas_y[1], canvas_y[1], canvas_y[0]],
    "c-",
    linewidth=2,
    label="Canvas",
)

# Catch zone
ax.axhline(y=0.3, color="red", linestyle="--", alpha=0.7, label="Catch zone")

# Origin
ax.plot(0, 0, "k+", markersize=15, markeredgewidth=2, label="Origin")

ax.set_xlabel("X Position (PsychoPy units)", fontsize=12)
ax.set_ylabel("Y Position (PsychoPy units)", fontsize=12)
ax.set_title(
    f"Prediction Phase Mouse Occupancy (N={len(trajectories)} trials)",
    fontsize=14,
    fontweight="bold",
)
ax.legend(loc="upper right")
ax.grid(True, alpha=0.3)

plt.colorbar(im, ax=ax, label="Normalized occupancy")
plt.tight_layout()

output_path = OUTPUT_DIR / "mouse_heatmap_prediction_phase.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
print(f"[SAVED] {output_path}")
plt.close()

# 2. PER-PARTICIPANT HEATMAPS

print("\n" + "=" * 80)
print("CREATING PER-PARTICIPANT HEATMAPS")
print("=" * 80)

# Group by participant
participants = {}
for traj in trajectories:
    p_id = traj["participant"]
    if p_id not in participants:
        participants[p_id] = []
    participants[p_id].append(traj)

print(f"Found {len(participants)} participants")

# Create subplot grid
n_participants = len(participants)
n_cols = 3
n_rows = (n_participants + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
axes = axes.flatten() if n_participants > 1 else [axes]

for idx, (p_id, p_trajs) in enumerate(sorted(participants.items())):
    ax = axes[idx]

    # Create heatmap for this participant
    heatmap_p = np.zeros((len(y_bins) - 1, len(x_bins) - 1))
    for traj in p_trajs:
        H, _, _ = np.histogram2d(traj["pred_y"], traj["pred_x"], bins=[y_bins, x_bins])
        heatmap_p += H

    heatmap_p = heatmap_p / len(p_trajs)
    heatmap_p_smooth = gaussian_filter(heatmap_p, sigma=2)

    im = ax.imshow(
        heatmap_p_smooth,
        extent=[-0.7, 0.7, -0.6, 0.6],
        origin="lower",
        cmap="YlOrRd",
        aspect="auto",
    )

    ax.plot(
        [canvas_x[0], canvas_x[1], canvas_x[1], canvas_x[0], canvas_x[0]],
        [canvas_y[0], canvas_y[0], canvas_y[1], canvas_y[1], canvas_y[0]],
        "c-",
        linewidth=1.5,
    )
    ax.axhline(y=0.3, color="red", linestyle="--", alpha=0.7)
    ax.plot(0, 0, "k+", markersize=12, markeredgewidth=2)

    ax.set_xlabel("X Position")
    ax.set_ylabel("Y Position")
    ax.set_title(f"{p_id[:8]}... (N={len(p_trajs)})", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.3)

    plt.colorbar(im, ax=ax, label="Norm. occupancy")

# Hide empty subplots
for idx in range(len(participants), len(axes)):
    axes[idx].axis("off")

plt.suptitle(
    "Prediction Phase Mouse Occupancy by Participant", fontsize=16, fontweight="bold"
)
plt.tight_layout()

output_path = OUTPUT_DIR / "mouse_heatmaps_prediction_by_participant.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
print(f"[SAVED] {output_path}")
plt.close()

# 3. SAMPLE TRAJECTORIES

print("\n" + "=" * 80)
print("CREATING SAMPLE TRAJECTORIES")
print("=" * 80)

# Select 4 diverse samples
sample_indices = np.linspace(0, len(trajectories) - 1, 4, dtype=int)
sample_trajs = [trajectories[i] for i in sample_indices]

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for idx, traj in enumerate(sample_trajs):
    ax = axes[idx]

    pred_x = traj["pred_x"]
    pred_y = traj["pred_y"]
    pred_time = traj["pred_time"]

    # Plot trajectory with time-colored gradient
    points = np.array([pred_x, pred_y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    from matplotlib.collections import LineCollection

    lc = LineCollection(segments, cmap="viridis", linewidth=2)
    lc.set_array(pred_time)
    ax.add_collection(lc)

    # Start and end markers
    ax.plot(pred_x[0], pred_y[0], "go", markersize=10, label="Start (objA release)")
    ax.plot(pred_x[-1], pred_y[-1], "r*", markersize=15, label="End (catch entry)")

    # Canvas
    ax.plot(
        [canvas_x[0], canvas_x[1], canvas_x[1], canvas_x[0], canvas_x[0]],
        [canvas_y[0], canvas_y[0], canvas_y[1], canvas_y[1], canvas_y[0]],
        "c-",
        linewidth=1.5,
        alpha=0.7,
        label="Canvas",
    )

    # Catch zone
    ax.axhline(y=0.3, color="red", linestyle="--", alpha=0.5, label="Catch zone")
    ax.plot(0, 0, "k+", markersize=10, markeredgewidth=1.5)

    ax.set_xlim(-0.7, 0.7)
    ax.set_ylim(-0.6, 0.6)
    ax.set_xlabel("X Position")
    ax.set_ylabel("Y Position")
    ax.set_title(
        f"Trial {traj['trial_num']} | Duration: {traj['duration']:.2f}s | Frames: {traj['n_frames']}",
        fontsize=10,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=7)

    plt.colorbar(lc, ax=ax, label="Time (s)")

plt.suptitle("Sample Prediction Phase Trajectories", fontsize=16, fontweight="bold")
plt.tight_layout()

output_path = OUTPUT_DIR / "mouse_sample_prediction_trajectories.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
print(f"[SAVED] {output_path}")
plt.close()

print("\n" + "=" * 80)
print("HEATMAP GENERATION COMPLETE")
print("=" * 80)
print(f"All heatmaps saved to: {OUTPUT_DIR}")
