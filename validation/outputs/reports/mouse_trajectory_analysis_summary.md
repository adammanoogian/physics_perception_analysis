# V4 Mouse Trajectory Analysis - Summary Report

**Date:** 2025-11-07
**Status:** Completed
**Output Location:** `validation/outputs/`

---

## Overview

Successfully implemented and validated a mouse trajectory analysis system for V4 human behavioral data. The system extracts per-frame mouse tracking data, generates occupancy heatmaps, and creates synchronized 3-panel GIF visualizations showing ground truth physics, occluded view, and mouse cursor movements.

---

## Data Extraction

### Mouse Trajectory Data
- **Source:** Raw PsychoPy CSV files from `physics_v4/data/`
- **Extracted:** 335 complete mouse trajectories from 5 participants
- **Per-frame tracking:** ~220 frames per trial (mean), captured at ~60 FPS
- **Trial duration:** ~3 seconds average

### Data Structure
```
Mouse coordinates: PsychoPy 'height' units [-0.5, 0.5]
X range: [-0.66, +0.50]
Y range: [-0.50, +0.50]
Format: Per-frame arrays of [x, y] positions with timestamps
```

### Physics Simulation Data
- **Source:** `data/task_v4/batch_data.npy`
- **Total trials:** 78 (67 valid with complete position data, 11 test/practice trials)
- **Valid trials:** Trials with complete A_pos and B_pos keys, no NaN values
- **Physics frames:** 120 frames per trial at ~60 FPS

---

## Visualizations Created

### 1. Mouse Occupancy Heatmaps

#### A. Aggregate Heatmap (`mouse_heatmap_aggregate.png`)
- **Description:** Combined occupancy density across all 335 trials and 5 participants
- **Features:**
  - Gaussian smoothing (sigma=2) for visual clarity
  - Canvas boundaries marked in cyan
  - Center marker showing origin
  - Normalized by number of trials
- **Key Findings:**
  - High occupancy in lower canvas region (starting position ~Y=-0.38)
  - Movement primarily vertical towards catch zone
  - Spread indicates variability in horizontal exploration

#### B. Per-Participant Heatmaps (`mouse_heatmaps_by_participant.png`)
- **Description:** 2x3 grid showing individual participant movement patterns
- **Participants:** 5 participants, ~67 trials each
- **Purpose:** Identify participant-specific cursor strategies and outliers

#### C. Sample Trajectories (`mouse_sample_trajectories.png`)
- **Description:** 6 individual trial trajectories with time-colored gradients
- **Features:**
  - Start position marked in green
  - End position marked in red
  - Color gradient shows temporal progression
  - Duration and path information displayed
- **Purpose:** Visualize individual decision-making trajectories

### 2. Side-by-Side GIF Visualizations

#### Created Files
```
validation/outputs/figures/mouse_gifs/
├── mouse_traj_trial_000_p55ac3198.gif (130 KB, 120 frames)
├── mouse_traj_trial_001_p55ac3198.gif (156 KB, 120 frames)
├── mouse_traj_trial_002_p55ac3198.gif (155 KB, 120 frames)
├── mouse_traj_trial_003_p55ac3198.gif (177 KB, 120 frames)
└── mouse_traj_trial_005_p55ac3198.gif (148 KB, 120 frames)
```

#### GIF Structure (3 Panels)
1. **Ground Truth** (Left panel)
   - Complete physics simulation
   - Ball A (red, cue ball) and Ball B (blue, target ball)
   - Full trajectories visible throughout trial

2. **Occluded View** (Center panel)
   - What participants actually saw
   - Pre-collision occlusion applied at cutoff_index
   - Ball B disappears when occluded

3. **Mouse Tracking** (Right panel)
   - Faded physics overlays (for reference)
   - Green mouse cursor with crosshair
   - Trailing effect (last 10 frames) showing movement
   - Real-time synchronization with physics simulation

#### Technical Specs
- **Resolution:** 3 panels × 400px + padding = 1250px width × 420px height
- **Frame rate:** 30 FPS
- **Duration:** 4 seconds (120 frames)
- **Synchronization:** Mouse position interpolated to match physics frame timing

---

## Scripts Created

All scripts follow existing project patterns and are ready for integration into main analysis pipeline.

### 1. Data Extraction
**File:** `validation/analyze_mouse_trajectories.py`
- Extracts mouse trajectories from raw PsychoPy CSVs
- Parses per-frame mouse.x, mouse.y, mouse.time arrays
- Handles participant ID forward-filling
- Exports summary statistics to CSV

### 2. Heatmap Generation
**File:** `validation/create_mouse_heatmaps.py`
- Generates 3 types of heatmaps (aggregate, per-participant, samples)
- Uses 2D histograms with Gaussian smoothing
- Matplotlib/Seaborn for publication-quality figures
- Standalone script, reusable for different datasets

### 3. GIF Visualization
**File:** `validation/create_mouse_gifs_v2.py`
**Status:** Fully working, follows `export_gifs.py` pattern

**Key Features:**
- **Modular design:** Separate functions for panel rendering, coordinate conversion
- **NaN handling:** Gracefully skips invalid coordinates
- **Trial validation:** Automatically filters to valid trials only
- **Coordinate system:** Matches v2 transformation (PsychoPy 'height' units)
- **Mouse synchronization:** Interpolates mouse position to match physics frame timing
- **Integration ready:** Uses same data structures and patterns as existing GIF scripts

**Functions:**
```python
coord_to_screen(coord_pair, panel_size)
  # Converts PsychoPy coords to screen pixels, handles NaN

render_panel(panel_size, ball_a_pos, ball_b_pos, ...)
  # Renders single panel with physics + optional mouse overlay

create_sidebyside_gif(trial_data, mouse_traj, output_path)
  # Main GIF creation function, combines 3 panels
```

### 4. Utility Scripts
- `validation/examine_mouse_data_structure.py` - Data format inspection
- `validation/examine_v4_batch_structure.py` - Physics data structure
- `validation/find_valid_trials.py` - Trial validation helper

---

## Key Technical Insights

### 1. Coordinate Systems
- **Physics simulation:** PsychoPy 'height' units [-0.5, 0.5]
- **Mouse tracking:** Same coordinate system (no transformation needed)
- **Screen rendering:** Conversion formula matches `export_gifs.py`
  ```python
  screen_x = int((x + 0.5) * panel_size)
  screen_y = int((1 - (y + 0.5)) * panel_size)  # Y-axis flip
  ```

### 2. Data Completeness
- **Valid trials:** 67 out of 78 (85.9%)
- **Invalid trials:** Missing position keys (likely test/practice runs)
- **NaN handling:** Some trials have NaN values in reduced positions (handled gracefully)

### 3. Mouse-Physics Synchronization
- **Physics:** 120 frames at ~60 FPS (fixed rate)
- **Mouse:** Variable frame count (76-648 frames) at ~60 FPS (actual capture rate)
- **Solution:** Nearest-neighbor interpolation based on timestamp matching

### 4. Performance
- **Heatmap generation:** ~5 seconds for all visualizations
- **GIF creation:** ~12 seconds per GIF (120 frames × 3 panels)
- **Batch processing:** Could generate all 335 trials in ~70 minutes

---

## Integration Pathway

### Phase 1: Validation (Current - COMPLETE)
✓ Extract mouse trajectories
✓ Create heatmap visualizations
✓ Generate sample 3-panel GIFs
✓ Validate coordinate transformations
✓ Confirm data quality

### Phase 2: Pipeline Integration (Ready)
**When approved by user:**

1. **Move scripts to main pipeline:**
   ```
   validation/create_mouse_gifs_v2.py
     → scripts/analysis/export_mouse_trajectory_gifs.py

   validation/create_mouse_heatmaps.py
     → scripts/analysis/generate_mouse_heatmaps_v4.py
   ```

2. **Add to analysis pipeline:**
   - Integrate mouse trajectory extraction into `get_human_data_v4.py`
   - Add heatmap generation to `generate_all_plots_v4.py`
   - Create batch GIF export function (parallelize for all valid trials)

3. **Update configuration:**
   - Add mouse trajectory analysis flags to `analysis_config_v4.py`
   - Add output directories to `docs/FOLDER_STRUCTURE.md`
   - Update `docs/ANALYSIS_PIPELINE_PLOTS.md`

4. **Testing:**
   - Run on complete v4 dataset (335 trials)
   - Verify all GIFs render correctly
   - Check heatmaps for data quality issues

---

## Future Enhancements

### Immediate Next Steps
1. **Quantitative metrics:**
   - Initial movement latency (time to first movement)
   - Movement velocity profiles
   - Trajectory straightness/curvature
   - Decision time (time cursor enters catch zone)

2. **Statistical analysis:**
   - Correlate movement patterns with error metrics
   - Compare trajectories across subconditions
   - Identify hesitation or correction patterns

3. **Advanced visualizations:**
   - Velocity heatmaps (speed across canvas regions)
   - Direction fields (movement vectors)
   - Confidence-weighted trajectories (link to slider ratings)

### Long-term Possibilities
- **Machine learning:** Classify prediction strategies from trajectory shape
- **Reaction time analysis:** Link trajectory onset to ball collision timing
- **Attention modeling:** Infer focus of attention from cursor position
- **Comparative analysis:** V2 vs V4 cursor movement patterns

---

## Files Generated

### Data
```
validation/outputs/data/
└── mouse_trajectories_summary.csv (335 trajectories × 9 metrics)
```

### Figures
```
validation/outputs/figures/
├── mouse_heatmap_aggregate.png (aggregate occupancy)
├── mouse_heatmaps_by_participant.png (5 participant heatmaps)
├── mouse_sample_trajectories.png (6 sample trajectories)
└── mouse_gifs/
    ├── mouse_traj_trial_000_p55ac3198.gif
    ├── mouse_traj_trial_001_p55ac3198.gif
    ├── mouse_traj_trial_002_p55ac3198.gif
    ├── mouse_traj_trial_003_p55ac3198.gif
    └── mouse_traj_trial_005_p55ac3198.gif
```

### Reports
```
validation/outputs/reports/
└── mouse_trajectory_analysis_summary.md (this document)
```

---

## Conclusion

Mouse trajectory analysis infrastructure is complete and validated. All scripts are modular, follow existing project patterns, and are ready for integration into the main analysis pipeline upon user approval.

The 3-panel GIF visualizations successfully demonstrate:
1. **Ground truth physics** - Full simulation
2. **Participant experience** - Occluded view
3. **Decision process** - Mouse cursor movements

This provides a comprehensive view of how participants interact with the task and make predictions about ball trajectories.

**Status:** ✓ Ready for integration when instructed
