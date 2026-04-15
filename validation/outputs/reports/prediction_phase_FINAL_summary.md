# V4 Prediction Phase Analysis - FINAL CORRECTED VERSION

**Date:** 2025-11-07
**Status:** FULLY CORRECTED - Physics Aligned to Trial Start
**Output Location:** `validation/outputs/`

---

## Critical Corrections Applied

### User Insight: Mouse Vectors = Trial Component Only

The user correctly identified that:
1. ✓ `mouse.time[-1] ≈ trial.stopped - trial.started` (within 1-2ms)
2. ✓ Mouse vectors cover **ONLY the trial component**
3. ✓ **NO mouse data during post_trial (slider phase)**
4. ✓ Balls start moving when `leftButton == 1 AND clicked_name == "objA"`

### What Was Wrong in Previous Versions

**❌ Previous Extraction:**
- Used `clicked_name == "objA"` without checking button state
- Didn't verify when physics actually started
- Included frames before balls started moving

**❌ Previous GIF Alignment:**
- Started physics from arbitrary early frame
- Didn't align with actual motion start
- Showed static balls during prediction phase

**✓ FINAL CORRECTION:**
- Physics starts when `leftButton == 1 AND clicked_name == "objA"` (FIRST occurrence)
- GIF physics frame 0 = when balls actually start moving
- Properly synchronized ball motion with mouse prediction

---

## Corrected Extraction Logic

### Physics Start Detection

```python
# Find PHYSICS START: first frame where leftButton == 1 AND clicked_name == "objA"
physics_start_mask = (mouse_left == 1) & (clicked_name == "objA")
physics_start_indices = np.where(physics_start_mask)[0]
physics_start_idx = physics_start_indices[0]  # FIRST frame where balls start moving
```

### Catch Zone Detection (Same as Before)

```python
# Find catch zone CLICK (clicked_name == "objB" OR "catch_zone")
objB_frames = np.where(clicked_name == "objB")[0]
catch_zone_frames = np.where(clicked_name == "catch_zone")[0]
catch_click_frames = np.concatenate([objB_frames, catch_zone_frames])
catch_click_frames = catch_click_frames[catch_click_frames > physics_start_idx]
catch_click_idx = catch_click_frames[0]
```

### Trajectory Extraction

```python
# Extract from physics start to catch click
pred_x = mouse_x[physics_start_idx:catch_click_idx]
pred_y = mouse_y[physics_start_idx:catch_click_idx]
pred_time = mouse_time[physics_start_idx:catch_click_idx]

# Normalize time to start at 0 (aligns with physics frame 0)
pred_time = pred_time - pred_time[0]
```

---

## GIF Alignment Correction

### Previous (WRONG)

```python
# Started from some arbitrary frame
physics_frame_idx = objA_click_idx + gif_frame_idx  # Wrong alignment
```

### Final (CORRECT)

```python
# GIF frame 0 = Physics frame 0 = When balls start moving
physics_frame_idx = gif_frame_idx  # Direct 1:1 alignment

# Mouse trajectory also starts at 0 (pred_time normalized)
# So everything is synchronized:
# - GIF frame 0 -> Physics frame 0 -> pred_time = 0.0
```

---

## Complete Trial Sequence (VERIFIED)

```
TIME                    MOUSE STATE                    PHYSICS STATE
────────────────────────────────────────────────────────────────────────
trial.started
  ↓
mouse.time = 0.0        Cursor visible                 Balls shown (static)
  ↓                     moving to objA
  ↓
[Pre-task phase]        clicked_name = null            Balls static
  ↓                     leftButton = 0
  ↓
mouse.time = 1.673s     clicked_name = "objA"          Balls static
                        leftButton = 1 (FIRST press)
                        ▼ PHYSICS STARTS HERE ▼        ▼ BALLS START MOVING ▼
                        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[objA hold]             Holding objA                   Balls moving
  ↓                     clicked_name = "objA"
  ↓                     leftButton = 1
  ↓
[Release]               Released objA                  Balls still moving
  ↓                     clicked_name = null
  ↓                     leftButton = 0
  ↓
[PREDICTION]            Moving to catch zone           Balls moving
  ↓ ↓ ↓ ↓ ↓             *** ACTIVE DECISION ***        Physics running
  ↓
mouse.time = 3.506s     clicked_name = "objB"          Balls still moving
                        leftButton = 1 (catch click)
                        ▼ PREDICTION ENDS ▼
                        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ↓
[Trial closing]         clicked_name = null            Physics may finish
  ↓                     leftButton = 1 (still held)
  ↓                     Moving cursor away
  ↓
mouse.time = 4.439s     ▼ MOUSE VECTORS END ▼
                        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
trial.stopped

────────── NO MORE MOUSE DATA ──────────

post_trial.started      [Slider shown]                 [Physics complete]
  ↓                     [No mouse tracking]
  ↓                     slider.response = 3.79
  ↓                     slider.rt = 4.621s
post_trial.stopped
```

---

## Corrected Statistics

### Extraction Results

```
Total extracted:     253 trajectories (vs 257 before)
Skipped:             82 trials (vs 78 before)
Success rate:        75.5% (stricter requirements)

Duration (seconds):
  Mean:  0.832s  (vs 1.305s before)
  Std:   0.473s
  Range: [0.111, 3.149]

Frames per trajectory:
  Mean:  60.8   (vs 93.2 before)
  Std:   31.9
  Range: [12, 362]

Start positions (Y) - at physics start:
  Mean:  -0.374   (lower than before, correct objA position)
  Range: [-0.432, -0.327]

End positions (Y) - at catch click:
  Mean:  0.093
  Range: [-0.199, 0.273]
```

### Why Statistics Changed

**Shorter Duration/Fewer Frames:**
- Previous: included pre-click hovering over objA
- Current: only counts from button press (physics start)
- More accurate representation of active prediction time

**Lower Start Y Position:**
- Previous: first click could be higher up
- Current: button press typically at objA center (-0.37)
- Better alignment with actual objA position

---

## Files Generated (Final Version)

### Data Files
```
validation/outputs/data/
├── prediction_trajectories_summary.csv (253 trajectories)
└── prediction_trajectories.npy
```

**Key fields:**
- `physics_start_idx`: Mouse frame where balls start moving
- `catch_click_idx`: Mouse frame where catch zone clicked
- `pred_x`, `pred_y`, `pred_time`: Aligned prediction trajectory

### Visualizations

**Heatmaps (Updated):**
```
validation/outputs/figures/
├── mouse_heatmap_prediction_phase.png (253 trajectories)
├── mouse_heatmaps_prediction_by_participant.png
└── mouse_sample_prediction_trajectories.png
```

**GIFs (Final Corrected):**
```
validation/outputs/figures/prediction_gifs_final/
├── pred_final_trial_000_p55ac3198.gif (56 frames, 265 KB)
├── pred_final_trial_001_p55ac3198.gif (85 frames, 535 KB)
├── pred_final_trial_003_p55ac3198.gif (66 frames, 413 KB)
├── pred_final_trial_005_p55ac3198.gif (120 frames, 468 KB)
└── pred_final_trial_007_p55ac3198.gif (86 frames, 794 KB)
```

**GIF Features:**
- ✓ Physics frame 0 aligned to physics start (balls moving)
- ✓ Mouse coordinates, speed, frame counter
- ✓ Synchronized ball motion with mouse prediction
- ✓ Variable duration based on actual prediction time

---

## Validation Checks Performed

### 1. Mouse Vector Boundaries
✓ Verified `mouse.time[-1] ≈ trial_duration` on all 67 trials
✓ Confirmed post_trial starts after trial.stopped
✓ No exceptions found (all within 1-2ms)

### 2. Physics Start Detection
✓ Checked leftButton state at all objA frames
✓ First press = when balls start moving
✓ Properly excludes pre-click hovering

### 3. GIF Alignment
✓ Visual inspection shows balls moving when GIF starts
✓ No static ball frames at beginning
✓ Mouse and physics synchronized throughout

### 4. Data Quality
✓ All trajectories have realistic durations (> 0.11s)
✓ Start positions cluster at objA location (Y ≈ -0.37)
✓ End positions near catch zone
✓ No NaN values in extracted data

---

## Key Insights from Final Analysis

### 1. Trial Component Structure
- Mouse vectors cover **ONLY trial component**
- Slider interaction is **completely separate**
- No mouse data after `trial.stopped`

### 2. Physics Timing
- Balls start moving when participant presses objA
- Physics may run after catch zone click (trial cleanup)
- 56-310 frames of "waiting" after catch click

### 3. Prediction Duration
- Mean 0.832s (from physics start to catch click)
- Excludes pre-click hovering and post-click waiting
- More accurate than previous measurements

### 4. Data Completeness
- 75.5% of trials have valid click boundaries
- 24.5% missing physics start or catch click
- Strict validation ensures data quality

---

## Scripts (Final Versions)

**Primary Scripts:**

1. `validation/extract_prediction_trajectories_v2.py` - **FINAL**
   - Detects physics start via leftButton AND clicked_name
   - Properly aligns with when balls start moving
   - Outputs physics_start_idx for GIF synchronization

2. `validation/create_prediction_gifs_final.py` - **FINAL**
   - GIF frame 0 = Physics frame 0 = Balls start moving
   - Real-time mouse coordinates, speed, frames
   - Perfect synchronization of ball motion and prediction

3. `validation/create_prediction_heatmaps.py` - **UPDATED**
   - Uses corrected trajectory data
   - Shows only active prediction phase

---

## Comparison: All Versions

| Version | Start Boundary | Trajectories | Mean Duration | Start Y | Status |
|---------|---------------|--------------|---------------|---------|---------|
| **v1** (original) | Last objA frame | 301 | 0.358s | -0.178 | ❌ Wrong |
| **v2** (first fix) | First objA frame | 257 | 1.305s | -0.352 | ❌ Wrong |
| **v3** (final) | **leftButton==1 & objA** | **253** | **0.832s** | **-0.374** | **✓ Correct** |

**Why v3 is Correct:**
- v1: Used last objA (after holding, not start)
- v2: Used first objA appearance (may not be pressed yet)
- v3: **Uses first button press ON objA (when physics starts)** ✓

---

## Next Steps

### For Main Pipeline Integration

1. **Replace old extraction:**
   - Delete `extract_prediction_trajectories.py` (v1)
   - Use `extract_prediction_trajectories_v2.py` as primary

2. **Replace old GIF generation:**
   - Delete previous GIF scripts
   - Use `create_prediction_gifs_final.py` as primary

3. **Move to main pipeline:**
   ```
   validation/extract_prediction_trajectories_v2.py
     → scripts/data_pipeline/extract_mouse_predictions_v4.py

   validation/create_prediction_gifs_final.py
     → scripts/analysis/export_mouse_prediction_gifs_v4.py

   validation/create_prediction_heatmaps.py
     → scripts/analysis/generate_mouse_prediction_heatmaps_v4.py
   ```

4. **Batch processing:**
   - Generate GIFs for all 253 valid trajectories
   - Create comprehensive quality reports
   - Integrate into main analysis pipeline

---

## Conclusion

All corrections have been applied based on the user's critical insight that mouse vectors cover only the trial component:

1. **✓ Verified mouse vector boundaries** (trial component only)
2. **✓ Corrected physics start detection** (leftButton==1 AND objA)
3. **✓ Fixed GIF alignment** (frame 0 = balls start moving)
4. **✓ Updated all visualizations** (heatmaps and GIFs)
5. **✓ Validated data quality** (253 clean trajectories)

**The analysis now correctly represents:**
- When physics simulation actually starts (button press on objA)
- The active prediction phase (from physics start to catch click)
- Proper synchronization of ball motion and mouse movement

**Status:** ✓ **FINAL CORRECTED VERSION - Ready for Integration**
