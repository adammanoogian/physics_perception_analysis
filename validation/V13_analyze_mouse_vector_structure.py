"""
Analyze Mouse Data Vector Structure
====================================

Examine what each element in mouse data vectors represents
by looking at trial timing and clicked_name patterns.
"""

import pandas as pd
import numpy as np
import ast
import json
from pathlib import Path

# Load one CSV file
csv_path = Path("C:/Users/aman0087/Documents/Github/physics_v4/data/55ac3198fdf99b6de3b68b23_physics_v4_2025-11-06_14h00.29.032.csv")

df = pd.read_csv(csv_path)
print(f"Loaded CSV: {csv_path.name}\n")

# Find rows with mouse data
mouse_rows = df[df['mouse.x'].notna() & df['trial.started'].notna()].copy()

# Examine first trial in detail
print("=" * 80)
print("DETAILED ANALYSIS OF FIRST TRIAL")
print("=" * 80)

row = mouse_rows.iloc[0]

# Parse all relevant columns
trial_num = row['PhysicsBlock.thisTrialN']
path_num = row['path_number']

# Timing columns
trial_started = row['trial.started']
trial_stopped = row['trial.stopped']
post_trial_started = row['post_trial.started']
post_trial_stopped = row['post_trial.stopped']

# Slider data
slider_response = row.get('slider.response', None)
slider_rt = row.get('slider.rt', None)

# Cue reminder
cue_reminder_started = row.get('cue_reminder.started', None)
cue_reminder_stopped = row.get('cue_reminder.stopped', None)
cue_key_press = row.get('key_resp_cue_reminder.keys', None)

print(f"\nTrial {trial_num}, Path {path_num}")
print("\nTIMING STRUCTURE:")
print(f"  trial.started:        {trial_started:.3f}s  (trial component starts)")
print(f"  trial.stopped:        {trial_stopped:.3f}s  (trial component ends)")
print(f"  Duration:             {trial_stopped - trial_started:.3f}s")
print()
print(f"  post_trial.started:   {post_trial_started:.3f}s  (slider appears)")
print(f"  post_trial.stopped:   {post_trial_stopped:.3f}s  (slider submitted)")
print(f"  Slider RT:            {slider_rt:.3f}s" if pd.notna(slider_rt) else "  Slider RT:            None")
print(f"  Slider response:      {slider_response}" if pd.notna(slider_response) else "  Slider response:      None")
print()
if pd.notna(cue_reminder_started):
    print(f"  cue_reminder.started: {cue_reminder_started:.3f}s")
    print(f"  cue_reminder.stopped: {cue_reminder_stopped:.3f}s")
    print(f"  Key press:            {cue_key_press}")

# Parse mouse data
mouse_x = ast.literal_eval(row['mouse.x'])
mouse_y = ast.literal_eval(row['mouse.y'])
mouse_time = ast.literal_eval(row['mouse.time'])
mouse_left = ast.literal_eval(row['mouse.leftButton'])
mouse_mid = ast.literal_eval(row.get('mouse.midButton', '[]'))
mouse_right = ast.literal_eval(row.get('mouse.rightButton', '[]'))
mouse_clicked = json.loads(row['mouse.clicked_name'])

print(f"\n\nMOUSE DATA STRUCTURE:")
print(f"  Total frames: {len(mouse_time)}")
print(f"  mouse.time range: [{mouse_time[0]:.3f}, {mouse_time[-1]:.3f}]s (relative to trial start)")
print(f"  Trial duration: {trial_stopped - trial_started:.3f}s")
print(f"  *** mouse.time is RELATIVE to trial.started, NOT absolute session time ***")

# Analyze clicked_name phases
print("\n\nCLICKED_NAME PHASE ANALYSIS:")
print("-" * 80)

# Count phases
null_count = sum(1 for x in mouse_clicked if x is None)
objA_count = sum(1 for x in mouse_clicked if x == "objA")
objB_count = sum(1 for x in mouse_clicked if x == "objB")
catch_zone_count = sum(1 for x in mouse_clicked if x == "catch_zone")

print(f"  null values:     {null_count:4d} frames  (no object clicked)")
print(f"  'objA' clicks:   {objA_count:4d} frames  (start ball clicked/held)")
print(f"  'objB' clicks:   {objB_count:4d} frames  (catch zone clicked)")
print(f"  'catch_zone':    {catch_zone_count:4d} frames  (future data)")

# Find phase transitions
objA_indices = [i for i, x in enumerate(mouse_clicked) if x == "objA"]
objB_indices = [i for i, x in enumerate(mouse_clicked) if x == "objB"]

if objA_indices:
    first_objA = objA_indices[0]
    last_objA = objA_indices[-1]
    print(f"\n  objA phase: frames [{first_objA}, {last_objA}]")
    print(f"    Start time: {mouse_time[first_objA]:.3f}s")
    print(f"    End time:   {mouse_time[last_objA]:.3f}s")
    print(f"    Duration:   {mouse_time[last_objA] - mouse_time[first_objA]:.3f}s")
    print(f"    Position at first objA: ({mouse_x[first_objA]:.3f}, {mouse_y[first_objA]:.3f})")

if objB_indices:
    first_objB = objB_indices[0]
    last_objB = objB_indices[-1]
    print(f"\n  objB phase: frames [{first_objB}, {last_objB}]")
    print(f"    Start time: {mouse_time[first_objB]:.3f}s")
    print(f"    End time:   {mouse_time[last_objB]:.3f}s")
    print(f"    Position at first objB: ({mouse_x[first_objB]:.3f}, {mouse_y[first_objB]:.3f})")

# Analyze button states
print("\n\nBUTTON STATE ANALYSIS:")
print("-" * 80)
left_pressed = sum(mouse_left)
print(f"  Left button pressed frames: {left_pressed}/{len(mouse_left)}")
print(f"  Mid button pressed frames:  {sum(mouse_mid)}/{len(mouse_mid)}")
print(f"  Right button pressed frames: {sum(mouse_right)}/{len(mouse_right)}")

# Show correlation between leftButton and clicked_name
print("\n  Correlation: leftButton vs clicked_name")
for i in range(min(20, len(mouse_clicked))):
    status = "PRESSED" if mouse_left[i] == 1 else "released"
    clicked = mouse_clicked[i] if mouse_clicked[i] is not None else "null"
    print(f"    Frame {i:3d}: left={status:8s} | clicked={clicked:10s} | pos=({mouse_x[i]:6.3f}, {mouse_y[i]:6.3f})")

# Detailed phase breakdown
print("\n\n" + "=" * 80)
print("PHASE BREAKDOWN WITH TIMELINE")
print("=" * 80)

phases = []
current_phase = None
phase_start = 0

for i, clicked in enumerate(mouse_clicked):
    if clicked != current_phase:
        if current_phase is not None:
            phases.append({
                'name': current_phase,
                'start_idx': phase_start,
                'end_idx': i - 1,
                'start_time': mouse_time[phase_start],
                'end_time': mouse_time[i - 1],
                'duration': mouse_time[i - 1] - mouse_time[phase_start],
                'frames': i - phase_start
            })
        current_phase = clicked
        phase_start = i

# Add final phase
phases.append({
    'name': current_phase,
    'start_idx': phase_start,
    'end_idx': len(mouse_clicked) - 1,
    'start_time': mouse_time[phase_start],
    'end_time': mouse_time[-1],
    'duration': mouse_time[-1] - mouse_time[phase_start],
    'frames': len(mouse_clicked) - phase_start
})

for idx, phase in enumerate(phases):
    phase_name = phase['name'] if phase['name'] is not None else "null"
    print(f"\nPhase {idx + 1}: {phase_name}")
    print(f"  Frames:   [{phase['start_idx']:3d}, {phase['end_idx']:3d}]")
    print(f"  Time:     [{phase['start_time']:6.3f}, {phase['end_time']:6.3f}]s")
    print(f"  Duration: {phase['duration']:6.3f}s ({phase['frames']} frames)")
    print(f"  Start pos: ({mouse_x[phase['start_idx']]:6.3f}, {mouse_y[phase['start_idx']]:6.3f})")
    print(f"  End pos:   ({mouse_x[phase['end_idx']]:6.3f}, {mouse_y[phase['end_idx']]:6.3f})")

# Summary interpretation
print("\n\n" + "=" * 80)
print("INTERPRETATION OF VECTOR ELEMENTS")
print("=" * 80)

print("""
Based on the analysis, each index in the mouse vectors represents:

1. TEMPORAL POSITION:
   - Index i corresponds to a discrete time point during the trial
   - mouse.time[i] = time in seconds (relative to trial.started)
   - Frames captured at ~60 FPS (16.7ms intervals)

2. SPATIAL POSITION:
   - mouse.x[i] = horizontal position in PsychoPy 'height' units [-0.5, 0.5]
   - mouse.y[i] = vertical position in PsychoPy 'height' units [-0.5, 0.5]

3. INTERACTION STATE:
   - mouse.leftButton[i] = 0 (released) or 1 (pressed)
   - Typically pressed (1) during objA hold and objB click

4. CLICKED OBJECT:
   - mouse.clicked_name[i] = null | "objA" | "objB" | "catch_zone"
   - null: cursor not over any clickable object
   - "objA": cursor clicking/hovering over start ball
   - "objB": cursor clicking/hovering over catch zone (current data)
   - "catch_zone": same as objB (future data collection)

5. PHASE IDENTIFICATION:
   From clicked_name patterns, we can identify:

   Phase 1: PRE-TASK (null values before first objA)
   - Cursor moving to objA position
   - No button pressed yet

   Phase 2: objA HOLD (consecutive "objA" values)
   - Participant clicking and holding start ball
   - Left button = 1
   - Required to start trial/show balls

   Phase 3: PREDICTION TRAJECTORY (null between last objA and first objB)
   - Active decision-making phase
   - Moving cursor from objA to predicted catch location
   - Left button typically = 0 (released)
   - *** THIS IS THE CRITICAL PREDICTION PHASE ***

   Phase 4: CATCH ZONE CLICK (consecutive "objB" or "catch_zone")
   - Clicking catch zone to submit prediction
   - Left button = 1
   - Triggers transition to confidence slider

   Phase 5: POST-CLICK (null after objB, if any)
   - Cursor may move during slider phase
   - Part of post_trial component timing

6. RELATIONSHIP TO TRIAL TIMING:
   - All mouse data occurs within [trial.started, trial.stopped]
   - mouse.time[0] ≈ 0.0 (start of trial component)
   - mouse.time[-1] ≈ trial.stopped - trial.started
   - After trial.stopped, no more mouse.x/y/time data
   - Slider interaction tracked separately (slider.response, slider.rt)
""")

print("\n" + "=" * 80)
print("CONCLUSION")
print("=" * 80)
print("""
Each element i in the mouse vectors represents:
  - A single frame of mouse tracking data
  - Captured during the trial component
  - At time mouse.time[i] seconds after trial start
  - With cursor at position (mouse.x[i], mouse.y[i])
  - With button state mouse.leftButton[i]
  - Interacting with object mouse.clicked_name[i]

The vectors form a complete timeline of cursor activity from trial
start to catch zone click, enabling reconstruction of the participant's
decision-making process and prediction strategy.
""")
