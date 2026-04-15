"""
Verify Mouse Vector Boundaries
===============================

Check if mouse vectors ONLY cover the trial component,
not the post_trial (slider) component.
"""

import pandas as pd
import numpy as np
import ast
import json
from pathlib import Path

# Load CSV
csv_path = Path("C:/Users/aman0087/Documents/Github/physics_v4/data/55ac3198fdf99b6de3b68b23_physics_v4_2025-11-06_14h00.29.032.csv")
df = pd.read_csv(csv_path)

print("=" * 80)
print("VERIFYING MOUSE VECTOR BOUNDARIES")
print("=" * 80)

# Examine multiple trials
mouse_rows = df[df['mouse.x'].notna() & df['trial.started'].notna()].copy()

print(f"\nAnalyzing {len(mouse_rows)} trials\n")

for i in range(min(5, len(mouse_rows))):
    row = mouse_rows.iloc[i]

    trial_num = row['PhysicsBlock.thisTrialN']

    # Timing
    trial_started = row['trial.started']
    trial_stopped = row['trial.stopped']
    trial_duration = trial_stopped - trial_started

    post_trial_started = row['post_trial.started']
    post_trial_stopped = row['post_trial.stopped']

    # Mouse data
    mouse_time = ast.literal_eval(row['mouse.time'])
    mouse_x = ast.literal_eval(row['mouse.x'])
    mouse_clicked = json.loads(row['mouse.clicked_name'])
    mouse_left = ast.literal_eval(row['mouse.leftButton'])

    mouse_duration = mouse_time[-1] - mouse_time[0]

    print(f"Trial {trial_num}:")
    print(f"  trial.started:      {trial_started:.3f}s")
    print(f"  trial.stopped:      {trial_stopped:.3f}s")
    print(f"  Trial duration:     {trial_duration:.3f}s")
    print()
    print(f"  mouse.time[0]:      {mouse_time[0]:.3f}s")
    print(f"  mouse.time[-1]:     {mouse_time[-1]:.3f}s")
    print(f"  Mouse duration:     {mouse_duration:.3f}s")
    print()
    print(f"  Difference:         {abs(trial_duration - mouse_time[-1]):.6f}s")
    print()
    print(f"  post_trial.started: {post_trial_started:.3f}s")
    print(f"  post_trial.stopped: {post_trial_stopped:.3f}s")
    print(f"  Gap (trial→post):   {post_trial_started - trial_stopped:.3f}s")
    print()

    # Check last frames
    last_clicked = mouse_clicked[-1]
    last_left = mouse_left[-1]
    last_pos = (mouse_x[-1], mouse_time[-1])

    print(f"  Last mouse frame:")
    print(f"    clicked_name:     {last_clicked}")
    print(f"    leftButton:       {last_left}")
    print(f"    time:             {mouse_time[-1]:.3f}s")
    print()

    # Find when catch zone was clicked
    objB_indices = [j for j, x in enumerate(mouse_clicked) if x == "objB" or x == "catch_zone"]
    if objB_indices:
        first_catch = objB_indices[0]
        last_catch = objB_indices[-1]
        print(f"  Catch zone clicks:")
        print(f"    First at frame:   {first_catch} (time: {mouse_time[first_catch]:.3f}s)")
        print(f"    Last at frame:    {last_catch} (time: {mouse_time[last_catch]:.3f}s)")
        print(f"    Frames after:     {len(mouse_time) - last_catch - 1}")
        print(f"    Time after:       {mouse_time[-1] - mouse_time[last_catch]:.3f}s")

    print("-" * 80)

print("\n" + "=" * 80)
print("INTERPRETATION CHECK")
print("=" * 80)

print("""
Based on the data:

1. mouse.time[-1] ≈ trial.stopped - trial.started
   → Mouse vectors cover ONLY the trial component

2. post_trial.started occurs AFTER trial.stopped
   → Slider interaction is NOT in mouse vectors

3. Frames exist AFTER catch zone click but BEFORE trial.stopped
   → These are "waiting" frames while trial component closes

CORRECTED SEQUENCE:
1. trial.started: Trial component begins, balls shown (static)
2. Participant moves mouse to objA
3. mouse.leftButton[i] == 1 AND mouse.clicked_name[i] == "objA":
   → Balls start moving (physics begins)
4. Participant releases objA, moves cursor (prediction phase)
5. Participant clicks catch zone (mouse.clicked_name == "objB")
6. Trial component waits/closes (frames after catch click)
7. trial.stopped: Trial component ends
8. mouse vectors END here (no more mouse data)
9. post_trial.started: Slider component begins (separate tracking)
10. Slider shown, participant rates confidence
11. post_trial.stopped: Slider submitted

CONCLUSION:
- Mouse vectors = trial component only
- Slider phase has NO mouse tracking (separate UI component)
- Last frames of mouse vectors may be "null" (waiting for trial to end)
""")

# Check if ANY trial has mouse data that extends into post_trial
print("\n" + "=" * 80)
print("CHECKING FOR EXCEPTIONS")
print("=" * 80)

exceptions = []
for i, row in mouse_rows.iterrows():
    trial_duration = row['trial.stopped'] - row['trial.started']
    mouse_time = ast.literal_eval(row['mouse.time'])
    mouse_duration = mouse_time[-1]

    diff = abs(trial_duration - mouse_duration)

    if diff > 0.1:  # More than 100ms difference
        exceptions.append({
            'trial': row['PhysicsBlock.thisTrialN'],
            'trial_duration': trial_duration,
            'mouse_duration': mouse_duration,
            'diff': diff
        })

if exceptions:
    print(f"\nFound {len(exceptions)} trials with >100ms difference:")
    for exc in exceptions[:5]:
        print(f"  Trial {exc['trial']}: trial={exc['trial_duration']:.3f}s, mouse={exc['mouse_duration']:.3f}s, diff={exc['diff']:.3f}s")
else:
    print("\nNo exceptions found. All trials have mouse.time[-1] ≈ trial_duration")
    print("CONFIRMED: Mouse vectors cover ONLY the trial component")
