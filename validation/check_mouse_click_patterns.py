"""
Check Mouse Click Patterns - Detailed Analysis
"""
import pandas as pd
import ast
import json
import numpy as np
from pathlib import Path

# Load a sample CSV
csv_path = Path("C:/Users/aman0087/Documents/Github/physics_v4/data/55ac3198fdf99b6de3b68b23_physics_v4_2025-11-06_14h00.29.032.csv")
df = pd.read_csv(csv_path)

print("=" * 80)
print("DETAILED MOUSE CLICK ANALYSIS")
print("=" * 80)

# Get first trial with mouse data
row = df[df['mouse.x'].notna()].iloc[0]
trial_num = row['PhysicsBlock.thisTrialN']

# Parse vectors
mouse_left = np.array(ast.literal_eval(row['mouse.leftButton']))
clicked_name = np.array(json.loads(row['mouse.clicked_name']), dtype=object)
mouse_x = np.array(ast.literal_eval(row['mouse.x']))
mouse_y = np.array(ast.literal_eval(row['mouse.y']))
mouse_time = np.array(ast.literal_eval(row['mouse.time']))

print(f"\nTrial {trial_num} - Total frames: {len(mouse_time)}")
print(f"Duration: {mouse_time[-1]:.3f}s")

# Analyze button states
print(f"\nButton states:")
print(f"  leftButton == 0 (released): {(mouse_left == 0).sum()} frames")
print(f"  leftButton == 1 (pressed): {(mouse_left == 1).sum()} frames")

# Analyze clicked_name values
print(f"\nClicked name distribution:")
unique_names = set(clicked_name)
for name in unique_names:
    count = (clicked_name == name).sum()
    print(f"  {repr(name)}: {count} frames")

# Find transitions
print(f"\nButton press events (transitions 0->1):")
button_presses = np.where(np.diff(mouse_left) == 1)[0] + 1
print(f"  Total press events: {len(button_presses)}")
for i, press_idx in enumerate(button_presses):
    name = clicked_name[press_idx]
    pos = (mouse_x[press_idx], mouse_y[press_idx])
    print(f"  Press {i+1}: frame {press_idx}, time {mouse_time[press_idx]:.3f}s, clicked={repr(name)}, pos=({pos[0]:.3f}, {pos[1]:.3f})")

# Find objA region (holding)
objA_frames = np.where(clicked_name == 'objA')[0]
if len(objA_frames) > 0:
    print(f"\nobjA region:")
    print(f"  First frame: {objA_frames[0]}, time: {mouse_time[objA_frames[0]]:.3f}s")
    print(f"  Last frame: {objA_frames[-1]}, time: {mouse_time[objA_frames[-1]]:.3f}s")
    print(f"  Total frames: {len(objA_frames)}")
    
    # Check if button is held during objA
    objA_pressed = mouse_left[objA_frames] == 1
    print(f"  Button pressed during objA: {objA_pressed.sum()} / {len(objA_frames)} frames")

# Find objB/catch_zone region
objB_frames = np.where((clicked_name == 'objB') | (clicked_name == 'catch_zone'))[0]
if len(objB_frames) > 0:
    print(f"\nobjB/catch_zone region:")
    print(f"  First frame: {objB_frames[0]}, time: {mouse_time[objB_frames[0]]:.3f}s")
    print(f"  Last frame: {objB_frames[-1]}, time: {mouse_time[objB_frames[-1]]:.3f}s")
    print(f"  Total frames: {len(objB_frames)}")
    
    # Check if button is pressed during objB
    objB_pressed = mouse_left[objB_frames] == 1
    print(f"  Button pressed during objB: {objB_pressed.sum()} / {len(objB_frames)} frames")
    
    if objB_pressed.sum() > 0:
        first_press_in_objB = objB_frames[np.where(objB_pressed)[0][0]]
        print(f"  First button press in objB: frame {first_press_in_objB}, time {mouse_time[first_press_in_objB]:.3f}s")

print(f"\n" + "=" * 80)
print("PROPOSED EXTRACTION LOGIC")
print("=" * 80)
print("""
Option 1 - Exact click events (current):
  Start: leftButton changes 0->1 AND clicked_name=='objA'
  End: leftButton changes 0->1 AND clicked_name in ['objB', 'catch_zone']
  Issue: May miss if button already pressed when hovering

Option 2 - Hover with button (safer):
  Start: First frame where (leftButton==1 AND clicked_name=='objA')
  End: First frame where (leftButton==1 AND clicked_name in ['objB', 'catch_zone'])
  Issue: May start late if they pressed before hovering objA

Option 3 - Hover regions (most inclusive):
  Start: First frame where clicked_name=='objA'
  End: First frame where clicked_name in ['objB', 'catch_zone']
  Issue: Includes hover time before click

Recommendation: Option 2 - catches actual interaction moments
""")
