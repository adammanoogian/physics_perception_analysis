"""
Check Mouse Vector Lengths and Structure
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
print("CHECKING MOUSE VECTOR LENGTHS")
print("=" * 80)

# Get first 5 trials with mouse data
mouse_rows = df[df['mouse.x'].notna()].head(5)

for idx, row in mouse_rows.iterrows():
    trial_num = row['PhysicsBlock.thisTrialN']
    
    # Parse vectors
    mouse_left = ast.literal_eval(row['mouse.leftButton'])
    clicked_name = json.loads(row['mouse.clicked_name'])
    mouse_x = ast.literal_eval(row['mouse.x'])
    mouse_y = ast.literal_eval(row['mouse.y'])
    mouse_time = ast.literal_eval(row['mouse.time'])
    
    print(f"\nTrial {trial_num}:")
    print(f"  mouse.x length: {len(mouse_x)}")
    print(f"  mouse.y length: {len(mouse_y)}")
    print(f"  mouse.time length: {len(mouse_time)}")
    print(f"  mouse.leftButton length: {len(mouse_left)}")
    print(f"  mouse.clicked_name length: {len(clicked_name)}")
    
    # Check for length mismatches
    lengths = [len(mouse_x), len(mouse_y), len(mouse_time), len(mouse_left), len(clicked_name)]
    if len(set(lengths)) > 1:
        print(f"  ⚠️ MISMATCH DETECTED!")
        print(f"    Min length: {min(lengths)}")
        print(f"    Max length: {max(lengths)}")
    else:
        print(f"  ✓ All vectors same length: {lengths[0]}")
    
    # Show unique clicked_name values
    print(f"  Unique clicked_name values: {set(clicked_name)}")
    
    # Find objA clicks with leftButton=1
    min_len = min(lengths)
    objA_clicks = [i for i in range(min_len) 
                   if clicked_name[i] == 'objA' and mouse_left[i] == 1]
    print(f"  objA clicks (leftButton=1): {len(objA_clicks)}")
    if objA_clicks:
        print(f"    First at index: {objA_clicks[0]}, time: {mouse_time[objA_clicks[0]]:.3f}s")
    
    # Find catch_zone clicks with leftButton=1
    catch_clicks = [i for i in range(min_len) 
                    if clicked_name[i] in ['objB', 'catch_zone'] and mouse_left[i] == 1]
    print(f"  catch_zone clicks (leftButton=1): {len(catch_clicks)}")
    if catch_clicks:
        print(f"    First at index: {catch_clicks[0]}, time: {mouse_time[catch_clicks[0]]:.3f}s")
        print(f"    Last at index: {catch_clicks[-1]}, time: {mouse_time[catch_clicks[-1]]:.3f}s")
        print(f"    Frames after last catch: {min_len - catch_clicks[-1] - 1}")

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print("""
Based on the data check:
1. Mouse vectors may have different lengths (this is the bug!)
2. Use min() of all lengths to avoid broadcasting errors
3. Start: leftButton=1 AND clicked_name='objA' (first occurrence)
4. End: leftButton=1 AND clicked_name in ['objB', 'catch_zone'] (first occurrence after start)
""")
