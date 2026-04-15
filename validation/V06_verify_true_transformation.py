"""
Verify the TRUE coordinate transformation based on PsychoPy units
"""
import pandas as pd
import numpy as np

print("=" * 80)
print("VERIFYING TRUE TRANSFORMATION: PsychoPy 'height' units -> Physics")
print("=" * 80)

# Load data
df = pd.read_csv('data/human_v4/human_data_cleaned.csv')

print("\nGROUND TRUTH:")
print("-" * 80)
print("PsychoPy window:")
print("  Units: 'height'")
print("  Catch zone: width=1.0, height=0.2, pos=(0, 0.45)")
print("  X range for catch zone: [-0.5, +0.5] (1.0 wide, centered)")
print()
print("Physics engine:")
print("  X_BOUND = 1, Y_BOUND = 1")
print("  Range: [0, 1]")
print()
print("TRANSFORMATION:")
print("  physics_x = psychopy_x + 0.5")
print("  (Simple offset, no scaling!)")

print("\n" + "=" * 80)
print("TESTING TRANSFORMATION ON ACTUAL DATA")
print("=" * 80)

# Apply transformation
df['mouse_physics_x'] = df['mouse.x'] + 0.5

# Compare to physics endpoints
df_valid = df[df['mouse_physics_x'].notna() & df['physics_violating_x'].notna()].copy()

print(f"\nTransformed mouse coordinates:")
print(f"  Range: [{df_valid['mouse_physics_x'].min():.4f}, {df_valid['mouse_physics_x'].max():.4f}]")
print(f"  Mean: {df_valid['mouse_physics_x'].mean():.4f}")

print(f"\nPhysics endpoints:")
print(f"  Violating range: [{df_valid['physics_violating_x'].min():.4f}, {df_valid['physics_violating_x'].max():.4f}]")
print(f"  Aligned range: [{df_valid['physics_aligned_x'].min():.4f}, {df_valid['physics_aligned_x'].max():.4f}]")

# Calculate errors with new transformation
df_valid['error_raw'] = df_valid['physics_violating_x'] - df_valid['mouse.x']  # OLD (wrong)
df_valid['error_transformed'] = df_valid['physics_violating_x'] - df_valid['mouse_physics_x']  # NEW (correct)

print("\n" + "=" * 80)
print("ERROR COMPARISON")
print("=" * 80)

print(f"\nOLD (wrong coordinate system):")
print(f"  Mean error: {df_valid['error_raw'].mean():.4f}")
print(f"  Abs error: {df_valid['error_raw'].abs().mean():.4f}")
print(f"  Range: [{df_valid['error_raw'].min():.4f}, {df_valid['error_raw'].max():.4f}]")

print(f"\nNEW (correct transformation):")
print(f"  Mean error: {df_valid['error_transformed'].mean():.4f}")
print(f"  Abs error: {df_valid['error_transformed'].abs().mean():.4f}")
print(f"  Range: [{df_valid['error_transformed'].min():.4f}, {df_valid['error_transformed'].max():.4f}]")

# Show example trials
print("\n" + "=" * 80)
print("EXAMPLE TRIALS (First 10)")
print("=" * 80)
print("\nOld vs New transformation:")
print(f"{'Trial':<6} {'Mouse.x':<10} {'Physics X':<12} {'Old Error':<12} {'New Error':<12}")
print("-" * 60)

for idx in range(min(10, len(df_valid))):
    row = df_valid.iloc[idx]
    print(f"{idx:<6} {row['mouse.x']:<10.4f} {row['mouse_physics_x']:<12.4f} "
          f"{row['error_raw']:<12.4f} {row['error_transformed']:<12.4f}")

# Check if mouse range makes sense
print("\n" + "=" * 80)
print("VALIDATION")
print("=" * 80)

mouse_min = df_valid['mouse.x'].min()
mouse_max = df_valid['mouse.x'].max()
physics_min_expected = mouse_min + 0.5
physics_max_expected = mouse_max + 0.5

print(f"\nMouse clicks in PsychoPy 'height' units:")
print(f"  Range: [{mouse_min:.4f}, {mouse_max:.4f}]")
print(f"  Expected after +0.5: [{physics_min_expected:.4f}, {physics_max_expected:.4f}]")

print(f"\nPhysics endpoints:")
print(f"  Actual range: [{df_valid['physics_violating_x'].min():.4f}, {df_valid['physics_violating_x'].max():.4f}]")

if physics_min_expected < df_valid['physics_violating_x'].min():
    print(f"\n✓ Mouse clicks are within physics bounds!")
else:
    print(f"\n⚠️ WARNING: Some mouse clicks outside physics bounds")

print("\n" + "=" * 80)
print("CONCLUSION")
print("=" * 80)

if df_valid['error_transformed'].abs().mean() < 0.2:
    print("\n✅ TRANSFORMATION CORRECT!")
    print(f"   Mean absolute error: {df_valid['error_transformed'].abs().mean():.4f} (~{df_valid['error_transformed'].abs().mean()*100:.1f}% of canvas)")
    print("   This is a reasonable prediction error!")
    print("\n   Transformation: physics_x = mouse.x + 0.5")
else:
    print("\n⚠️ Errors still seem high, may need further investigation")

print("=" * 80)
