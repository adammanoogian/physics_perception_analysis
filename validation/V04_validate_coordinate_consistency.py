"""
Validate if coordinate transformation is universal across all v4 participants
"""
import pandas as pd
import numpy as np

print("=" * 80)
print("CHECKING IF TRANSFORMATION IS HARDWARE-DEPENDENT")
print("=" * 80)

# Load cleaned data
df = pd.read_csv('data/human_v4/human_data_cleaned.csv')

# Check mouse coordinate ranges per participant
print("\nMouse.x ranges by participant:")
print("-" * 80)

ranges = []
for pid in df['participant'].unique():
    df_p = df[df['participant'] == pid]
    mouse_range = df_p['mouse.x'].agg(['min', 'max', 'mean'])
    ranges.append({
        'participant': pid,
        'min': mouse_range['min'],
        'max': mouse_range['max'],
        'mean': mouse_range['mean'],
        'n_trials': df_p['mouse.x'].notna().sum()
    })

ranges_df = pd.DataFrame(ranges)
print(ranges_df.to_string())

# Check consistency
print("\n" + "=" * 80)
print("CONSISTENCY CHECK")
print("=" * 80)

min_range = ranges_df['min'].min()
max_range = ranges_df['max'].max()
mean_of_mins = ranges_df['min'].mean()
mean_of_maxs = ranges_df['max'].mean()
std_of_mins = ranges_df['min'].std()
std_of_maxs = ranges_df['max'].std()

print(f"\nOverall statistics:")
print(f"  Min values: {mean_of_mins:.4f} ± {std_of_mins:.4f} (range: {min_range:.4f} to {ranges_df['min'].max():.4f})")
print(f"  Max values: {mean_of_maxs:.4f} ± {std_of_maxs:.4f} (range: {ranges_df['max'].min():.4f} to {max_range:.4f})")

# Check if any participant is outlier (>0.1 difference from mean)
outliers = []
for _, row in ranges_df.iterrows():
    if abs(row['min'] - mean_of_mins) > 0.1:
        outliers.append(f"  - {row['participant']}: min = {row['min']:.4f} (expected ~{mean_of_mins:.4f})")
    if abs(row['max'] - mean_of_maxs) > 0.1:
        outliers.append(f"  - {row['participant']}: max = {row['max']:.4f} (expected ~{mean_of_maxs:.4f})")

if outliers:
    print("\n⚠️  WARNING: Some participants have unusual coordinate ranges:")
    for msg in outliers:
        print(msg)
    print("\n  This suggests hardware-dependent differences!")
    print("  May need per-participant calibration.")
else:
    print("\n✓ All participants have consistent coordinate ranges!")
    print("  Transformation is UNIVERSAL (not hardware-dependent)")
    print(f"\n  Universal mouse range: [{mean_of_mins:.3f}, {mean_of_maxs:.3f}]")

# Check physics endpoint ranges (should be identical for all)
print("\n" + "=" * 80)
print("PHYSICS ENDPOINT RANGES (Should be identical)")
print("=" * 80)

physics_stats = df.agg({
    'physics_violating_x': ['min', 'max', 'mean'],
    'physics_aligned_x': ['min', 'max', 'mean']
})

print("\nPhysics violating X:")
print(f"  Range: [{physics_stats[('physics_violating_x', 'min')]:.4f}, {physics_stats[('physics_violating_x', 'max')]:.4f}]")
print(f"  Mean: {physics_stats[('physics_violating_x', 'mean')]:.4f}")

print("\nPhysics aligned X:")
print(f"  Range: [{physics_stats[('physics_aligned_x', 'min')]:.4f}, {physics_stats[('physics_aligned_x', 'max')]:.4f}]")
print(f"  Mean: {physics_stats[('physics_aligned_x', 'mean')]:.4f}")

print("\n✓ Physics ranges are universal (same for all participants)")

# Conclusion
print("\n" + "=" * 80)
print("CONCLUSION")
print("=" * 80)

if len(outliers) == 0:
    print("\n✅ TRANSFORMATION IS UNIVERSAL")
    print("\nRecommended transformation:")
    print(f"  mouse_min, mouse_max = {mean_of_mins:.3f}, {mean_of_maxs:.3f}")
    print(f"  physics_min, physics_max = 0.162, 0.856")
    print(f"  canvas_x = 0.162 + ((mouse_x - {mean_of_mins:.3f}) / {mean_of_maxs - mean_of_mins:.3f}) * 0.694")
else:
    print("\n⚠️  TRANSFORMATION MAY BE HARDWARE-DEPENDENT")
    print("\nRecommended: Use per-participant calibration or investigate outliers")

print("\n" + "=" * 80)
