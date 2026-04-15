"""
Regenerate v4 CSV files with sequential path numbering.
"""
import numpy as np
import pandas as pd
from pathlib import Path

# Load v4 batch data
batch_data = np.load('data/task_v4/batch_data.npy', allow_pickle=True)
design_data = pd.read_excel('data/task_v4/experiment_design.xlsx')

# Process successful trials
trial_mapping = []
metadata = []
reduced_data = {}
full_data = {}
path_counter = 0
base_diameter = 0.125

for idx, run in enumerate(batch_data):
    if not isinstance(run, dict):
        continue

    original_trial = run.get("run_index", idx)
    objA_reduced = run.get("A_pos_reduced", [])
    objB_reduced = run.get("B_pos_reduced", [])
    objA_full = run.get("A_pos", [])
    objB_full = run.get("B_pos", [])

    if not objA_reduced or not objB_reduced:
        print(f"Skipping trial {original_trial} (no trajectory data)")
        continue

    # Get size info
    if original_trial < len(design_data):
        setup = design_data.iloc[original_trial]
        size_multiplier = setup.get("size", 1.0)
    else:
        size_multiplier = 1.0

    # Save reduced paths with sequential numbering
    reduced_data[f"path{path_counter}_objA_x"] = [pos[0] for pos in objA_reduced]
    reduced_data[f"path{path_counter}_objA_y"] = [pos[1] for pos in objA_reduced]
    reduced_data[f"path{path_counter}_objB_x"] = [pos[0] for pos in objB_reduced]
    reduced_data[f"path{path_counter}_objB_y"] = [pos[1] for pos in objB_reduced]

    # Save full paths with sequential numbering
    if objA_full and objB_full:
        full_data[f"path{path_counter}_objA_x"] = [pos[0] for pos in objA_full]
        full_data[f"path{path_counter}_objA_y"] = [pos[1] for pos in objA_full]
        full_data[f"path{path_counter}_objB_x"] = [pos[0] for pos in objB_full]
        full_data[f"path{path_counter}_objB_y"] = [pos[1] for pos in objB_full]

    # Record mapping and metadata
    trial_mapping.append({
        'original_trial': original_trial,
        'path_number': path_counter
    })

    metadata.append({
        'path_number': path_counter,
        'original_trial': original_trial,
        'cueSizeA': size_multiplier * base_diameter,
        'cueSizeB': base_diameter
    })

    path_counter += 1

# Save all files
output_dir = Path('data/task_v4')

df_reduced = pd.DataFrame(reduced_data)
df_reduced.to_csv(output_dir / 'reduced_paths.csv', index=False)
print(f"✓ Saved reduced_paths.csv ({path_counter} paths)")

df_full = pd.DataFrame(dict([(k, pd.Series(v)) for k, v in full_data.items()]))
df_full.to_csv(output_dir / 'full_paths.csv', index=False)
print(f"✓ Saved full_paths.csv")

df_mapping = pd.DataFrame(trial_mapping)
df_mapping.to_csv(output_dir / 'trial_index_mapping.csv', index=False)
print(f"✓ Saved trial_index_mapping.csv")

df_metadata = pd.DataFrame(metadata)
df_metadata.to_csv(output_dir / 'trial_metadata.csv', index=False)
print(f"✓ Saved trial_metadata.csv")

print(f"\nSuccessful trials: {path_counter}")
print(f"Failed trials: {78 - path_counter}")
print(f"Failed trial numbers: {[i for i in range(78) if i not in [m['original_trial'] for m in trial_mapping]]}")
