"""Find trials with complete position data (no NaNs)"""

import numpy as np
from pathlib import Path

batch_data_path = Path("data/task_v4/batch_data.npy")
batch_data = np.load(batch_data_path, allow_pickle=True)

print(f"Checking {len(batch_data)} trials for completeness...\n")

valid_trials = []

for idx, trial in enumerate(batch_data):
    # Check if has required keys
    if 'A_pos' not in trial or 'B_pos' not in trial:
        print(f"Trial {idx}: Missing position keys")
        continue

    A_pos = trial['A_pos']
    B_pos = trial['B_pos']

    # Check for NaN values
    has_nan = False
    for i, pos in enumerate(A_pos):
        if any(np.isnan(coord) for coord in pos):
            has_nan = True
            break

    if not has_nan:
        for i, pos in enumerate(B_pos):
            if any(np.isnan(coord) for coord in pos):
                has_nan = True
                break

    if not has_nan:
        valid_trials.append(idx)
        print(f"Trial {idx}: Valid (run_index={trial.get('run_index', '?')})")

print(f"\n\nFound {len(valid_trials)} valid trials:")
print(valid_trials[:20])  # Print first 20
