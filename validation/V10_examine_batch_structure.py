"""Examine v4 batch_data.npy structure"""

import numpy as np
from pathlib import Path

batch_data_path = Path("data/task_v4/batch_data.npy")
batch_data = np.load(batch_data_path, allow_pickle=True)

print(f"Loaded {len(batch_data)} trials")
print(f"\nFirst trial keys: {list(batch_data[0].keys())}")

# Check structure
trial = batch_data[0]
for key in sorted(trial.keys()):
    value = trial[key]
    if isinstance(value, np.ndarray):
        print(f"{key}: shape={value.shape}, dtype={value.dtype}")
        if len(value) > 0 and isinstance(value[0], (list, np.ndarray)):
            print(f"  First element: {value[0][:3] if len(value[0]) > 2 else value[0]}")
        else:
            print(f"  Sample: {value[:3] if len(value) > 2 else value}")
    else:
        print(f"{key}: {type(value).__name__} = {str(value)[:60]}")
