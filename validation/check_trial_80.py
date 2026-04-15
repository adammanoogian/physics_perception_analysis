import numpy as np

batch = np.load('data/task_v5/batch_data.npy', allow_pickle=True)
print(f'Total trials in batch: {len(batch)}')
print(f'Trial 80 exists: {len(batch) > 80}')
if len(batch) > 80:
    print(f'Trial 80 has A_pos: {"A_pos" in batch[80]}')
    print(f'Trial 80 run_index: {batch[80].get("run_index", "N/A")}')
