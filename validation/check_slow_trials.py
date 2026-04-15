import numpy as np

batch = np.load('data/task_v5/batch_data.npy', allow_pickle=True)
print(f'Total trials: {len(batch)}')
print('\nSlow trials (74-83):')
for idx in range(74, 84):
    if idx < len(batch):
        trial = batch[idx]
        has_data = 'A_pos' in trial and len(trial['A_pos']) > 0
        run_idx = trial.get('run_index', idx)
        cond_group = trial.get('condition_group', 'unknown')
        print(f'  Trial {idx}: run_index={run_idx}, condition={cond_group}, has_data={has_data}')
    else:
        print(f'  Trial {idx}: NOT FOUND')
