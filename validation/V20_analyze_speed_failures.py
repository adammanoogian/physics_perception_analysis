"""Analyze failure rates by speed for v4 task."""
import numpy as np
import pandas as pd

# Load data
data = np.load('data/task_v4/batch_data.npy', allow_pickle=True)
design = pd.read_excel('data/task_v4/experiment_design.xlsx')

print('=' * 70)
print('FAILURE ANALYSIS BY SPEED')
print('=' * 70)

# Collect results
results = []
for i, d in enumerate(data):
    if isinstance(d, dict):
        trial_data = {
            'trial': i,
            'speed': design.iloc[i]['speed_factor'],
            'failed': d.get('failed', False),
            'reason': d.get('failure_reason', 'success')
        }
        results.append(trial_data)

df = pd.DataFrame(results)

# Summary by speed
print('\nTotal trials per speed:')
print(df.groupby('speed').size())

print('\nFailures per speed:')
failures = df[df['failed'] == True]
if len(failures) > 0:
    print(failures.groupby('speed').size())
else:
    print('No failures')

print('\nFailure rate by speed:')
for speed in sorted(df['speed'].unique()):
    total = len(df[df['speed'] == speed])
    failed = len(df[(df['speed'] == speed) & (df['failed'] == True)])
    success = total - failed
    rate = (failed / total) * 100
    print(f'  Speed {speed}:  {failed}/{total} failed ({rate:.1f}%) | {success} successful ({100-rate:.1f}%)')

print('\nSpeed details:')
print(f'  Speed 1.25 = 0.0125 per frame (40 frames flight time)')
print(f'  Speed 1.77 = 0.0177 per frame (23 frames flight time)')
print(f'  Speed 2.25 = 0.0225 per frame (18 frames flight time)')

if len(failures) > 0:
    print('\n' + '=' * 70)
    print('FAILED TRIALS DETAILS')
    print('=' * 70)
    print(failures[['trial', 'speed', 'reason']])
else:
    print('\n✓ All trials succeeded!')
