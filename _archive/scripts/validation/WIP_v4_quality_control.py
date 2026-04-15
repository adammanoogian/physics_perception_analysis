"""
Physics V4 - Participant Quality Control Analysis
==================================================

Analyzes new data from physics_v4 to identify:
1. Participants who did not complete the task
2. Participants who completed too quickly (fast responders)
3. Participants with low performance (poor tracking/careless responding)

Author: AM
Date: 2025-12-15
"""

import pandas as pd
import numpy as np
from pathlib import Path
import ast
import warnings
warnings.filterwarnings('ignore')

# Paths
V4_DATA_DIR = Path(r'C:\Users\aman0087\Documents\Github\physics_v4\data')
OUTPUT_DIR = Path(r'C:\Users\aman0087\Documents\Github\physics_dev\data')
FIGURES_DIR = Path(r'C:\Users\aman0087\Documents\Github\physics_dev\figures\validation')
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("PHYSICS V4 - PARTICIPANT QUALITY CONTROL ANALYSIS")
print("=" * 90)
print()

# Get all CSV files
csv_files = list(V4_DATA_DIR.glob('*.csv'))

# Filter to real participant files (exclude test runs and metadata)
data_files = [f for f in csv_files if 'reduced_paths' not in f.name
              and 'trial_index' not in f.name
              and 'trial_metadata' not in f.name
              and not f.name.startswith('PARTICIPANT_')
              and not f.name.startswith('physics_v4_')]

print(f"Found {len(data_files)} participant files to process")
print()

# Load all data
all_data = []
participant_meta = []

for f in data_files:
    try:
        df = pd.read_csv(f)

        # Get participant ID from filename
        filename_parts = f.stem.split('_')
        file_id = filename_parts[0]

        # Get date
        date_part = None
        for p in filename_parts:
            if p.startswith('2025-'):
                date_part = p
                break
        if date_part is None:
            date_part = 'unknown'

        # Check if PhysicsBlock exists
        if 'PhysicsBlock.thisTrialN' not in df.columns:
            participant_meta.append({
                'participant': file_id,
                'date': date_part,
                'status': 'NO_TASK_DATA',
                'n_trials': 0,
                'filename': f.name
            })
            continue

        # Filter to physics trials
        physics_trials = df[df['PhysicsBlock.thisTrialN'].notna()].copy()
        n_trials = len(physics_trials)

        if n_trials == 0:
            participant_meta.append({
                'participant': file_id,
                'date': date_part,
                'status': 'NO_TRIALS',
                'n_trials': 0,
                'filename': f.name
            })
            continue

        # Extract final mouse.x position (last value in the array)
        def get_final_x(mouse_x_str):
            try:
                arr = ast.literal_eval(mouse_x_str)
                return arr[-1] if arr else np.nan
            except:
                return np.nan

        physics_trials['final_mouse_x'] = physics_trials['mouse.x'].apply(get_final_x)
        physics_trials['participant'] = file_id
        physics_trials['date'] = date_part
        physics_trials['source_file'] = f.name

        all_data.append(physics_trials)

        participant_meta.append({
            'participant': file_id,
            'date': date_part,
            'status': 'COMPLETE' if n_trials >= 67 else 'INCOMPLETE',
            'n_trials': n_trials,
            'filename': f.name
        })

    except Exception as e:
        print(f'Error: {f.name} - {e}')

# Combine data
df_combined = pd.concat(all_data, ignore_index=True)
meta_df = pd.DataFrame(participant_meta)

print(f"Total files processed: {len(meta_df)}")
print(f"Total trials loaded: {len(df_combined)}")
print(f"Unique participants with trial data: {df_combined['participant'].nunique()}")
print()

# ============================================================================
# 1. INCOMPLETE PARTICIPANTS
# ============================================================================
print("=" * 90)
print("1. INCOMPLETE PARTICIPANTS (Did not finish physics task)")
print("=" * 90)
print()

no_task = meta_df[meta_df['status'] == 'NO_TASK_DATA']
incomplete = meta_df[(meta_df['status'] != 'NO_TASK_DATA') & (meta_df['n_trials'] < 67)]

print(f"Participants who NEVER STARTED physics task: {len(no_task)}")
for _, row in no_task.iterrows():
    print(f"  - {row['participant']} ({row['date']})")

print()
print(f"Participants with INCOMPLETE trials (<67): {len(incomplete)}")
for _, row in incomplete.iterrows():
    print(f"  - {row['participant']}: {row['n_trials']} trials ({row['date']})")

# ============================================================================
# 2. FAST COMPLETERS (Reaction Time Analysis)
# ============================================================================
print()
print("=" * 90)
print("2. FAST COMPLETERS (Suspiciously quick response times)")
print("=" * 90)
print()

# Compute RT stats per participant using slider.rt
rt_stats = df_combined.groupby('participant').agg({
    'slider.rt': ['mean', 'median', 'min', 'std', 'count']
}).reset_index()
rt_stats.columns = ['participant', 'mean_rt', 'median_rt', 'min_rt', 'std_rt', 'n_trials']

# Also compute trial duration from mouse.time
def get_trial_duration(time_str):
    try:
        arr = ast.literal_eval(time_str)
        return arr[-1] - arr[0] if len(arr) > 1 else np.nan
    except:
        return np.nan

df_combined['trial_duration'] = df_combined['mouse.time'].apply(get_trial_duration)

duration_stats = df_combined.groupby('participant').agg({
    'trial_duration': ['mean', 'median', 'min']
}).reset_index()
duration_stats.columns = ['participant', 'mean_duration', 'median_duration', 'min_duration']
rt_stats = rt_stats.merge(duration_stats, on='participant', how='left')

# Calculate total task time per participant
total_time = df_combined.groupby('participant')['trial_duration'].sum().reset_index()
total_time.columns = ['participant', 'total_task_time']
total_time['total_task_minutes'] = total_time['total_task_time'] / 60
rt_stats = rt_stats.merge(total_time, on='participant', how='left')

# Compute data-driven thresholds based on distribution
# Use 10th percentile as threshold for "suspiciously fast"
FAST_MEDIAN_RT = max(0.8, rt_stats['median_rt'].quantile(0.10))  # At least 0.8s or 10th percentile
FAST_MEAN_RT = max(1.0, rt_stats['mean_rt'].quantile(0.10))      # At least 1.0s or 10th percentile
FAST_TOTAL_TIME = rt_stats['total_task_minutes'].quantile(0.05)  # 5th percentile for total time

# Override with absolute minimums that are clearly problematic
FAST_MEDIAN_RT = 0.8   # seconds - median RT below this is very suspicious (< 1s per response)
FAST_MEAN_RT = 1.0     # seconds - mean RT below this is suspicious
# Don't use total time as a flag - task duration varies naturally

rt_stats['flag_fast_median'] = rt_stats['median_rt'] < FAST_MEDIAN_RT
rt_stats['flag_fast_mean'] = rt_stats['mean_rt'] < FAST_MEAN_RT
rt_stats['is_fast'] = rt_stats['flag_fast_median'] | rt_stats['flag_fast_mean']

print(f"Overall RT Statistics (slider response time in seconds):")
print(f"  Population mean RT: {rt_stats['mean_rt'].mean():.2f}s (SD: {rt_stats['mean_rt'].std():.2f}s)")
print(f"  Population median RT: {rt_stats['median_rt'].median():.2f}s")
print(f"  Population mean total time: {rt_stats['total_task_minutes'].mean():.1f} minutes")
print(f"  10th percentile total time: {rt_stats['total_task_minutes'].quantile(0.10):.1f} minutes")
print()

print(f"Flagging criteria (strict - clearly problematic):")
print(f"  - Median RT < {FAST_MEDIAN_RT}s (too fast to be engaging)")
print(f"  - Mean RT < {FAST_MEAN_RT}s (rushing through)")
print()

fast_participants = rt_stats[rt_stats['is_fast']].sort_values('median_rt')
print(f"FAST RESPONDERS FLAGGED: {len(fast_participants)}")
if len(fast_participants) > 0:
    print("-" * 80)
    print(f"{'Participant':<30} {'Median RT':<12} {'Mean RT':<12} {'Total Time':<12} {'Flags'}")
    print("-" * 80)
    for _, row in fast_participants.iterrows():
        flags = []
        if row['flag_fast_median']: flags.append('median<0.8s')
        if row['flag_fast_mean']: flags.append('mean<1.0s')
        print(f"{row['participant']:<30} {row['median_rt']:.2f}s{'':<6} {row['mean_rt']:.2f}s{'':<6} {row['total_task_minutes']:.1f}min{'':<5} {', '.join(flags)}")

# Also show participants with any extremely fast trials
very_fast_trials = df_combined[df_combined['slider.rt'] < 0.3]
if len(very_fast_trials) > 0:
    print()
    print(f"Participants with any RT < 0.3s (button mashing):")
    for pid in very_fast_trials['participant'].unique():
        count = len(very_fast_trials[very_fast_trials['participant'] == pid])
        print(f"  - {pid}: {count} trials with RT < 0.3s")

# ============================================================================
# 3. LOW PERFORMERS (Response Pattern Analysis)
# ============================================================================
print()
print("=" * 90)
print("3. LOW PERFORMERS (Poor tracking / careless responding)")
print("=" * 90)
print()

# Compute response statistics
response_stats = df_combined.groupby('participant').agg({
    'final_mouse_x': ['mean', 'std', 'min', 'max'],
    'slider.response': ['mean', 'std', 'min', 'max', 'nunique']
}).reset_index()
response_stats.columns = ['participant', 'mean_x', 'std_x', 'min_x', 'max_x',
                          'mean_confidence', 'std_confidence', 'min_conf', 'max_conf', 'unique_conf']

# Calculate response range
response_stats['x_range'] = response_stats['max_x'] - response_stats['min_x']
response_stats['conf_range'] = response_stats['max_conf'] - response_stats['min_conf']

# Flagging criteria
LOW_X_STD = 0.05       # Very low variance suggests not tracking
HIGH_BIAS = 0.25       # Strong mean bias to one side
LOW_CONF_UNIQUE = 3    # Using only a few confidence values

response_stats['flag_low_variance'] = response_stats['std_x'] < LOW_X_STD
response_stats['flag_extreme_bias'] = response_stats['mean_x'].abs() > HIGH_BIAS
response_stats['flag_low_conf_variety'] = response_stats['unique_conf'] <= LOW_CONF_UNIQUE
response_stats['is_poor_performer'] = response_stats['flag_low_variance'] | response_stats['flag_extreme_bias'] | response_stats['flag_low_conf_variety']

print(f"Response Pattern Statistics:")
print(f"  Population mean mouse.x std: {response_stats['std_x'].mean():.3f}")
print(f"  Population mean confidence: {response_stats['mean_confidence'].mean():.2f}")
print()

print(f"Flagging criteria:")
print(f"  - Response std < {LOW_X_STD} (not tracking)")
print(f"  - Mean response bias > {HIGH_BIAS} (always one side)")
print(f"  - Confidence variety <= {LOW_CONF_UNIQUE} unique values")
print()

poor_performers = response_stats[response_stats['is_poor_performer']].sort_values('std_x')
print(f"POOR PERFORMERS FLAGGED: {len(poor_performers)}")
if len(poor_performers) > 0:
    print("-" * 90)
    print(f"{'Participant':<30} {'Std X':<10} {'Mean X':<10} {'Conf Unique':<12} {'Flags'}")
    print("-" * 90)
    for _, row in poor_performers.iterrows():
        flags = []
        if row['flag_low_variance']: flags.append('low_var')
        if row['flag_extreme_bias']: flags.append('bias')
        if row['flag_low_conf_variety']: flags.append('conf')
        print(f"{row['participant']:<30} {row['std_x']:.4f}{'':<4} {row['mean_x']:.3f}{'':<5} {row['unique_conf']:<12} {', '.join(flags)}")

# ============================================================================
# 4. COMBINED SUMMARY
# ============================================================================
print()
print("=" * 90)
print("4. COMBINED SUMMARY - PARTICIPANTS TO REVIEW FOR CREDIT")
print("=" * 90)
print()

# Merge all stats (handle duplicate column names)
# rt_stats has n_trials from count, rename it to avoid conflict
rt_stats_renamed = rt_stats.rename(columns={'n_trials': 'n_trials_rt'})
all_stats = rt_stats_renamed.merge(response_stats, on='participant', how='outer', suffixes=('', '_resp'))
all_stats = all_stats.merge(meta_df[['participant', 'date', 'status', 'n_trials', 'filename']], on='participant', how='left')

# Fill NaN flags with False
flag_cols = [c for c in all_stats.columns if c.startswith('flag_') or c.startswith('is_')]
for col in flag_cols:
    all_stats[col] = all_stats[col].fillna(False)

# Create combined flag
all_stats['any_flag'] = all_stats['is_fast'].fillna(False) | all_stats['is_poor_performer'].fillna(False)

# Summary counts
n_no_task = len(meta_df[meta_df['status'] == 'NO_TASK_DATA'])
n_incomplete = len(meta_df[(meta_df['status'] != 'NO_TASK_DATA') & (meta_df['n_trials'] < 67)])
n_fast = len(rt_stats[rt_stats['is_fast']])
n_poor = len(response_stats[response_stats['is_poor_performer']])
complete_mask = meta_df['n_trials'] >= 67
n_complete = len(meta_df[complete_mask])
n_complete_flagged = len(all_stats[all_stats['any_flag'] & (all_stats['n_trials'] >= 67)])
n_complete_good = n_complete - n_complete_flagged

print(f"SUMMARY:")
print(f"  Total participant files: {len(meta_df)}")
print()
print(f"  A. DID NOT COMPLETE TASK: {n_no_task + n_incomplete}")
print(f"     - Never started physics task: {n_no_task}")
print(f"     - Started but incomplete (<67 trials): {n_incomplete}")
print()
print(f"  B. COMPLETED BUT FLAGGED: {len(all_stats[all_stats['any_flag'] & (all_stats['n_trials'] >= 67)])}")
print(f"     - Fast responders: {n_fast}")
print(f"     - Poor performance patterns: {n_poor}")
print()
print(f"  C. COMPLETED AND GOOD QUALITY: {n_complete_good}")
print()

# List all flagged participants
print("-" * 90)
print("RECOMMENDED: DO NOT GIVE CREDIT TO THESE PARTICIPANTS")
print("-" * 90)
print()

# No task data
print("Category A1 - Never started physics task:")
for _, row in no_task.iterrows():
    print(f"  {row['participant']}")

# Incomplete
print()
print("Category A2 - Did not complete (< 67 trials):")
for _, row in incomplete.iterrows():
    print(f"  {row['participant']} ({row['n_trials']} trials)")

# Fast responders
print()
print("Category B1 - Fast responders (completed but suspicious speed):")
for _, row in fast_participants.iterrows():
    print(f"  {row['participant']} (median RT: {row['median_rt']:.2f}s, total time: {row['total_task_minutes']:.1f}min)")

# Poor performers
print()
print("Category B2 - Poor performance (completed but careless responding):")
for _, row in poor_performers.iterrows():
    flags = []
    if row['flag_low_variance']: flags.append('low variance')
    if row['flag_extreme_bias']: flags.append('extreme bias')
    if row['flag_low_conf_variety']: flags.append('low conf variety')
    print(f"  {row['participant']} ({', '.join(flags)})")

# Save detailed stats
output_csv = OUTPUT_DIR / 'physics_v4_qc_stats.csv'
all_stats.to_csv(output_csv, index=False)
print()
print(f"Detailed statistics saved to: {output_csv}")

# Save exclusion list
exclusion_list = []

# Add no-task participants
for _, row in no_task.iterrows():
    exclusion_list.append({'participant': row['participant'], 'reason': 'no_task_data', 'date': row['date']})

# Add incomplete participants
for _, row in incomplete.iterrows():
    exclusion_list.append({'participant': row['participant'], 'reason': f'incomplete_{row["n_trials"]}_trials', 'date': row['date']})

# Add fast responders
for _, row in fast_participants.iterrows():
    exclusion_list.append({'participant': row['participant'], 'reason': 'fast_responder', 'date': all_stats[all_stats['participant']==row['participant']]['date'].iloc[0]})

# Add poor performers
for _, row in poor_performers.iterrows():
    exclusion_list.append({'participant': row['participant'], 'reason': 'poor_performance', 'date': all_stats[all_stats['participant']==row['participant']]['date'].iloc[0]})

exclusion_df = pd.DataFrame(exclusion_list).drop_duplicates(subset=['participant'])
exclusion_csv = OUTPUT_DIR / 'physics_v4_exclusion_list.csv'
exclusion_df.to_csv(exclusion_csv, index=False)
print(f"Exclusion list saved to: {exclusion_csv}")

print()
print("=" * 90)
print("QUALITY CONTROL COMPLETE")
print("=" * 90)
