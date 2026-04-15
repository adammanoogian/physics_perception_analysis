#!/usr/bin/env python
"""
Quick 2-phase DDM test with 20 participants to verify new pipeline.

Tests:
1. Threshold-based discretization
2. Endpoint separation as signal strength
3. 2-phase model (visible vs occluded)
4. 2-phase + HQ model
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import sys

print('='*60, flush=True)
print('2-PHASE DDM ANALYSIS TEST', flush=True)
print('='*60, flush=True)

# Setup
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / 'figures' / 'v5' / 'ddm'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = PROJECT_ROOT / 'data' / 'human_v5' / 'ddm_outputs'
DATA_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# STEP 1: PREPARE DATA WITH NEW 2-PHASE APPROACH
# =============================================================================
print('\n[Step 1] Loading and preparing data...', flush=True)

# Load raw data
df = pd.read_csv(PROJECT_ROOT / 'data' / 'human_v5' / 'human_data_cleaned.csv')
print(f'Loaded {len(df)} trials, {df["participant"].nunique()} participants', flush=True)

# Load batch data for timing
batch_data = np.load(PROJECT_ROOT / 'data' / 'task_v5' / 'batch_data.npy', allow_pickle=True)

# Filter to egress subcondition and deviating trials
df = df[(df['subcondition'] == 'egress') & (df['is_deviating'] == True)].copy()
print(f'Filtered to egress deviating: {len(df)} trials', flush=True)

# Exclude slow trials
df = df[df['fixed_speed_factor'].isna() | (df['fixed_speed_factor'] != 0.5)].copy()

# RT filtering
RT_FLOOR = 0.3
RT_CEILING = 10.0
rt_col = 'reaction_time'
df = df[(df[rt_col] >= RT_FLOOR) & (df[rt_col] <= RT_CEILING)].copy()

# 20 participant subset for quick test
np.random.seed(42)
test_participants = np.random.choice(df['participant'].unique(), size=20, replace=False)
df = df[df['participant'].isin(test_participants)].copy()
print(f'Subset to 20 participants: {len(df)} trials', flush=True)

# =============================================================================
# ADD NEW 2-PHASE FEATURES
# =============================================================================
print('\n[Step 2] Adding 2-phase features...', flush=True)

# Endpoint separation (signal strength)
df['endpoint_sep'] = abs(df['D_catch_x'] - df['B_catch_x'])
df['endpoint_sep_norm'] = df['endpoint_sep'] / df['endpoint_sep'].max()
print(f'  Endpoint sep range: [{df["endpoint_sep"].min():.4f}, {df["endpoint_sep"].max():.4f}]', flush=True)

# Speed factor normalization
df['speed_factor_filled'] = df['fixed_speed_factor'].fillna(1.75)
df['speed_factor_norm'] = df['speed_factor_filled'] / 1.75
print(f'  Speed factor norm range: [{df["speed_factor_norm"].min():.3f}, {df["speed_factor_norm"].max():.3f}]', flush=True)

# HQ z-scoring
hq_mean = df['HQ_composite'].mean()
hq_std = df['HQ_composite'].std()
df['hq_z'] = (df['HQ_composite'] - hq_mean) / hq_std
print(f'  HQ: mean={hq_mean:.3f}, std={hq_std:.3f}', flush=True)

# Threshold-based discretization
ERROR_THRESHOLD = 0.02
n_before = len(df)
df = df[abs(df['error_raw_directional']) > ERROR_THRESHOLD].copy()
n_excluded = n_before - len(df)
print(f'\n  Threshold discretization (|error| > {ERROR_THRESHOLD}):', flush=True)
print(f'    Excluded {n_excluded} ambiguous trials ({100*n_excluded/n_before:.1f}%)', flush=True)
print(f'    Retained {len(df)} trials ({100*len(df)/n_before:.1f}%)', flush=True)

# Binary choice: error < 0 = physics-aligned (choice=1)
df['choice'] = (df['error_raw_directional'] < 0).astype(int)
print(f'\n  Choice distribution:', flush=True)
print(f'    Physics-aligned (choice=1): {(df["choice"]==1).sum()} ({100*(df["choice"]==1).mean():.1f}%)', flush=True)
print(f'    Physics-violating (choice=0): {(df["choice"]==0).sum()} ({100*(df["choice"]==0).mean():.1f}%)', flush=True)

# Get trial timing from batch_data
PHYSICS_DURATION = 5.0
PHYSICS_TOTAL_FRAMES = 300

def get_t_occlusion(row):
    """Get occlusion time in display seconds."""
    import math
    speed_factor = row['speed_factor_filled']
    trial = batch_data[int(row['path_number'])]
    cutoff_idx = trial['cutoff_index']
    D_catch_idx = trial['D_catch_idx']
    occlusion_idx = (cutoff_idx + D_catch_idx) // 2
    physics_time = occlusion_idx * (PHYSICS_DURATION / PHYSICS_TOTAL_FRAMES)
    return physics_time / speed_factor

df['t_occlusion'] = df.apply(get_t_occlusion, axis=1)
print(f'\n  t_occlusion range: [{df["t_occlusion"].min():.3f}, {df["t_occlusion"].max():.3f}] s', flush=True)

# Final data prep
df = df.rename(columns={rt_col: 'rt', 'choice': 'correct'})
df = df.dropna(subset=['rt', 'correct', 't_occlusion', 'endpoint_sep_norm', 'hq_z'])

print(f'\nFinal dataset: {len(df)} trials, {df["participant"].nunique()} participants', flush=True)

# Save prepared data
df.to_csv(DATA_DIR / 'ddm_prepared_data_2phase_test.csv', index=False)

# =============================================================================
# STEP 3: FIT MODELS
# =============================================================================
print('\n[Step 3] Fitting models...', flush=True)

try:
    import pyddm
    print(f'PyDDM version: {pyddm.__version__}', flush=True)
except ImportError:
    print('ERROR: PyDDM not installed. Run: pip install pyddm', flush=True)
    sys.exit(1)

# Compute T_dur
max_rt = df['rt'].max()
T_dur = np.ceil(max_rt) + 2.0
print(f'Max RT: {max_rt:.2f}s -> T_dur={T_dur:.1f}s', flush=True)

results = {}

# --- NULL MODEL ---
print('\n--- Fitting NULL model ---', flush=True)
sample_null = pyddm.Sample.from_pandas_dataframe(
    df[['rt', 'correct']], rt_column_name='rt', choice_column_name='correct'
)
model_null = pyddm.gddm(
    drift='v', bound='B', nondecision='ndt',
    parameters={'v': (-2, 4), 'B': (0.5, 3), 'ndt': (0.1, 1.0)}, T_dur=T_dur
)
fitted_null = pyddm.fit_adjust_model(model=model_null, sample=sample_null,
                                      fitting_method='simplex', verbose=False)
params_null = dict(zip(fitted_null.get_model_parameter_names(),
                       [float(v) for v in fitted_null.get_model_parameters()]))
bic_null = pyddm.get_model_loss(fitted_null, sample_null, lossfunction=pyddm.LossBIC)
results['null'] = {'params': params_null, 'bic': bic_null, 'n_params': 3}
print(f'  BIC={bic_null:.1f}', flush=True)

# --- 2-PHASE MODEL ---
print('\n--- Fitting 2-PHASE model ---', flush=True)
def two_phase_drift(t, v_visible, v_occ, t_occlusion, endpoint_sep_norm):
    if t < t_occlusion:
        return v_visible * endpoint_sep_norm
    else:
        return v_occ * endpoint_sep_norm

model_2phase = pyddm.gddm(
    drift=two_phase_drift, bound='B', starting_position='z', nondecision='ndt',
    parameters={'v_visible': (0, 5), 'v_occ': (-1, 3), 'B': (0.5, 3),
                'z': (-0.4, 0.4), 'ndt': (0.1, 0.8)},
    conditions=['t_occlusion', 'endpoint_sep_norm'], T_dur=T_dur
)
sample_2phase = pyddm.Sample.from_pandas_dataframe(
    df[['rt', 'correct', 't_occlusion', 'endpoint_sep_norm']],
    rt_column_name='rt', choice_column_name='correct'
)
fitted_2phase = pyddm.fit_adjust_model(model=model_2phase, sample=sample_2phase,
                                        fitting_method='simplex', verbose=False)
params_2phase = dict(zip(fitted_2phase.get_model_parameter_names(),
                         [float(v) for v in fitted_2phase.get_model_parameters()]))
bic_2phase = pyddm.get_model_loss(fitted_2phase, sample_2phase, lossfunction=pyddm.LossBIC)
results['2phase'] = {'params': params_2phase, 'bic': bic_2phase, 'n_params': 5}
print(f'  BIC={bic_2phase:.1f}', flush=True)
print(f'  v_visible={params_2phase["v_visible"]:.3f}, v_occ={params_2phase["v_occ"]:.3f}', flush=True)

# --- 2-PHASE + HQ MODEL ---
print('\n--- Fitting 2-PHASE_HQ model ---', flush=True)
def two_phase_drift_hq(t, v_base, v_hq, v_occ_ratio, t_occlusion, endpoint_sep_norm, hq_z):
    v_eff = v_base + v_hq * hq_z
    if t < t_occlusion:
        return v_eff * endpoint_sep_norm
    else:
        return v_eff * v_occ_ratio * endpoint_sep_norm

model_2phase_hq = pyddm.gddm(
    drift=two_phase_drift_hq, bound='B', starting_position='z', nondecision='ndt',
    parameters={'v_base': (0, 4), 'v_hq': (-2, 2), 'v_occ_ratio': (0, 1.0),
                'B': (0.5, 3), 'z': (-0.3, 0.3), 'ndt': (0.1, 0.8)},
    conditions=['t_occlusion', 'endpoint_sep_norm', 'hq_z'], T_dur=T_dur
)
sample_2phase_hq = pyddm.Sample.from_pandas_dataframe(
    df[['rt', 'correct', 't_occlusion', 'endpoint_sep_norm', 'hq_z']],
    rt_column_name='rt', choice_column_name='correct'
)
fitted_2phase_hq = pyddm.fit_adjust_model(model=model_2phase_hq, sample=sample_2phase_hq,
                                           fitting_method='simplex', verbose=False)
params_2phase_hq = dict(zip(fitted_2phase_hq.get_model_parameter_names(),
                            [float(v) for v in fitted_2phase_hq.get_model_parameters()]))
bic_2phase_hq = pyddm.get_model_loss(fitted_2phase_hq, sample_2phase_hq, lossfunction=pyddm.LossBIC)
results['2phase_hq'] = {'params': params_2phase_hq, 'bic': bic_2phase_hq, 'n_params': 6}
print(f'  BIC={bic_2phase_hq:.1f}', flush=True)
print(f'  v_base={params_2phase_hq["v_base"]:.3f}, v_hq={params_2phase_hq["v_hq"]:.3f}', flush=True)

# =============================================================================
# STEP 4: RESULTS
# =============================================================================
print('\n' + '='*60, flush=True)
print('MODEL COMPARISON', flush=True)
print('='*60, flush=True)

for name, r in sorted(results.items(), key=lambda x: x[1]['bic']):
    print(f"{name}: BIC={r['bic']:.1f} ({r['n_params']} params)", flush=True)

best_model = min(results.items(), key=lambda x: x[1]['bic'])[0]
print(f'\nBest model: {best_model}', flush=True)

# Key HQ finding
v_hq = params_2phase_hq.get('v_hq', 0)
print(f"\nKey HQ parameter: v_hq = {v_hq:.3f}", flush=True)
if v_hq < 0:
    print('  => Higher HQ -> slower drift toward physics-aligned', flush=True)
else:
    print('  => Higher HQ -> faster drift toward physics-aligned', flush=True)

# =============================================================================
# STEP 5: FIGURES
# =============================================================================
print('\n--- Creating figures ---', flush=True)

# Figure 1: Model comparison BIC
fig, ax = plt.subplots(figsize=(8, 5))
models = list(results.keys())
bics = [results[m]['bic'] for m in models]
colors = ['gray', 'steelblue', 'coral']
bars = ax.bar(models, bics, color=colors)
ax.set_ylabel('BIC (lower is better)')
ax.set_title('2-Phase DDM Model Comparison')
for bar, bic in zip(bars, bics):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            f'{bic:.0f}', ha='center', fontsize=10)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'model_comparison_2phase.png', dpi=150)
plt.close()
print(f'  Saved: model_comparison_2phase.png', flush=True)

# Figure 2: HQ effect on drift
fig, ax = plt.subplots(figsize=(8, 5))
v_base = params_2phase_hq.get('v_base', 0)
hq_range = np.linspace(-2.5, 2.5, 100)
drift_pred = v_base + v_hq * hq_range
ax.plot(hq_range, drift_pred, 'b-', linewidth=3)
ax.fill_between(hq_range, drift_pred - 0.5, drift_pred + 0.5, alpha=0.2)
ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
ax.axhline(v_base, color='green', linestyle=':', label=f'v_base={v_base:.2f}')
ax.axvline(0, color='gray', linestyle='-', alpha=0.3)
ax.set_xlabel('HQ Composite (z-scored)')
ax.set_ylabel('Predicted Drift Rate (visible phase)')
ax.set_title(f'HQ Effect on Drift Rate (2-Phase Model)\nv_hq = {v_hq:.3f}')
interp = 'Higher HQ = slower toward physics' if v_hq < 0 else 'Higher HQ = faster toward physics'
ax.text(0.05, 0.95, interp, transform=ax.transAxes, fontsize=10, va='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
ax.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'hq_drift_2phase.png', dpi=150)
plt.close()
print(f'  Saved: hq_drift_2phase.png', flush=True)

# Figure 3: Parameter summary
fig, ax = plt.subplots(figsize=(10, 6))
all_params = []
y_labels = []
for model, r in results.items():
    for p, v in r['params'].items():
        all_params.append({'model': model, 'param': p, 'value': v})
        y_labels.append(f'{model}: {p}')

y_pos = np.arange(len(all_params))
values = [p['value'] for p in all_params]
colors_bar = ['gray' if p['model']=='null' else 'steelblue' if p['model']=='2phase' else 'coral'
              for p in all_params]
ax.barh(y_pos, values, color=colors_bar, alpha=0.7)
ax.set_yticks(y_pos)
ax.set_yticklabels(y_labels, fontsize=9)
ax.set_xlabel('Parameter Value')
ax.set_title('Fitted 2-Phase DDM Parameters')
ax.axvline(0, color='gray', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'parameter_forest_2phase.png', dpi=150)
plt.close()
print(f'  Saved: parameter_forest_2phase.png', flush=True)

# Save summary CSV
summary = {'model': [], 'bic': [], 'n_params': [], 'delta_bic': []}
best_bic = min(r['bic'] for r in results.values())
for name, r in results.items():
    summary['model'].append(name)
    summary['bic'].append(r['bic'])
    summary['n_params'].append(r['n_params'])
    summary['delta_bic'].append(r['bic'] - best_bic)
pd.DataFrame(summary).to_csv(DATA_DIR / 'model_comparison_2phase.csv', index=False)
print(f'  Saved: model_comparison_2phase.csv', flush=True)

# Save full results
params_summary = {'n_trials': len(df), 'n_participants': df['participant'].nunique(),
                  'error_threshold': ERROR_THRESHOLD}
for name, r in results.items():
    params_summary[f'{name}_bic'] = r['bic']
    for p, v in r['params'].items():
        params_summary[f'{name}_{p}'] = v
pd.DataFrame([params_summary]).to_csv(DATA_DIR / 'ddm_results_2phase_test.csv', index=False)
print(f'  Saved: ddm_results_2phase_test.csv', flush=True)

print('\n' + '='*60, flush=True)
print('DONE', flush=True)
print('='*60, flush=True)
