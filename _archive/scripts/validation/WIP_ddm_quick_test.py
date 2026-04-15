#!/usr/bin/env python
"""
Quick DDM test with 20 participants to verify pipeline and generate figures.
"""
import pandas as pd
import numpy as np
import pyddm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import sys

print('='*60, flush=True)
print('DDM ANALYSIS - 20 PARTICIPANTS', flush=True)
print('='*60, flush=True)

# Setup
PROJECT_ROOT = Path(__file__).parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / 'figures' / 'v5' / 'ddm'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = PROJECT_ROOT / 'data' / 'human_v5' / 'ddm_outputs'

# Load data
print('\nLoading data...', flush=True)
df = pd.read_csv(DATA_DIR / 'ddm_prepared_data.csv')

# 20 participant subset for reasonable fit time
np.random.seed(42)
test_participants = np.random.choice(df['participant'].unique(), size=20, replace=False)
df_test = df[df['participant'].isin(test_participants)].copy()
df_test = df_test[(df_test['rt'] > 0.3) & (df_test['rt'] < 8)].copy()
print(f'Data: {len(df_test)} trials, 20 participants', flush=True)

results = {}

# ========== NULL MODEL ==========
print('\n--- Fitting NULL model ---', flush=True)
sample_null = pyddm.Sample.from_pandas_dataframe(
    df_test[['rt', 'correct']], rt_column_name='rt', choice_column_name='correct'
)
model_null = pyddm.gddm(
    drift='v', bound='B', nondecision='ndt',
    parameters={'v': (-2, 4), 'B': (0.5, 3), 'ndt': (0.1, 1.0)}, T_dur=10.0
)
fitted_null = pyddm.fit_adjust_model(model=model_null, sample=sample_null, fitting_method='simplex', verbose=False)
params_null = dict(zip(fitted_null.get_model_parameter_names(), [float(v) for v in fitted_null.get_model_parameters()]))
bic_null = pyddm.get_model_loss(fitted_null, sample_null, lossfunction=pyddm.LossBIC)
results['null'] = {'params': params_null, 'bic': bic_null, 'n_params': 3}
print(f'  BIC={bic_null:.1f}', flush=True)

# ========== PHASE MODEL ==========
print('\n--- Fitting PHASE model ---', flush=True)
def phase_drift(t, v_pre, v_post, v_occluded, t_collision, t_occlusion, egress_strength):
    egress_scale = egress_strength / 15.0
    if t < t_collision:
        return v_pre * egress_scale
    elif t < t_occlusion:
        return v_post * egress_scale
    else:
        return v_occluded * egress_scale

model_phase = pyddm.gddm(
    drift=phase_drift, bound='B', starting_position='z', nondecision='ndt',
    parameters={'v_pre': (0, 5), 'v_post': (0, 4), 'v_occluded': (-1, 3),
                'B': (0.5, 3), 'z': (-0.4, 0.4), 'ndt': (0.1, 0.8)},
    conditions=['t_collision', 't_occlusion', 'egress_strength'], T_dur=10.0
)
sample_phase = pyddm.Sample.from_pandas_dataframe(
    df_test[['rt', 'correct', 't_collision', 't_occlusion', 'egress_strength']],
    rt_column_name='rt', choice_column_name='correct'
)
fitted_phase = pyddm.fit_adjust_model(model=model_phase, sample=sample_phase, fitting_method='simplex', verbose=False)
params_phase = dict(zip(fitted_phase.get_model_parameter_names(), [float(v) for v in fitted_phase.get_model_parameters()]))
bic_phase = pyddm.get_model_loss(fitted_phase, sample_phase, lossfunction=pyddm.LossBIC)
results['phase'] = {'params': params_phase, 'bic': bic_phase, 'n_params': 6}
print(f'  BIC={bic_phase:.1f}', flush=True)

# ========== PHASE_HQ MODEL ==========
print('\n--- Fitting PHASE_HQ model ---', flush=True)
def phase_drift_hq(t, v_base, v_hq, v_post_ratio, v_occ_ratio,
                   t_collision, t_occlusion, egress_strength, hq_z):
    v_eff = v_base + v_hq * hq_z
    egress_scale = egress_strength / 15.0
    if t < t_collision:
        return v_eff * egress_scale
    elif t < t_occlusion:
        return v_eff * v_post_ratio * egress_scale
    else:
        return v_eff * v_occ_ratio * egress_scale

model_hq = pyddm.gddm(
    drift=phase_drift_hq, bound='B', starting_position='z', nondecision='ndt',
    parameters={'v_base': (0, 4), 'v_hq': (-2, 2), 'v_post_ratio': (0.2, 1.0),
                'v_occ_ratio': (0, 0.8), 'B': (0.5, 3), 'z': (-0.3, 0.3), 'ndt': (0.1, 0.8)},
    conditions=['t_collision', 't_occlusion', 'egress_strength', 'hq_z'], T_dur=10.0
)
sample_hq = pyddm.Sample.from_pandas_dataframe(
    df_test[['rt', 'correct', 't_collision', 't_occlusion', 'egress_strength', 'hq_z']],
    rt_column_name='rt', choice_column_name='correct'
)
fitted_hq = pyddm.fit_adjust_model(model=model_hq, sample=sample_hq, fitting_method='simplex', verbose=False)
params_hq = dict(zip(fitted_hq.get_model_parameter_names(), [float(v) for v in fitted_hq.get_model_parameters()]))
bic_hq = pyddm.get_model_loss(fitted_hq, sample_hq, lossfunction=pyddm.LossBIC)
results['phase_hq'] = {'params': params_hq, 'bic': bic_hq, 'n_params': 7}
print(f'  BIC={bic_hq:.1f}', flush=True)

# ========== RESULTS ==========
print('\n' + '='*60, flush=True)
print('MODEL COMPARISON', flush=True)
print('='*60, flush=True)
for name, r in sorted(results.items(), key=lambda x: x[1]['bic']):
    print(f"{name}: BIC={r['bic']:.1f} ({r['n_params']} params)", flush=True)

best_model = min(results.items(), key=lambda x: x[1]['bic'])[0]
print(f'\nBest model: {best_model}', flush=True)

# Key HQ finding
print(f"\nKey HQ parameter: v_hq = {params_hq.get('v_hq', 0):.3f}", flush=True)
if params_hq.get('v_hq', 0) < 0:
    print('  => Higher HQ -> slower evidence accumulation toward physics-aligned', flush=True)
else:
    print('  => Higher HQ -> faster evidence accumulation toward physics-aligned', flush=True)

# ========== FIGURES ==========
print('\n--- Creating figures ---', flush=True)

# Figure 1: Model comparison BIC
fig, ax = plt.subplots(figsize=(8, 5))
models = list(results.keys())
bics = [results[m]['bic'] for m in models]
colors = ['gray', 'steelblue', 'coral']
bars = ax.bar(models, bics, color=colors)
ax.set_ylabel('BIC (lower is better)')
ax.set_title('DDM Model Comparison')
for bar, bic in zip(bars, bics):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, f'{bic:.0f}', ha='center', fontsize=10)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'model_comparison_bic.png', dpi=150)
plt.close()
print(f'  Saved: model_comparison_bic.png', flush=True)

# Figure 2: HQ effect on drift
fig, ax = plt.subplots(figsize=(8, 5))
v_base = params_hq.get('v_base', 0)
v_hq = params_hq.get('v_hq', 0)
hq_range = np.linspace(-2.5, 2.5, 100)
drift_pred = v_base + v_hq * hq_range
ax.plot(hq_range, drift_pred, 'b-', linewidth=3)
ax.fill_between(hq_range, drift_pred - 0.5, drift_pred + 0.5, alpha=0.2)
ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
ax.axhline(v_base, color='green', linestyle=':', label=f'v_base={v_base:.2f}')
ax.axvline(0, color='gray', linestyle='-', alpha=0.3)
ax.set_xlabel('HQ Composite (z-scored)')
ax.set_ylabel('Predicted Drift Rate')
ax.set_title(f'HQ Effect on Drift Rate\nv_hq = {v_hq:.3f}')
interp = 'Higher HQ = slower toward physics' if v_hq < 0 else 'Higher HQ = faster toward physics'
ax.text(0.05, 0.95, interp, transform=ax.transAxes, fontsize=10, va='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
ax.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'hq_drift_regression.png', dpi=150)
plt.close()
print(f'  Saved: hq_drift_regression.png', flush=True)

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
colors_bar = ['gray' if p['model']=='null' else 'steelblue' if p['model']=='phase' else 'coral' for p in all_params]
ax.barh(y_pos, values, color=colors_bar, alpha=0.7)
ax.set_yticks(y_pos)
ax.set_yticklabels(y_labels, fontsize=9)
ax.set_xlabel('Parameter Value')
ax.set_title('Fitted DDM Parameters')
ax.axvline(0, color='gray', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'parameter_forest.png', dpi=150)
plt.close()
print(f'  Saved: parameter_forest.png', flush=True)

# Save summary CSV
summary = {'model': [], 'bic': [], 'n_params': [], 'delta_bic': []}
best_bic = min(r['bic'] for r in results.values())
for name, r in results.items():
    summary['model'].append(name)
    summary['bic'].append(r['bic'])
    summary['n_params'].append(r['n_params'])
    summary['delta_bic'].append(r['bic'] - best_bic)
pd.DataFrame(summary).to_csv(DATA_DIR / 'model_comparison.csv', index=False)
print(f'  Saved: model_comparison.csv', flush=True)

# Save params
params_summary = {'n_trials': len(df_test), 'n_participants': 20}
for name, r in results.items():
    params_summary[f'{name}_bic'] = r['bic']
    for p, v in r['params'].items():
        params_summary[f'{name}_{p}'] = v
pd.DataFrame([params_summary]).to_csv(DATA_DIR / 'ddm_results_summary.csv', index=False)
print(f'  Saved: ddm_results_summary.csv', flush=True)

print('\n' + '='*60, flush=True)
print('DONE', flush=True)
print('='*60, flush=True)
