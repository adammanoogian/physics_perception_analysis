"""
Create cluster profile overview showing all participants before/after clustering.
Uses GRAND TOTAL scores for PDI and CAPS (endorsement + subscales), not just endorsement.

PDI grand_total = yesno + distress + preoccupation + conviction
CAPS grand_total = yesno + distress + frequency + intensity
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats

# Create validation directory if needed
Path('figures/validation').mkdir(parents=True, exist_ok=True)

# Load data
df = pd.read_csv('data/human_v5/human_data_cleaned.csv')
participants = df.groupby('participant').first().reset_index()

# Use GRAND TOTAL scores (endorsement + subscales), not just yesno/endorsement
participants['pdi_total'] = participants['pdi_grand_total']
participants['caps_total'] = participants['caps_grand_total']
participants['spq_total'] = participants['total_spq_score']

print("=== Using GRAND TOTAL scores (endorsement + subscales) ===")
print(f"PDI grand_total range: {participants['pdi_total'].min():.0f} - {participants['pdi_total'].max():.0f}")
print(f"CAPS grand_total range: {participants['caps_total'].min():.0f} - {participants['caps_total'].max():.0f}")
print(f"SPQ total range: {participants['spq_total'].min():.0f} - {participants['spq_total'].max():.0f}")

# Determine which cluster is High HQ based on mean scores
c1 = participants[participants['cluster_label'] == 'Cluster 1']
c2 = participants[participants['cluster_label'] == 'Cluster 2']

print("\nCluster 1 means (GRAND TOTALS):")
print(f"  PDI: {c1['pdi_total'].mean():.2f}")
print(f"  SPQ: {c1['spq_total'].mean():.2f}")
print(f"  CAPS: {c1['caps_total'].mean():.2f}")

print("\nCluster 2 means (GRAND TOTALS):")
print(f"  PDI: {c2['pdi_total'].mean():.2f}")
print(f"  SPQ: {c2['spq_total'].mean():.2f}")
print(f"  CAPS: {c2['caps_total'].mean():.2f}")

# Map cluster labels to High/Low HQ based on SPQ scores
if c1['spq_total'].mean() > c2['spq_total'].mean():
    cluster_map = {'Cluster 1': 'High HQ', 'Cluster 2': 'Low HQ'}
else:
    cluster_map = {'Cluster 1': 'Low HQ', 'Cluster 2': 'High HQ'}

participants['hq_group'] = participants['cluster_label'].map(cluster_map)
print(f"\nMapping: {cluster_map}")

# ============================================================
# FIGURE 1: Main overview panel (2x3 grid)
# ============================================================
fig = plt.figure(figsize=(16, 12))

# Color scheme
colors = ['#E74C3C' if g == 'High HQ' else '#3498DB' for g in participants['hq_group']]

# Panel 1: PDI vs SPQ scatter
ax1 = fig.add_subplot(2, 3, 1)
ax1.scatter(participants['pdi_total'], participants['spq_total'],
            c=colors, s=100, alpha=0.7, edgecolors='black', linewidth=0.5)
ax1.set_xlabel('PDI Grand Total', fontsize=11)
ax1.set_ylabel('SPQ Total Score', fontsize=11)
ax1.set_title('PDI vs SPQ', fontsize=12, fontweight='bold')
from matplotlib.patches import Patch
high_n = sum(participants['hq_group']=='High HQ')
low_n = sum(participants['hq_group']=='Low HQ')
legend_elements = [Patch(facecolor='#E74C3C', label=f'High HQ (n={high_n})'),
                   Patch(facecolor='#3498DB', label=f'Low HQ (n={low_n})')]
ax1.legend(handles=legend_elements, loc='lower right')

# Panel 2: PDI vs CAPS scatter
ax2 = fig.add_subplot(2, 3, 2)
ax2.scatter(participants['pdi_total'], participants['caps_total'],
            c=colors, s=100, alpha=0.7, edgecolors='black', linewidth=0.5)
ax2.set_xlabel('PDI Grand Total', fontsize=11)
ax2.set_ylabel('CAPS Grand Total', fontsize=11)
ax2.set_title('PDI vs CAPS', fontsize=12, fontweight='bold')

# Panel 3: SPQ vs CAPS scatter
ax3 = fig.add_subplot(2, 3, 3)
ax3.scatter(participants['spq_total'], participants['caps_total'],
            c=colors, s=100, alpha=0.7, edgecolors='black', linewidth=0.5)
ax3.set_xlabel('SPQ Total Score', fontsize=11)
ax3.set_ylabel('CAPS Grand Total', fontsize=11)
ax3.set_title('SPQ vs CAPS', fontsize=12, fontweight='bold')

# Panel 4: Strip plot with individual participants
ax4 = fig.add_subplot(2, 3, 4)
scales = ['pdi_total', 'spq_total', 'caps_total']
scale_labels = ['PDI', 'SPQ', 'CAPS']

for i, (scale, label) in enumerate(zip(scales, scale_labels)):
    scores = participants[scale].dropna()
    hq_groups = participants.loc[scores.index, 'hq_group']
    colors_strip = ['#E74C3C' if g == 'High HQ' else '#3498DB' for g in hq_groups]

    jitter = np.random.uniform(-0.15, 0.15, len(scores))
    ax4.scatter([i + jitter[j] for j in range(len(scores))], scores,
                c=colors_strip, s=80, alpha=0.7, edgecolors='black', linewidth=0.5)

ax4.set_xticks([0, 1, 2])
ax4.set_xticklabels(scale_labels)
ax4.set_ylabel('Raw Score (Grand Total)', fontsize=11)
ax4.set_title('Individual Scores by Scale', fontsize=12, fontweight='bold')

# Panel 5: Parallel coordinates (z-scored)
ax5 = fig.add_subplot(2, 3, 5)

valid_idx = participants['caps_total'].notna()
participants_valid = participants[valid_idx].copy()
participants_valid['z_pdi'] = stats.zscore(participants_valid['pdi_total'])
participants_valid['z_spq'] = stats.zscore(participants_valid['spq_total'])
participants_valid['z_caps'] = stats.zscore(participants_valid['caps_total'])

for idx, row in participants_valid.iterrows():
    color = '#E74C3C' if row['hq_group'] == 'High HQ' else '#3498DB'
    alpha = 0.8 if row['hq_group'] == 'High HQ' else 0.5
    ax5.plot([0, 1, 2], [row['z_pdi'], row['z_spq'], row['z_caps']],
             color=color, alpha=alpha, linewidth=1.5)

ax5.set_xticks([0, 1, 2])
ax5.set_xticklabels(['PDI (z)', 'SPQ (z)', 'CAPS (z)'])
ax5.set_ylabel('Z-Score', fontsize=11)
ax5.set_title('Parallel Coordinates (Z-Scored)', fontsize=12, fontweight='bold')
ax5.axhline(y=0, color='gray', linestyle='--', alpha=0.5)

# Panel 6: Correlation matrix
ax6 = fig.add_subplot(2, 3, 6)
corr_pdi_spq = participants['pdi_total'].corr(participants['spq_total'])
corr_pdi_caps = participants['pdi_total'].corr(participants['caps_total'])
corr_spq_caps = participants['spq_total'].corr(participants['caps_total'])

corr_matrix = np.array([
    [1.0, corr_pdi_spq, corr_pdi_caps],
    [corr_pdi_spq, 1.0, corr_spq_caps],
    [corr_pdi_caps, corr_spq_caps, 1.0]
])

im = ax6.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
ax6.set_xticks([0, 1, 2])
ax6.set_yticks([0, 1, 2])
ax6.set_xticklabels(['PDI', 'SPQ', 'CAPS'])
ax6.set_yticklabels(['PDI', 'SPQ', 'CAPS'])
ax6.set_title('Scale Correlations', fontsize=12, fontweight='bold')

for i in range(3):
    for j in range(3):
        ax6.text(j, i, f'{corr_matrix[i, j]:.2f}',
                ha='center', va='center',
                color='white' if abs(corr_matrix[i, j]) > 0.5 else 'black',
                fontsize=12, fontweight='bold')

plt.colorbar(im, ax=ax6, shrink=0.8)

plt.suptitle('All Participants: Psychometric Profile Overview (N=29)\nUsing Grand Total Scores (Endorsement + Subscales)',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('figures/validation/DRAFT_all_participants_cluster_profile.png', dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()

print("\nSaved: figures/validation/DRAFT_all_participants_cluster_profile.png")

# ============================================================
# FIGURE 2: Radar plot with individual participant lines
# ============================================================
fig2, ax_radar = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

# Get all subscale columns for radar
subscale_cols = [
    'pdi_yesno_score', 'pdi_distress_score', 'pdi_preoccupation_score', 'pdi_conviction_score',
    'spq_total',
    'caps_yesno_score', 'caps_distress_score', 'caps_frequency_score', 'caps_intensity_score'
]
subscale_labels = [
    'PDI Endorse', 'PDI Distress', 'PDI Preoccup.', 'PDI Convict.',
    'SPQ Total',
    'CAPS Endorse', 'CAPS Distress', 'CAPS Freq.', 'CAPS Intens.'
]

# Z-score normalize each subscale for comparability
participants_radar = participants.copy()
for col in subscale_cols:
    if col in participants_radar.columns:
        participants_radar[f'{col}_z'] = stats.zscore(participants_radar[col].fillna(0))

# Radar plot setup
num_vars = len(subscale_cols)
angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
angles += angles[:1]  # Complete the loop

# Plot each participant as a line
for idx, row in participants_radar.iterrows():
    values = [row[f'{col}_z'] for col in subscale_cols]
    values += values[:1]  # Complete the loop

    color = '#E74C3C' if row['hq_group'] == 'High HQ' else '#3498DB'
    alpha = 0.6 if row['hq_group'] == 'High HQ' else 0.4
    linewidth = 1.5 if row['hq_group'] == 'High HQ' else 1.0

    ax_radar.plot(angles, values, color=color, alpha=alpha, linewidth=linewidth)

# Add mean lines for each group (thicker)
for group, color, label in [('High HQ', '#E74C3C', 'High HQ Mean'), ('Low HQ', '#3498DB', 'Low HQ Mean')]:
    group_data = participants_radar[participants_radar['hq_group'] == group]
    mean_values = [group_data[f'{col}_z'].mean() for col in subscale_cols]
    mean_values += mean_values[:1]
    ax_radar.plot(angles, mean_values, color=color, linewidth=3, linestyle='--', label=label)

# Configure radar plot
ax_radar.set_xticks(angles[:-1])
ax_radar.set_xticklabels(subscale_labels, size=10)
ax_radar.set_ylim(-2.5, 3)
ax_radar.set_title('Individual Participant Profiles on All Subscales (Z-Scored)\nEach line = one participant',
                   fontsize=14, fontweight='bold', y=1.08)
ax_radar.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

plt.tight_layout()
plt.savefig('figures/validation/DRAFT_radar_individual_participants.png', dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()

print("Saved: figures/validation/DRAFT_radar_individual_participants.png")

# ============================================================
# Print summary statistics
# ============================================================
print("\n" + "="*60)
print("=== Summary Statistics (GRAND TOTALS) ===")
print("="*60)

high_hq = participants[participants['hq_group'] == 'High HQ']
low_hq = participants[participants['hq_group'] == 'Low HQ']

print(f"\nHigh HQ (n={len(high_hq)}):")
print(f"  PDI Grand Total: M={high_hq['pdi_total'].mean():.2f}, SD={high_hq['pdi_total'].std():.2f}")
print(f"  SPQ Total: M={high_hq['spq_total'].mean():.2f}, SD={high_hq['spq_total'].std():.2f}")
print(f"  CAPS Grand Total: M={high_hq['caps_total'].mean():.2f}, SD={high_hq['caps_total'].std():.2f}")

print(f"\nLow HQ (n={len(low_hq)}):")
print(f"  PDI Grand Total: M={low_hq['pdi_total'].mean():.2f}, SD={low_hq['pdi_total'].std():.2f}")
print(f"  SPQ Total: M={low_hq['spq_total'].mean():.2f}, SD={low_hq['spq_total'].std():.2f}")
print(f"  CAPS Grand Total: M={low_hq['caps_total'].mean():.2f}, SD={low_hq['caps_total'].std():.2f}")

print(f"\nScale Correlations (all participants, grand totals):")
print(f"  PDI-SPQ: r={corr_pdi_spq:.3f}")
print(f"  PDI-CAPS: r={corr_pdi_caps:.3f}")
print(f"  SPQ-CAPS: r={corr_spq_caps:.3f}")

# Also show subscale breakdown
print("\n=== Subscale Breakdown ===")
print("\nHigh HQ PDI subscales:")
print(f"  Endorsement: M={high_hq['pdi_yesno_score'].mean():.2f}")
print(f"  Distress: M={high_hq['pdi_distress_score'].mean():.2f}")
print(f"  Preoccupation: M={high_hq['pdi_preoccupation_score'].mean():.2f}")
print(f"  Conviction: M={high_hq['pdi_conviction_score'].mean():.2f}")

print("\nHigh HQ CAPS subscales:")
print(f"  Endorsement: M={high_hq['caps_yesno_score'].mean():.2f}")
print(f"  Distress: M={high_hq['caps_distress_score'].mean():.2f}")
print(f"  Frequency: M={high_hq['caps_frequency_score'].mean():.2f}")
print(f"  Intensity: M={high_hq['caps_intensity_score'].mean():.2f}")
