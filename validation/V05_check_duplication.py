import pandas as pd

# Check scale data for duplicates
print('=== SCALE DATA ANALYSIS ===')
print()

# PDI
df_pdi = pd.read_csv('data/human_v4/pdi_scale.csv')
print(f'PDI rows: {len(df_pdi)}')
print(f'PDI unique participants: {df_pdi["participant"].nunique()}')
print(f'PDI duplicates: {df_pdi["participant"].duplicated().sum()}')
print()

# SPQ
df_spq = pd.read_csv('data/human_v4/spq_scale.csv')
print(f'SPQ rows: {len(df_spq)}')
print(f'SPQ unique participants: {df_spq["participant"].nunique()}')
print(f'SPQ duplicates: {df_spq["participant"].duplicated().sum()}')
print()

# CAPS
df_caps = pd.read_csv('data/human_v4/caps_scale.csv')
print(f'CAPS rows: {len(df_caps)}')
print(f'CAPS unique participants: {df_caps["participant"].nunique()}')
print(f'CAPS duplicates: {df_caps["participant"].duplicated().sum()}')
print()

# Check behavioral data
df_cleaned = pd.read_csv('data/human_v4/human_data_cleaned.csv')
print(f'Cleaned behavioral data rows: {len(df_cleaned)}')
print(f'Unique participants: {df_cleaned["participant"].nunique()}')
print(f'Participant value counts:')
print(df_cleaned['participant'].value_counts())
