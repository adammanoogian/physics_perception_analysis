import pandas as pd

# Load raw v4 data
raw_csv = r'C:\Users\aman0087\Documents\Github\physics_v4\data\55ac3198fdf99b6de3b68b23_physics_v4_2025-11-06_14h00.29.032.csv'
df_raw = pd.read_csv(raw_csv, encoding='utf-8-sig')

# Check mouse columns
mouse_cols = [col for col in df_raw.columns if 'mouse' in col.lower()]
print('Mouse columns in raw data:')
for col in mouse_cols[:15]:
    print(f'  {col}')

# Check coordinate ranges
if 'mouse.x' in df_raw.columns:
    print(f'\nmouse.x range: {df_raw["mouse.x"].min():.4f} to {df_raw["mouse.x"].max():.4f}')
    print(f'  Non-null: {df_raw["mouse.x"].notna().sum()} / {len(df_raw)}')

if 'mouse_2.x' in df_raw.columns:
    print(f'\nmouse_2.x range: {df_raw["mouse_2.x"].min():.4f} to {df_raw["mouse_2.x"].max():.4f}')
    print(f'  Non-null: {df_raw["mouse_2.x"].notna().sum()} / {len(df_raw)}')

# Check if there's a transformation clue in column names
physics_cols = [col for col in df_raw.columns if 'physics' in col.lower()]
print('\nPhysics-related columns:')
for col in physics_cols[:10]:
    print(f'  {col}')
