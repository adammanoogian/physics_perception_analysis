"""
Script to update old column names to new coordinate-specific names.

Old: physics_aligned, physics_violating
New: physics_aligned_x, physics_violating_x
"""

from __future__ import annotations

import re

files_to_update = [
    "analyze_human_data.py",
    "analyze_human_data_v2.py",
    "analyze_human_data_with_panels.py",
    "analyze_full_pipeline.py",
]

for filepath in files_to_update:
    print(f"Updating {filepath}...")

    with open(filepath, encoding="utf-8") as f:
        content = f.read()

    # Replace in function calls (aligned_col='physics_aligned' -> aligned_col='physics_aligned_x')
    content = re.sub(
        r"aligned_col=['\"]physics_aligned['\"]",
        "aligned_col='physics_aligned_x'",
        content,
    )

    content = re.sub(
        r"violating_col=['\"]physics_violating['\"]",
        "violating_col='physics_violating_x'",
        content,
    )

    # Replace in column lists (['physics_aligned'] -> ['physics_aligned_x'])
    content = re.sub(
        r"['\"]physics_aligned['\"](?!_)",  # Not followed by underscore
        "'physics_aligned_x'",
        content,
    )

    content = re.sub(
        r"['\"]physics_violating['\"](?!_)",  # Not followed by underscore
        "'physics_violating_x'",
        content,
    )

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"  [OK] Updated {filepath}")

print("\nAll files updated!")
