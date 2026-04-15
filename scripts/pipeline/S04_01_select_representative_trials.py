#!/usr/bin/env python3
"""
Select representative trials from task_v4 showing variety of conditions.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

from pathlib import Path

import numpy as np

batch_data_path = PROJECT_ROOT / "data/task_v5/batch_data.npy"

log.info("Loading batch data...")
batch_data = np.load(batch_data_path, allow_pickle=True)

log.info(f"Loaded {len(batch_data)} trials\n")

log.info("TRIAL CONDITIONS ANALYSIS")

# Analyze conditions
conditions_seen = {}
for idx, trial in enumerate(batch_data):
    block_type = trial.get("block_type", "unknown")
    occlusion = trial.get("occlusion_type", "unknown")
    a_diam = trial.get("A_diameter", 0)
    b_diam = trial.get("B_diameter", 0)
    physics_cond = trial.get("physics_conditions", "unknown")

    # Create condition key
    key = f"{block_type}_{occlusion}_{a_diam:.4f}_{b_diam:.4f}"

    if key not in conditions_seen:
        conditions_seen[key] = []

    conditions_seen[key].append(idx)

log.info(f"{len(conditions_seen)} unique condition combinations found:\n")

for condition_key, trials in sorted(conditions_seen.items()):
    log.info("%s:", condition_key)
    log.info(f"  Trials: {trials[:10]}...")  # Show first 1)
    log.info(f"Total: {len(trials)} trials")

log.info("REPRESENTATIVE TRIALS SELECTION")

# Select one trial from each condition (preferring earlier trials)
representative_trials = []
for condition_key, trials in sorted(conditions_seen.items()):
    selected_trial = trials[0]  # Take first trial of each condition
    representative_trials.append(selected_trial)

    trial = batch_data[selected_trial]
    log.info("Trial %s:", selected_trial)
    log.info("Condition: %s", condition_key)
    log.info(f"Block type: {trial.get('block_type')}")
    log.info(f"Occlusion: {trial.get('occlusion_type')}")
    log.info(f"A diameter: {trial.get('A_diameter')}")
    log.info(f"B diameter: {trial.get('B_diameter')}")

log.info(f"SELECTED REPRESENTATIVE TRIALS: {sorted(representative_trials)}")
log.info("Command to generate multi-participant overlay GIFs:")
log.info(
    f"python scripts/pipeline/_manual/02.8_export_gifs_unified.py --mode prediction --overlay-participants --trials {' '.join(map(str, sorted(representative_trials)))} --fps 10"
)
