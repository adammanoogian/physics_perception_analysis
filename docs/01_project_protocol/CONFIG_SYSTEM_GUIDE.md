# PhysicsTask Configuration System Guide

## Overview

The configuration system allows you to design complex physics experiments with:
- Multiple block types (michotte, michotte_angle, two_random)
- Grouped condition manipulations
- Even distribution across blocks
- Single-factor and multi-factor designs

## Quick Start

### 1. Test with Dry Run (no simulations)
```bash
python -m physicsTask.scripts.run_from_config example_experiment_config.json --dry-run
```

### 2. Run Experiment
```bash
python -m physicsTask.scripts.run_from_config example_experiment_config.json
```

### 3. Run with Custom Output Directory
```bash
python -m physicsTask.scripts.run_from_config example_experiment_config.json --output data/my_experiment
```

---

## Configuration File Structure

The config uses JSON format (YAML also supported if PyYAML is installed).

### Basic Structure

```json
{
  "experiment_name": "my_experiment",
  "design_type": "full_factorial",

  "block_types": ["michotte", "michotte_angle", "two_random"],

  "condition_groups": [
    {
      "name": "group_name",
      "description": "What this group tests",
      "block_types": ["michotte", "michotte_angle", "two_random"],
      "conditions": {
        "overlap": {"values": [0.9, 1.0, 1.1]},
        "egress": {"values": [0.0]},
        "temporal": {"values": [0]},
        "mass": {"values": [1.0]},
        "size": {"values": [1.0]}
      }
    }
  ],

  "simulation": {
    "frameN": 120,
    "max_retries": 3,
    "seed": 42
  },

  "output": {
    "directory": "data/my_experiment",
    "save_batch_data": true,
    "save_reduced_paths": true,
    "save_full_paths": true,
    "save_design_excel": true
  }
}
```

---

## Example Experiment Design

The `example_experiment_config.json` demonstrates:

### Single-Factor Groups

**1. Overlap Only** (Spatial Contact)
```json
"overlap": {"values": [0.5, 0.75, 0.9, 1.0, 1.1, 1.25]}
```
- Tests: Does spatial contact affect physics perception?
- Trials: 6 conditions × 3 blocks = **18 trials**

**2. Egress Only** (Angular Deviation)
```json
"egress": {"values": [-30.0, -15.0, -7.5, 0.0, 7.5, 15.0, 30.0]}
```
- Tests: Does angular deviation affect physics perception?
- Trials: 7 conditions × 3 blocks = **21 trials**

**3. Temporal Only** (Asynchrony)
```json
"temporal": {"values": [0, 2, 4, 6, 8]}
```
- Tests: Does temporal delay affect physics perception?
- Trials: 5 conditions × 3 blocks = **15 trials**

### Two-Factor Interaction Groups

**4. Overlap × Egress**
```json
"overlap": {"values": [0.75, 1.0, 1.25]},
"egress": {"values": [-15.0, 0.0, 15.0]}
```
- Tests: Does egress effect depend on spatial contact?
- Trials: 3×3 = 9 conditions × 3 blocks = **27 trials**

**5. Temporal × Egress**
```json
"temporal": {"values": [0, 4, 8]},
"egress": {"values": [-15.0, 0.0, 15.0]}
```
- Tests: Does temporal delay interact with angular deviation?
- Trials: 3×3 = 9 conditions × 3 blocks = **27 trials**

**6. Size × Mass**
```json
"size": {"values": [0.71, 1.0, 1.4]},
"mass": {"values": [0.5, 1.0, 2.0]}
```
- Tests: Do size and mass cues combine for mass perception?
- Trials: 3×3 = 9 conditions × 3 blocks = **27 trials**

**7. Egress × Size**
```json
"egress": {"values": [-15.0, 0.0, 15.0]},
"size": {"values": [0.71, 1.0, 1.4]}
```
- Tests: Does object size affect egress perception?
- Trials: 3×3 = 9 conditions × 3 blocks = **27 trials**

### Total Design
- **162 trials** total
- **Even distribution**: 54 trials per block type
- **Balanced design**: Tests both main effects and interactions

---

## Block Types

### 1. michotte
- Classic Michotte launching effect
- Two objects collide, second launches after contact
- Standard physics causality paradigm

### 2. michotte_angle
- Angled collision variant
- Objects approach at specific angle
- Tests generalization across geometries

### 3. two_random
- Two objects with random initial conditions
- Less structured than michotte
- Tests physics understanding in varied scenarios

---

## Condition Parameters

| Parameter | Type | Range | Description |
|-----------|------|-------|-------------|
| `overlap` | float | [0, ∞) | Spatial overlap: <1 = separated, =1 = touching, >1 = overlapping |
| `egress` | float | [-180°, 180°] | Angular deviation from physics-aligned trajectory |
| `temporal` | int | [0, ∞) | Frame delay between object movements (0 = simultaneous) |
| `mass` | float | (0, ∞) | Mass ratio (mass_B / mass_A) |
| `size` | float | (0, ∞) | Size ratio (diameter_B / diameter_A) |

### Typical Values

```json
"overlap": [0.5, 0.75, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25]
"egress": [-45, -30, -15, -7.5, 0, 7.5, 15, 30, 45]
"temporal": [0, 1, 2, 3, 4, 5, 6, 8, 10]
"mass": [0.5, 0.71, 1.0, 1.4, 2.0]
"size": [0.71, 1.0, 1.4]
```

---

## Output Files

When you run an experiment, the following files are generated:

### 1. experiment_design.xlsx
- Complete trial specifications
- Includes all conditions and groupings
- Useful for counterbalancing and analysis planning

### 2. batch_data.npy
- Complete simulation data
- Contains positions, velocities, angles for all objects
- **NEW**: Includes trajectory metrics (velocity, angle, changes)
- Format: NumPy array of dictionaries

```python
import numpy as np
data = np.load('data/my_experiment/batch_data.npy', allow_pickle=True)
trial_0 = data[0]

# Access trajectory metrics
velocities = trial_0['A_velocity']  # Speed at each frame
angles = trial_0['A_angle']          # Direction at each frame
```

### 3. reduced_paths.csv
- Occluded trajectories for PsychoPy
- Shows only visible frames (pre-occlusion)
- Ready to import into experiment software

### 4. full_paths.csv
- Complete trajectories (all frames)
- For analysis and validation

---

## Advanced Usage

### Custom Condition Ranges

Create focused designs by specifying exact values:

```json
{
  "name": "critical_range",
  "conditions": {
    "overlap": {"values": [0.95, 1.0, 1.05]},
    "egress": {"values": [-5.0, 0.0, 5.0]},
    "temporal": {"values": [0, 1, 2]}
  }
}
```

### Subset of Block Types

Run specific blocks only:

```json
{
  "name": "michotte_only",
  "block_types": ["michotte"],
  "conditions": {...}
}
```

### Randomization

Control trial order:

```json
"simulation": {
  "seed": 42  // Reproducible randomization
  // Or null for random each time
}
```

### Add Control Trials

After loading the generated design, you can add control trials programmatically:

```python
import pandas as pd

# Load generated design
df = pd.read_excel('experiment_design.xlsx')

# Add control trials (all conditions = 1.0)
controls = pd.DataFrame({
    'condition_group': ['control'] * 10,
    'block_type': ['michotte'] * 10,
    'overlap': [1.0] * 10,
    'egress': [0.0] * 10,
    'temporal': [0] * 10,
    'mass': [1.0] * 10,
    'size': [1.0] * 10
})

df = pd.concat([df, controls], ignore_index=True)
df['run_index'] = range(len(df))

# Save modified design
df.to_excel('experiment_design_with_controls.xlsx', index=False)
```

---

## Visualizing Results

After running experiments:

```bash
# View all trials
python -m physicsTask.scripts.visualize data/my_experiment/batch_data.npy

# View specific trial
python -m physicsTask.scripts.visualize data/my_experiment/batch_data.npy --run-index 10

# Filter by condition
python -m physicsTask.scripts.visualize data/my_experiment/batch_data.npy --filter "egress > 15"

# Show both physics-violating and physics-aligned
python -m physicsTask.scripts.visualize data/my_experiment/batch_data.npy --show-aligned
```

---

## Tips for Experiment Design

### 1. Start Small
Test with a subset first:
```json
"overlap": {"values": [0.9, 1.0, 1.1]}  // 3 levels instead of 6
```

### 2. Use Dry Run
Always test design generation before running:
```bash
python -m physicsTask.scripts.run_from_config my_config.json --dry-run
```

### 3. Balance Factors
- Keep similar numbers of levels per factor
- Example: 3×3 designs work well (overlap × egress)

### 4. Consider Power
- Single-factor: 5-7 levels minimum
- Two-factor: 3×3 = 9 conditions minimum
- Include multiple blocks for generalization

### 5. Pilot Data
Run a small batch first:
```json
"overlap": {"values": [0.9, 1.0, 1.1]},
"block_types": ["michotte"]  // Only one block
```

---

## Troubleshooting

### "Module 'yaml' not found"
Use JSON format (.json) instead of YAML (.yaml)

### Trials Failing
Increase max_retries:
```json
"simulation": {"max_retries": 5}
```

### Uneven Block Distribution
Check that each group includes all desired block_types:
```json
"block_types": ["michotte", "michotte_angle", "two_random"]
```

### Output Directory Issues
Ensure parent directory exists or use absolute path:
```json
"output": {"directory": "C:/full/path/to/output"}
```

---

## Example: Minimal Experiment

For quick testing:

```json
{
  "experiment_name": "quick_test",
  "block_types": ["michotte"],

  "condition_groups": [{
    "name": "egress_test",
    "block_types": ["michotte"],
    "conditions": {
      "overlap": {"values": [1.0]},
      "egress": {"values": [-15.0, 0.0, 15.0]},
      "temporal": {"values": [0]},
      "mass": {"values": [1.0]},
      "size": {"values": [1.0]}
    }
  }],

  "simulation": {"frameN": 120, "max_retries": 3},
  "output": {"directory": "data/quick_test"}
}
```

This generates just **3 trials** for rapid testing!

---

## Summary

✅ **Even block distribution** - All block types get equal trials
✅ **Grouped conditions** - Organize by research questions
✅ **Flexible design** - Single-factor and multi-factor supported
✅ **JSON format** - No external dependencies
✅ **Trajectory metrics** - Velocity and angle data included
✅ **Dry run testing** - Validate design before running

See `example_experiment_config.json` for a complete working example!
