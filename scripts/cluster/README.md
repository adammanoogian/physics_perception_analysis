# DDM Cluster Running Guide

## Quick Start

### Local Test (before cluster)
```bash
# Quick test - 2 models, ~5-10 min
python scripts/cluster/ddm_runner.py quick

# Subset test - 4 models, ~20-40 min
python scripts/cluster/ddm_runner.py subset
```

### Cluster Submission (SLURM)
```bash
# Submit job
sbatch scripts/cluster/ddm_slurm.sh subset

# Check job status
squeue -u $USER

# View output
tail -f ddm_*.out
```

---

## Requirements

### 1. Python Environment
- Python 3.8+
- PyDDM 0.9.0+ (`pip install pyddm`)
- pandas, numpy, matplotlib, scipy

### 2. Data Files (must be in place)
```
data/human_v5/human_data_cleaned.csv  # Main data
data/task_v5/batch_data.npy           # Trial timing info
```

### 3. Cluster Setup
Edit `ddm_slurm.sh` to:
1. Load appropriate modules
2. Activate conda environment
3. Set correct project path

---

## Presets

| Preset | Models | Est. Time | CPUs |
|--------|--------|-----------|------|
| `quick` | null, null_hq | 5-10 min | 1 |
| `subset` | null, null_hq, 2phase, 2phase_hq | 20-40 min | 1 |
| `standard` | All 2-phase models (6) | 1-2 hours | 4 |
| `extended` | 4 models × 3 conditions | 2-4 hours | 4 |
| `full` | All models × all conditions | 4-8 hours | 8 |

```bash
# List all presets
python scripts/cluster/ddm_runner.py list
```

---

## Model Comparison Questions

The DDM analysis answers:

1. **Does HQ affect drift at all?**
   - Compare: `null` vs `null_hq`
   - If null_hq wins by ΔBIC > 6: HQ affects drift

2. **Does HQ affect drift given phase structure?**
   - Compare: `2phase` vs `2phase_hq`

3. **Does phase structure add value?**
   - Compare: `null_hq` vs `2phase_hq`
   - If 2phase_hq wins: Phase transitions matter for HQ effect

4. **Does speed affect drift?**
   - Compare: `2phase` vs `2phase_speed`

---

## Output Files

After running:
```
data/human_v5/ddm_outputs/
├── ddm_prepared_data_v2.csv    # Prepared trial data
├── model_comparison.csv         # BIC/AIC comparison
└── ddm_results_summary.csv      # Full parameter estimates

figures/v5/ddm/
├── model_comparison_bic.png     # BIC bar plot
├── parameter_forest.png         # Parameter values
└── hq_drift_regression.png      # HQ effect visualization
```

---

## Troubleshooting

### Job fails immediately
- Check module loads in `ddm_slurm.sh`
- Verify conda environment activation
- Check project path is correct

### Model doesn't converge
- Check for NaN in data
- Try different starting parameters
- Increase `--n-cpus` for parallel fitting

### Out of memory
- Reduce subset of participants first
- Use `--prepare-only` to just prepare data
- Request more memory: `#SBATCH --mem=32G`

---

## Custom Run Example

```bash
# Run specific models on specific conditions
python scripts/cluster/ddm_runner.py custom \
    --subconditions egress \
    --models null,null_hq,2phase_hq \
    --n-cpus 4
```
