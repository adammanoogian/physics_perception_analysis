# Cluster Setup Guide

## One-Time Setup

### Step 1: Clone Repository on Cluster
```bash
# SSH into your supercomputer
ssh user@cluster.edu

# Clone the repo (gets all code + CSV data)
git clone https://github.com/YOUR_USERNAME/physics_dev.git
cd physics_dev
```

### Step 2: Transfer the .npy File (not in git)
```bash
# From your LOCAL Windows machine (Git Bash or PowerShell):
scp "C:\Users\aman0087\Documents\Github\physics_dev\data\task_v5\batch_data.npy" \
    user@cluster.edu:~/physics_dev/data/task_v5/

# Or using rsync (more robust for large files):
rsync -avz data/task_v5/batch_data.npy user@cluster.edu:~/physics_dev/data/task_v5/
```

### Step 3: Set Up Python Environment on Cluster

**Option A: Conda (recommended)**
```bash
# On cluster
module load anaconda  # adjust for your cluster

# Create environment from file
conda env create -f environment.yml

# Activate
conda activate physics_dev
```

**Option B: Pip only (if no conda)**
```bash
# On cluster
module load python/3.10  # adjust for your cluster

# Create virtual environment
python -m venv ~/physics_venv
source ~/physics_venv/bin/activate

# Install from requirements
pip install -r requirements.txt
```

**Option C: Check/fix existing environment**
```bash
# Check what's installed
python scripts/setup_environment.py

# Install missing packages
python scripts/setup_environment.py --install
```

### Step 4: Edit SLURM Script
```bash
# Edit the SLURM script for your cluster
nano scripts/cluster/ddm_slurm.sh

# Update these lines:
# - module load commands for your cluster
# - conda activation path
# - project directory path
```

### Step 5: Test Run
```bash
# Quick test (should take ~5 min)
conda activate ddm_env
python scripts/cluster/ddm_runner.py quick --prepare-only

# If that works, submit a job:
sbatch scripts/cluster/ddm_slurm.sh quick
```

---

## Keeping in Sync

### When You Update Code Locally
```bash
# On your Windows machine
git add -A
git commit -m "Update DDM analysis"
git push
```

### On the Cluster
```bash
cd ~/physics_dev
git pull
```

### If You Update the CSV Data
The `human_data_cleaned.csv` is tracked in git, so:
```bash
# Locally: commit and push the new CSV
git add data/human_v5/human_data_cleaned.csv
git commit -m "Update cleaned data"
git push

# On cluster: pull the changes
git pull
```

### If You Update batch_data.npy (rare)
```bash
# Transfer again via scp
scp data/task_v5/batch_data.npy user@cluster.edu:~/physics_dev/data/task_v5/
```

---

## Quick Reference

| Task | Command |
|------|---------|
| Sync code to cluster | `git push` (local) → `git pull` (cluster) |
| Check job status | `squeue -u $USER` |
| View job output | `tail -f ddm_*.out` |
| Cancel job | `scancel <job_id>` |
| Interactive test | `python scripts/cluster/ddm_runner.py quick` |
| Submit job | `sbatch scripts/cluster/ddm_slurm.sh subset` |

---

## Files Required on Cluster

```
physics_dev/
├── scripts/
│   ├── analysis/
│   │   └── 09_pyddm_analysis.py    # Main DDM script
│   └── cluster/
│       ├── ddm_runner.py           # Runner with presets
│       └── ddm_slurm.sh            # SLURM submission
├── data/
│   ├── human_v5/
│   │   └── human_data_cleaned.csv  # From git (117 MB)
│   └── task_v5/
│       └── batch_data.npy          # Via scp (8.5 MB)
└── figures/v5/ddm/                  # Created automatically
```

Total data needed: ~125 MB
