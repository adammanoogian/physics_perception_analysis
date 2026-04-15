# Project TODOs - Physics Dev

**Last Updated:** 2025-12-26

This folder contains active project tracking and critical bug documentation.

---


-see if its possible to verify the linearity of the HQ vs egress error relationship, as its only the top 25% of HQ that are driving the effect









## Mouse Trajectory Analysis

**STATUS:** Pending optimization (2025-12-26)

### Issue
The `08d_mouse_trajectory_by_subcondition.py` script is slow because it parses ~16,000 trials of trajectory data stored as string arrays (e.g., `"[0.001, 0.012, ...]"`).

### Scripts to Review
| Script | Purpose | Status |
|--------|---------|--------|
| `08_analyze_slow_trials.py` | Basic slow trial analysis | Needs testing |
| `08b_slow_trial_velocity_trajectories.py` | Velocity-based trajectories | Needs testing |
| `08c_slow_trial_drift_diffusion.py` | Mouse X-position time-series by HQ | Needs testing |
| `08d_mouse_trajectory_by_subcondition.py` | Main comprehensive script | Slow - needs optimization |
| `08d_mouse_trajectory_pipeline.py` | Pipeline wrapper | Needs testing |
| `08d_slow_trials_scale_correlations.py` | Scale correlations for slow trials | Needs testing |

### Output Structure
```
figures/v5/by_subcondition/{subcondition}/mouse_trajectory/
├── mouse_trajectory_{level}_by_hq.png  (e.g., mouse_trajectory_egress_-15.0_by_hq.png)
└── mouse_trajectory_all_levels.png     (summary across all levels)
```

### To Do
- [ ] Profile `08d_mouse_trajectory_by_subcondition.py` to identify bottlenecks
- [ ] Consider pre-parsing mouse trajectories during data pipeline (not at analysis time)
- [ ] Add progress bar for long-running trajectory parsing
- [ ] Test all 08* scripts with current data
- [ ] Document expected outputs and runtime for each script

---


## Notes

- **CRITICAL:** Always use `data/human_v5/human_data_cleaned.csv` (corrected version)
- **DO NOT USE:** Any files with "design" physics conditions without validation
- **CHECK FIRST:** Run validation protocol before trusting any analysis result
---
