# Phase 5: HQ→Error Crossover Completion - Context

**Gathered:** 2026-02-04
**Status:** Ready for planning

<domain>
## Phase Boundary

Extend Bayesian GLMM HQ→Error analysis (script 12.5) to cover the two crossover conditions: egress+temporal and egress+overlap. This completes full coverage across all 6 conditions. The analysis approach, model structure, and output format should match existing single-condition analyses.

</domain>

<decisions>
## Implementation Decisions

### Crossover Level Structure
- Crossover conditions only have egress ±15° available (not full egress range)
- Use **second manipulation levels** as the analysis axis:
  - egress+temporal: levels = temporal frames (available values in data)
  - egress+overlap: levels = overlap ratios (available values in data)
- **Pool across egress directions** — do not include egress direction as covariate
- Use whatever level values are available in the data (no need for special coding)

### Regression Panel Format
- **Same layout as single-condition panels**: one subplot per level, HQ on x-axis, error on y-axis
- **Clear labeling**: panel titles should indicate "Egress + Temporal" or "Egress + Overlap" to distinguish from single conditions
- **Bayesian credible intervals**: show 94% HDI from posterior (no frequentist comparison)
- **Participant means** as data points (one point per participant, not trial-level)

### Posterior Probability Thresholds
- **95% threshold** for credible effects: P(β > 0 | data) ≥ 95% or ≤ 5%
- **On-panel annotation**: show "P(β>0) = 0.XX" on each subplot, starred (*) if ≥95%
- **Bayesian-only output**: summary CSVs report posterior mean, 94% HDI, P(β>0) — no frequentist p-values
- **Report all conditions** regardless of significance (generate panels and CSVs even if no credible effects)
- **Full diagnostics**: include trace plots, R-hat, ESS in diagnostics subfolder (same as single conditions)

### Claude's Discretion
- Exact subplot arrangement (grid layout, spacing)
- Color scheme (should follow existing HQ color conventions)
- File naming within established structure
- Model hyperparameters (priors, chains, samples) matching 12.5 defaults

</decisions>

<specifics>
## Specific Ideas

- Output structure should mirror existing: `figures/v5/by_subcondition/{condition}/bayesian_glmm/`
- Follow patterns established in 12.5 for egress_magnitude, temporal, overlap, mass_size
- Crossover conditions complete the "all 6 conditions" coverage mentioned in roadmap

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope

</deferred>

---

*Phase: 05-hq-error-crossover*
*Context gathered: 2026-02-04*
