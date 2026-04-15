# Phase 6: HQ→Confidence Full Coverage - Context

**Gathered:** 2026-02-05
**Status:** Ready for planning

<domain>
## Phase Boundary

All 6 conditions have Bayesian GLMM HQ→Confidence analysis with regression panels, mirroring Phase 5's HQ→Error coverage. Script 12.6 already handles 4 conditions; this phase adds the 2 crossover conditions and generates regression panels for all 6.

</domain>

<decisions>
## Implementation Decisions

### Confidence metric
- Use normalized confidence (slider value as-is) — not z-scored or raw
- Model: `confidence ~ HQ_z * Level + (1|participant)` with σ varying by level

### Pattern matching with 12.5
- Match 12.5 patterns exactly: same output structure, same CLI flags, same figure layouts
- Add `--egress-temporal` and `--egress-overlap` flags matching 12.5's crossover support
- `--all` flag processes all 6 conditions (4 original + 2 crossovers)
- Same credibility threshold: 95% posterior probability for "credible" effects
- Same diagnostic suite: trace plots, posterior predictive, sigma-by-level
- Regression panels follow 12.5's format with Bayesian credible intervals

### Crossover level axis
- Same as 12.5: use temporal/overlap as level axis (not egress) since egress is fixed at +/-15 in crossovers

### Claude's Discretion
- Figure subplot arrangement details
- Exact prior specifications (should match 12.5 defaults)
- Any minor code refactoring needed to add crossover support

</decisions>

<specifics>
## Specific Ideas

No specific requirements beyond matching 12.5 patterns — open to standard approaches.

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope.

</deferred>

---

*Phase: 06-hq-confidence-coverage*
*Context gathered: 2026-02-05*
