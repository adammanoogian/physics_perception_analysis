# Requirements: HQ Decomposition Pipeline (Milestone v3.1)

**Defined:** 2026-04-07
**Core Value:** Run full Bayesian analysis with theoretically-motivated HQ decompositions, produce multi-variant comparison figures, and create Quarto manuscript.

## v3.1 Requirements

### Pipeline Infrastructure

- [x] **PIPE-01**: Add `--hq-variant` CLI flag to S06_03 (bivariate error-confidence)
- [x] **PIPE-02**: Add `--hq-variant` CLI flag to S06_04 (latent class mixture)
- [x] **PIPE-03**: Add `--hq-variant` CLI flag to S06_05 (combined cross-condition GLMM)
- [x] **PIPE-04**: Add `--hq-variant` CLI flag to S06_06 (mediation analysis)
- [x] **PIPE-05**: Add `--hq-variant` CLI flag to S06_07 (halfeye plots)
- [x] **PIPE-06**: Remove S05 frequentist GLMM from pipeline runner and clean up stale outputs
- [x] **PIPE-07**: Ensure all S06/S07 output paths route to `{variant}/` subdirectories

### Cluster Execution

- [ ] **CLUS-01**: Create cluster scripts for Fork 1 (pdi_caps_composite, spq_total) running full S06 suite
- [ ] **CLUS-02**: Create cluster scripts for Fork 2 (pdi_total, perceptual_composite, spq_disorganized) running full S06 suite
- [ ] **CLUS-03**: Execute Fork 1 on cluster and verify outputs
- [ ] **CLUS-04**: Execute Fork 2 on cluster and verify outputs

### Comparison & Visualization

- [ ] **VIZ-01**: Save v3.0 10-variant sensitivity comparison as formal CSV/figure output
- [ ] **VIZ-02**: Create multi-variant halfeye plots for Fork 1 (pdi_caps vs spq side-by-side)
- [ ] **VIZ-03**: Create multi-variant halfeye plots for Fork 2 (pdi vs perceptual vs spq_disorg)
- [ ] **VIZ-04**: Cross-fork comparison table (effect sizes, credibility across all 5 variants)

### Manuscript & Documentation

- [ ] **DOC-01**: Create Quarto manuscript (.qmd) with curated paper content
- [ ] **DOC-02**: Update docs/04 LaTeX methods/results with full analysis coverage
- [ ] **DOC-03**: Integrate fork comparison figures into manuscript

## Future Requirements

### Release Preparation (from v1.0)

- **RELS-01**: Create concise public-facing README with quick start
- **RELS-02**: Set up public release workflow (clean branch for GitHub/OSF)

## Out of Scope

| Feature | Reason |
|---------|--------|
| Rerunning S01-S04 per variant | Data cleaning/mouse tracking are HQ-independent |
| S05 frequentist GLMM with variants | Being removed from pipeline entirely |
| GPU cluster jobs | CPU numpyro is sufficient for these models |
| PC1/PC2/individual subscale variants | Covered in v3.0 sensitivity; v3.1 uses theoretically-motivated forks only |

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| PIPE-01 | Phase 14 | Complete |
| PIPE-02 | Phase 14 | Complete |
| PIPE-03 | Phase 14 | Complete |
| PIPE-04 | Phase 14 | Complete |
| PIPE-05 | Phase 14 | Complete |
| PIPE-06 | Phase 14 | Complete |
| PIPE-07 | Phase 14 | Complete |
| CLUS-01 | Phase 15 | Pending |
| CLUS-02 | Phase 15 | Pending |
| CLUS-03 | Phase 15 | Pending |
| CLUS-04 | Phase 15 | Pending |
| VIZ-01 | Phase 16 | Pending |
| VIZ-02 | Phase 16 | Pending |
| VIZ-03 | Phase 16 | Pending |
| VIZ-04 | Phase 16 | Pending |
| DOC-01 | Phase 17 | Pending |
| DOC-02 | Phase 17 | Pending |
| DOC-03 | Phase 17 | Pending |

**Coverage:**
- v3.1 requirements: 18 total
- Mapped to phases: 18
- Unmapped: 0

---
*Requirements defined: 2026-04-07*
*Last updated: 2026-04-08 -- Phase 14 requirements complete (PIPE-01 through PIPE-07)*
