# Stats Quick Reference for Custom Report

## Available Statistical Macros

### Sample Characteristics
```
%%STAT:Nparticipants%%          → 29
%%STAT:Ntrials%%                → 2335
```

### Scale Descriptives
```
%%STAT:PDImean%%                → 3.68
%%STAT:PDISD%%                  → 3.14

%%STAT:SPQmean%%                → 57.96
%%STAT:SPQSD%%                  → 22.70

%%STAT:CAPSmean%%               → 3.96
%%STAT:CAPSSD%%                 → 5.02
```

### Performance Descriptives
```
%%STAT:Meanabsoluteerror%%      → 0.218
%%STAT:Meanconfidence%%         → 4.113
```

---

## HQ Group Comparisons (t-tests)

**Pattern:** `%%STAT:HQ{condition}{metric}{statistic}%%`

### Conditions Available
- `egress` - Egress angle manipulation
- `overlap` - Object overlap manipulation
- `temporal` - Temporal delay manipulation
- `baseline` - Natural physics control trials

### Metrics Available
- `DirectionalError` - Signed error (physics-aligned vs violating)
- `AbsoluteError` - Unsigned distance error
- `Confidence` - Self-reported confidence (0-100)
- `ReactionTime` - Response time in seconds

### Statistics Available
- `HighMean` - Mean for High HQ group
- `LowMean` - Mean for Low HQ group
- `HighN` - Sample size High HQ
- `LowN` - Sample size Low HQ
- `T` - t-statistic
- `P` - p-value (formatted: "< .001", "= 0.234")
- `D` - Cohen's d effect size
- `Sig` - Significance marker (*** ** * ns)

### Examples

**Confidence differences:**
```latex
High HQ ($M$ = %%STAT:HQegressConfidenceHighMean%%)
vs. Low HQ ($M$ = %%STAT:HQegressConfidenceLowMean%%),
$t$ = %%STAT:HQegressConfidenceT%%,
$p$ %%STAT:HQegressConfidenceP%%,
$d$ = %%STAT:HQegressConfidenceD%%
```

**Accuracy differences:**
```latex
$t$ = %%STAT:HQoverlapDirectionalErrorT%%,
$p$ %%STAT:HQoverlapDirectionalErrorP%%,
$d$ = %%STAT:HQoverlapDirectionalErrorD%%
```

**Reaction time:**
```latex
High HQ: $M$ = %%STAT:HQtemporalReactionTimeHighMean%% s
Low HQ: $M$ = %%STAT:HQtemporalReactionTimeLowMean%% s
$t$ = %%STAT:HQtemporalReactionTimeT%%
```

---

## ANOVA Results (Egress Manipulation)

**Pattern:** `%%STAT:egress{metric}ANOVA{statistic}%%`

### Metrics
- `DirectionalError`
- `AbsoluteError`
- `Confidence`
- `ReactionTime`

### Statistics
- `F` - F-statistic
- `DFbetween` - Between-groups df
- `DFwithin` - Within-groups df
- `P` - p-value
- `EtaSq` - Eta-squared effect size
- `Sig` - Significance marker

### Example

```latex
$F$(%%STAT:egressDirectionalErrorANOVADFbetween%%,
    %%STAT:egressDirectionalErrorANOVADFwithin%%) =
    %%STAT:egressDirectionalErrorANOVAF%%,
$p$ %%STAT:egressDirectionalErrorANOVAP%%,
$\eta^2$ = %%STAT:egressDirectionalErrorANOVAEtaSq%%
```

---

## Pairwise Level Comparisons (Post-Hoc Tests)

These tests determine **which specific subcondition levels differ from each other** following a significant ANOVA level effect.

**Pattern:** Available in `figures/v5/by_subcondition/pairwise_comparisons.csv`

### Interpretation Guide

**On Figures:**
- **Gray brackets** spanning between x-axis positions show significant pairwise comparisons
- Brackets are drawn from level A to level B when they differ significantly
- Up to 5 most significant comparisons shown per plot

**Test Details:**
- Test type: Paired t-test (same participants across levels)
- Correction: FDR-Benjamini-Hochberg (controls false discovery rate)
- Effect size: Cohen's d for paired data

### Example Interpretation

```
Overlap error_zscore: 0.75 vs 1.25
  t = -2.87, p_corrected = 0.020*, d = -0.56

Interpretation: Participants showed significantly more negative (toward physics-
aligned) z-scored error at overlap=0.75 compared to overlap=1.25. The medium
effect size (d = 0.56) indicates a meaningful difference in prediction bias
between low and high overlap conditions.
```

### CSV Structure

| Column | Description |
|--------|-------------|
| `level1`, `level2` | The two levels being compared |
| `comparison` | Human-readable string |
| `mean1`, `mean2` | Mean values at each level |
| `mean_diff` | Difference (level1 - level2) |
| `n_pairs` | Number of participants with data at both levels |
| `t` | Paired t-statistic |
| `p_raw` | Uncorrected p-value |
| `p_corrected` | FDR-corrected p-value |
| `cohens_d` | Standardized effect size |
| `sig_marker` | *, **, ***, or ns |
| `significant` | Boolean |
| `subcondition` | Which subcondition |
| `metric` | Which outcome variable |

---

## Available Figures

### By Subcondition Plots
Located in: `figures/v5/by_subcondition/`

**For each condition (egress, overlap, temporal, mass, size):**

Directional error by scale:
```
%%FIG:egress_directional_error_caps%%
%%FIG:egress_directional_error_pdi%%
%%FIG:egress_directional_error_spq%%
%%FIG:egress_directional_error_cluster%%
%%FIG:egress_directional_error_hq%%
```

Confidence by scale:
```
%%FIG:egress_confidence_caps%%
%%FIG:egress_confidence_pdi%%
%%FIG:egress_confidence_spq%%
%%FIG:egress_confidence_cluster%%
%%FIG:egress_confidence_hq%%
```

Reaction time by scale:
```
%%FIG:egress_reaction_time_hq%%
%%FIG:overlap_reaction_time_hq%%
%%FIG:temporal_reaction_time_hq%%
```

### Error Correlations
Located in: `figures/v5/error_correlations/`

```
%%FIG:error_rt_confidence_panel%%               # 4-panel correlation plot
%%FIG:absolute_error_vs_confidence%%
%%FIG:absolute_error_vs_rt%%
%%FIG:directional_error_vs_confidence%%
%%FIG:directional_error_vs_rt%%
```

### HQ Clustering
Located in: `figures/v5/hallucinatory_quotient/`

```
%%FIG:optimal_clusters%%                # Silhouette analysis
%%FIG:cluster_radar_plot%%              # 12-subscale radar
%%FIG:cluster_comparison_bars%%         # Subscale comparisons
%%FIG:pca_analysis%%                    # PCA visualization
```

### Mouse Trajectory Analysis
Located in: `figures/v5/mouse_metrics/`

```
%%FIG:directional_bias_by_egress%%
%%FIG:static_by_pdi%%
%%FIG:static_by_spq%%
%%FIG:static_by_caps%%
```

### Distributions
Located in: `figures/v5/distributions/`

```
%%FIG:scale_distributions%%             # PDI, SPQ, CAPS distributions
%%FIG:behavioral_metric_distributions%%
%%FIG:scale_correlation_matrix%%
```

---

## Quick Lookup: Most Common Patterns

### The Metacognitive Dissociation Story

**High confidence in High HQ:**
```latex
%%STAT:HQegressConfidenceHighMean%% vs %%STAT:HQegressConfidenceLowMean%%
$t$ = %%STAT:HQegressConfidenceT%%, $p$ %%STAT:HQegressConfidenceP%%
$d$ = %%STAT:HQegressConfidenceD%%
```

**No accuracy difference:**
```latex
Directional error: $t$ = %%STAT:HQegressDirectionalErrorT%%,
$p$ %%STAT:HQegressDirectionalErrorP%%, $d$ = %%STAT:HQegressDirectionalErrorD%%

Absolute error: $t$ = %%STAT:HQegressAbsoluteErrorT%%,
$p$ %%STAT:HQegressAbsoluteErrorP%%, $d$ = %%STAT:HQegressAbsoluteErrorD%%
```

**Faster responses:**
```latex
%%STAT:HQegressReactionTimeHighMean%% vs %%STAT:HQegressReactionTimeLowMean%%
$t$ = %%STAT:HQegressReactionTimeT%%, $p$ %%STAT:HQegressReactionTimeP%%
```

### Egress Effects

```latex
$F$(%%STAT:egressDirectionalErrorANOVADFbetween%%,
    %%STAT:egressDirectionalErrorANOVADFwithin%%) =
    %%STAT:egressDirectionalErrorANOVAF%%,
$p$ %%STAT:egressDirectionalErrorANOVAP%%
```

---

## How to Use

1. **Write your interpretation in [YOUR INTERPRETATION] sections**
2. **Copy-paste stat patterns from above where you need them**
3. **When ready, run the filler:**
   ```bash
   python scripts/reporting/fill_template_report.py \
       YOUR_CUSTOM_REPORT.tex --output YOUR_CUSTOM_REPORT_filled.tex
   ```
4. **Compile the filled version**

---

## Tips

- Start with the high-level story, then add statistical details
- Use bullet lists for multiple comparisons (easier to read)
- Always include effect sizes (Cohen's d) alongside p-values
- Reference figures right after describing results
- Keep interpretation separate from statistical reporting
