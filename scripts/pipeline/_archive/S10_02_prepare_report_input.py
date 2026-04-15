"""
Prepare Claude Report Input
============================

Aggregates all analysis outputs into a structured format for Claude
to generate a comprehensive markdown analysis report.

Author: AM
Date: 2025-01-12
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from pathlib import Path

import pandas as pd


print("=" * 100)
print("PREPARING CLAUDE REPORT INPUT")
print("=" * 100)
print()

# Create output directory in data folder
output_dir = PROJECT_ROOT / "data" / "human_v5" / "analysis_outputs"
output_dir.mkdir(parents=True, exist_ok=True)

# 1. LOAD ALL SUMMARIES

print("Loading analysis summaries...")

# Publication data summary
pub_summary_path = PROJECT_ROOT / "data" / "human_v5" / "publication_data_summary.txt"
if pub_summary_path.exists():
    with open(pub_summary_path) as f:
        pub_summary = f.read()
    print("  Loaded publication data summary")
else:
    pub_summary = "Publication data summary not found"
    print("  Warning: Publication data summary not found")

# Analysis summary
analysis_summary_path = output_dir / "analysis_summary.txt"
if analysis_summary_path.exists():
    with open(analysis_summary_path) as f:
        analysis_summary = f.read()
    print("  Loaded analysis summary")
else:
    analysis_summary = (
        "Analysis summary not found. Please run 06_collate_analysis_summary.py first."
    )
    print("  Warning: Analysis summary not found")

# Key statistics
stats_path = output_dir / "key_statistics.csv"
if stats_path.exists():
    df_stats = pd.read_csv(stats_path)
    try:
        stats_table = df_stats.to_markdown(index=False)
    except ImportError:
        # tabulate not installed, use simple format
        stats_table = df_stats.to_string(index=False)
    print(f"  Loaded key statistics: {len(df_stats)} rows")
else:
    stats_table = "Key statistics not found"
    print("  Warning: Key statistics not found")

# Figure inventory
figure_inv_path = output_dir / "figure_inventory.csv"
if figure_inv_path.exists():
    df_figures = pd.read_csv(figure_inv_path)
    # Select key figures for report
    key_figure_categories = [
        "v5",
        "quality_control",
        "distributions",
        "hallucinatory_quotient",
        "control_trials_analysis",
        "egress_analysis",
    ]
    df_key_figures = df_figures[
        df_figures["category"].isin(key_figure_categories)
    ].copy()
    figures_list = df_key_figures.groupby("category")["filename"].apply(list).to_dict()
    print(
        f"  Loaded figure inventory: {len(df_figures)} total figures, {len(df_key_figures)} key figures"
    )
else:
    figures_list = {}
    print("  Warning: Figure inventory not found")

# Quality control
qc_metrics_path = (
    PROJECT_ROOT
    / "figures"
    / "v5"
    / "quality_control"
    / "participant_quality_metrics.csv"
)
if qc_metrics_path.exists():
    df_qc = pd.read_csv(qc_metrics_path)
    qc_summary = f"""
Quality Control Summary:
- Total participants: {len(df_qc)}
- Mean absolute error: {df_qc["mean_abs_error"].mean():.3f} (SD: {df_qc["mean_abs_error"].std():.3f})
- Flagged by any method: {df_qc["flagged_any"].sum() if "flagged_any" in df_qc.columns else 0}
- Recommended exclusions: {df_qc["recommended_exclude"].sum() if "recommended_exclude" in df_qc.columns else 0}
"""
    print("  Loaded quality control metrics")
else:
    qc_summary = "Quality control metrics not found"
    print("  Warning: Quality control metrics not found")

# Hallucinatory quotient
halluc_path = (
    PROJECT_ROOT
    / "figures"
    / "v5"
    / "hallucinatory_quotient"
    / "hallucinatory_quotient_scores.csv"
)
if halluc_path.exists():
    df_halluc = pd.read_csv(halluc_path)
    halluc_summary = f"""
Hallucinatory Quotient Summary:
- N participants: {len(df_halluc)}
- PC1 Mean: {df_halluc["PC1"].mean():.3f} (SD: {df_halluc["PC1"].std():.3f})
- PC1 Range: [{df_halluc["PC1"].min():.3f}, {df_halluc["PC1"].max():.3f}]
- Clusters: {df_halluc["cluster"].nunique()} identified
"""
    print("  Loaded hallucinatory quotient scores")
else:
    halluc_summary = "Hallucinatory quotient not found"
    print("  Warning: Hallucinatory quotient not found")

print()

# 2. CREATE STRUCTURED PROMPT FOR CLAUDE

print("Creating structured prompt for Claude...")

prompt_sections = []

# Header
prompt_sections.append("=" * 100)
prompt_sections.append("ANALYSIS DATA FOR MARKDOWN REPORT GENERATION")
prompt_sections.append("=" * 100)
prompt_sections.append("")
prompt_sections.append(
    "This file contains all analysis outputs aggregated for report generation."
)
prompt_sections.append(
    "Use this information to create a comprehensive markdown analysis report."
)
prompt_sections.append("")

# Section 1: Publication Data Summary
prompt_sections.append("=" * 100)
prompt_sections.append("1. PUBLICATION DATA SUMMARY")
prompt_sections.append("=" * 100)
prompt_sections.append("")
prompt_sections.append(pub_summary)
prompt_sections.append("")

# Section 2: Quality Control
prompt_sections.append("=" * 100)
prompt_sections.append("2. QUALITY CONTROL RESULTS")
prompt_sections.append("=" * 100)
prompt_sections.append("")
prompt_sections.append(qc_summary)
prompt_sections.append("")

# Section 3: Key Statistics
prompt_sections.append("=" * 100)
prompt_sections.append("3. KEY STATISTICS TABLE")
prompt_sections.append("=" * 100)
prompt_sections.append("")
prompt_sections.append(stats_table)
prompt_sections.append("")

# Section 4: Hallucinatory Quotient
prompt_sections.append("=" * 100)
prompt_sections.append("4. HALLUCINATORY QUOTIENT ANALYSIS")
prompt_sections.append("=" * 100)
prompt_sections.append("")
prompt_sections.append(halluc_summary)
prompt_sections.append("")

# Section 5: Analysis Summary
prompt_sections.append("=" * 100)
prompt_sections.append("5. COMPLETE ANALYSIS SUMMARY")
prompt_sections.append("=" * 100)
prompt_sections.append("")
prompt_sections.append(analysis_summary)
prompt_sections.append("")

# Section 6: Figure Inventory
prompt_sections.append("=" * 100)
prompt_sections.append("6. KEY FIGURES FOR REPORT")
prompt_sections.append("=" * 100)
prompt_sections.append("")
for category, files in figures_list.items():
    prompt_sections.append(f"{category}:")
    for filename in files[:10]:  # Limit to first 10 per category
        prompt_sections.append(f"  - {filename}")
    if len(files) > 10:
        prompt_sections.append(f"  ... and {len(files) - 10} more")
    prompt_sections.append("")

prompt_text = "\n".join(prompt_sections)

print()

# 3. CREATE REPORT TEMPLATE

print("Creating report template...")

template = """# Physics Task V5 Analysis Report

**Date:** {date}
**Analyst:** [Your Name]
**Sample:** N = {n_participants} participants

---

## Executive Summary

[Brief 3-4 sentence summary of the study and key findings]

Key findings:
- [Finding 1]
- [Finding 2]
- [Finding 3]

---

## 1. Methods

### 1.1 Participants

[Sample size after exclusions]
[Exclusion criteria applied]
[Demographics if available]

### 1.2 Task Design

The physics prediction task required participants to predict the outcome of collision events. Manipulations included:
- **Overlap**: Object overlap at collision (natural physics = 1.0)
- **Egress**: Launch angle deviation (natural physics = 0°)
- **Temporal**: Timing manipulation (natural physics = 1.0)
- **Mass/Size**: Object property manipulation

### 1.3 Psychometric Scales

Three scales were administered:
- **PDI (Peters Delusion Inventory)**: [Range and interpretation]
- **SPQ (Schizotypal Personality Questionnaire)**: [Range and interpretation]
- **CAPS (Cardiff Anomalous Perceptions Scale)**: [Range and interpretation]

A composite "Hallucinatory Quotient" was derived via PCA on subscales.

### 1.4 Analysis Pipeline

[Brief description of preprocessing, quality control, and analysis steps]

---

## 2. Results

### 2.1 Sample Characteristics

[Table of demographics and scale scores]

### 2.2 Quality Control

[Number excluded, rationale, final sample]

**Key figures:**
- `figures/v5/quality_control/01_participant_quality_distributions.png`
- `figures/v5/quality_control/02_participant_ranking.png`

### 2.3 Distribution of Scales and Metrics

[Description of scale distributions, normality, outliers]

**Key figures:**
- `figures/v5/distributions/01_scale_distributions.png`
- `figures/v5/distributions/02_behavioral_metric_distributions.png`
- `figures/v5/distributions/03_scale_correlation_matrix.png`

### 2.4 Task Performance

[Overall error rates, confidence, reaction times]
[Performance by condition]

### 2.5 Manipulation Effects

#### 2.5.1 Control Trials
[Directional error patterns in natural physics trials]

**Key figures:**
- `figures/control_trials_analysis/...`

#### 2.5.2 Overlap Manipulation
[Effect on prediction accuracy]

#### 2.5.3 Egress Manipulation
[Trajectory shift effects]

**Key figures:**
- `figures/egress_analysis/...`

#### 2.5.4 Temporal Manipulation
[Timing effects]

#### 2.5.5 Mass/Size Manipulation
[Object property effects]

### 2.6 Individual Differences

#### 2.6.1 Hallucinatory Quotient
[PC1 from subscale PCA]
[Clustering results]

**Key figures:**
- `figures/v5/hallucinatory_quotient/...`

#### 2.6.2 Scale Correlations with Performance
[PDI, SPQ, CAPS relationships with error, confidence, RT]

### 2.7 Mouse Tracking

[Behavioral patterns from mouse trajectories]
[Decision style clusters]

**Key figures:**
- `figures/v5/mouse_metrics/...`

---

## 3. Discussion

### 3.1 Summary of Findings

[Recap key results]

### 3.2 Interpretation

[What do these findings mean?]
[Relationship to prior work]

### 3.3 Limitations

- [Limitation 1]
- [Limitation 2]

### 3.4 Future Directions

- [Direction 1]
- [Direction 2]

---

## 4. Conclusions

[Final concluding paragraph]

---

## Appendices

### Appendix A: Key Statistics

{key_statistics_table}

### Appendix B: Figure Index

See `data/human_v5/analysis_outputs/figure_inventory.csv` for complete list of generated figures.

### Appendix C: Data Files

- **Publication data:** `data/human_v5/publication_data.csv`
- **Data dictionary:** `data/human_v5/publication_data_dictionary.csv`
- **Quality metrics:** `figures/v5/quality_control/participant_quality_metrics.csv`

---

## References

[Add references as needed]
"""

print()

# 4. SAVE OUTPUTS

print("Saving outputs...")

# Save Claude input
input_path = output_dir / "claude_report_input.txt"
with open(input_path, "w", encoding="utf-8") as f:
    f.write(prompt_text)
print(f"  Saved Claude input: {input_path}")

# Save template
template_path = output_dir / "report_template.md"
with open(template_path, "w", encoding="utf-8") as f:
    f.write(template)
print(f"  Saved report template: {template_path}")

# Save instructions for user
instructions = """
====================================================================================================
INSTRUCTIONS FOR GENERATING MARKDOWN REPORT WITH CLAUDE
====================================================================================================

You now have two files prepared for report generation:

1. claude_report_input.txt - Contains all analysis data and summaries
2. report_template.md - Template structure for the report

TO GENERATE THE REPORT:

Method 1: Using Claude Code (Recommended)
------------------------------------------

Open Claude Code and use this prompt:

'''
I need you to generate a comprehensive scientific analysis report in markdown format.

Please read the following files:
1. data/human_v5/analysis_outputs/claude_report_input.txt - Contains all analysis data
2. data/human_v5/analysis_outputs/key_statistics.csv - Summary statistics table
3. data/human_v5/publication_data_summary.txt - Sample overview

Then create a complete markdown report following the structure in:
- data/human_v5/analysis_outputs/report_template.md

The report should:
- Use publication-quality scientific writing
- Include all key findings from the analysis summaries
- Reference appropriate figures from the figure inventory
- Include the statistics table in markdown format
- Be comprehensive but concise (aim for 15-20 pages when rendered)

Save the output to: data/human_v5/analysis_outputs/ANALYSIS_REPORT.md
'''

Method 2: Manual Copy-Paste
----------------------------

1. Open claude_report_input.txt and read through all sections
2. Use the report_template.md as a guide
3. Fill in each section with relevant information from the input file
4. Add appropriate figure references based on figure_inventory.csv
5. Save as data/human_v5/analysis_outputs/ANALYSIS_REPORT.md

AFTER GENERATING THE REPORT:
-----------------------------

1. Review the report for accuracy
2. Add any missing interpretations or context
3. Verify figure references are correct
4. Update the report template if needed for future use

====================================================================================================
"""

instructions_path = output_dir / "REPORT_GENERATION_INSTRUCTIONS.txt"
with open(instructions_path, "w", encoding="utf-8") as f:
    f.write(instructions)
print(f"  Saved instructions: {instructions_path}")

print()
print("=" * 100)
print("CLAUDE REPORT INPUT PREPARATION COMPLETE")
print("=" * 100)
print()
print(f"Output directory: {output_dir}")
print("  - claude_report_input.txt (input data for Claude)")
print("  - report_template.md (report structure template)")
print("  - REPORT_GENERATION_INSTRUCTIONS.txt (how to generate report)")
print()
print("Next step: Use Claude to generate the markdown report")
print("See REPORT_GENERATION_INSTRUCTIONS.txt for detailed instructions")
print()
