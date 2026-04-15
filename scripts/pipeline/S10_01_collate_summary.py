"""Collate analysis summary: scans all output directories for figures and key statistics."""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

import json
from pathlib import Path

import numpy as np
import pandas as pd


# Custom JSON encoder to handle numpy/pandas types
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif pd.isna(obj):
            return None
        return super().default(obj)


log.info("ANALYSIS SUMMARY COLLATION")

# Create output directory in data folder
output_dir = PROJECT_ROOT / "data" / "human_v5" / "analysis_outputs"
output_dir.mkdir(parents=True, exist_ok=True)

# 1. SCAN FIGURE DIRECTORIES

log.info("Scanning figure directories...")

figures_root = PROJECT_ROOT / "figures"
figure_inventory = []

# Recursively find all figure files
for fig_path in figures_root.rglob("*.png"):
    rel_path = fig_path.relative_to(figures_root)
    category = rel_path.parts[0] if len(rel_path.parts) > 1 else "root"

    figure_inventory.append(
        {
            "category": category,
            "subcategory": rel_path.parts[1] if len(rel_path.parts) > 2 else "",
            "filename": fig_path.name,
            "full_path": str(fig_path),
            "relative_path": str(rel_path),
            "size_kb": fig_path.stat().st_size / 1024,
        }
    )

df_figures = pd.DataFrame(figure_inventory)
log.info(f"Found {len(df_figures)} figure files")
log.info(f"Categories: {df_figures['category'].nunique()}")

# 2. COLLECT KEY STATISTICS

log.info("Collecting key statistics...")

key_stats = {}

# Publication data summary
pub_summary_path = PROJECT_ROOT / "data" / "human_v5" / "publication_data_summary.txt"
if pub_summary_path.exists():
    with open(pub_summary_path) as f:
        pub_summary = f.read()
    key_stats["publication_data_summary"] = pub_summary
    log.info("Loaded publication data summary")

# Quality control results
qc_metrics_path = (
    PROJECT_ROOT
    / "data"
    / "human_v5"
    / "analysis_outputs"
    / "participant_quality_metrics.csv"
)
if qc_metrics_path.exists():
    df_qc = pd.read_csv(qc_metrics_path)
    key_stats["qc_total_participants"] = len(df_qc)
    key_stats["qc_flagged_any"] = (
        df_qc["flagged_any"].sum() if "flagged_any" in df_qc.columns else 0
    )
    key_stats["qc_recommended_exclude"] = (
        df_qc["recommended_exclude"].sum()
        if "recommended_exclude" in df_qc.columns
        else 0
    )
    log.info(
        f"Quality control: {key_stats['qc_total_participants']} participants, {key_stats['qc_recommended_exclude']} recommended exclusions"
    )

# Hallucinatory quotient
halluc_path = PROJECT_ROOT / "data" / "hallucinatory_quotient_scores.csv"
if halluc_path.exists():
    df_halluc = pd.read_csv(halluc_path)
    key_stats["halluc_n_participants"] = len(df_halluc)
    key_stats["halluc_pc1_mean"] = df_halluc["HQ_composite"].mean()
    key_stats["halluc_pc1_std"] = df_halluc["HQ_composite"].std()
    log.info(f"Hallucinatory quotient: {len(df_halluc)} participants")

# Mouse metrics
mouse_metrics_path = PROJECT_ROOT / "data" / "task_v5" / "mouse_metrics.csv"
if mouse_metrics_path.exists():
    try:
        df_mouse = pd.read_csv(mouse_metrics_path)
        if len(df_mouse) > 0:
            key_stats["mouse_n_trials"] = len(df_mouse)
            mouse_metric_cols = [
                col
                for col in df_mouse.columns
                if col not in ["participant", "trial_id", "condition_group"]
            ]
            key_stats["mouse_n_metrics"] = len(mouse_metric_cols)
            log.info(
                f"Mouse metrics: {len(df_mouse)} trials, {len(mouse_metric_cols)} metrics"
            )
        else:
            log.info("Mouse metrics: file exists but is empty (expected for v4 data)")
    except pd.errors.EmptyDataError:
        log.info("Mouse metrics: file exists but is empty (expected for v4 data)")


# 3. CREATE STRUCTURED SUMMARY

log.info("Creating structured summary...")

summary_sections = []

# Header
summary_sections.append("=" * 100)
summary_sections.append("ANALYSIS SUMMARY REPORT")
summary_sections.append("=" * 100)
summary_sections.append(
    f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}"
)
summary_sections.append("")

# Sample overview
summary_sections.append("SAMPLE OVERVIEW")
summary_sections.append("-" * 100)
if "qc_total_participants" in key_stats:
    summary_sections.append(
        f"  Total participants analyzed: {key_stats['qc_total_participants']}"
    )
    summary_sections.append(
        f"  Recommended exclusions: {key_stats['qc_recommended_exclude']}"
    )
    summary_sections.append(
        f"  Final sample: {key_stats['qc_total_participants'] - key_stats['qc_recommended_exclude']}"
    )
summary_sections.append("")

# Quality control
summary_sections.append("QUALITY CONTROL")
summary_sections.append("-" * 100)
if "qc_flagged_any" in key_stats:
    summary_sections.append(
        f"  Participants flagged by any method: {key_stats['qc_flagged_any']}"
    )
    summary_sections.append(
        f"  Participants recommended for exclusion: {key_stats['qc_recommended_exclude']}"
    )
summary_sections.append("  Quality control plots:")
qc_dir = PROJECT_ROOT / "figures" / "v5" / "quality_control"
if qc_dir.exists():
    for plot in qc_dir.glob("*.png"):
        summary_sections.append(f"    - {plot.name}")
summary_sections.append("")

# Distribution analyses
summary_sections.append("DISTRIBUTION ANALYSES")
summary_sections.append("-" * 100)
dist_dir = PROJECT_ROOT / "figures" / "v5" / "distributions"
if dist_dir.exists():
    dist_plots = list(dist_dir.glob("*.png"))
    summary_sections.append(f"  Generated {len(dist_plots)} distribution plots:")
    for plot in dist_plots:
        summary_sections.append(f"    - {plot.name}")
summary_sections.append("")

# Hallucinatory quotient
summary_sections.append("HALLUCINATORY QUOTIENT ANALYSIS")
summary_sections.append("-" * 100)
if "halluc_n_participants" in key_stats:
    summary_sections.append(f"  Participants: {key_stats['halluc_n_participants']}")
    summary_sections.append(f"  PC1 Mean: {key_stats['halluc_pc1_mean']:.3f}")
    summary_sections.append(f"  PC1 SD: {key_stats['halluc_pc1_std']:.3f}")
halluc_dir = PROJECT_ROOT / "figures" / "v5" / "hallucinatory_quotient"
if halluc_dir.exists():
    halluc_plots = list(halluc_dir.glob("*.png"))
    summary_sections.append(
        f"  Generated {len(halluc_plots)} hallucinatory quotient plots"
    )
summary_sections.append("")

# Mouse tracking
summary_sections.append("MOUSE TRACKING ANALYSIS")
summary_sections.append("-" * 100)
if "mouse_n_trials" in key_stats:
    summary_sections.append(f"  Trials analyzed: {key_stats['mouse_n_trials']}")
    summary_sections.append(f"  Metrics computed: {key_stats['mouse_n_metrics']}")
mouse_dir = PROJECT_ROOT / "figures" / "v5" / "mouse_metrics"
if mouse_dir.exists():
    mouse_plots = list(mouse_dir.glob("**/*.png"))
    summary_sections.append(f"  Generated {len(mouse_plots)} mouse tracking plots")
summary_sections.append("")

# V5-specific analyses
summary_sections.append("V5-SPECIFIC ANALYSES")
summary_sections.append("-" * 100)

analysis_dirs = [
    ("Control trials", "control_trials_analysis"),
    ("Egress trajectory shift", "egress_analysis"),
    ("Confidence thresholds", "confidence_threshold_analysis"),
]

for name, dir_name in analysis_dirs:
    analysis_dir = PROJECT_ROOT / "figures" / dir_name
    if analysis_dir.exists():
        plots = list(analysis_dir.glob("**/*.png"))
        summary_sections.append(f"  {name}: {len(plots)} plots")

summary_sections.append("")

# Figure inventory summary
summary_sections.append("FIGURE INVENTORY SUMMARY")
summary_sections.append("-" * 100)
summary_sections.append(f"  Total figures generated: {len(df_figures)}")
summary_sections.append(f"  Total size: {df_figures['size_kb'].sum() / 1024:.1f} MB")
summary_sections.append("")
summary_sections.append("  Figures by category:")
category_counts = df_figures["category"].value_counts()
for cat, count in category_counts.items():
    total_size_mb = df_figures[df_figures["category"] == cat]["size_kb"].sum() / 1024
    summary_sections.append(f"    {cat}: {count} figures ({total_size_mb:.1f} MB)")
summary_sections.append("")

# Key output files
summary_sections.append("KEY OUTPUT FILES")
summary_sections.append("-" * 100)

key_files = [
    ("Publication data", "data/human_v5/publication_data.csv"),
    ("Data dictionary", "data/human_v5/publication_data_dictionary.csv"),
    (
        "Quality metrics",
        "data/human_v5/analysis_outputs/participant_quality_metrics.csv",
    ),
    ("Exclusion list", "figures/v5/quality_control/recommended_exclusions.csv"),
    ("Hallucinatory quotient scores", "data/hallucinatory_quotient_scores.csv"),
    ("Mouse metrics", "data/task_v5/mouse_metrics.csv"),
]

for name, rel_path in key_files:
    file_path = PROJECT_ROOT / rel_path
    if file_path.exists():
        size_kb = file_path.stat().st_size / 1024
        summary_sections.append(f"  {name}: {rel_path} ({size_kb:.1f} KB)")
    else:
        summary_sections.append(f"  {name}: NOT FOUND")

summary_sections.append("")
summary_sections.append("=" * 100)

summary_text = "\n".join(summary_sections)

log.info(summary_text)

# 4. CREATE MACHINE-READABLE SUMMARY

log.info("Creating machine-readable summary...")

summary_json = {
    "generated_at": pd.Timestamp.now().isoformat(),
    "sample": {
        "total_participants": key_stats.get("qc_total_participants", None),
        "recommended_exclusions": key_stats.get("qc_recommended_exclude", None),
        "final_n": key_stats.get("qc_total_participants", 0)
        - key_stats.get("qc_recommended_exclude", 0),
    },
    "quality_control": {
        "flagged_any": key_stats.get("qc_flagged_any", None),
        "recommended_exclude": key_stats.get("qc_recommended_exclude", None),
    },
    "hallucinatory_quotient": {
        "n_participants": key_stats.get("halluc_n_participants", None),
        "pc1_mean": key_stats.get("halluc_pc1_mean", None),
        "pc1_std": key_stats.get("halluc_pc1_std", None),
    },
    "mouse_tracking": {
        "n_trials": key_stats.get("mouse_n_trials", None),
        "n_metrics": key_stats.get("mouse_n_metrics", None),
    },
    "figures": {
        "total_count": len(df_figures),
        "total_size_mb": df_figures["size_kb"].sum() / 1024,
        "by_category": category_counts.to_dict(),
    },
}

# 5. CREATE KEY STATISTICS TABLE

log.info("Creating key statistics table...")

# Load publication data for statistics
pub_data_path = PROJECT_ROOT / "data" / "human_v5" / "publication_data.csv"
if pub_data_path.exists():
    df_pub = pd.read_csv(pub_data_path)

    stats_rows = []

    # Sample statistics
    stats_rows.append(
        {
            "category": "Sample",
            "statistic": "N participants",
            "value": df_pub["participant"].nunique(),
            "unit": "count",
        }
    )
    stats_rows.append(
        {
            "category": "Sample",
            "statistic": "N trials",
            "value": len(df_pub),
            "unit": "count",
        }
    )

    # Performance statistics
    stats_rows.append(
        {
            "category": "Performance",
            "statistic": "Mean absolute error",
            "value": df_pub["abs_error_from_physics"].mean(),
            "unit": "normalized units",
        }
    )
    stats_rows.append(
        {
            "category": "Performance",
            "statistic": "Mean confidence",
            "value": df_pub["slider.response"].mean(),
            "unit": "0-100 scale",
        }
    )

    # Scale statistics
    for scale in ["total_pdi_score", "total_spq_score", "total_caps_score"]:
        if scale in df_pub.columns:
            scale_name = scale.replace("total_", "").replace("_score", "").upper()
            mean_val = df_pub.groupby("participant")[scale].first().mean()
            std_val = df_pub.groupby("participant")[scale].first().std()

            stats_rows.append(
                {
                    "category": "Scales",
                    "statistic": f"{scale_name} mean",
                    "value": mean_val,
                    "unit": "score",
                }
            )
            stats_rows.append(
                {
                    "category": "Scales",
                    "statistic": f"{scale_name} SD",
                    "value": std_val,
                    "unit": "score",
                }
            )

    df_stats = pd.DataFrame(stats_rows)
else:
    df_stats = pd.DataFrame()
    log.info("Warning: Publication data not found, skipping statistics table")


# 6. SAVE OUTPUTS

log.info("Saving outputs...")

# Save text summary
summary_txt_path = output_dir / "analysis_summary.txt"
with open(summary_txt_path, "w") as f:
    f.write(summary_text)
log.info("Saved text summary: %s", summary_txt_path)

# Save JSON summary
summary_json_path = output_dir / "analysis_summary.json"
with open(summary_json_path, "w") as f:
    json.dump(summary_json, f, indent=2, cls=NumpyEncoder)
log.info("Saved JSON summary: %s", summary_json_path)

# Save figure inventory
figure_inv_path = output_dir / "figure_inventory.csv"
df_figures.to_csv(figure_inv_path, index=False)
log.info("Saved figure inventory: %s", figure_inv_path)

# Save key statistics
if len(df_stats) > 0:
    stats_path = output_dir / "key_statistics.csv"
    df_stats.to_csv(stats_path, index=False)
    log.info("Saved key statistics: %s", stats_path)

log.info("ANALYSIS SUMMARY COLLATION COMPLETE")
log.info("Output directory: %s", output_dir)
log.info("- analysis_summary.txt (human-readable)")
log.info("- analysis_summary.json (machine-readable)")
log.info("- figure_inventory.csv (all figures)")
log.info("- key_statistics.csv (summary statistics)")
