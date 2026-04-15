"""
Data Cleaning and Quality Control Pipeline
===========================================

Comprehensive data cleaning with automated quality control reporting.

Key Functions:
--------------
- clean_human_data(): Main cleaning pipeline
- generate_qc_report(): Generate HTML QC report
- detect_outliers(): Z-score based outlier detection
- exclude_participants(): Apply participant-level exclusions
- exclude_trials(): Apply trial-level exclusions

Author: AM
Last Updated: 2025-01-25
"""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt

from analysis_config import AnalysisConfig


def detect_outliers(
    df: pd.DataFrame, column: str, threshold: float = 3.0, method: str = "zscore"
) -> pd.Series:
    """
    Detect outliers in a column using z-score or IQR method.

    Args:
        df: DataFrame containing data
        column: Column name to check for outliers
        threshold: Z-score threshold (default: 3.0) or IQR multiplier
        method: 'zscore' or 'iqr'

    Returns
    -------
        Boolean Series where True = outlier
    """
    if column not in df.columns:
        return pd.Series(False, index=df.index)

    values = df[column].dropna()

    if method == "zscore":
        z_scores = np.abs((values - values.mean()) / values.std())
        outliers = z_scores > threshold
    elif method == "iqr":
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - threshold * iqr
        upper = q3 + threshold * iqr
        outliers = (values < lower) | (values > upper)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Map back to original dataframe index
    result = pd.Series(False, index=df.index)
    result.loc[outliers.index[outliers]] = True

    return result


def remove_outliers_by_column(
    df: pd.DataFrame, column: str, threshold: float = 3.0, method: str = "zscore"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove outliers from dataframe and return both cleaned data and excluded trials.

    Args:
        df: DataFrame containing data
        column: Column to check for outliers
        threshold: Outlier detection threshold
        method: 'zscore' or 'iqr'

    Returns
    -------
        Tuple of (cleaned_df, excluded_trials_df)
    """
    outlier_mask = detect_outliers(df, column, threshold, method)
    excluded = df[outlier_mask].copy()
    excluded["exclusion_reason"] = f"Outlier in {column}"

    cleaned = df[~outlier_mask].copy()

    return cleaned, excluded


def remove_outliers_per_subcondition(
    df: pd.DataFrame,
    column: str,
    subconditions: list[str],
    threshold: float = 2.5,
    method: str = "zscore",
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Remove outliers separately within each subcondition to account for different distributions.

    This is especially important for metrics like error_from_physics where different
    subconditions (overlap, egress, temporal, mass, size) may have different distributions.

    Args:
        df: DataFrame containing data
        column: Column to check for outliers
        subconditions: List of subcondition column names (e.g., ['overlap', 'egress', 'temporal', 'mass', 'size'])
        threshold: Outlier detection threshold (z-score or IQR multiplier)
        method: 'zscore' or 'iqr'

    Returns
    -------
        Tuple of (cleaned_df, excluded_trials_df, exclusion_stats_dict)
    """
    if column not in df.columns:
        return df, pd.DataFrame(), {}

    # Track which indices to exclude (use set to avoid duplicates)
    outlier_indices = set()
    all_excluded = []
    exclusion_stats = {}

    # For each subcondition, detect outliers separately
    for subcond in subconditions:
        if subcond not in df.columns:
            continue

        # Get trials for this subcondition (where subcond column is not NaN)
        subcond_mask = df[subcond].notna()
        df_subcond = df[subcond_mask].copy()

        if len(df_subcond) == 0:
            continue

        # Detect outliers within this subcondition
        outlier_mask = detect_outliers(df_subcond, column, threshold, method)

        # Track excluded trial indices
        excluded_indices = df_subcond[outlier_mask].index
        outlier_indices.update(excluded_indices)

        # Track excluded trials for reporting
        excluded = df_subcond[outlier_mask].copy()
        excluded["exclusion_reason"] = f"Outlier in {column} (subcondition: {subcond})"
        excluded["exclusion_subcondition"] = subcond
        all_excluded.append(excluded)

        # Record statistics
        exclusion_stats[subcond] = {
            "total_trials": len(df_subcond),
            "outliers_removed": len(excluded),
            "percent_removed": 100 * len(excluded) / len(df_subcond)
            if len(df_subcond) > 0
            else 0,
        }

    # Create cleaned dataframe by removing outlier indices
    cleaned_df = df[~df.index.isin(outlier_indices)].copy()

    # Combine excluded trials for reporting
    if all_excluded:
        excluded_df = pd.concat(all_excluded, ignore_index=True)
    else:
        excluded_df = pd.DataFrame()

    return cleaned_df, excluded_df, exclusion_stats


def exclude_trials_by_rt(
    df: pd.DataFrame, rt_column: str, min_rt: float = 0.1, max_rt: float = 10.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Exclude trials based on reaction time bounds.

    Args:
        df: DataFrame containing data
        rt_column: Column name for RT
        min_rt: Minimum acceptable RT (seconds)
        max_rt: Maximum acceptable RT (seconds)

    Returns
    -------
        Tuple of (cleaned_df, excluded_trials_df)
    """
    if rt_column not in df.columns:
        return df, pd.DataFrame()

    valid_rt = (df[rt_column] >= min_rt) & (df[rt_column] <= max_rt)
    excluded = df[~valid_rt].copy()
    excluded["exclusion_reason"] = f"RT out of bounds [{min_rt}, {max_rt}]"

    cleaned = df[valid_rt].copy()

    return cleaned, excluded


def get_participant_trial_counts(
    df: pd.DataFrame, participant_col: str = "participant"
) -> pd.DataFrame:
    """
    Get trial count statistics per participant.

    Args:
        df: DataFrame containing data
        participant_col: Column name for participant ID

    Returns
    -------
        DataFrame with participant statistics
    """
    stats = (
        df.groupby(participant_col)
        .agg(
            {
                participant_col: "count"  # Total trials
            }
        )
        .rename(columns={participant_col: "n_trials"})
    )

    return stats.reset_index()


def exclude_participants_by_trial_count(
    df: pd.DataFrame, min_trials: int = 20, participant_col: str = "participant"
) -> tuple[pd.DataFrame, list[str]]:
    """
    Exclude participants with insufficient trial counts.

    Args:
        df: DataFrame containing data
        min_trials: Minimum number of trials required
        participant_col: Column name for participant ID

    Returns
    -------
        Tuple of (cleaned_df, excluded_participant_ids)
    """
    trial_counts = df.groupby(participant_col).size()
    valid_participants = trial_counts[trial_counts >= min_trials].index
    excluded_participants = trial_counts[trial_counts < min_trials].index.tolist()

    cleaned = df[df[participant_col].isin(valid_participants)].copy()

    return cleaned, excluded_participants


def exclude_participants_by_accuracy(
    df: pd.DataFrame,
    accuracy_metric: str,
    min_accuracy: float,
    participant_col: str = "participant",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Exclude participants with low accuracy (chance-level performance).

    Args:
        df: DataFrame containing data
        accuracy_metric: Column name for accuracy metric
        min_accuracy: Minimum mean accuracy threshold
        participant_col: Column name for participant ID

    Returns
    -------
        Tuple of (cleaned_df, excluded_participant_ids)
    """
    if accuracy_metric not in df.columns:
        return df, []

    participant_accuracy = df.groupby(participant_col)[accuracy_metric].mean()
    valid_participants = participant_accuracy[
        participant_accuracy >= min_accuracy
    ].index
    excluded_participants = participant_accuracy[
        participant_accuracy < min_accuracy
    ].index.tolist()

    cleaned = df[df[participant_col].isin(valid_participants)].copy()

    return cleaned, excluded_participants


def clean_human_data(
    df: pd.DataFrame, config: AnalysisConfig = None
) -> tuple[pd.DataFrame, dict]:
    """
    Comprehensive data cleaning pipeline.

    Args:
        df: Raw human behavioral data
        config: AnalysisConfig instance (uses default if None)

    Returns
    -------
        Tuple of (cleaned_df, cleaning_report_dict)
    """
    if config is None:
        config = AnalysisConfig()

    # Initialize cleaning report
    report = {
        "n_trials_initial": len(df),
        "n_participants_initial": df[config.PARTICIPANT_VAR].nunique(),
        "excluded_trials": [],
        "excluded_participants": {},
        "n_trials_final": 0,
        "n_participants_final": 0,
        "exclusion_summary": {},
    }

    print("=" * 80)
    print("DATA CLEANING PIPELINE")
    print("=" * 80)
    print(
        f"\nInitial data: {report['n_trials_initial']} trials from {report['n_participants_initial']} participants"
    )

    # Stage 1: Remove outliers
    print("\n--- Stage 1: Outlier removal ---")
    df_cleaned = df.copy()
    all_excluded_trials = []

    for metric in config.OUTLIER_METRICS:
        if metric in df_cleaned.columns:
            n_before = len(df_cleaned)

            # Determine appropriate threshold based on metric type
            is_error_metric = "error" in metric.lower()
            is_rt_metric = "rt" in metric.lower() or "reaction_time" in metric.lower()

            if is_error_metric and hasattr(config, "ERROR_OUTLIER_THRESHOLD"):
                threshold = config.ERROR_OUTLIER_THRESHOLD
            elif is_rt_metric and hasattr(config, "RT_OUTLIER_THRESHOLD"):
                threshold = config.RT_OUTLIER_THRESHOLD
            else:
                threshold = config.OUTLIER_THRESHOLD

            # Use per-subcondition outlier removal for error_from_physics if enabled
            if (
                metric == "error_from_physics"
                and hasattr(config, "OUTLIER_PER_SUBCONDITION")
                and config.OUTLIER_PER_SUBCONDITION
            ):
                df_cleaned, excluded, subcond_stats = remove_outliers_per_subcondition(
                    df_cleaned, metric, config.SUBCONDITIONS, threshold, method="zscore"
                )

                n_excluded = n_before - len(df_cleaned)
                all_excluded_trials.append(excluded)

                print(f"  {metric} (per-subcondition, z={threshold}):")
                for subcond, stats in subcond_stats.items():
                    print(
                        f"    {subcond}: removed {stats['outliers_removed']} of {stats['total_trials']} trials ({stats['percent_removed']:.1f}%)"
                    )
                print(
                    f"    Total removed: {n_excluded} outliers ({100 * n_excluded / n_before:.1f}%)"
                )

                report["exclusion_summary"][f"outlier_{metric}"] = n_excluded
                report["exclusion_summary"][f"outlier_{metric}_by_subcondition"] = (
                    subcond_stats
                )

            else:
                # Standard outlier removal for other metrics
                df_cleaned, excluded = remove_outliers_by_column(
                    df_cleaned, metric, threshold, method="zscore"
                )
                n_excluded = n_before - len(df_cleaned)
                all_excluded_trials.append(excluded)

                print(
                    f"  {metric} (z={threshold}): removed {n_excluded} outliers ({100 * n_excluded / n_before:.1f}%)"
                )
                report["exclusion_summary"][f"outlier_{metric}"] = n_excluded

    if all_excluded_trials:
        report["excluded_trials"] = pd.concat(all_excluded_trials, ignore_index=True)

    # Stage 2: RT-based exclusions
    print("\n--- Stage 2: RT-based exclusions ---")
    if config.RT_COLUMN in df_cleaned.columns:
        n_before = len(df_cleaned)
        df_cleaned, excluded_rt = exclude_trials_by_rt(
            df_cleaned,
            config.RT_COLUMN,
            config.RT_MIN_THRESHOLD,
            config.RT_MAX_THRESHOLD,
        )
        n_excluded = n_before - len(df_cleaned)
        print(
            f"  RT bounds [{config.RT_MIN_THRESHOLD}, {config.RT_MAX_THRESHOLD}]: removed {n_excluded} trials ({100 * n_excluded / n_before:.1f}%)"
        )
        report["exclusion_summary"]["rt_bounds"] = n_excluded

        if not excluded_rt.empty:
            all_excluded_trials.append(excluded_rt)
            report["excluded_trials"] = pd.concat(
                all_excluded_trials, ignore_index=True
            )

    # Stage 3: Participant-level exclusions
    print("\n--- Stage 3: Participant-level exclusions ---")

    # 3a: Trial count
    n_participants_before = df_cleaned[config.PARTICIPANT_VAR].nunique()
    df_cleaned, excluded_ppts_count = exclude_participants_by_trial_count(
        df_cleaned, config.MIN_TRIALS_PER_PARTICIPANT, config.PARTICIPANT_VAR
    )
    n_excluded = n_participants_before - df_cleaned[config.PARTICIPANT_VAR].nunique()
    print(
        f"  Min trials ({config.MIN_TRIALS_PER_PARTICIPANT}): removed {n_excluded} participants"
    )
    report["excluded_participants"]["trial_count"] = excluded_ppts_count
    report["exclusion_summary"]["participants_low_trial_count"] = n_excluded

    # 3b: Accuracy (optional)
    if config.MIN_ACCURACY is not None:
        n_participants_before = df_cleaned[config.PARTICIPANT_VAR].nunique()
        df_cleaned, excluded_ppts_acc = exclude_participants_by_accuracy(
            df_cleaned,
            config.ACCURACY_METRIC,
            config.MIN_ACCURACY,
            config.PARTICIPANT_VAR,
        )
        n_excluded = (
            n_participants_before - df_cleaned[config.PARTICIPANT_VAR].nunique()
        )
        print(
            f"  Min accuracy ({config.MIN_ACCURACY:.2f}): removed {n_excluded} participants"
        )
        report["excluded_participants"]["low_accuracy"] = excluded_ppts_acc
        report["exclusion_summary"]["participants_low_accuracy"] = n_excluded

    # Final statistics
    report["n_trials_final"] = len(df_cleaned)
    report["n_participants_final"] = df_cleaned[config.PARTICIPANT_VAR].nunique()

    print("\n" + "=" * 80)
    print(
        f"Final data: {report['n_trials_final']} trials from {report['n_participants_final']} participants"
    )
    print(
        f"Total excluded: {report['n_trials_initial'] - report['n_trials_final']} trials ({100 * (report['n_trials_initial'] - report['n_trials_final']) / report['n_trials_initial']:.1f}%)"
    )
    print("=" * 80)

    return df_cleaned, report


def generate_qc_report(
    df_original: pd.DataFrame,
    df_cleaned: pd.DataFrame,
    cleaning_report: dict,
    output_path: Path,
    config: AnalysisConfig = None,
):
    """
    Generate HTML quality control report.

    Args:
        df_original: Original (uncleaned) dataframe
        df_cleaned: Cleaned dataframe
        cleaning_report: Dictionary from clean_human_data()
        output_path: Path to save HTML report
        config: AnalysisConfig instance
    """
    if config is None:
        config = AnalysisConfig()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Generate plots for report
    plot_dir = output_path.parent / "qc_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    print("\n--- Generating QC Report ---")

    # Get current timestamp
    report_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Build HTML report
    html_parts = []

    # Header
    html_parts.append(f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Data Quality Control Report</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 20px;
                background-color: #f5f5f5;
            }}
            h1 {{
                color: #333;
                border-bottom: 3px solid #4CAF50;
            }}
            h2 {{
                color: #555;
                border-bottom: 2px solid #ddd;
                margin-top: 30px;
            }}
            h3 {{
                color: #666;
            }}
            table {{
                border-collapse: collapse;
                width: 100%;
                background-color: white;
                margin: 20px 0;
            }}
            th, td {{
                border: 1px solid #ddd;
                padding: 12px;
                text-align: left;
            }}
            th {{
                background-color: #4CAF50;
                color: white;
            }}
            tr:nth-child(even) {{
                background-color: #f2f2f2;
            }}
            .summary-box {{
                background-color: white;
                padding: 20px;
                margin: 20px 0;
                border-radius: 5px;
                box-shadow: 0 2px 5px rgba(0,0,0,0.1);
            }}
            .metric {{
                font-size: 24px;
                font-weight: bold;
                color: #4CAF50;
            }}
            .warning {{
                color: #ff9800;
            }}
            .error {{
                color: #f44336;
            }}
            img {{
                max-width: 100%;
                height: auto;
                margin: 20px 0;
            }}
        </style>
    </head>
    <body>
        <h1>Data Quality Control Report</h1>
        <p><strong>Generated:</strong> {report_timestamp}</p>
        <p><strong>Dataset:</strong> {config.DATA_FILE.name}</p>
    """)

    # Summary statistics
    html_parts.append(
        """
        <h2>1. Summary Statistics</h2>
        <div class="summary-box">
            <h3>Data Overview</h3>
            <table>
                <tr>
                    <th>Metric</th>
                    <th>Initial</th>
                    <th>Final</th>
                    <th>Excluded</th>
                    <th>% Retained</th>
                </tr>
                <tr>
                    <td><strong>Trials</strong></td>
                    <td class="metric">{}</td>
                    <td class="metric">{}</td>
                    <td class="warning">{}</td>
                    <td>{:.1f}%</td>
                </tr>
                <tr>
                    <td><strong>Participants</strong></td>
                    <td class="metric">{}</td>
                    <td class="metric">{}</td>
                    <td class="warning">{}</td>
                    <td>{:.1f}%</td>
                </tr>
            </table>
        </div>
    """.format(
            cleaning_report["n_trials_initial"],
            cleaning_report["n_trials_final"],
            cleaning_report["n_trials_initial"] - cleaning_report["n_trials_final"],
            100
            * cleaning_report["n_trials_final"]
            / cleaning_report["n_trials_initial"],
            cleaning_report["n_participants_initial"],
            cleaning_report["n_participants_final"],
            cleaning_report["n_participants_initial"]
            - cleaning_report["n_participants_final"],
            100
            * cleaning_report["n_participants_final"]
            / cleaning_report["n_participants_initial"],
        )
    )

    # Exclusion breakdown
    html_parts.append("""
        <h2>2. Exclusion Breakdown</h2>
        <div class="summary-box">
            <table>
                <tr>
                    <th>Exclusion Criterion</th>
                    <th>N Excluded</th>
                </tr>
    """)

    for criterion, n_excluded in cleaning_report["exclusion_summary"].items():
        html_parts.append(f"""
                <tr>
                    <td>{criterion.replace("_", " ").title()}</td>
                    <td>{n_excluded}</td>
                </tr>
        """)

    html_parts.append("""
            </table>
        </div>
    """)

    # Data distributions (before and after)
    html_parts.append("""
        <h2>3. Data Distributions</h2>
        <p>Comparison of data distributions before and after cleaning.</p>
    """)

    # Plot key metrics
    for metric in config.OUTLIER_METRICS:
        if metric in df_original.columns and metric in df_cleaned.columns:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))

            # Before cleaning
            axes[0].hist(
                df_original[metric].dropna(),
                bins=30,
                edgecolor="black",
                alpha=0.7,
                color="red",
            )
            axes[0].set_title(f"{metric} - Before Cleaning")
            axes[0].set_xlabel(metric)
            axes[0].set_ylabel("Frequency")
            axes[0].axvline(
                df_original[metric].mean(), color="blue", linestyle="--", label="Mean"
            )
            axes[0].legend()

            # After cleaning
            axes[1].hist(
                df_cleaned[metric].dropna(),
                bins=30,
                edgecolor="black",
                alpha=0.7,
                color="green",
            )
            axes[1].set_title(f"{metric} - After Cleaning")
            axes[1].set_xlabel(metric)
            axes[1].set_ylabel("Frequency")
            axes[1].axvline(
                df_cleaned[metric].mean(), color="blue", linestyle="--", label="Mean"
            )
            axes[1].legend()

            plt.tight_layout()

            plot_path = plot_dir / f"{metric}_distribution.png"
            plt.savefig(plot_path, dpi=config.QC_PLOT_DPI)
            plt.close()

            html_parts.append(f"""
                <h3>{metric}</h3>
                <img src="qc_plots/{plot_path.name}" alt="{metric} distribution">
            """)

    # Participant summary
    html_parts.append("""
        <h2>4. Participant Summary</h2>
        <div class="summary-box">
            <h3>Trials per Participant</h3>
    """)

    participant_counts = df_cleaned.groupby(config.PARTICIPANT_VAR).size()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(participant_counts, bins=20, edgecolor="black", alpha=0.7)
    ax.axvline(
        config.MIN_TRIALS_PER_PARTICIPANT,
        color="red",
        linestyle="--",
        label=f"Min threshold ({config.MIN_TRIALS_PER_PARTICIPANT})",
    )
    ax.set_xlabel("Trials per Participant")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Trial Counts per Participant")
    ax.legend()
    plt.tight_layout()

    plot_path = plot_dir / "trials_per_participant.png"
    plt.savefig(plot_path, dpi=config.QC_PLOT_DPI)
    plt.close()

    html_parts.append(f"""
            <img src="qc_plots/{plot_path.name}" alt="Trials per participant">
            <p><strong>Mean trials per participant:</strong> {participant_counts.mean():.1f}</p>
            <p><strong>Median trials per participant:</strong> {participant_counts.median():.1f}</p>
        </div>
    """)

    # Footer
    html_parts.append("""
        <h2>5. Recommendations</h2>
        <div class="summary-box">
            <ul>
                <li>Review excluded participants and trials to identify patterns</li>
                <li>Check if exclusion criteria are appropriate for your research question</li>
                <li>Ensure remaining sample size is sufficient for planned analyses</li>
                <li>Document all exclusions in methods section of manuscript</li>
            </ul>
        </div>

        <hr>
        <p style="text-align: center; color: #888;">
            Report generated by physics_dev analysis pipeline | {report_timestamp}
        </p>
    </body>
    </html>
    """)

    # Write HTML file
    with open(output_path, "w") as f:
        f.write("\n".join(html_parts))

    print(f"  QC report saved: {output_path}")


def clean_and_report(
    df: pd.DataFrame, config: AnalysisConfig = None
) -> tuple[pd.DataFrame, dict]:
    """
    Run full cleaning pipeline and generate QC report.

    Args:
        df: Raw human behavioral data
        config: AnalysisConfig instance

    Returns
    -------
        Tuple of (cleaned_df, cleaning_report)
    """
    if config is None:
        config = AnalysisConfig()

    # Clean data
    df_cleaned, report = clean_human_data(df, config)

    # Generate QC report
    generate_qc_report(df, df_cleaned, report, config.QC_REPORT_HTML, config)

    return df_cleaned, report


if __name__ == "__main__":
    # Test data cleaning pipeline
    from analysis_config import AnalysisConfig

    config = AnalysisConfig()

    print("=" * 80)
    print("DATA CLEANING MODULE TEST")
    print("=" * 80)

    if config.DATA_FILE.exists():
        df = pd.read_csv(config.DATA_FILE)

        print(f"\nLoaded data: {len(df)} trials")

        # Run cleaning pipeline
        df_cleaned, report = clean_and_report(df, config)

        print("\nCleaning report summary:")
        print(f"  Trials: {report['n_trials_initial']} -> {report['n_trials_final']}")
        print(
            f"  Participants: {report['n_participants_initial']} -> {report['n_participants_final']}"
        )

        print("\nTest complete!")
    else:
        print(f"\nERROR: Data file not found: {config.DATA_FILE}")
