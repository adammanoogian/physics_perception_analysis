"""Extract raw behavioral data, psychometric scales, and demographics from participant CSVs.

Produces human_data_raw.csv (trial-level) plus participant-level scale files
(PDI, CAPS, SPQ with subscales) and demographics.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

import argparse
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


DEFAULT_RAW_DATA_DIR = PROJECT_ROOT.parent / "physics_v4" / "data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "human_v5"

# ---------------------------------------------------------------------------
# Location → Country mapping for privacy (city-level → country-level)
# ---------------------------------------------------------------------------
LOCATION_TO_COUNTRY = {
    "(mansoura, Egypt)": "Egypt",
    "ATHENS, GREECE": "Greece",
    "Abbotsford, Victoria, Australia": "Australia",
    "Adelaide, SA": "Australia",
    "Adelaide, South Australia": "Australia",
    "Agouza/Giza/Egypt": "Egypt",
    "Alexandria/Egypt": "Egypt",
    "Athens, Greece": "Greece",
    "Barcelona, Spain": "Spain",
    "Belgium": "Belgium",
    "Birmingham, England": "United Kingdom",
    "Birmingham, England. UK": "United Kingdom",
    "Birmingham, UK": "United Kingdom",
    "Bolton, England": "United Kingdom",
    "Brampton, Canada": "Canada",
    "Brasilia, DF/Brazil": "Brazil",
    "Budapest, Hungary": "Hungary",
    "Byron Bay, NSW/Australia": "Australia",
    "Cambridge, Ontario/Canada": "Canada",
    "Canberra, ACT Australia": "Australia",
    "Cape Town": "South Africa",
    "Cape Town South Africa": "South Africa",
    "Cape Town, South Africa": "South Africa",
    "Central Macedonia, Greece": "Greece",
    "Cheshire, United Kingdom": "United Kingdom",
    "Chile": "Chile",
    "Cincinnati, Ohio USA": "United States",
    "Cornwall, UK": "United Kingdom",
    "Derry, NH, USA": "United States",
    "Drama, Greece": "Greece",
    "Dulwich hill, NSW, Australia": "Australia",
    "Durban ": "South Africa",
    "Durban, Kwa-Zulu Natal, South Africa": "South Africa",
    "Durban, Kwazulu Natal, South Africa": "South Africa",
    "Durban, South africa": "South Africa",
    "Edinburgh": "United Kingdom",
    "Edinburgh, UK": "United Kingdom",
    "Egypt": "Egypt",
    "Elbląg, Poland": "Poland",
    "England, London": "United Kingdom",
    "Fredericton, New Brunswick, Canada": "Canada",
    "GAUTENG": "South Africa",
    "Gauteng/ South Africa": "South Africa",
    "Gdansk, Poland": "Poland",
    "Gdańsk, województwo pomorskie, Polska": "Poland",
    "Germany, Erlangen": "Germany",
    "Ghaziabad, UP/India": "India",
    "Grantham, Lincolnshire, United Kingdom": "United Kingdom",
    "Greater Manchester, United Kingdom": "United Kingdom",
    "Greece": "Greece",
    "Grenoble France": "France",
    "Haifa, Israel": "Israel",
    "Helsinki, Finland": "Finland",
    "Hertford, UK": "United Kingdom",
    "Hungary": "Hungary",
    "India": "India",
    "Israel": "Israel",
    "Italy": "Italy",
    "Jalisco, Mexico": "Mexico",
    "Johannesburg south africa": "South Africa",
    "Johannesburg, Gauteng, South Africa": "South Africa",
    "Johannesburg, South Africa": "South Africa",
    "Johannesburg, South Africa ": "South Africa",
    "Katowice, Poland": "Poland",
    "Kenya": "Kenya",
    "Kochi, Kerala / India": "India",
    "Kosice, Slovakia": "Slovakia",
    "Kołobrzeg, Poland": "Poland",
    "Kwazulu Natal, South Africa": "South Africa",
    "Lancashire, England": "United Kingdom",
    "Lancashire, UK": "United Kingdom",
    "Lappeenranta, Finland": "Finland",
    "Leeds, UK": "United Kingdom",
    "Leiria, Portugal": "Portugal",
    "Lisbon, Portugal": "Portugal",
    "London UK": "United Kingdom",
    "London, England, UK": "United Kingdom",
    "London, Ontario/Canada": "Canada",
    "London, UK": "United Kingdom",
    "London, United Kingdom": "United Kingdom",
    "London/UK": "United Kingdom",
    "Long Beach, Mississippi, USA": "United States",
    "Madrid": "Spain",
    "Malawi": "Malawi",
    "Manchester, United Kingdom": "United Kingdom",
    "Melbourne, Victoria, Australia": "Australia",
    "Mexico": "Mexico",
    "Milan, Italy": "Italy",
    "Milton Keynes, Buckinghamshire": "United Kingdom",
    "Milton Keynes, Bucks, England": "United Kingdom",
    "Monterrey,Mexico": "Mexico",
    "Morelia, Michoacan, Mexico": "Mexico",
    "Morelia, Michoacán, México": "Mexico",
    "NAIROI": "Kenya",
    "Nagpur, Maharashtra, India": "India",
    "Nairobi, Kenya": "Kenya",
    "Nairobi, Kenya.": "Kenya",
    "Nairobi, Nairobi County, Kenya": "Kenya",
    "New York": "United States",
    "Norwich, Norfolk": "United Kingdom",
    "Oldenburg, Lower saxony, Germany": "Germany",
    "PRETORIA SOUTH AFRICA": "South Africa",
    "Palermo, Sicily, Italy": "Italy",
    "Piet Retief, South Africa": "South Africa",
    "Poland": "Poland",
    "Poland, Warsaw": "Poland",
    "Porto, Portugal": "Portugal",
    "Portugal": "Portugal",
    "Poznań, Poland": "Poland",
    "Pretoria,South Africa": "South Africa",
    "Rehovot, Israel": "Israel",
    "Rolling Meadows, IL, USA": "United States",
    "SOUTH AFRICA": "South Africa",
    "Salerno, Italy": "Italy",
    "Sanlúcar de Barrameda, Spain": "Spain",
    "Scotland": "United Kingdom",
    "Secunda,  Mpumalanga,South Africa": "South Africa",
    "Seminole, Florida": "United States",
    "Seville, Spain": "Spain",
    "Sheffield, United Kingdom": "United Kingdom",
    "Shrewsbury, West Midlands, UK": "United Kingdom",
    "Slovenia, Novo mesto": "Slovenia",
    "South Africa": "South Africa",
    "South Africa ": "South Africa",
    "South Africa, Johannesburg": "South Africa",
    "South Africa/Gauteng/Johannesburg": "South Africa",
    "SouthAfrica": "South Africa",
    "Spain": "Spain",
    "Suffolk, United Kingdom": "United Kingdom",
    "Sunderland, Tyne and Wear, England": "United Kingdom",
    "Swadlincote, Derbyshire": "United Kingdom",
    "Sweden, Uppsala ": "Sweden",
    "Sydney": "Australia",
    "Sydney, NSW, Australia": "Australia",
    "Temuco, Chile.": "Chile",
    "Toronto, Canada": "Canada",
    "Toronto,Ontario,Canada": "Canada",
    "UK": "United Kingdom",
    "USA-CALIFORNIA": "United States",
    "Udine, Italy": "Italy",
    "United Kingdom": "United Kingdom",
    "Utrecht, Netherlands": "Netherlands",
    "Vancouver, Canada": "Canada",
    "Vicar, Andalusia/Spain": "Spain",
    "Villeurbanne, France": "France",
    "Virginia, United States": "United States",
    "Volos/Greece": "Greece",
    "Warsaw Poland": "Poland",
    "Warsaw, Masovian Voivodeship / Warsaw": "Poland",
    "Warsaw, Poland": "Poland",
    "Warsaw, masovian voivodeship, Poland": "Poland",
    "Whitby , North East England ,UK": "United Kingdom",
    "Wiesthal, Bavaria/Germany": "Germany",
    "Woking, United Kingdom": "United Kingdom",
    "Zeerust, South Africa": "South Africa",
    "belfast northern ireland": "United Kingdom",
    "blackpool, lancashire, united kingdom": "United Kingdom",
    "dallas, tx usa": "United States",
    "doncaster": "United Kingdom",
    "france": "France",
    "helston, cornwall, UK": "United Kingdom",
    "jersey, new jersey, united states of america": "United States",
    "johanessburg south Africa": "South Africa",
    "johannesburg, south africa": "South Africa",
    "johannesburg,gauteng,south africa": "South Africa",
    "la madeleine France": "France",
    "lakewood ohio usa": "United States",
    "los angeles, ca": "United States",
    "manchester uk": "United Kingdom",
    "mexico": "Mexico",
    "milan italy": "Italy",
    "milan, italy ": "Italy",
    "polokwane, South Africa": "South Africa",
    "polokwane, south africa": "South Africa",
    "south africa": "South Africa",
    "south africa pretoria": "South Africa",
    "uk": "United Kingdom",
    "uk london": "United Kingdom",
    "united Kingdom": "United Kingdom",
}


def _coarsen_location(series: pd.Series) -> pd.Series:
    """Map city-level locations to country-level for privacy."""
    unmapped = set(series.dropna().unique()) - set(LOCATION_TO_COUNTRY.keys())
    if unmapped:
        log.warning(
            "Unmapped location values (%d) - passing through as-is: %s",
            len(unmapped), unmapped,
        )
    return series.map(LOCATION_TO_COUNTRY).fillna(series)


# STEP 1: Extract Raw Behavioral Data


def is_prolific_id(participant_id: str) -> bool:
    """
    Check if participant ID looks like a Prolific ID (24-char hex string).

    Excludes test participants with prefixes like 'physics', 'PARTICIPANT', 'Essam', etc.
    """
    import re

    # Prolific IDs are 24-character hex strings
    return bool(re.match(r"^[0-9a-f]{24}$", participant_id.lower()))


def extract_behavioral_data(
    raw_data_dir: Path, include_test_participants: bool = False, verbose: bool = True
) -> pd.DataFrame:
    """
    Extract behavioral data from all valid participant CSV files.

    Parameters
    ----------
    raw_data_dir : Path
        Directory containing raw participant CSV files
    include_test_participants : bool
        If True, include all participants. If False (default), only Prolific IDs.
    verbose : bool
        Print progress messages

    Returns
    -------
    pd.DataFrame : Combined behavioral data from all participants
    """
    log.info("STEP 1: EXTRACTING RAW BEHAVIORAL DATA")
    log.info("Source directory: %s", raw_data_dir)
    log.info("Include test participants: %s", include_test_participants)

    csv_files = list(raw_data_dir.glob("*.csv"))
    log.info(f"Found {len(csv_files)} CSV files")

    all_trials = []
    valid_participants = []
    skipped_test = 0

    # Behavioral columns to extract
    behavioral_cols = [
        "participant",
        "date",
        "frameRate",
        "PhysicsBlock.thisTrialN",
        "PhysicsBlock.thisN",
        "path_number",
        "expName",
        "mouse.x",
        "mouse.y",
        "mouse.time",
        "mouse.leftButton",
        "slider.response",
        "slider.rt",
    ]

    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)

            # Get participant ID from filename
            participant_id = csv_file.stem.split("_")[0]

            # Filter out test participants (unless include_test_participants=True)
            if not include_test_participants and not is_prolific_id(participant_id):
                skipped_test += 1
                continue

            # Check for valid physics trials
            if "PhysicsBlock.thisTrialN" not in df.columns:
                continue

            # Filter to physics block trials
            df_physics = df[df["PhysicsBlock.thisTrialN"].notna()].copy()

            if len(df_physics) == 0:
                continue

            # Select relevant columns (if they exist)
            cols_present = [c for c in behavioral_cols if c in df_physics.columns]
            df_trial = df_physics[cols_present].copy()

            # Ensure participant ID is correct
            df_trial["participant"] = participant_id
            df_trial["source_file"] = csv_file.name

            all_trials.append(df_trial)
            valid_participants.append(
                {
                    "participant_id": participant_id,
                    "file": csv_file.name,
                    "num_trials": len(df_trial),
                    "frameRate": df["frameRate"].iloc[0]
                    if "frameRate" in df.columns
                    else np.nan,
                }
            )

        except Exception as e:
            log.info(f"Error processing {csv_file.name}: {e}")

    log.info(f"Successfully extracted data from {len(valid_participants)} participants")
    if skipped_test > 0:
        log.info("Skipped %s test/pilot participants (non-Prolific IDs)", skipped_test)

    # Combine all trials
    df_all = pd.concat(all_trials, ignore_index=True)
    df_valid = pd.DataFrame(valid_participants)

    return df_all, df_valid


def fix_duplicate_participant_ids(
    df: pd.DataFrame, df_valid: pd.DataFrame, verbose: bool = True
):
    """
    Create unique IDs for participants with duplicate base IDs.

    Parameters
    ----------
    df : pd.DataFrame
        Trial-level data
    df_valid : pd.DataFrame
        Valid participants info
    verbose : bool
        Print progress

    Returns
    -------
    tuple : (DataFrame with unique IDs, file→unique_id mapping dict)
    """
    log.info("FIXING DUPLICATE PARTICIPANT IDS")

    # Check for duplicates
    n_duplicates = df_valid["participant_id"].duplicated().sum()
    log.info("Duplicate base IDs: %s", n_duplicates)

    # Create unique IDs based on file order
    df_valid = df_valid.reset_index(drop=True)

    def create_unique_id(row):
        base_id = row["participant_id"]
        mask = (df_valid["participant_id"] == base_id) & (df_valid.index <= row.name)
        count = mask.sum()
        return base_id if count == 1 else f"{base_id}_{count}"

    df_valid["unique_id"] = df_valid.apply(create_unique_id, axis=1)

    # Create mapping from source_file to unique_id
    file_to_unique = dict(zip(df_valid["file"], df_valid["unique_id"]))

    # Apply to trial data
    df["participant"] = df["source_file"].map(file_to_unique)

    log.info(f"Created {df_valid['unique_id'].nunique()} unique participant IDs")

    return df, file_to_unique


# STEP 2: Extract Scale Data


def extract_pdi_data(raw_data_dir: Path, verbose: bool = True) -> pd.DataFrame:
    """
    Extract PDI (Peters Delusion Inventory) data with subscales.

    Subscales:
    - Yes/No (endorsement): 0-21
    - Distress (_a suffix): Sum of distress ratings
    - Preoccupation (_b suffix): Sum of preoccupation ratings
    - Conviction (_c suffix): Sum of conviction ratings
    """
    log.info("Extracting PDI data...")

    csv_files = list(raw_data_dir.glob("*.csv"))
    pdi_data = []

    for csv_file in csv_files:
        participant_id = csv_file.stem.split("_")[0]
        try:
            df = pd.read_csv(csv_file)
            pdi_cols = [col for col in df.columns if "pdi.block_1/q" in col.lower()]

            if len(pdi_cols) == 0:
                continue

            pdi_row = {"participant": participant_id, "source_file": csv_file.name}
            for col in pdi_cols:
                values = df[col].dropna()
                if len(values) > 0:
                    pdi_row[col] = values.iloc[0]

            if len(pdi_row) > 2:  # participant + source_file + at least 1 pdi col
                pdi_data.append(pdi_row)
        except:
            pass

    df_pdi = pd.DataFrame(pdi_data)

    if len(df_pdi) > 0:
        # Identify column types
        binary_cols = [
            col
            for col in df_pdi.columns
            if col.startswith("pdi.block_1/q") and not col.endswith(("_a", "_b", "_c"))
        ]
        distress_cols = [col for col in df_pdi.columns if col.endswith("_a")]
        preoccupation_cols = [col for col in df_pdi.columns if col.endswith("_b")]
        conviction_cols = [col for col in df_pdi.columns if col.endswith("_c")]

        # Calculate scores
        df_pdi["PDI_Endorsement"] = 0
        for col in binary_cols:
            df_pdi["PDI_Endorsement"] += df_pdi[col].apply(
                lambda x: (
                    1 if pd.notna(x) and (x == True or str(x).upper() == "TRUE") else 0
                )
            )

        df_pdi["PDI_Distress"] = (
            df_pdi[distress_cols].fillna(0).sum(axis=1) if distress_cols else 0
        )
        df_pdi["PDI_Preoccupation"] = (
            df_pdi[preoccupation_cols].fillna(0).sum(axis=1)
            if preoccupation_cols
            else 0
        )
        df_pdi["PDI_Conviction"] = (
            df_pdi[conviction_cols].fillna(0).sum(axis=1) if conviction_cols else 0
        )
        df_pdi["PDI_Total"] = (
            df_pdi["PDI_Endorsement"]
            + df_pdi["PDI_Distress"]
            + df_pdi["PDI_Preoccupation"]
            + df_pdi["PDI_Conviction"]
        )

        log.info(
            f"PDI: {len(df_pdi)} participants, Endorsement range: {df_pdi['PDI_Endorsement'].min():.0f}-{df_pdi['PDI_Endorsement'].max():.0f}"
        )

    return df_pdi


def extract_caps_data(raw_data_dir: Path, verbose: bool = True) -> pd.DataFrame:
    """
    Extract CAPS (Cardiff Anomalous Perceptions Scale) data with subscales.

    Subscales:
    - Yes/No (endorsement): 0-32
    - Distress (_a suffix)
    - Frequency (_b suffix)
    - Intensity (_c suffix)
    """
    log.info("Extracting CAPS data...")

    csv_files = list(raw_data_dir.glob("*.csv"))
    caps_data = []

    for csv_file in csv_files:
        participant_id = csv_file.stem.split("_")[0]
        try:
            df = pd.read_csv(csv_file)
            caps_cols = [col for col in df.columns if "cape.block_1/q" in col.lower()]

            if len(caps_cols) == 0:
                continue

            caps_row = {"participant": participant_id, "source_file": csv_file.name}
            for col in caps_cols:
                values = df[col].dropna()
                if len(values) > 0:
                    caps_row[col] = values.iloc[0]

            if len(caps_row) > 2:  # participant + source_file + at least 1 caps col
                caps_data.append(caps_row)
        except:
            pass

    df_caps = pd.DataFrame(caps_data)

    if len(df_caps) > 0:
        binary_cols = [
            col
            for col in df_caps.columns
            if col.startswith("cape.block_1/q")
            and not col.endswith(("_a", "_b", "_c"))
            and "followup" not in col
        ]
        distress_cols = [col for col in df_caps.columns if col.endswith("_a")]
        frequency_cols = [col for col in df_caps.columns if col.endswith("_b")]
        intensity_cols = [col for col in df_caps.columns if col.endswith("_c")]

        df_caps["CAPS_Endorsement"] = 0
        for col in binary_cols:
            df_caps["CAPS_Endorsement"] += df_caps[col].apply(
                lambda x: (
                    1 if pd.notna(x) and (x == True or str(x).upper() == "TRUE") else 0
                )
            )

        df_caps["CAPS_Distress"] = (
            df_caps[distress_cols].fillna(0).sum(axis=1) if distress_cols else 0
        )
        df_caps["CAPS_Frequency"] = (
            df_caps[frequency_cols].fillna(0).sum(axis=1) if frequency_cols else 0
        )
        df_caps["CAPS_Intensity"] = (
            df_caps[intensity_cols].fillna(0).sum(axis=1) if intensity_cols else 0
        )
        df_caps["CAPS_Total"] = (
            df_caps["CAPS_Endorsement"]
            + df_caps["CAPS_Distress"]
            + df_caps["CAPS_Frequency"]
            + df_caps["CAPS_Intensity"]
        )

        log.info(
            f"CAPS: {len(df_caps)} participants, Endorsement range: {df_caps['CAPS_Endorsement'].min():.0f}-{df_caps['CAPS_Endorsement'].max():.0f}"
        )

    return df_caps


def extract_spq_data(raw_data_dir: Path, verbose: bool = True) -> pd.DataFrame:
    """
    Extract SPQ (Schizotypal Personality Questionnaire) data.

    SPQ uses continuous 0-4 scale, no subscales in our version.
    """
    log.info("Extracting SPQ data...")

    csv_files = list(raw_data_dir.glob("*.csv"))
    spq_data = []

    for csv_file in csv_files:
        participant_id = csv_file.stem.split("_")[0]
        try:
            df = pd.read_csv(csv_file)
            spq_cols = [col for col in df.columns if "spu_bru.block_1/q" in col.lower()]

            if len(spq_cols) == 0:
                continue

            spq_row = {"participant": participant_id, "source_file": csv_file.name}
            for col in spq_cols:
                values = df[col].dropna()
                if len(values) > 0:
                    spq_row[col] = values.iloc[0]

            item_cols = [
                col for col in spq_row.keys() if col.startswith("spu_bru.block_1/q")
            ]
            if len(item_cols) > 0:
                spq_row["SPQ_Total"] = sum(
                    [float(spq_row[col]) for col in item_cols if pd.notna(spq_row[col])]
                )
                spq_data.append(spq_row)
        except:
            pass

    df_spq = pd.DataFrame(spq_data)

    log.info(
        f"SPQ: {len(df_spq)} participants, Total range: {df_spq['SPQ_Total'].min():.0f}-{df_spq['SPQ_Total'].max():.0f}"
    )

    return df_spq


def extract_demographics_data(raw_data_dir: Path, verbose: bool = True) -> pd.DataFrame:
    """
    Extract demographics data from participant CSV files.

    Demographics columns (from Pavlovia):
    - demographics.block_1/age
    - demographics.block_1/handedness
    - demographics.block_1/location
    - demographics.block_1/vision
    - demographics.block_1/gender
    - demographics.block_1/education
    """
    log.info("Extracting demographics data...")

    csv_files = list(raw_data_dir.glob("*.csv"))
    demo_data = []

    raw_cols = [
        "demographics.block_1/age",
        "demographics.block_1/handedness",
        "demographics.block_1/location",
        "demographics.block_1/vision",
        "demographics.block_1/gender",
        "demographics.block_1/education",
    ]
    clean_names = ["age", "handedness", "location", "vision", "gender", "education"]

    for csv_file in csv_files:
        participant_id = csv_file.stem.split("_")[0]
        try:
            df_file = pd.read_csv(csv_file)
            present = [c for c in raw_cols if c in df_file.columns]
            if len(present) == 0:
                continue

            row = {"participant": participant_id, "source_file": csv_file.name}
            for raw_col, clean_col in zip(raw_cols, clean_names):
                if raw_col in df_file.columns:
                    values = df_file[raw_col].dropna()
                    if len(values) > 0:
                        row[clean_col] = values.iloc[0]

            if len(row) > 2:
                demo_data.append(row)
        except:
            pass

    df_demo = pd.DataFrame(demo_data)

    log.info(f"Demographics: {len(df_demo)} participants")

    return df_demo


def merge_scales_into_trials(
    df: pd.DataFrame,
    df_pdi: pd.DataFrame,
    df_caps: pd.DataFrame,
    df_spq: pd.DataFrame,
    df_demo: pd.DataFrame = None,
    file_to_unique: dict = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Merge scale summary scores and demographics into trial-level data.

    Uses source_file → unique_participant_id mapping to ensure proper matching.
    """
    log.info("MERGING SCALES INTO TRIAL DATA")

    # If we have file → unique_id mapping, apply it to scale dataframes
    if file_to_unique is not None:
        if "source_file" in df_pdi.columns and len(df_pdi) > 0:
            df_pdi["participant"] = df_pdi["source_file"].map(file_to_unique)
            df_pdi = df_pdi[df_pdi["participant"].notna()]  # Keep only matched
            log.info(f"Mapped PDI: {len(df_pdi)} participants matched")

        if "source_file" in df_caps.columns and len(df_caps) > 0:
            df_caps["participant"] = df_caps["source_file"].map(file_to_unique)
            df_caps = df_caps[df_caps["participant"].notna()]  # Keep only matched
            log.info(f"Mapped CAPS: {len(df_caps)} participants matched")

        if "source_file" in df_spq.columns and len(df_spq) > 0:
            df_spq["participant"] = df_spq["source_file"].map(file_to_unique)
            df_spq = df_spq[df_spq["participant"].notna()]  # Keep only matched
            log.info(f"Mapped SPQ: {len(df_spq)} participants matched")

        if (
            df_demo is not None
            and "source_file" in df_demo.columns
            and len(df_demo) > 0
        ):
            df_demo["participant"] = df_demo["source_file"].map(file_to_unique)
            df_demo = df_demo[df_demo["participant"].notna()]
            log.info(f"Mapped Demographics: {len(df_demo)} participants matched")

    # Select summary columns for merge (include source_file for reference)
    pdi_summary_cols = [
        "participant",
        "PDI_Endorsement",
        "PDI_Distress",
        "PDI_Preoccupation",
        "PDI_Conviction",
        "PDI_Total",
    ]
    caps_summary_cols = [
        "participant",
        "CAPS_Endorsement",
        "CAPS_Distress",
        "CAPS_Frequency",
        "CAPS_Intensity",
        "CAPS_Total",
    ]
    spq_summary_cols = ["participant", "SPQ_Total"]

    # Filter to columns that exist
    pdi_cols = [c for c in pdi_summary_cols if c in df_pdi.columns]
    caps_cols = [c for c in caps_summary_cols if c in df_caps.columns]
    spq_cols = [c for c in spq_summary_cols if c in df_spq.columns]

    # Ensure participant column types match to prevent Cartesian product
    df["participant"] = df["participant"].astype(str)
    if "participant" in df_pdi.columns:
        df_pdi["participant"] = df_pdi["participant"].astype(str)
    if "participant" in df_caps.columns:
        df_caps["participant"] = df_caps["participant"].astype(str)
    if "participant" in df_spq.columns:
        df_spq["participant"] = df_spq["participant"].astype(str)

    # Merge
    if len(pdi_cols) > 1:
        df = df.merge(df_pdi[pdi_cols], on="participant", how="left")
        log.info(f"Merged PDI: {len(pdi_cols) - 1} columns")

    if len(caps_cols) > 1:
        df = df.merge(df_caps[caps_cols], on="participant", how="left")
        log.info(f"Merged CAPS: {len(caps_cols) - 1} columns")

    if len(spq_cols) > 1:
        df = df.merge(df_spq[spq_cols], on="participant", how="left")
        log.info(f"Merged SPQ: {len(spq_cols) - 1} columns")

    # Merge demographics
    if df_demo is not None and len(df_demo) > 0:
        demo_summary_cols = [
            "participant",
            "age",
            "handedness",
            "location",
            "vision",
            "gender",
            "education",
        ]
        demo_cols = [c for c in demo_summary_cols if c in df_demo.columns]
        if "participant" in df_demo.columns:
            df_demo["participant"] = df_demo["participant"].astype(str)
        if len(demo_cols) > 1:
            df = df.merge(df_demo[demo_cols], on="participant", how="left")
            log.info(f"Merged Demographics: {len(demo_cols) - 1} columns")

    return df


# STEP 3: Create Participant Summary


def create_participant_summary(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Create participant-level summary with trial counts and scale scores.
    """
    log.info("CREATING PARTICIPANT SUMMARY")

    # Aggregate by participant
    agg_dict = {"PhysicsBlock.thisTrialN": "count"}

    # Add scale columns if present
    scale_cols = [
        "PDI_Endorsement",
        "PDI_Total",
        "CAPS_Endorsement",
        "CAPS_Total",
        "SPQ_Total",
    ]
    for col in scale_cols:
        if col in df.columns:
            agg_dict[col] = "first"

    summary = df.groupby("participant").agg(agg_dict).reset_index()
    summary.rename(columns={"PhysicsBlock.thisTrialN": "n_trials"}, inplace=True)

    log.info(f"Created summary for {len(summary)} participants")
    log.info(f"Trial range: {summary['n_trials'].min()}-{summary['n_trials'].max()}")

    return summary


def main(
    raw_data_dir: Path = DEFAULT_RAW_DATA_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    include_test_participants: bool = False,
    dry_run: bool = False,
    verbose: bool = True,
):
    """
    Main extraction pipeline.

    Parameters
    ----------
    raw_data_dir : Path
        Directory containing raw participant CSV files
    output_dir : Path
        Output directory for processed files
    include_test_participants : bool
        If True, include test/pilot participants. Default False (Prolific only).
    dry_run : bool
        If True, don't save files
    verbose : bool
        Print progress messages
    """
    log.info("V5 PIPELINE: EXTRACT RAW DATA AND SCALES")
    log.info(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info("Raw data: %s", raw_data_dir)
    log.info("Output: %s", output_dir)
    log.info("Include test participants: %s", include_test_participants)
    log.info(f"Mode: {'DRY RUN' if dry_run else 'LIVE'}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Extract behavioral data
    df, df_valid = extract_behavioral_data(
        raw_data_dir, include_test_participants, verbose
    )

    # Fix duplicate IDs and get file → unique_id mapping
    df, file_to_unique = fix_duplicate_participant_ids(df, df_valid, verbose)

    # Step 2: Extract scales
    log.info("STEP 2: EXTRACTING SCALE DATA")

    df_pdi = extract_pdi_data(raw_data_dir, verbose)
    df_caps = extract_caps_data(raw_data_dir, verbose)
    df_spq = extract_spq_data(raw_data_dir, verbose)
    df_demo = extract_demographics_data(raw_data_dir, verbose)

    # Merge scales + demographics into trial data (using file_to_unique mapping for proper ID matching)
    df = merge_scales_into_trials(
        df, df_pdi, df_caps, df_spq, df_demo, file_to_unique, verbose
    )

    # Step 3: Create participant summary
    summary = create_participant_summary(df, verbose)

    # Summary statistics
    log.info("EXTRACTION SUMMARY")
    log.info(f"Participants: {df['participant'].nunique()}")
    log.info(f"Trials: {len(df)}")
    log.info(f"Columns: {len(df.columns)}")
    log.info("Scale coverage:")
    if "PDI_Total" in df.columns:
        log.info(
            f"PDI: {df['PDI_Total'].notna().sum() // len(df) * df['participant'].nunique()} participants"
        )
    if "CAPS_Total" in df.columns:
        log.info(
            f"CAPS: {df['CAPS_Total'].notna().sum() // len(df) * df['participant'].nunique()} participants"
        )
    if "SPQ_Total" in df.columns:
        log.info(
            f"SPQ: {df['SPQ_Total'].notna().sum() // len(df) * df['participant'].nunique()} participants"
        )
    if "age" in df.columns:
        log.info(
            f"Demographics: {df['age'].notna().sum() // len(df) * df['participant'].nunique()} participants"
        )

    # --------------- Privacy sanitization before saving ---------------
    # Drop source_file (contains Pavlovia filenames with embedded IDs + timestamps)
    for _df in [df, df_pdi, df_caps, df_spq, df_demo]:
        if _df is not None and "source_file" in _df.columns:
            _df.drop(columns=["source_file"], inplace=True)
    log.info("Dropped source_file column from all DataFrames")

    # Coarsen location to country-level
    if "location" in df.columns:
        df["location"] = _coarsen_location(df["location"])
    if df_demo is not None and "location" in df_demo.columns:
        df_demo["location"] = _coarsen_location(df_demo["location"])
    log.info("Coarsened location to country-level")

    # Save files
    if dry_run:
        log.info("DRY RUN - No files saved")
    else:
        log.info("SAVING FILES")

        # Save trial-level data
        raw_path = output_dir / "human_data_raw.csv"
        df.to_csv(raw_path, index=False)
        log.info(f"Saved: {raw_path.name} ({len(df)} trials)")

        # Save scale files (for reference/HQ computation)
        if len(df_pdi) > 0:
            pdi_path = output_dir / "pdi_scale_FULL.csv"
            df_pdi.to_csv(pdi_path, index=False)
            log.info(f"Saved: {pdi_path.name} ({len(df_pdi)} participants)")

        if len(df_caps) > 0:
            caps_path = output_dir / "caps_scale_FULL.csv"
            df_caps.to_csv(caps_path, index=False)
            log.info(f"Saved: {caps_path.name} ({len(df_caps)} participants)")

        if len(df_spq) > 0:
            spq_path = output_dir / "spq_scale_FULL.csv"
            df_spq.to_csv(spq_path, index=False)
            log.info(f"Saved: {spq_path.name} ({len(df_spq)} participants)")

        if len(df_demo) > 0:
            demo_path = output_dir / "demographics_data.csv"
            df_demo.to_csv(demo_path, index=False)
            log.info(f"Saved: {demo_path.name} ({len(df_demo)} participants)")

        # Save participant summary
        summary_path = output_dir / "participant_summary.csv"
        summary.to_csv(summary_path, index=False)
        log.info(f"Saved: {summary_path.name} ({len(summary)} participants)")

    log.info("EXTRACTION COMPLETE")

    return df, df_pdi, df_caps, df_spq, df_demo, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract raw behavioral data and scales from participant CSVs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Default extraction (Prolific participants only)
    python 01_extract_raw_data.py

    # Preview without saving
    python 01_extract_raw_data.py --dry-run

    # Include test/pilot participants
    python 01_extract_raw_data.py --include-test

    # Custom paths
    python 01_extract_raw_data.py --raw-data-dir /path/to/data --output-dir /path/to/output
        """,
    )
    parser.add_argument(
        "--raw-data-dir",
        type=Path,
        default=DEFAULT_RAW_DATA_DIR,
        help=f"Directory with raw CSVs (default: {DEFAULT_RAW_DATA_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="Include test/pilot participants (non-Prolific IDs)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview without saving files"
    )

    args = parser.parse_args()

    main(
        raw_data_dir=args.raw_data_dir,
        output_dir=args.output_dir,
        include_test_participants=args.include_test,
        dry_run=args.dry_run,
    )
