#!/usr/bin/env python3
"""Sanitize data files for public repository release.

Removes privacy-sensitive columns:
- `source_file`: contains Pavlovia filenames with embedded participant IDs + timestamps
- `location`: coarsened from city-level to country-level only

Usage:
    python scripts/validation/WIP_sanitize_public_data.py [--dry-run]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "human_v5"

# ---------------------------------------------------------------------------
# Location → Country mapping (179 unique values → country)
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

# ---------------------------------------------------------------------------
# Files to sanitize
# ---------------------------------------------------------------------------
FILES_DROP_SOURCE_FILE_ONLY = [
    "pdi_scale_FULL.csv",
    "caps_scale_FULL.csv",
    "spq_scale_FULL.csv",
]

FILES_DROP_SOURCE_FILE_AND_COARSEN_LOCATION = [
    "demographics_data.csv",
    "human_data_raw.csv",
    "human_data_cleaned.csv",
    "human_data_filtered.csv",
]


def coarsen_location(series: pd.Series) -> pd.Series:
    """Map city-level locations to country-level using the explicit dictionary."""
    unmapped = set(series.dropna().unique()) - set(LOCATION_TO_COUNTRY.keys())
    if unmapped:
        raise ValueError(
            f"Unmapped location values ({len(unmapped)}):\n"
            + "\n".join(f"  {repr(v)}" for v in sorted(unmapped))
        )
    return series.map(LOCATION_TO_COUNTRY)


def sanitize_file(filepath: Path, drop_source_file: bool, coarsen_loc: bool,
                   dry_run: bool) -> None:
    """Sanitize a single CSV file in place."""
    print(f"\n{'='*60}")
    print(f"Processing: {filepath.name}")
    print(f"{'='*60}")

    df = pd.read_csv(filepath)
    original_shape = df.shape
    print(f"  Rows: {len(df):,}  Columns: {len(df.columns)}")

    if drop_source_file:
        if "source_file" in df.columns:
            df = df.drop(columns=["source_file"])
            print(f"  Dropped: source_file")
        else:
            print(f"  SKIP: source_file not found (already removed?)")

    if coarsen_loc:
        if "location" in df.columns:
            before = df["location"].nunique()
            df["location"] = coarsen_location(df["location"])
            after = df["location"].nunique()
            print(f"  Coarsened location: {before} unique values -> {after} countries")
            print(f"  Countries: {sorted(df['location'].dropna().unique())}")
        else:
            print(f"  SKIP: location not found")

    new_shape = df.shape
    print(f"  Shape: {original_shape} -> {new_shape}")

    if dry_run:
        print(f"  DRY RUN: would overwrite {filepath}")
    else:
        df.to_csv(filepath, index=False)
        print(f"  Saved: {filepath}")


def main():
    parser = argparse.ArgumentParser(description="Sanitize data files for public release")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without writing")
    args = parser.parse_args()

    print("=" * 60)
    print("DATA SANITIZATION FOR PUBLIC REPOSITORY")
    print("=" * 60)
    if args.dry_run:
        print("*** DRY RUN MODE - no files will be modified ***")

    # Validate all files exist first
    all_files = FILES_DROP_SOURCE_FILE_ONLY + FILES_DROP_SOURCE_FILE_AND_COARSEN_LOCATION
    for fname in all_files:
        fpath = DATA_DIR / fname
        if not fpath.exists():
            print(f"ERROR: File not found: {fpath}")
            sys.exit(1)

    # Process scale files (drop source_file only)
    for fname in FILES_DROP_SOURCE_FILE_ONLY:
        sanitize_file(DATA_DIR / fname, drop_source_file=True, coarsen_loc=False,
                       dry_run=args.dry_run)

    # Process data files (drop source_file + coarsen location)
    for fname in FILES_DROP_SOURCE_FILE_AND_COARSEN_LOCATION:
        sanitize_file(DATA_DIR / fname, drop_source_file=True, coarsen_loc=True,
                       dry_run=args.dry_run)

    # Verification
    print(f"\n{'='*60}")
    print("VERIFICATION")
    print(f"{'='*60}")
    if not args.dry_run:
        for fname in all_files:
            df = pd.read_csv(DATA_DIR / fname, nrows=5)
            has_sf = "source_file" in df.columns
            has_loc = "location" in df.columns
            if has_sf:
                print(f"  FAIL: {fname} still has source_file!")
            if has_loc:
                vals = pd.read_csv(DATA_DIR / fname, usecols=["location"])["location"].unique()
                # Check no city-level values remain
                city_vals = [v for v in vals if "," in str(v)]
                if city_vals:
                    print(f"  FAIL: {fname} still has city-level locations: {city_vals[:3]}")
                else:
                    print(f"  OK: {fname} - location is country-level ({len(vals)} countries)")
            else:
                print(f"  OK: {fname} - no source_file, no location column")
    else:
        print("  Skipped (dry-run mode)")

    print(f"\n{'='*60}")
    print("DONE" + (" (dry run)" if args.dry_run else ""))
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
