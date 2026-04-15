#!/usr/bin/env python
"""
Environment Setup Script for Physics Perception Study
======================================================

This script helps set up the Python environment for running analyses.

Usage:
    python scripts/setup_environment.py              # Check current environment
    python scripts/setup_environment.py --install    # Install missing packages
    python scripts/setup_environment.py --create     # Create new conda env
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

# Required packages with minimum versions
REQUIRED = {
    "numpy": "1.24",
    "pandas": "2.0",
    "matplotlib": "3.7",
    "scipy": "1.10",
    "seaborn": "0.12",
    "scikit-learn": "1.2",
    "statsmodels": "0.14",
    "pyddm": "0.9.0",
}

OPTIONAL = {
    "pygame": None,  # GIF export
    "imageio": None,  # GIF export
    "pillow": None,  # Image processing
}


def get_installed_version(package):
    """Get installed version of a package."""
    try:
        import importlib.metadata

        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def parse_version(version_str):
    """Parse version string into tuple for comparison."""
    try:
        parts = version_str.split(".")
        return tuple(int(p) for p in parts[:3])
    except (ValueError, AttributeError):
        return (0, 0, 0)


def version_at_least(installed, required):
    """Check if installed version meets required minimum."""
    return parse_version(installed) >= parse_version(required)


def check_environment():
    """Check current environment for required packages."""
    print("=" * 60)
    print("ENVIRONMENT CHECK")
    print("=" * 60)
    print(f"Python: {sys.version.split()[0]}")
    print(f"Executable: {sys.executable}")
    print()

    missing = []
    outdated = []

    print("Required packages:")
    for pkg, min_ver in REQUIRED.items():
        installed = get_installed_version(pkg)
        if installed is None:
            print(f"  [MISSING] {pkg} (need >= {min_ver})")
            missing.append(pkg)
        else:
            if min_ver and not version_at_least(installed, min_ver):
                print(f"  [OUTDATED] {pkg}: {installed} (need >= {min_ver})")
                outdated.append(pkg)
            else:
                print(f"  [OK] {pkg}: {installed}")

    print()
    print("Optional packages:")
    for pkg, min_ver in OPTIONAL.items():
        installed = get_installed_version(pkg)
        if installed is None:
            print(f"  [not installed] {pkg}")
        else:
            print(f"  [OK] {pkg}: {installed}")

    print()
    if missing or outdated:
        print("=" * 60)
        print("ISSUES FOUND")
        print("=" * 60)
        if missing:
            print(f"Missing packages: {', '.join(missing)}")
        if outdated:
            print(f"Outdated packages: {', '.join(outdated)}")
        print()
        print("To fix, run one of:")
        print("  python scripts/setup_environment.py --install")
        print("  pip install -r requirements.txt")
        print("  conda env update -f environment.yml")
        return False
    else:
        print("All required packages are installed!")
        return True


def install_packages():
    """Install missing packages using pip."""
    print("Installing packages from requirements.txt...")
    req_file = PROJECT_ROOT / "requirements.txt"

    if not req_file.exists():
        print(f"Error: {req_file} not found")
        return False

    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(req_file)],
        capture_output=False,
    )

    if result.returncode == 0:
        print("\nInstallation complete!")
        return True
    else:
        print("\nInstallation failed!")
        return False


def create_conda_env():
    """Create new conda environment from environment.yml."""
    print("Creating conda environment 'physics_dev'...")
    env_file = PROJECT_ROOT / "environment.yml"

    if not env_file.exists():
        print(f"Error: {env_file} not found")
        return False

    result = subprocess.run(
        ["conda", "env", "create", "-f", str(env_file)], capture_output=False
    )

    if result.returncode == 0:
        print("\nEnvironment created!")
        print("Activate with: conda activate physics_dev")
        return True
    else:
        print("\nEnvironment creation failed!")
        print("Try: conda env create -f environment.yml")
        return False


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Environment setup for Physics Perception Study",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/setup_environment.py              # Check environment
  python scripts/setup_environment.py --install    # Install via pip
  python scripts/setup_environment.py --create     # Create conda env
        """,
    )
    parser.add_argument(
        "--install", action="store_true", help="Install missing packages via pip"
    )
    parser.add_argument(
        "--create", action="store_true", help="Create new conda environment"
    )

    args = parser.parse_args()

    if args.create:
        return 0 if create_conda_env() else 1
    elif args.install:
        return 0 if install_packages() else 1
    else:
        return 0 if check_environment() else 1


if __name__ == "__main__":
    sys.exit(main())
