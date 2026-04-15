#!/bin/bash
# Create/update public-release branch for publishing
# Usage: ./scripts/create_public_release.sh [--push]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR"

echo "========================================"
echo "Creating Public Release Branch"
echo "========================================"

# Save current branch
CURRENT_BRANCH=$(git branch --show-current)

# Ensure we're on master and up to date
echo "Checking out master..."
git checkout master

# Delete old public-release branch if exists
git branch -D public-release 2>/dev/null || true

# Create orphan branch (no history)
echo "Creating orphan branch..."
git checkout --orphan public-release

# Remove all files from staging
git rm -rf --cached . 2>/dev/null || true

# Add only v5 relevant files
echo "Adding v5 files only..."
git add \
    README.md \
    .gitignore \
    .gitattributes \
    environment.yml \
    data/hallucinatory_quotient_scores.csv \
    data/human_v5 \
    data/task_v5 \
    docs/00_current_todos \
    docs/01_project_protocol \
    docs/02_pipeline_guide \
    docs/03_methods_reference \
    docs/README.md \
    scripts/analysis \
    scripts/data_pipeline \
    scripts/utils \
    figures/v5 \
    scales \
    physicsTask \
    2>/dev/null || true

# Commit
RELEASE_DATE=$(date +%Y-%m-%d)
echo "Committing release..."
git commit --no-verify -m "Release: Physics Intuition Study v5 Analysis - $RELEASE_DATE

Complete analysis pipeline for studying physics prediction and
hallucinatory quotient in a ball collision task.

Includes:
- Cleaned human behavioral data (N=121 participants)
- Full analysis pipeline scripts
- Statistical analysis outputs
- Publication-ready figures
- Methods and results documentation
"

echo ""
echo "========================================"
echo "Public release branch created!"
echo "========================================"
echo ""
echo "Files included: $(git ls-files | wc -l)"
echo "Commit: $(git log --oneline -1)"
echo ""

# Push if requested
if [[ "$1" == "--push" ]]; then
    if git remote | grep -q "^public$"; then
        echo "Pushing to 'public' remote..."
        git push public public-release:main --force
        echo "Pushed successfully!"
    else
        echo "ERROR: No 'public' remote configured."
        echo "Add it with: git remote add public https://github.com/username/repo.git"
    fi
fi

# Return to original branch (force checkout to handle orphan branch state)
echo ""
echo "Returning to $CURRENT_BRANCH..."
git checkout -f "$CURRENT_BRANCH"

echo ""
echo "Done! To push manually:"
echo "  git push public public-release:main --force"
