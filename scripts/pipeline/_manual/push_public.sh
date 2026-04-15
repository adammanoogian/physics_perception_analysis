#!/bin/bash
# Push a clean snapshot (no history) to the public-facing repository.
#
# Public repo:  https://github.com/adammanoogian/physics_perception_analysis
# Private repo: https://github.com/adammanoogian/physics_dev (remote: myrepo)
#
# Usage:
#   bash scripts/pipeline/_manual/push_public.sh
#   bash scripts/pipeline/_manual/push_public.sh --dry-run

set -e

REMOTE="public"
TARGET_BRANCH="master"

# --- Parse args ---
DRY_RUN=false
if [[ "$1" == "--dry-run" ]]; then
    DRY_RUN=true
    echo "[DRY RUN] No changes will be pushed."
fi

# --- Safety checks ---
REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

CURRENT_BRANCH="$(git branch --show-current)"
if [[ -z "$CURRENT_BRANCH" ]]; then
    echo "ERROR: Not on a branch (detached HEAD). Aborting."
    exit 1
fi

if [[ -n "$(git status --porcelain)" ]]; then
    echo "ERROR: Working tree has uncommitted changes. Commit or stash first."
    exit 1
fi

if ! git remote get-url "$REMOTE" &>/dev/null; then
    echo "ERROR: Remote '$REMOTE' not found. Add it with:"
    echo "  git remote add public https://github.com/adammanoogian/physics_perception_analysis.git"
    exit 1
fi

PUBLIC_URL="$(git remote get-url "$REMOTE")"
echo "Public repo:  $PUBLIC_URL"
echo "Source branch: $CURRENT_BRANCH"
echo ""

# --- Create orphan branch, commit, push ---
TEMP_BRANCH="public-clean-$$"

git checkout --orphan "$TEMP_BRANCH"
git add -A
git commit -m "Update: Physics Intuition Study v5 analysis pipeline ($(date +%Y-%m-%d))"

if $DRY_RUN; then
    echo ""
    echo "[DRY RUN] Would push $TEMP_BRANCH -> $REMOTE/$TARGET_BRANCH (force)"
else
    git push "$REMOTE" "$TEMP_BRANCH:$TARGET_BRANCH" --force
    echo ""
    echo "Public repo updated: $PUBLIC_URL"
fi

# --- Cleanup: return to original branch ---
git checkout "$CURRENT_BRANCH"
git branch -D "$TEMP_BRANCH"

echo "Done."
