#!/usr/bin/env bash
# Delete and recreate GitHub repo with a single commit authored as chenpaul2005 only.
# Requires: gh auth with delete_repo scope, git, correct tree in project root.
set -euo pipefail

REPO_OWNER="${REPO_OWNER:-chenpaul2005}"
REPO_NAME="${REPO_NAME:-2026_Jetbot_Fastlap}"
GIT_NAME="${GIT_NAME:-chenpaul2005}"
GIT_EMAIL="${GIT_EMAIL:-blacklab83@proton.me}"
DESCRIPTION="${DESCRIPTION:-JetBot fast-lap: collect on Jetson, train on Mac/Linux, dynamic throttle road following}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "==> Checking gh auth (need delete_repo)..."
if ! /opt/homebrew/bin/gh auth status 2>&1 | grep -q 'delete_repo'; then
  echo "ERROR: gh token missing delete_repo scope."
  echo "Run: gh auth refresh -h github.com -s delete_repo"
  exit 1
fi

echo "==> Rebuilding local git history (single commit, ${GIT_NAME})..."
rm -rf .git
git init -b main
git add -A
export GIT_AUTHOR_NAME="$GIT_NAME" GIT_AUTHOR_EMAIL="$GIT_EMAIL"
export GIT_COMMITTER_NAME="$GIT_NAME" GIT_COMMITTER_EMAIL="$GIT_EMAIL"
git commit -m "Initial commit: JetBot fast-lap workflow.

Collect on Jetson, train on Mac/Linux, dynamic throttle controller,
telemetry tools, and beginner documentation."

echo "==> Deleting remote repo (if exists)..."
/opt/homebrew/bin/gh repo delete "${REPO_OWNER}/${REPO_NAME}" --yes 2>/dev/null || true

echo "==> Creating remote repo..."
/opt/homebrew/bin/gh repo create "$REPO_NAME" --public \
  --description "$DESCRIPTION" \
  --remote origin \
  --source "$ROOT" \
  --push

echo "==> Verify author:"
git log -1 --format='%an <%ae>'
echo "==> Done: https://github.com/${REPO_OWNER}/${REPO_NAME}"
