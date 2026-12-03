#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-./baselines}"
mkdir -p "$ROOT"; cd "$ROOT"

REPOS_A=(
  "https://github.com/XLearning-SCU/2022-TPAMI-SURE.git|SURE"
  "https://github.com/sunyuan-cs/2025-CVPR-ROLL.git|ROLL"
)
REPOS_B=(
  "https://github.com/XLearning-SCU/2024-AAAI-DIVIDE.git|DIVIDE"
  "https://github.com/XLearning-SCU/2024-NeurIPS-CANDY.git|CANDY"
  "https://github.com/XLearning-SCU/2026-ICLR-CorreGen.git|CorreGen"
  "https://github.com/XLearning-SCU/2026-NeurIPS-PLCI.git|PLCI"
)
REPOS_C=(
  "https://github.com/Galaxy922/GCFAggMVC.git|GCFAgg"
  "https://github.com/zoyadai/2025_CVPR_FreeCSL.git|FreeCSL"
  "https://github.com/XLearning-SCU/2025-TPAMI-CAMERA.git|CAMERA"
)

PIN="${PIN:-1}"
PINFILE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/baseline-versions.txt"
[ "$PIN" = 1 ] && [ ! -f "$PINFILE" ] && {
  echo "$PINFILE not found; use PIN=0 to take HEAD, but the results will not correspond to the paper's versions"; exit 1; }

LOG="versions.txt"; : > "$LOG"
for entry in "${REPOS_A[@]}" "${REPOS_B[@]}" "${REPOS_C[@]}"; do
  url="${entry%%|*}"; name="${entry##*|}"
  if [ -d "$name/.git" ]; then
    echo "== $name already present, skipping clone"
  else
    echo "== clone $name"
    ok=0
    for attempt in 1 2 3 4 5; do
      if git clone --depth 50 "$url" "$name" 2>&1 | tail -2; then ok=1; break; fi
      echo "   retry $attempt ..."; rm -rf "$name"; sleep 3
    done
    [ "$ok" = 1 ] || { echo "   FAILED: $name"; continue; }
  fi
  if [ "$PIN" = 1 ]; then
    want=$(awk -v n="$name" '$1==n {print $2}' "$PINFILE")
    if [ -n "$want" ]; then
      git -C "$name" cat-file -e "$want^{commit}" 2>/dev/null || \
        git -C "$name" fetch --quiet --unshallow 2>/dev/null || \
        git -C "$name" fetch --quiet --depth 1000 2>/dev/null || true
      git -C "$name" checkout --quiet "$want" || echo "   cannot check out $want, staying at $(git -C "$name" rev-parse --short HEAD)"
    else
      echo "   $name is not in the pin list, staying at HEAD"
    fi
  fi
  hash=$(git -C "$name" rev-parse HEAD)
  date=$(git -C "$name" log -1 --format=%cI)
  printf '%-10s %s  %s  %s\n' "$name" "$hash" "$date" "$url" | tee -a "$LOG"
done

PATCH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/patches/ROLL-datapath.patch"
if [ -d "ROLL/.git" ] && [ -f "$PATCH" ]; then
  if git -C ROLL apply --check "$PATCH" 2>/dev/null; then
    git -C ROLL apply "$PATCH" && echo "== ROLL data-path patch applied"
  else
    echo "== ROLL patch not applied (already applied, or upstream changed); see setup/patches/README.md"
  fi
fi

echo
echo "version record written to $ROOT/$LOG -- compare it with setup/baseline-versions.txt to confirm the versions match"
echo "note: PLCI is run on the diagnostic cells only and reported separately (see docs/baselines.md Section 3)"
