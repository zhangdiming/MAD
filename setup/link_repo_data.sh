#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SHARED="$ROOT/data/multiview"

link() {
  local repo="$ROOT/baselines/$1" rel="$2"
  [ -d "$repo" ] || { echo "skipping $1 (repository not present)"; return 0; }
  mkdir -p "$(dirname "$repo/$rel")"
  if [ -e "$repo/$rel" ] && [ ! -L "$repo/$rel" ]; then
    echo "skipping $1/$rel (already exists and is not a symlink)"; return 0
  fi
  local depth rel_up=""
  depth=$(( $(echo "$rel" | tr -cd '/' | wc -c) + 2 ))
  for _ in $(seq 1 $depth); do rel_up="../$rel_up"; done
  ln -sfn "${rel_up}data/multiview" "$repo/$rel"
  echo "$1/$rel -> ${rel_up}data/multiview"
}

link DIVIDE data/multiview
link CANDY  data/multiview

if [ -f "$ROOT/baselines/CAMERA/data/cub_googlenet_doc2vec_c10.mat" ]; then
  mkdir -p "$SHARED"
  ln -sfn ../../baselines/CAMERA/data/cub_googlenet_doc2vec_c10.mat \
      "$SHARED/cub_googlenet_doc2vec_c10.mat"
  echo "data/multiview/cub_googlenet_doc2vec_c10.mat -> baselines/CAMERA/data/"
fi
