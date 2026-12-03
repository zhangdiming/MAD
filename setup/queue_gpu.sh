#!/usr/bin/env bash
set -u
gpu="${1:?usage: queue_gpu.sh <gpu> <queue file>}"
qfile="${2:?usage: queue_gpu.sh <gpu> <queue file>}"
threads="${3:-12}"
root="${MVL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
qname="$(basename "$qfile" .txt)"
qlog="$root/runs/$qname.queue.log"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
cd "$root" || exit 1

echo "=== queue $qname started $(date '+%F %T') GPU=$gpu" >> "$qlog"
n=0
while IFS= read -r line; do
    case "$line" in ''|'#'*) continue ;; esac
    n=$((n + 1))
    env_name="${line%%|*}"
    rest="${line#*|}"
    extra_env="${rest%%|*}"
    args="${rest#*|}"
    log="$root/runs/$qname.$n.log"
    echo "--- [$n] env=$env_name $(date '+%F %T')" >> "$qlog"
    echo "    env:  ${extra_env:-(none)}" >> "$qlog"
    echo "    args: $args" >> "$qlog"
    conda activate "$env_name" || { echo "    conda activate failed, skipping" >> "$qlog"; continue; }
    env CUDA_VISIBLE_DEVICES="$gpu" \
        OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" \
        OPENBLAS_NUM_THREADS="$threads" NUMEXPR_NUM_THREADS="$threads" \
        $extra_env \
        python -u -m harness.run_grid $args > "$log" 2>&1 < /dev/null
    echo "    exit code $? $(date '+%F %T') log $log" >> "$qlog"
done < "$qfile"
echo "=== queue $qname finished $(date '+%F %T'), $n jobs" >> "$qlog"
