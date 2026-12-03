#!/usr/bin/env bash
set -u
tag="${1:?usage: launch_block.sh <tag> [threads] [--wait]}"
threads="${2:-10}"
wait_first="${3:-}"
root="$HOME/mvl-degrade"
qd="$root/run/ctrl/$tag"
cd "$root" || exit 1
mapfile -t queues < <(cd "$qd" 2>/dev/null && ls q_"${tag}"_*.txt 2>/dev/null)
[ "${#queues[@]}" -gt 0 ] || { echo "no queue files q_${tag}_*.txt in $qd" >&2; exit 1; }

free_gpus() {
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | awk -F', ' '$2 < 1000 {print $1}'
}

if [ "$wait_first" = "--wait" ]; then
    t0=$(date +%s)
    while :; do
        busy=$(pgrep -fc "[q]ueue_gpu.sh " || true)
        nfree=$(free_gpus | wc -l)
        echo "$(date '+%F %T') queues running: ${busy:-0}, free GPUs: $nfree"
        if [ "${busy:-0}" -eq 0 ] && [ "$nfree" -ge "${#queues[@]}" ]; then
            break
        fi
        if [ $(( $(date +%s) - t0 )) -gt 43200 ]; then
            echo "gave up after 12 h; nothing started" >&2
            exit 3
        fi
        sleep 300
    done
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
mapfile -t free < <(free_gpus)
if [ "${#free[@]}" -lt "${#queues[@]}" ]; then
    echo "only ${#free[@]} free GPU(s): ${free[*]:-none}; need ${#queues[@]}. Nothing started." >&2
    exit 2
fi
for i in "${!queues[@]}"; do
    g="${free[$i]}"; q="${queues[$i]}"
    setsid nohup bash "$root/setup/queue_gpu.sh" "$g" "$qd/$q" "$threads" > /dev/null 2>&1 < /dev/null &
    echo "$(date '+%F %T') started $q on GPU $g (pid $!)"
done
