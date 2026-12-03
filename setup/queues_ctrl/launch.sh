#!/usr/bin/env bash
set -u
threads="${1:-10}"
root="$HOME/mvl-degrade"
here="$root/run/ctrl"
cd "$root" || exit 1
mapfile -t free < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
                    | awk -F', ' '$2 < 1000 {print $1}')
queues=(q_sure.txt q_roll.txt q_camera.txt q_divide.txt)
if [ "${#free[@]}" -lt "${#queues[@]}" ]; then
    echo "only ${#free[@]} free GPU(s): ${free[*]:-none}; need ${#queues[@]}. Nothing started." >&2
    exit 2
fi
for i in "${!queues[@]}"; do
    g="${free[$i]}"; q="${queues[$i]}"
    setsid nohup bash "$root/setup/queue_gpu.sh" "$g" "$here/$q" "$threads" > /dev/null 2>&1 < /dev/null &
    echo "started $q on GPU $g (pid $!)"
done
