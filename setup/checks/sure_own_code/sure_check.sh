#!/usr/bin/env bash
set -u
gpu="${1:?gpu}"; waitq="${2:?queue file name to wait for}"; plan="${3:?plan BA or C}"
root="$HOME/mvl-degrade"
cd "$root" || exit 1
source "$HOME/miniconda3/etc/profile.d/conda.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
t=10
tsv="$root/runs/sure_own_check.tsv"

esc=$(printf '%s' "$waitq" | sed 's/\./\\./g')
while pgrep -f "[q]ueue_gpu.sh $gpu .*$esc" > /dev/null; do sleep 120; done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu")
if [ "$used" -ge 1000 ]; then echo "$(date '+%F %T') card $gpu busy (${used} MiB); stopping"; exit 2; fi
echo "$(date '+%F %T') $waitq finished; card $gpu free; plan $plan"

own_run() {
    local log="$root/runs/sure_own_$1_rep$4.log" t0 t1 line
    t0=$(date +%s)
    echo "$(date '+%F %T') own code $1 rep$4: --aligned-prop $2 --complete-prop $3"
    ( cd baselines/SURE && conda activate mvl-legacy && \
      env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=$t MKL_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t \
          NUMEXPR_NUM_THREADS=$t python -u run.py --data 3 --gpu "$gpu" --settings 2 \
          --aligned-prop "$2" --complete-prop "$3" ) > "$log" 2>&1 < /dev/null
    t1=$(date +%s)
    line=$(grep -o 'Clustering: acc=[0-9.]*, nmi=[0-9.]*, ari=[0-9.]*' "$log" | tail -n 1)
    if [ -z "$line" ]; then
        f=$(ls -t baselines/SURE/log/NoisyMNIST-30000/ | head -n 1)
        line=$(grep -o 'Clustering: acc=[0-9.]*, nmi=[0-9.]*, ari=[0-9.]*' \
               "baselines/SURE/log/NoisyMNIST-30000/$f" | tail -n 1)
    fi
    [ -f "$tsv" ] || printf 'config\trep\tacc\tnmi\tari\tseconds\n' > "$tsv"
    printf '%s\t%s\t%s\t%s\n' "$1" "$4" \
        "$(echo "$line" | sed -E 's/Clustering: acc=([0-9.]*), nmi=([0-9.]*), ari=([0-9.]*)/\1\t\2\t\3/')" \
        "$((t1 - t0))" >> "$tsv"
    echo "$(date '+%F %T')   -> ${line:-no result line found}"
}

case "$plan" in
BA)
    q="$root/run/ctrl/ds2_chk/q_ds2chk_adapter.txt"
    cat > "$q" <<'EOF'
mvl-legacy|MVL_SURE_SKIP_MIDDLE_EVAL=1 MVL_RELIABILITY=1|--artifacts ./artifacts_ds2_chk --repos ./baselines --methods SURE --datasets NoisyMNIST --cells Z0_M0_nomis --out ./runs/chk_ds2_sure_nomis.jsonl --workdir ./runs/work_chk_ds2 --resume
EOF
    echo "$(date '+%F %T') B: adapter on Z0_M0_nomis"
    bash "$root/setup/queue_gpu.sh" "$gpu" "$q" "$t"
    echo "$(date '+%F %T') B done: $(grep -c '"status": "ok"' runs/chk_ds2_sure_nomis.jsonl 2>/dev/null) ok rows"
    own_run A_missing_only 1.0 0.2 0
    own_run A_missing_only 1.0 0.2 1
    ;;
C)
    own_run C_g0_makeup 0.1 0.111 0
    own_run C_g0_makeup 0.1 0.111 1
    ;;
A[0-9]*)
    rep="${plan#A}"
    sleep $(( (rep % 10) * 5 ))
    own_run A_missing_only 1.0 0.2 "$rep"
    ;;
*) echo "unknown plan $plan"; exit 1 ;;
esac
echo "$(date '+%F %T') plan $plan done"
