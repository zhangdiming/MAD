#!/usr/bin/env bash
set -u
gpu="${1:?gpu}"; method="${2:?method}"; ds="${3:?dataset}"; queue="${4:?queue file}"
root="$HOME/mvl-degrade"
py="$HOME/miniconda3/envs/mvl-mid/bin/python"
out="$root/runs/p0_ds2_${method}_${ds}.jsonl"
verdict="$root/runs/p0_ds2_verdict_${method}_${ds}.txt"
cd "$root" || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
t=10
echo "$(date '+%F %T') gate $method/$ds on GPU $gpu"
env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=$t MKL_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t \
    NUMEXPR_NUM_THREADS=$t "$py" -u analysis/run_paper_protocol.py --methods "$method" \
    --datasets "$ds" --out "$out" --logdir "$root/runs/p0_logs_ds2" --resume < /dev/null
rc=$?
echo "$(date '+%F %T') gate finished (exit $rc)"

"$py" - "$out" "$method" "$ds" "$verdict" <<'EOF'
import json, sys
import yaml
out, m, ds, vpath = sys.argv[1:]
rows = [json.loads(l) for l in open(out) if l.strip()]
rows = [r for r in rows if r["method"] == m and r["dataset"] == ds]
ok = [r["acc"] for r in rows if r.get("status") == "ok" and r.get("acc") is not None]
ref = yaml.safe_load(open("analysis/reference/published.yaml"))[m]["datasets"][ds]
if not ok:
    v = f"no-run {m} {ds}: {len(rows)} row(s), statuses {sorted({r.get('status') for r in rows})}"
else:
    mean = 100 * sum(ok) / len(ok)
    d = mean - float(ref["acc"])
    v = (f"{'pass' if abs(d) <= 2.0 else 'fail'} {m} {ds}: ACC {mean:.2f} over {len(ok)} run(s) "
         f"[{', '.join(f'{100 * a:.2f}' for a in ok)}], paper {ref['acc']}, difference {d:+.2f}")
open(vpath, "w").write(v + "\n")
print(v)
EOF

if grep -q '^pass ' "$verdict" 2>/dev/null; then
    echo "$(date '+%F %T') gate passed; starting $queue on GPU $gpu"
    exec bash "$root/setup/queue_gpu.sh" "$gpu" "$queue" "$t"
fi
echo "$(date '+%F %T') gate not passed; control queue not started"
