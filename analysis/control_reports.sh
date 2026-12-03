#!/usr/bin/env bash
set -euo pipefail
PY="${PY:-python}"
here="$(cd "$(dirname "$0")" && pwd)"
ctrl="$(cd "$here/../../raw-results/control" && pwd)"
out="$ctrl/reports"
mkdir -p "$out"
cd "$ctrl"

blocks=(
  "first|artifacts_ctrl|runs/ctrl_*.jsonl|r=0.4, q=0.5"
  "r20|artifacts_r20_ctrl|runs/ctrl_r20_*.jsonl|r=0.2, q=0.5"
  "r20q25|artifacts_r20q25_ctrl|runs/ctrl_r20q25_*.jsonl|r=0.2, q=0.25"
  "ds2|artifacts_ds2_ctrl|runs/ctrl_ds2_*.jsonl|new datasets, r=0.4"
)
cd_args=()
cmp_args=()
done_tags=" "
for b in "${blocks[@]}"; do
    IFS='|' read -r tag root pattern label <<< "$b"
    if [ ! -d "$root" ] || ! ls $pattern > /dev/null 2>&1; then
        echo "block $tag: no records in raw-results/control; skipped"
        continue
    fi
    "$PY" "$here/analyze_controls.py" --runs ../runs --ctrl-artifacts "$root" \
        --ctrl-runs "$pattern" --reference rerun --json "$out/ctrl_${tag}_report.json" \
        > "$out/ctrl_${tag}_report.md"
    cd_args+=(--block "$label" "$root" "$pattern")
    cmp_args+=("$label=$out/ctrl_${tag}_report.json")
    done_tags+="$tag "
    echo "block $tag: report written"
done
"$PY" "$here/class_damage.py" "${cd_args[@]}" --json "$out/class_damage.json" \
    > "$out/class_damage.md"
"$PY" "$here/m_axis_class_damage.py" --artifacts ../artifacts --runs ../runs \
    --class-damage "$out/class_damage.json" --json "$out/m_axis_class_damage.json" \
    > "$out/m_axis_class_damage.md"
"$PY" "$here/class_damage_checks.py" --class-damage "$out/class_damage.json" \
    --ctrl-artifacts artifacts_ctrl --ctrl-runs 'runs/ctrl_*.jsonl' \
    --grid-artifacts ../artifacts --grid-runs ../runs \
    --json "$out/class_damage_checks.json" > "$out/class_damage_checks.md"
if [[ "$done_tags" == *" r20 "* && "$done_tags" == *" r20q25 "* ]]; then
    "$PY" "$here/compare_mismatch_fraction.py" --class-damage "$out/class_damage.json" \
        --high "r=0.2, q=0.5" artifacts_r20_ctrl 'runs/ctrl_r20_*.jsonl' \
        --low "r=0.2, q=0.25" artifacts_r20q25_ctrl 'runs/ctrl_r20q25_*.jsonl' \
        --json "$out/mismatch_fraction.json" > "$out/mismatch_fraction.md"
else
    echo "mismatch-fraction comparison skipped: needs blocks r20 and r20q25"
fi
if [[ "$done_tags" == *" ds2 "* ]]; then
    "$PY" "$here/adapter_checks.py" --gates gates --own runs/sure_own_check.tsv \
        --adapter runs/chk_ds2_sure_nomis.jsonl --block-report "$out/ctrl_ds2_report.json" \
        --json "$out/adapter_checks.json" > "$out/adapter_checks.md"
else
    echo "adapter checks skipped: need block ds2"
fi
"$PY" "$here/compare_control_blocks.py" "${cmp_args[@]}" > "$out/ctrl_blocks.md"
echo "reports in $out"
