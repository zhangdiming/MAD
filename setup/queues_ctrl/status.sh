#!/usr/bin/env bash
cd "$HOME/mvl-degrade" || exit 1
for q in q_sure q_roll q_camera q_divide; do
    [ -f runs/$q.queue.log ] && { echo "== $q"; tail -n 3 runs/$q.queue.log; }
done
python3 - <<'PY'
import glob, json, collections
c = collections.Counter(); bad = collections.Counter()
for f in glob.glob("runs/ctrl_*.jsonl"):
    for line in open(f):
        if line.strip():
            r = json.loads(line)
            if str(r.get("artifacts", "")).rstrip("/").split("/")[-1] != "artifacts_ctrl":
                continue
            (c if r.get("status") == "ok" else bad)[(r["method"], r["dataset"], r["cell"])] += 1
for k in sorted(c): print("ok    ", *k, c[k])
for k in sorted(bad): print("NOT OK", *k, bad[k])
PY
ps -eo pid,etime,cmd | grep -v grep | grep "run_grid.*artifacts_ctrl" | cut -c1-160
