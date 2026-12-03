#!/usr/bin/env bash
tag="${1:?usage: status_block.sh <tag>}"
cd "$HOME/mvl-degrade" || exit 1
[ -f "runs/launch_$tag.log" ] && { echo "== launcher"; tail -n 2 "runs/launch_$tag.log"; }
for q in sure roll camera divide; do
    f="runs/q_${tag}_$q.queue.log"
    [ -f "$f" ] && { echo "== q_${tag}_$q"; tail -n 3 "$f"; }
done
TAG="$tag" python3 - <<'PY'
import collections, glob, json, os
tag = os.environ["TAG"]
block = f"artifacts_{tag}_ctrl"
ok = collections.Counter(); bad = collections.Counter(); sec = collections.defaultdict(list)
for f in glob.glob(f"runs/ctrl_{tag}_*.jsonl"):
    for line in open(f):
        if not line.strip():
            continue
        r = json.loads(line)
        if os.path.basename(str(r.get("artifacts"))) != block:
            continue
        k = (r["method"], r["dataset"], r["cell"])
        if r.get("status") == "ok":
            ok[k] += 1; sec[(r["method"], r["dataset"])].append(r.get("seconds") or 0)
        else:
            bad[k] += 1
for k in sorted(ok): print("ok    ", *k, ok[k])
for k in sorted(bad): print("NOT OK", *k, bad[k])
for k in sorted(sec): print("mean s", *k, round(sum(sec[k]) / len(sec[k])))
PY
ps -eo pid,etime,cmd | grep -v grep | grep "run_grid.*artifacts_${tag}_ctrl" | cut -c1-160
