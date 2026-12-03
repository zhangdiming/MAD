from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_paper_protocol import DEFAULT_K, parse_metrics

NAME_RE = re.compile(r"^(?P<method>[^_]+)_(?P<dataset>.+)_rep(?P<rep>\d+)\.log$")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", type=Path, default=HERE.parent / "runs" / "p0_logs")
    ap.add_argument("--spec", type=Path, default=HERE / "p0_runs.yaml")
    ap.add_argument("--out", type=Path, default=HERE.parent / "runs" / "p0_reparsed.jsonl")
    ap.add_argument("--tail-k", type=int, default=DEFAULT_K)
    ap.add_argument("--print-only", action="store_true")
    a = ap.parse_args()

    spec_all = yaml.safe_load(a.spec.read_text())["methods"]
    rows = []

    for f in sorted(a.logs.glob("*.log")):
        m = NAME_RE.match(f.name)
        if not m:
            print(f"skipping log whose filename cannot be parsed: {f.name}", file=sys.stderr)
            continue
        method, dataset, rep = m["method"], m["dataset"], int(m["rep"])
        s = spec_all.get(method)
        if s is None:
            print(f"skipping method absent from the spec: {method}", file=sys.stderr)
            continue

        text = f.read_text(errors="replace")
        head = text.splitlines()[:2]
        rc = next((int(l.split(":", 1)[1]) for l in head if l.startswith("# rc:")), None)
        met, agg = parse_metrics(text, s, k=a.tail_k)

        rows.append({
            "method": method, "dataset": dataset, "cell": "P0_paper_protocol", "seed": rep,
            "status": "ok" if met.get("acc") is not None else "failed",
            "acc": met.get("acc"), "nmi": met.get("nmi"), "ari": met.get("ari"),
            "acc_std": met.get("acc_std"), "agg": agg,
            "seconds": 0.0, "commit": None, "reliability_path": None,
            "note": (f"reparsed from {f.name}"
                     + (f"; rc={rc}" if rc else "")
                     + ("" if s.get("verified") else "; unverified-spec")),
            "log": str(f),
        })

    print(f"{'method':<10}{'dataset':<16}{'ACC':<10}{'+/-std':<9}{'rule':<16}{'status'}")
    for r in rows:
        std = f"{r['acc_std']*100:.2f}" if r.get("acc_std") else "n/a"
        acc = f"{r['acc']*100:.2f}" if r["acc"] is not None else "n/a"
        print(f"  {r['method']:<10}{r['dataset']:<16}{acc:<10}{std:<9}{r['agg']:<16}{r['status']}")

    if not a.print_only:
        a.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
        print(f"\nwritten to {a.out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
