from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

GATE = re.compile(r"^(pass|fail)\S* (\S+) (\S+): ACC ([\d.]+) over (\d+) run\(s\) \[([^\]]*)\], "
                  r"paper ([\d.]+), difference ([+-][\d.]+)")


def summary(xs) -> dict:
    a = np.asarray(xs, dtype=float)
    return {"n": int(a.size), "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else None,
            "min": float(a.min()), "max": float(a.max()), "values": a.tolist()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", type=Path, default=Path("gates"))
    ap.add_argument("--own", type=Path, default=Path("runs/sure_own_check.tsv"))
    ap.add_argument("--adapter", type=Path, default=Path("runs/chk_ds2_sure_nomis.jsonl"))
    ap.add_argument("--block-report", type=Path, default=Path("reports/ctrl_ds2_report.json"))
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()

    gates = []
    for f in sorted(a.gates.glob("p0_ds2_verdict_*.txt")):
        m = GATE.match(f.read_text().strip())
        assert m, f
        gates.append({"method": m[2], "dataset": m[3], "passed": m[1] == "pass", "acc": float(m[4]),
                      "runs": int(m[5]), "paper": float(m[7]), "difference": float(m[8])})

    own: dict = {}
    with a.own.open() as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            own.setdefault(row["config"], []).append(100.0 * float(row["acc"]))
    adapter = [100.0 * json.loads(line)["acc"] for line in a.adapter.read_text().splitlines()
               if line.strip() and json.loads(line)["status"] == "ok"]
    rep = json.loads(a.block_report.read_text())
    unif = rep["accuracy"]["NoisyMNIST"]["SURE"]["G0_M0_N0"]

    out = {"gates": gates,
           "sure_own_missing_only": summary(own["A_missing_only"]),
           "sure_adapter_missing_only": summary(adapter),
           "sure_own_g0_makeup": summary(own["C_g0_makeup"]),
           "sure_adapter_uniform": unif}
    out["missing_only_difference"] = (out["sure_own_missing_only"]["mean"]
                                      - out["sure_adapter_missing_only"]["mean"])

    lines = ["# Reproduction gates of the new datasets, and the SURE own-code check", "",
             "| Method | Dataset | Result | Accuracy | Runs | Published | Difference |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for g in gates:
        lines.append(f"| {g['method']} | {g['dataset']} | {'pass' if g['passed'] else 'fail'} | "
                     f"{g['acc']:.2f} | {g['runs']} | {g['paper']:.2f} | {g['difference']:+.2f} |")
    s = out
    lines += ["", "SURE on NoisyMNIST, accuracy (%):", "",
              "| Setting | Code | Runs | Mean | SD | Range |", "| --- | --- | --- | --- | --- | --- |"]
    for label, code, k in (("views missing, no mismatch", "SURE's own code", "sure_own_missing_only"),
                           ("views missing, no mismatch", "adapter (seeds)", "sure_adapter_missing_only"),
                           ("make-up of uniform shuffling, aligned pairs known", "SURE's own code",
                            "sure_own_g0_makeup")):
        r = s[k]
        sd = f"{r['sd']:.1f}" if r["sd"] is not None else "--"
        lines.append(f"| {label} | {code} | {r['n']} | {r['mean']:.1f} | {sd} | "
                     f"{r['min']:.1f}-{r['max']:.1f} |")
    lines += ["", f"Adapter under uniform shuffling (block report, mean over seeds): {unif:.1f}.",
              f"Own code minus adapter, views missing only: {s['missing_only_difference']:+.1f}."]
    print("\n".join(lines))
    if a.json:
        a.json.write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
