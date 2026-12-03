from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_controls import (CELL_ORDER, DATASETS, PUBLISHED, REFLINES, SHORT,
                              fmt, load_rows, tci)

CLEAN = "Z0_M0_nomis"
RANDOM_SAME_CLASS = ("X1_M0_CMrand", "X4_M0_Srand")


def line_fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0:
        return None
    slope, icept, r, _, _ = stats.linregress(x, y)
    rho = stats.spearmanr(x, y).correlation
    return {"n_cells": int(len(x)), "slope": float(slope), "intercept": float(icept),
            "r2": float(r * r), "spearman": float(rho)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", nargs=3, action="append", required=True,
                    metavar=("LABEL", "CTRL_ARTIFACTS", "RUNS_GLOB"))
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()

    out = ["# Accuracy change against the true pairs, ordered by class damage", "",
           "Change = accuracy in a cell minus accuracy under Z0 (G0's missing mask, true "
           "pairs), in points, paired by seed. Seed level: the published methods averaged "
           "within each seed, then mean, Student t 95% interval and positive seeds; a seed "
           "enters only when every published method has both cells. Cross-class fraction "
           "and partner distance are means over seeds from the block manifest.", ""]
    dump: dict = {}
    for label, root, pattern in a.block:
        root = Path(root)
        rows = load_rows(sorted(glob.glob(pattern)), root.name)
        out += [f"## Block {label} (`{root.name}`)", ""]
        found = False
        for ds in DATASETS:
            mpath = root / ds / "manifest.json"
            if not mpath.exists():
                continue
            man = json.loads(mpath.read_text())
            desc = {**man.get("reference", {}), **man.get("cells", {})}
            if CLEAN not in desc:
                out += [f"{ds}: no Z0 cell in this block; skipped.", ""]
                continue
            seeds = sorted(int(s) for s in desc[CLEAN])

            def acc(m, c, s):
                r = rows.get((m, ds, c, s))
                return None if r is None else 100.0 * r["acc"]

            pub = [m for m in PUBLISHED if any(acc(m, CLEAN, s) is not None for s in seeds)]
            refl = [m for m in REFLINES if any(acc(m, CLEAN, s) is not None for s in seeds)]
            if not pub:
                out += [f"{ds}: Z0 exported but no published-method runs yet; skipped.", ""]
                continue
            found = True
            cells = [c for c in CELL_ORDER if c != CLEAN and c in desc
                     and all(any(acc(m, c, s) is not None for s in seeds) for m in pub)]
            cells.sort(key=lambda c: np.mean([desc[c][s]["cross_class_fraction"]
                                              for s in desc[c]]))
            out += [f"### {ds}", "",
                    "| Cell | Cross-class fraction | Partner distance | Change, seed level | "
                    + " | ".join(pub + refl) + " |",
                    "| --- | --- | --- | --- | " + "--- | " * len(pub + refl)]
            rec = {}
            for c in cells:
                cf = float(np.mean([desc[c][s]["cross_class_fraction"] for s in desc[c]]))
                pdist = float(np.mean([desc[c][s]["relative_partner_distance"] for s in desc[c]]))
                per_seed = []
                for s in seeds:
                    d = [acc(m, c, s) - acc(m, CLEAN, s) for m in pub
                         if acc(m, c, s) is not None and acc(m, CLEAN, s) is not None]
                    if len(d) == len(pub):
                        per_seed.append(float(np.mean(d)))
                mu, lo, hi = tci(per_seed) if per_seed else (float("nan"),) * 3
                by_m = {}
                for m in pub + refl:
                    d = [acc(m, c, s) - acc(m, CLEAN, s) for s in seeds
                         if acc(m, c, s) is not None and acc(m, CLEAN, s) is not None]
                    if d:
                        by_m[m] = {"mean": float(np.mean(d)), "positive": int(sum(x > 0 for x in d)),
                                   "n": len(d)}
                rec[c] = {"cross_class_fraction": cf, "relative_partner_distance": pdist,
                          "change": {"mean": mu, "lo": lo, "hi": hi, "per_seed": per_seed,
                                     "positive": int(sum(x > 0 for x in per_seed))},
                          "by_method": by_m}
                sl = (f"{fmt(mu)} [{fmt(lo)}, {fmt(hi)}] {sum(x > 0 for x in per_seed)}/"
                      f"{len(per_seed)}" if per_seed else "--")
                cols = [f"{fmt(by_m[m]['mean'])}" if m in by_m else "--" for m in pub + refl]
                out.append(f"| {SHORT[c]} | {cf:.3f} | {pdist:.3f} | {sl} | " + " | ".join(cols) + " |")
            out.append("")
            fits = {}
            for name, keep in (("all cells", cells),
                               ("without X1 and X4", [c for c in cells if c not in RANDOM_SAME_CLASS])):
                f = line_fit([rec[c]["cross_class_fraction"] for c in keep],
                             [rec[c]["change"]["mean"] for c in keep])
                fits[name] = f
                if f:
                    out.append(f"- Line, {name} ({f['n_cells']} cells): change = "
                               f"{f['intercept']:+.1f} {f['slope']:+.1f} x cross-class fraction, "
                               f"R^2 = {f['r2']:.2f}, Spearman {f['spearman']:+.2f}.")
            out.append("")
            dump.setdefault(label, {})[ds] = {"methods": pub, "reference_lines": refl,
                                              "cells": rec, "fits": fits}
        if not found:
            out += ["No dataset of this block has Z0 runs yet.", ""]
    print("\n".join(out))
    if a.json:
        a.json.write_text(json.dumps(dump, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
