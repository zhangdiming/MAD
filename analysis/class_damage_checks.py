from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_controls import fmt, tci
from analyze_controls import load_rows as load_ctrl_rows
from make_tables import BLOCK_METHODS, SIMPLE_METHODS
from make_tables import load_rows as load_grid_rows

MAIN_BLOCK = "r=0.4, q=0.5"
CLEAN = "Z0_M0_nomis"
HELD_OUT = {"C1_M0_N1k5": "nearest neighbour, k=5", "C2_M0_N1k25": "nearest neighbour, k=25",
            "G5_M0_N2": "subgroup permutation"}
MASK_CHECK = ["G0_M0_N0", "G4_M0_N1", *HELD_OUT]
RANDOM_SAME_CLASS = ("X1_M0_CMrand", "X4_M0_Srand")
NEAR_SAME_CLASS = "X5_M0_SNN"
BLOCK_TAG = {"r=0.4, q=0.5": "first", "r=0.2, q=0.5": "r20", "r=0.2, q=0.25": "r20q25",
             "new datasets, r=0.4": "ds2"}
REFLINES = ["S1_singleview", "S2_concat", "S3_completecase"]


def cross_class_fraction(f: Path, y: np.ndarray) -> float:
    z = np.load(f)
    mism, perm = z["mismatched"], z["perm"]
    vs = [v for v in range(mism.shape[1]) if mism[:, v].any()]
    assert len(vs) == 1, f"{f}: expected one mismatched view"
    s = np.flatnonzero(mism[:, vs[0]])
    return float((y[s] != y[perm[s, vs[0]]]).mean())


def held_out(cd: dict, ctrl_root: Path, ctrl_glob: str, grid_root: Path, grid_runs: Path) -> dict:
    ctrl = load_ctrl_rows(sorted(glob.glob(ctrl_glob)), ctrl_root.name)
    grid = load_grid_rows(grid_runs, BLOCK_METHODS["main"] | SIMPLE_METHODS, str(grid_root))
    gacc = {(r["method"], r["dataset"], r["cell"], r["seed"]): 100.0 * r["acc"] for r in grid}
    out = {}
    for ds, rec in cd[MAIN_BLOCK].items():
        if not (grid_root / ds).exists():
            continue
        y = np.asarray(np.load(grid_root / ds / "data.npz")["y"]).ravel()
        seeds = sorted(int(f.stem[4:]) for f in (ctrl_root / ds / CLEAN).glob("seed*.npz"))
        masks_identical = all(
            np.array_equal(np.load(grid_root / ds / c / f"seed{s}.npz")["mask"],
                           np.load(ctrl_root / ds / CLEAN / f"seed{s}.npz")["mask"])
            for c in MASK_CHECK for s in seeds)
        assert masks_identical, f"{ds}: a main-grid mask differs from the true-pairs mask"
        fit = rec["fits"]["without X1 and X4"]
        slope, icept = fit["slope"], fit["intercept"]
        pub = rec["methods"]
        cells = {}
        for c in HELD_OUT:
            ccf = float(np.mean([cross_class_fraction(grid_root / ds / c / f"seed{s}.npz", y)
                                 for s in seeds]))
            per_seed = []
            for s in seeds:
                z0 = [ctrl.get((m, ds, CLEAN, s)) for m in pub]
                g = [gacc.get((m, ds, c, s)) for m in pub]
                assert all(v is not None for v in z0 + g), f"{ds} {c} seed {s}: missing run"
                per_seed.append(float(np.mean([gv - 100.0 * zr["acc"] for gv, zr in zip(g, z0)])))
            mu, lo, hi = tci(per_seed)
            pred = icept + slope * ccf
            cells[c] = {"cross_class_fraction": ccf, "predicted": pred,
                        "observed": {"mean": mu, "lo": lo, "hi": hi, "per_seed": per_seed,
                                     "positive": int(sum(x > 0 for x in per_seed))},
                        "residual": mu - pred, "inside": bool(lo <= pred <= hi)}
        in_fit = [v["change"]["mean"] - (icept + slope * v["cross_class_fraction"])
                  for k, v in rec["cells"].items() if k not in RANDOM_SAME_CLASS]
        out[ds] = {"masks_identical": masks_identical, "slope": slope, "intercept": icept,
                   "cells": cells, "in_fit_residuals": in_fit}
    return out


def refline_slopes(cd: dict) -> dict:
    out = {}
    for label, per_ds in cd.items():
        for ds, rec in per_ds.items():
            row = {}
            for m in rec["methods"] + REFLINES:
                pts = [(v["cross_class_fraction"], v["by_method"][m]["mean"])
                       for k, v in rec["cells"].items()
                       if k not in RANDOM_SAME_CLASS and m in v["by_method"]]
                if len(pts) >= 3:
                    x, yv = zip(*pts)
                    row[m] = float(stats.linregress(x, yv).slope)
            out.setdefault(label, {})[ds] = row
    return out


def compare_with_reflines(cd: dict, slopes: dict, reports: Path) -> dict:
    out = {}
    for label, per_ds in cd.items():
        acc = json.loads((reports / f"ctrl_{BLOCK_TAG[label]}_report.json").read_text())["accuracy"]
        for ds, rec in per_ds.items():
            a = acc[ds]
            seed = rec["fits"]["without X1 and X4"]["slope"]
            true_pub = float(np.mean([a[m][CLEAN] for m in rec["methods"]]))
            refs = {m: (slopes[label][ds][m], a[m][CLEAN]) for m in REFLINES if m in slopes[label][ds]}
            out.setdefault(label, {})[ds] = {
                "seed_slope": seed, "seed_true_acc": true_pub,
                "seed_relative": seed / true_pub,
                "ref": {m: {"slope": s, "true_acc": z, "relative": s / z} for m, (s, z) in refs.items()},
                "steeper_points": bool(seed < min(s for s, _ in refs.values())),
                "steeper_relative": bool(seed / true_pub < min(s / z for s, z in refs.values()))}
    return out


def without_near_same_class(cd: dict, ho: dict) -> dict:
    out = {}
    for ds, rec in cd[MAIN_BLOCK].items():
        pts = [(v["cross_class_fraction"], v["change"]["mean"]) for k, v in rec["cells"].items()
               if k not in RANDOM_SAME_CLASS and k != NEAR_SAME_CLASS]
        if NEAR_SAME_CLASS not in rec["cells"] or len(pts) < 3:
            continue
        x, yv = zip(*pts)
        r = stats.linregress(x, yv)
        full = rec["fits"]["without X1 and X4"]
        out[ds] = {"with": {"slope": full["slope"], "intercept": full["intercept"], "r2": full["r2"]},
                   "without": {"slope": float(r.slope), "intercept": float(r.intercept),
                               "r2": float(r.rvalue ** 2), "n_cells": len(pts)},
                   "near_same_class_vs_true": rec["cells"][NEAR_SAME_CLASS]["change"]["mean"]}
        pool = [(v["cross_class_fraction"], v["change"]["mean"]) for k, v in rec["cells"].items()
                if k not in RANDOM_SAME_CLASS]
        pool += [(v["cross_class_fraction"], v["observed"]["mean"])
                 for v in ho.get(ds, {}).get("cells", {}).values()]
        x = np.array([p[0] for p in pool]); yv = np.array([p[1] for p in pool])
        sse1 = float(((yv - np.polyval(np.polyfit(x, yv, 1), x)) ** 2).sum())
        sse2 = float(((yv - np.polyval(np.polyfit(x, yv, 2), x)) ** 2).sum())
        dof = len(x) - 3
        F = (sse1 - sse2) / (sse2 / dof)
        out[ds]["shape"] = {"n_cells": len(x), "sse_line": sse1, "sse_quadratic": sse2,
                            "F": F, "dof": dof, "p": float(stats.f.sf(F, 1, dof))}
    return out


def leave_one_out(cd: dict) -> dict:
    out = {}
    for label, per_ds in cd.items():
        for ds, rec in per_ds.items():
            pts = sorted((v["cross_class_fraction"], v["change"]["mean"], k)
                         for k, v in rec["cells"].items() if k not in RANDOM_SAME_CLASS)
            x = [p[0] for p in pts]; yv = [p[1] for p in pts]
            full = rec["fits"]["without X1 and X4"]
            assert abs(float(stats.linregress(x, yv).slope) - full["slope"]) < 1e-9
            low = stats.linregress(x[1:], yv[1:])
            others = [float(stats.linregress(x[:i] + x[i + 1:], yv[:i] + yv[i + 1:]).slope)
                      for i in range(1, len(x))]
            out.setdefault(label, {})[ds] = {
                "n_cells": len(x), "cells": [p[2] for p in pts], "slope": full["slope"],
                "lowest": {"cell": pts[0][2], "cross_class_fraction": x[0], "change": yv[0]},
                "without_lowest": {"slope": float(low.slope), "intercept": float(low.intercept),
                                   "r2": float(low.rvalue ** 2), "x_min": x[1], "x_max": x[-1]},
                "without_other": {"min": min(others), "max": max(others),
                                  "max_abs_change": max(abs(s - full["slope"]) for s in others)}}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--class-damage", type=Path, required=True)
    ap.add_argument("--ctrl-artifacts", type=Path, required=True,
                    help="artefact root of the first control block (holds Z0)")
    ap.add_argument("--ctrl-runs", required=True, help="glob of the control run records")
    ap.add_argument("--grid-artifacts", type=Path, required=True, help="main-grid artefact root")
    ap.add_argument("--grid-runs", type=Path, required=True, help="directory of grid_*.jsonl")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()

    cd = json.loads(a.class_damage.read_text())
    ho = held_out(cd, a.ctrl_artifacts, a.ctrl_runs, a.grid_artifacts, a.grid_runs)
    rs = refline_slopes(cd)
    cmp_ref = compare_with_reflines(cd, rs, a.class_damage.parent)
    nx5 = without_near_same_class(cd, ho)
    loo = leave_one_out(cd)

    out = ["# Checks of the class-damage lines with cells outside the fit", "",
           f"## 1. Held-out main-grid cells, block `{MAIN_BLOCK}`", "",
           "Line: least squares without X1 and X4 (class_damage.json). Observed: change "
           "against the true pairs on the same mask, published methods averaged within each "
           "seed, mean with Student t 95% interval and positive seeds.", "",
           "| Dataset | Cell | Cross-class fraction | Predicted | Observed | Residual | Inside |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for ds, r in ho.items():
        for c, v in r["cells"].items():
            o = v["observed"]
            out.append(f"| {ds} | {c.split('_')[0]} ({HELD_OUT[c]}) | {v['cross_class_fraction']:.3f} | "
                       f"{fmt(v['predicted'])} | {fmt(o['mean'])} [{fmt(o['lo'])}, {fmt(o['hi'])}] "
                       f"{o['positive']}/{len(o['per_seed'])} | {fmt(v['residual'])} | "
                       f"{'yes' if v['inside'] else 'no'} |")
    out.append("")
    for ds, r in ho.items():
        out.append(f"{ds}: masks identical to Z0 in every seed: {r['masks_identical']}; residuals "
                   "of the cells in the fit: " + ", ".join(fmt(x) for x in r["in_fit_residuals"]))
    out += ["", "## 2. Slopes of each method's and each reference line's own line", "",
            "| Block | Dataset | " + " | ".join(["CAMERA", "DIVIDE", "ROLL", "SURE"] + REFLINES) + " |",
            "| --- | --- | " + "--- | " * 7]
    for label, per_ds in rs.items():
        for ds, row in per_ds.items():
            out.append(f"| {label} | {ds} | " + " | ".join(
                fmt(row[m]) if m in row else "--"
                for m in ["CAMERA", "DIVIDE", "ROLL", "SURE"] + REFLINES) + " |")
    out += ["", "## 3. Seed-level line against the reference lines", "",
            "Relative: slope divided by the line's accuracy with the true pairs.", "",
            "| Block | Dataset | Seed slope | Seed relative | Reference relative | Steeper (points / relative) |",
            "| --- | --- | --- | --- | --- | --- |"]
    for label, per_ds in cmp_ref.items():
        for ds, c in per_ds.items():
            out.append(f"| {label} | {ds} | {fmt(c['seed_slope'])} | {c['seed_relative']:+.3f} | "
                       + ", ".join(f"{v['relative']:+.3f}" for v in c["ref"].values())
                       + f" | {'yes' if c['steeper_points'] else 'no'} / "
                       f"{'yes' if c['steeper_relative'] else 'no'} |")
    out += ["", f"## 4. Lines at `{MAIN_BLOCK}` without the near same-class cell", "",
            "| Dataset | Slope with | Slope without | Intercept without | R^2 without | X5 vs true "
            "| Pooled cells | Quadratic F | p |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for ds, v in nx5.items():
        out.append(f"| {ds} | {fmt(v['with']['slope'])} | {fmt(v['without']['slope'])} | "
                   f"{fmt(v['without']['intercept'])} | {v['without']['r2']:.2f} | "
                   f"{fmt(v['near_same_class_vs_true'])} | {v['shape']['n_cells']} | "
                   f"{v['shape']['F']:.2f} | {v['shape']['p']:.3f} |")
    out += ["", "## 5. Every line without one cell", "",
            "| Block | Dataset | Cells | Slope | Lowest cell (x) | Slope without it | Intercept | R^2 "
            "| x left | Without any other cell |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for label, per_ds in loo.items():
        for ds, v in per_ds.items():
            w, lo = v["without_lowest"], v["lowest"]
            out.append(f"| {label} | {ds} | {v['n_cells']} | {fmt(v['slope'])} | "
                       f"{lo['cell'].split('_')[0]} ({lo['cross_class_fraction']:.3f}) | {fmt(w['slope'])} | "
                       f"{fmt(w['intercept'])} | {w['r2']:.2f} | {w['x_min']:.3f}-{w['x_max']:.3f} | "
                       f"{fmt(v['without_other']['min'])} to {fmt(v['without_other']['max'])} |")
    print("\n".join(out))
    if a.json:
        a.json.write_text(json.dumps({"held_out": ho, "slopes": rs, "reference_comparison": cmp_ref,
                                      "without_near_same_class": nx5, "leave_one_out": loo}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
