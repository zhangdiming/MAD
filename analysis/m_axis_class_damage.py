from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_controls import fmt, tci
from make_tables import BLOCK_METHODS, SIMPLE_METHODS, load_rows

PAIRS = [("G1_M1_N0", "G0_M0_N0", "label-dependent missing, uniform mismatch"),
         ("G2_M2_N0", "G0_M0_N0", "feature-dependent missing, uniform mismatch"),
         ("G6_M1_N1", "G4_M0_N1", "label-dependent missing, nearest-neighbour mismatch"),
         ("G7_M2_N1", "G4_M0_N1", "feature-dependent missing, nearest-neighbour mismatch")]
PUBLISHED = ["CAMERA", "DIVIDE", "ROLL", "SURE"]
RANDOM_SAME_CLASS = ("X1_M0_CMrand", "X4_M0_Srand")


def cross_class_fraction(f: Path, y: np.ndarray) -> float:
    z = np.load(f)
    mism, perm = z["mismatched"], z["perm"]
    vs = [v for v in range(mism.shape[1]) if mism[:, v].any()]
    assert len(vs) == 1, f"{f}: expected one mismatched view"
    s = np.flatnonzero(mism[:, vs[0]])
    return float((y[s] != y[perm[s, vs[0]]]).mean())


def method_slope(cells: dict, m: str) -> float | None:
    pts = [(c["cross_class_fraction"], c["by_method"][m]["mean"]) for k, c in cells.items()
           if k not in RANDOM_SAME_CLASS and m in c["by_method"]]
    if len(pts) < 3:
        return None
    x, yv = zip(*pts)
    return float(stats.linregress(x, yv).slope)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, required=True, help="main-grid artefact root")
    ap.add_argument("--runs", type=Path, required=True, help="directory of grid_*.jsonl")
    ap.add_argument("--class-damage", type=Path, required=True,
                    help="JSON written by analysis/class_damage.py")
    ap.add_argument("--block", default="r=0.4, q=0.5",
                    help="block label in that JSON at the main grid's rate setting")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()

    cd = json.loads(a.class_damage.read_text())[a.block]
    rows = load_rows(a.runs, BLOCK_METHODS["main"] | SIMPLE_METHODS, str(a.artifacts))
    acc = {(r["method"], r["dataset"], r["cell"], r["seed"]): 100.0 * r["acc"] for r in rows}

    out = ["# M-axis effects and the shift in class damage", "",
           f"Main grid (`{a.artifacts.name}`); class-damage slopes from the control block "
           f"`{a.block}`. Changes in accuracy points, paired by seed. Seed level: published "
           "methods averaged within each seed, then mean, Student t 95% interval, positive "
           "seeds. Predicted = slope x shift in cross-class fraction; remainder = observed - "
           "predicted (with the slope that leaves out X1 and X4).", ""]
    dump: dict = {}
    for ds, rec in cd.items():
        root = a.artifacts / ds
        if not root.exists():
            continue
        y = np.asarray(np.load(root / "data.npz")["y"]).ravel()
        seeds = sorted({int(f.stem[4:]) for f in (root / "G0_M0_N0").glob("seed*.npz")})
        frac = {c: {s: cross_class_fraction(root / c / f"seed{s}.npz", y) for s in seeds}
                for c in {c for p in PAIRS for c in p[:2]}}
        pub = [m for m in PUBLISHED if all((m, ds, c, s) in acc for p in PAIRS
                                           for c in p[:2] for s in seeds)]
        refl = [m for m in sorted(SIMPLE_METHODS) if all((m, ds, c, s) in acc for p in PAIRS
                                                         for c in p[:2] for s in seeds)]
        sl_all = rec["fits"]["all cells"]["slope"]
        sl_red = rec["fits"]["without X1 and X4"]["slope"]
        m_slope = {m: method_slope(rec["cells"], m) for m in pub + refl}

        out += [f"## {ds}", "",
                f"Class-damage slopes, seed level: {sl_red:+.1f} (without X1 and X4) and "
                f"{sl_all:+.1f} (all cells) points per unit of cross-class fraction. Per method "
                "(without X1 and X4): " + ", ".join(
                    f"{m} {m_slope[m]:+.1f}" for m in pub + refl if m_slope[m] is not None) + ".",
                "",
                "| M cell vs partner | Cross-class fraction, partner -> M cell | Observed | "
                "Predicted from class damage | Remainder |",
                "| --- | --- | --- | --- | --- |"]
        dd = {}
        for mc, base, what in PAIRS:
            shift = [frac[mc][s] - frac[base][s] for s in seeds]
            obs = [float(np.mean([acc[(m, ds, mc, s)] - acc[(m, ds, base, s)] for m in pub]))
                   for s in seeds]
            rem = [o - sl_red * d for o, d in zip(obs, shift)]
            mo, lo, hi = tci(obs)
            mr, rlo, rhi = tci(rem)
            ms = float(np.mean(shift))
            out.append(
                f"| {mc.split('_')[0]} vs {base.split('_')[0]} ({what}) | "
                f"{np.mean(list(frac[base].values())):.3f} -> {np.mean(list(frac[mc].values())):.3f} | "
                f"{fmt(mo)} [{fmt(lo)}, {fmt(hi)}] {sum(x > 0 for x in obs)}/{len(obs)} | "
                f"{fmt(sl_red * ms)} ({fmt(sl_all * ms)}) | "
                f"{fmt(mr)} [{fmt(rlo)}, {fmt(rhi)}] {sum(x > 0 for x in rem)}/{len(rem)} |")
            per_m = {}
            for m in pub + refl:
                o = [acc[(m, ds, mc, s)] - acc[(m, ds, base, s)] for s in seeds]
                p = None if m_slope[m] is None else [m_slope[m] * d for d in shift]
                per_m[m] = {"observed": float(np.mean(o)),
                            "predicted": None if p is None else float(np.mean(p)),
                            "remainder": None if p is None else float(np.mean(o) - np.mean(p)),
                            "slope": m_slope[m]}
            dd[mc] = {"partner": base, "shift_per_seed": shift, "observed_per_seed": obs,
                      "remainder_per_seed": rem,
                      "observed": {"mean": mo, "lo": lo, "hi": hi},
                      "predicted": {"without_X1_X4": sl_red * ms, "all_cells": sl_all * ms},
                      "remainder": {"mean": mr, "lo": rlo, "hi": rhi},
                      "by_method": per_m}
        out.append("")
        out += ["Per method: observed / predicted from the method's own slope / remainder.", "",
                "| M cell | " + " | ".join(pub + refl) + " |",
                "| --- | " + "--- | " * len(pub + refl)]
        for mc, _, _ in PAIRS:
            cols = []
            for m in pub + refl:
                v = dd[mc]["by_method"][m]
                cols.append(f"{fmt(v['observed'])} / {fmt(v['predicted'])} / {fmt(v['remainder'])}"
                            if v["predicted"] is not None else f"{fmt(v['observed'])} / -- / --")
            out.append(f"| {mc.split('_')[0]} | " + " | ".join(cols) + " |")
        out.append("")
        dump[ds] = {"methods": pub, "reference_lines": refl,
                    "slopes": {"without_X1_X4": sl_red, "all_cells": sl_all, "by_method": m_slope},
                    "cross_class_fraction": frac, "pairs": dd}
    print("\n".join(out))
    if a.json:
        a.json.write_text(json.dumps(dump, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
