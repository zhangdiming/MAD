from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_controls import PUBLISHED, REFLINES, fmt, load_rows, tci

CORE = ["G0_M0_N0", "G4_M0_N1", "X2_M0_XNN", "X3_M0_Xrand"]
CLEAN = "Z0_M0_nomis"


def slope(x, y) -> float:
    return float(stats.linregress(x, y).slope)


def same_inputs(a: Path, b: Path) -> bool:
    za, zb = np.load(a), np.load(b)
    return sorted(za.files) == sorted(zb.files) and all(np.array_equal(za[k], zb[k]) for k in za.files)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--class-damage", type=Path, required=True)
    ap.add_argument("--high", nargs=3, required=True, metavar=("LABEL", "CTRL_ARTIFACTS", "RUNS_GLOB"))
    ap.add_argument("--low", nargs=3, required=True, metavar=("LABEL", "CTRL_ARTIFACTS", "RUNS_GLOB"))
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()

    cd = json.loads(a.class_damage.read_text())
    blocks = {}
    for key, (label, root, pattern) in (("high", a.high), ("low", a.low)):
        root = Path(root)
        blocks[key] = {"label": label, "root": root,
                       "rows": load_rows(sorted(glob.glob(pattern)), root.name)}

    out = ["# Halving the mismatched pairs: does the class-damage slope halve?", "",
           f"Blocks: `{a.high[0]}` (`{a.high[1]}`) and `{a.low[0]}` (`{a.low[1]}`). "
           "Slope = least-squares slope of the change in accuracy against the true pairs on the "
           "cross-class fraction, over the cells " + ", ".join(c.split("_")[0] for c in CORE) +
           ". Test quantity = slope(low) - ratio x slope(high), with ratio = q(low)/q(high); zero "
           "when every class-changing pair costs the same. Mean, Student t 95% interval and "
           "positive seeds over seeds paired across the blocks.", ""]
    dump: dict = {}
    for ds in cd[a.high[0]]:
        if ds not in cd[a.low[0]]:
            continue
        info = {}
        for key, b in blocks.items():
            man = json.loads((b["root"] / ds / "manifest.json").read_text())
            desc = {**man.get("reference", {}), **man.get("cells", {})}
            seeds = sorted(int(s) for s in desc[CLEAN])
            info[key] = {"desc": desc, "seeds": seeds}
        qh = float(a.high[0].split("q=")[1])
        ql = float(a.low[0].split("q=")[1])
        ratio = ql / qh
        seeds = sorted(set(info["high"]["seeds"]) & set(info["low"]["seeds"]))
        methods = [m for m in PUBLISHED if all((m, ds, c, s) in blocks[k]["rows"]
                                               for k in blocks for c in CORE + [CLEAN] for s in seeds)]
        refl = [m for m in REFLINES if all((m, ds, c, s) in blocks[k]["rows"]
                                           for k in blocks for c in CORE + [CLEAN] for s in seeds)]

        def acc(k, m, c, s):
            return 100.0 * blocks[k]["rows"][(m, ds, c, s)]["acc"]

        def xfrac(k):
            d = info[k]["desc"]
            return [float(np.mean([d[c][s]["cross_class_fraction"] for s in d[c]])) for c in CORE]

        per = {}
        for k in blocks:
            x = xfrac(k)
            per[k] = {}
            for m in methods + refl:
                per[k][m] = [slope(x, [acc(k, m, c, s) - acc(k, m, CLEAN, s) for c in CORE])
                             for s in seeds]
            per[k]["seed level"] = [slope(x, [np.mean([acc(k, m, c, s) - acc(k, m, CLEAN, s)
                                                       for m in methods]) for c in CORE])
                                    for s in seeds]

        def xfrac_own(k, s):
            d = info[k]["desc"]
            return [float(d[c][str(s)]["cross_class_fraction"]) for c in CORE]

        own = {k: np.array([slope(xfrac_own(k, s),
                                  [np.mean([acc(k, m, c, s) - acc(k, m, CLEAN, s) for m in methods])
                                   for c in CORE]) for s in seeds]) for k in blocks}
        d_own = own["low"] - ratio * own["high"]
        mu, l95, h95 = tci(d_own)
        own_x = {"slope_high": float(own["high"].mean()), "slope_low": float(own["low"].mean()),
                 "ratio_of_means": float(own["low"].mean() / own["high"].mean()),
                 "test": {"mean": mu, "lo": l95, "hi": h95, "per_seed": d_own.tolist(),
                          "positive": int((d_own > 0).sum())}}

        rows = {}
        for m in ["seed level"] + methods + refl:
            hi, lo = np.array(per["high"][m]), np.array(per["low"][m])
            d = lo - ratio * hi
            mu, l95, h95 = tci(d)
            rows[m] = {"slope_high": float(hi.mean()), "slope_low": float(lo.mean()),
                       "ratio_of_means": float(lo.mean() / hi.mean()) if hi.mean() != 0 else None,
                       "test": {"mean": mu, "lo": l95, "hi": h95, "per_seed": d.tolist(),
                                "positive": int((d > 0).sum())},
                       "slope_high_per_seed": hi.tolist(), "slope_low_per_seed": lo.tolist()}

        floor = {}
        for k in blocks:
            floor[k] = {}
            for c in CORE + [CLEAN]:
                fl = max(np.mean([acc(k, r, c, s) for s in seeds]) for r in refl)
                floor[k][c] = {"floor": float(fl), "below": {
                    m: float(np.mean([acc(k, m, c, s) for s in seeds])) for m in methods
                    if np.mean([acc(k, m, c, s) for s in seeds]) < fl}}
        below_core = {m: {k: sum(m in floor[k][c]["below"] for c in CORE) for k in blocks}
                      for m in methods}

        ident = all(same_inputs(blocks["high"]["root"] / ds / CLEAN / f"seed{s}.npz",
                                blocks["low"]["root"] / ds / CLEAN / f"seed{s}.npz") for s in seeds)
        rep = {}
        if ident:
            for m in methods + refl:
                dd = [acc("low", m, CLEAN, s) - acc("high", m, CLEAN, s) for s in seeds]
                rep[m] = {"per_seed": dd, "median_abs": float(np.median(np.abs(dd))),
                          "max_abs": float(np.max(np.abs(dd)))}
            sl = [float(np.mean([acc("low", m, CLEAN, s) - acc("high", m, CLEAN, s) for m in methods]))
                  for s in seeds]
            rep["seed level"] = {"per_seed": sl, "median_abs": float(np.median(np.abs(sl))),
                                 "max_abs": float(np.max(np.abs(sl)))}

        out += [f"## {ds}", "",
                f"q = {qh} and q = {ql}; predicted slope ratio {ratio:.2f}. Seeds {seeds}.", "",
                "| | Slope, q high | Slope, q low | Ratio of mean slopes | slope(low) - "
                f"{ratio:.2f} x slope(high) | Core cells below the floor (high / low) |",
                "| --- | --- | --- | --- | --- | --- |"]
        for m, r in rows.items():
            t = r["test"]
            fl = (f"{below_core[m]['high']} / {below_core[m]['low']}" if m in below_core else "")
            out.append(f"| {m} | {fmt(r['slope_high'])} | {fmt(r['slope_low'])} | "
                       f"{r['ratio_of_means']:.2f} | {fmt(t['mean'])} [{fmt(t['lo'])}, {fmt(t['hi'])}] "
                       f"{t['positive']}/{len(seeds)} | {fl} |")
        t = own_x["test"]
        out += ["", f"Check with each seed's own cross-class fractions as x (seed level): ratio "
                f"{own_x['ratio_of_means']:.2f}, test {fmt(t['mean'])} [{fmt(t['lo'])}, "
                f"{fmt(t['hi'])}] {t['positive']}/{len(seeds)}."]
        out.append("")
        out += ["Floor: strongest signal-free reference line per cell; methods below it "
                "(accuracy, mean over seeds).", "",
                "| Cell | Floor, q high | Below, q high | Floor, q low | Below, q low |",
                "| --- | --- | --- | --- | --- |"]
        for c in CORE + [CLEAN]:
            fh, fl_ = floor["high"][c], floor["low"][c]
            out.append(f"| {c.split('_')[0]} | {fh['floor']:.1f} | " +
                       (", ".join(f"{m} ({v:.1f})" for m, v in fh["below"].items()) or "none") +
                       f" | {fl_['floor']:.1f} | " +
                       (", ".join(f"{m} ({v:.1f})" for m, v in fl_["below"].items()) or "none") + " |")
        out.append("")
        if ident:
            out += ["Repeat runs: Z0 has identical input files in both blocks (checked array by "
                    "array), so each difference below is one method run twice on the same input "
                    "and seed. Accuracy points, second block minus first.", "",
                    "| | Differences by seed | Median absolute | Largest absolute |",
                    "| --- | --- | --- | --- |"]
            for m, r in rep.items():
                out.append(f"| {m} | " + " ".join(f"{x:+.1f}" for x in r["per_seed"]) +
                           f" | {r['median_abs']:.2f} | {r['max_abs']:.2f} |")
        else:
            out.append("Z0 input files differ between the blocks; no repeat-run comparison.")
        out.append("")
        dump[ds] = {"q_high": qh, "q_low": ql, "ratio": ratio, "seeds": seeds,
                    "methods": methods, "reference_lines": refl, "slopes": rows,
                    "seed_level_own_x": own_x,
                    "floor": floor, "core_cells_below_floor": below_core,
                    "z0_inputs_identical": ident, "repeat_runs": rep}
    print("\n".join(out))
    if a.json:
        a.json.write_text(json.dumps(dump, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
