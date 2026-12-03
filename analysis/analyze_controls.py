from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

PUBLISHED = ["CAMERA", "DIVIDE", "ROLL", "SURE"]
REFLINES = ["S1_singleview", "S2_concat", "S3_completecase"]
CELL_ORDER = ["Z0_M0_nomis", "G0_M0_N0", "X3_M0_Xrand", "X1_M0_CMrand", "X4_M0_Srand",
              "X2_M0_XNN", "X5_M0_SNN", "G4_M0_N1", "C1_M0_N1k5", "C2_M0_N1k25", "G5_M0_N2"]
SHORT = {
    "G0_M0_N0": "G0 uniform", "G4_M0_N1": "G4 NN k=1", "C1_M0_N1k5": "C1 NN k=5",
    "C2_M0_N1k25": "C2 NN k=25", "G5_M0_N2": "G5 subgroup",
    "X1_M0_CMrand": "X1 random, G4 class mix", "X2_M0_XNN": "X2 NN, cross-class only",
    "X3_M0_Xrand": "X3 random, cross-class only", "X4_M0_Srand": "X4 random, same class",
    "X5_M0_SNN": "X5 NN, same class",
    "Z0_M0_nomis": "Z0 no mismatch (true pairs)",
}
CONTRASTS = [
    ("G4 - X1", "G4_M0_N1", "X1_M0_CMrand",
     "partner similarity, class damage held at G4's"),
    ("X2 - X3", "X2_M0_XNN", "X3_M0_Xrand",
     "partner similarity, every swap changes the class"),
    ("X1 - X3", "X1_M0_CMrand", "X3_M0_Xrand",
     "class damage (G4 mix vs all cross-class), random partners"),
    ("G4 - X2", "G4_M0_N1", "X2_M0_XNN",
     "class damage (G4 mix vs all cross-class), near partners"),
    ("X5 - X4", "X5_M0_SNN", "X4_M0_Srand",
     "partner similarity, every swap keeps the class"),
    ("X5 - X2", "X5_M0_SNN", "X2_M0_XNN",
     "same-class vs cross-class, near partners"),
    ("X4 - Z0", "X4_M0_Srand", "Z0_M0_nomis",
     "random same-class partners vs the true partners"),
    ("X5 - Z0", "X5_M0_SNN", "Z0_M0_nomis",
     "near same-class partners vs the true partners"),
    ("X1 - Z0", "X1_M0_CMrand", "Z0_M0_nomis",
     "random partners with G4's class mix vs the true partners"),
    ("G4 - Z0", "G4_M0_N1", "Z0_M0_nomis",
     "nearest-neighbour mismatch vs the true partners"),
    ("G0 - Z0", "G0_M0_N0", "Z0_M0_nomis",
     "uniform mismatch vs the true partners"),
    ("X4 - X3", "X4_M0_Srand", "X3_M0_Xrand",
     "same-class vs cross-class, random partners"),
    ("X2 - G0", "X2_M0_XNN", "G0_M0_N0",
     "hard-to-detect class-changing mismatch vs the standard one"),
    ("G4 - G0", "G4_M0_N1", "G0_M0_N0",
     "the paper's original N-axis effect, for reference"),
]
DATASETS = ["Scene15", "Reuters", "LandUse21", "NoisyMNIST", "Caltech101"]


def load_rows(files, block):
    rows = []
    for f in files:
        if "smoke" in Path(f).name:
            continue
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") != "ok" or r.get("acc") is None:
                continue
            if r.get("artifacts") is None or Path(r["artifacts"]).name != block:
                continue
            rows.append(r)
    dedup = {}
    for r in rows:
        dedup[(r["method"], r["dataset"], r["cell"], r["seed"])] = r
    return dedup


def relocate(raw, runs_root: Path):
    if not raw:
        return None
    p = Path(raw)
    if p.exists():
        return p
    parts = p.parts
    if "runs" in parts:
        i = len(parts) - 1 - parts[::-1].index("runs")
        q = runs_root.joinpath(*parts[i + 1:])
        if q.exists():
            return q
    for w in ("work", "work_ctrl"):
        if w in parts:
            i = len(parts) - 1 - parts[::-1].index(w)
            q = runs_root.parent.joinpath("npy", *parts[i + 1:])
            if q.exists():
                return q
    return None


def tci(x):
    x = np.asarray(x, float)
    m = float(x.mean())
    if len(x) < 2:
        return m, float("nan"), float("nan")
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return m, m - h, m + h


def fmt(x, nd=1, sign=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True,
                    help="directory holding the main-block grid_*.jsonl")
    ap.add_argument("--ctrl-runs", required=True, help="glob for the control-block jsonl")
    ap.add_argument("--ctrl-artifacts", type=Path, required=True)
    ap.add_argument("--main-block", default="artifacts")
    ap.add_argument("--ctrl-block", default=None,
                    help="artefact root name of the control rows (default: basename of "
                         "--ctrl-artifacts)")
    ap.add_argument("--reference", choices=["main", "rerun"], default="main",
                    help="where G0/G4 accuracies come from")
    ap.add_argument("--json", type=Path, default=None, help="also write numbers as JSON")
    a = ap.parse_args()

    ctrl_block = a.ctrl_block or a.ctrl_artifacts.name
    main = load_rows(sorted(glob.glob(str(a.runs / "grid_*.jsonl"))), a.main_block)
    ctrl = load_rows(sorted(glob.glob(a.ctrl_runs)), ctrl_block)
    if not ctrl:
        print(f"> no control rows found in {a.ctrl_runs} with artefact root {ctrl_block}")

    def acc(m, ds, c, s):
        if c.startswith(("X", "Z")):
            r = ctrl.get((m, ds, c, s))
        elif a.reference == "rerun":
            r = ctrl.get((m, ds, c, s))
        else:
            r = main.get((m, ds, c, s))
        return None if r is None else 100.0 * r["acc"]

    out: list[str] = ["# Label-controlled mismatch cells: report", ""]
    out += [f"Reference cells (G0, G4, C1, C2, G5) from the `{a.reference}` records; "
            f"control cells from `{ctrl_block}`. Accuracy in points; contrasts are paired "
            "by seed (same mask in every cell, and the same mismatched instances in every "
            "cell except Z0, which has none).", ""]
    dump: dict = {"descriptors": {}, "accuracy": {}, "contrasts": {}}

    for ds in DATASETS:
        mpath = a.ctrl_artifacts / ds / "manifest.json"
        if not mpath.exists():
            continue
        man = json.loads(mpath.read_text())
        desc = {**man.get("reference", {}), **man.get("cells", {})}
        seeds = sorted({int(s) for c in desc.values() for s in c})
        methods = [m for m in PUBLISHED + REFLINES
                   if any(acc(m, ds, c, s) is not None for c in CELL_ORDER for s in seeds)]
        pub = [m for m in methods if m in PUBLISHED]
        out += [f"## {ds}", ""]
        sp = man.get("source_params", {})
        if sp:
            nt = sorted({max(v) for v in sp.get("n_target", {}).values()})
            out += [f"Block: missing rate r = {sp.get('rate')}, mismatch fraction q = "
                    f"{sp.get('q')}, mismatched instances per seed = "
                    f"{', '.join(map(str, nt)) or '?'} of n = {man.get('n')}.", ""]
            dump.setdefault("block", {})[ds] = {"rate": sp.get("rate"), "q": sp.get("q"),
                                                "n_mismatched": nt, "n": man.get("n")}

        out += ["### Protocol side (mean over seeds)", "",
                "| Cell | Cross-class fraction | Relative partner distance | H_conf |",
                "| --- | --- | --- | --- |"]
        for c in CELL_ORDER:
            if c not in desc:
                continue
            v = desc[c]
            mean = lambda k: float(np.mean([v[s][k] for s in v]))
            f3 = lambda x: "--" if not np.isfinite(x) else f"{x:.3f}"
            out.append(f"| {SHORT[c]} | {f3(mean('cross_class_fraction'))} | "
                       f"{f3(mean('relative_partner_distance'))} | {f3(mean('H_conf'))} |")
            dump["descriptors"].setdefault(ds, {})[c] = {
                k: mean(k) for k in ("cross_class_fraction", "relative_partner_distance", "H_conf")}
        out.append("")

        cells = [c for c in CELL_ORDER if c in desc
                 and any(acc(m, ds, c, s) is not None for m in methods for s in seeds)]
        out += ["### Accuracy (mean over seeds, n seeds in brackets)", "",
                "| Method | " + " | ".join(SHORT[c].split(" ")[0] for c in cells) + " |",
                "| --- " * (len(cells) + 1) + "|"]
        for m in methods:
            cellv = []
            for c in cells:
                xs = [acc(m, ds, c, s) for s in seeds]
                xs = [x for x in xs if x is not None]
                cellv.append(f"{np.mean(xs):.1f} ({len(xs)})" if xs else "--")
                if xs:
                    dump["accuracy"].setdefault(ds, {}).setdefault(m, {})[c] = float(np.mean(xs))
            out.append(f"| {m} | " + " | ".join(cellv) + " |")
        out.append("")

        out += ["### Paired contrasts", "",
                "Per method: mean difference over seeds [positive seeds / seeds]. "
                "Seed level: published methods averaged within each seed, then mean, "
                "Student t 95% interval, positive seeds. Seeds enter only when every "
                "published method has both cells.", "",
                "| Contrast | Question | " + " | ".join(methods) + " | Seed level |",
                "| --- | --- | " + "--- | " * len(methods) + "--- |"]
        for lab, c1, c2, q in CONTRASTS:
            if c1 not in desc or c2 not in desc:
                continue
            cols = []
            for m in methods:
                d = [acc(m, ds, c1, s) - acc(m, ds, c2, s) for s in seeds
                     if acc(m, ds, c1, s) is not None and acc(m, ds, c2, s) is not None]
                cols.append(f"{fmt(float(np.mean(d)))} [{sum(x > 0 for x in d)}/{len(d)}]"
                            if d else "--")
                if d:
                    dump.setdefault("contrasts_by_method", {}).setdefault(ds, {}) \
                        .setdefault(lab, {})[m] = {"mean": float(np.mean(d)), "diffs": d,
                                                   "positive": int(sum(x > 0 for x in d))}
            per_seed = []
            for s in seeds:
                ds_ = [acc(m, ds, c1, s) - acc(m, ds, c2, s) for m in pub
                       if acc(m, ds, c1, s) is not None and acc(m, ds, c2, s) is not None]
                if pub and len(ds_) == len(pub):
                    per_seed.append(float(np.mean(ds_)))
            if per_seed:
                mu, lo, hi = tci(per_seed)
                sl = (f"{fmt(mu)} [{fmt(lo)}, {fmt(hi)}] "
                      f"{sum(x > 0 for x in per_seed)}/{len(per_seed)}")
                dump["contrasts"].setdefault(ds, {})[lab] = {
                    "mean": mu, "lo": lo, "hi": hi, "per_seed": per_seed}
            else:
                sl = "--"
            out.append(f"| {lab} | {q} | " + " | ".join(cols) + f" | {sl} |")
        out.append("")

        out += ["### Floor check (strongest reference line per cell)", "",
                "| Cell | Floor | Below the floor |", "| --- | --- | --- |"]
        for c in cells:
            fl = []
            for m in REFLINES:
                xs = [acc(m, ds, c, s) for s in seeds]
                xs = [x for x in xs if x is not None]
                if xs:
                    fl.append((float(np.mean(xs)), m))
            if not fl:
                continue
            fv, fm = max(fl)
            below = []
            for m in pub:
                xs = [acc(m, ds, c, s) for s in seeds]
                xs = [x for x in xs if x is not None]
                if xs and np.mean(xs) < fv:
                    below.append(f"{m} ({np.mean(xs):.1f})")
            out.append(f"| {SHORT[c]} | {fv:.1f} ({fm}) | {', '.join(below) or 'none'} |")
        out.append("")

        try:
            from sklearn.metrics import roc_auc_score
        except ImportError:
            roc_auc_score = None
        if roc_auc_score is not None:
            lines = []
            for m in pub:
                vals = []
                for c in cells:
                    au = []
                    for s in seeds:
                        src = ctrl if (c.startswith(("X", "Z")) or a.reference == "rerun") else main
                        r = src.get((m, ds, c, s))
                        p = relocate(r.get("reliability_path") if r else None, a.runs)
                        if p is None:
                            continue
                        fs = [a.ctrl_artifacts / ds / cc / f"seed{s}.npz"
                              for cc in (c, "G0_M0_N0", "X1_M0_CMrand")]
                        fs = [f for f in fs if f.exists()]
                        if not fs:
                            continue
                        lab = np.load(fs[0])["mismatched"].any(axis=1)
                        rel = np.asarray(np.load(p), float).ravel()
                        ok = np.isfinite(rel)
                        if len(rel) != len(lab) or ok.sum() < 10 or lab[ok].min() == lab[ok].max():
                            continue
                        au.append(float(roc_auc_score(lab[ok], -rel[ok])))
                    vals.append(f"{np.mean(au):.3f} ({len(au)})" if au else "--")
                    if au:
                        dump.setdefault("auc_rel", {}).setdefault(ds, {}).setdefault(m, {})[c] = {
                            "mean": float(np.mean(au)), "per_seed": au}
                if any(v != "--" for v in vals):
                    lines.append(f"| {m} | " + " | ".join(vals) + " |")
            if lines:
                out += ["### AUC_rel of each method's own reliability signal "
                        "(mean over seeds, n in brackets)", "",
                        "| Method | " + " | ".join(SHORT[c].split(" ")[0] for c in cells) + " |",
                        "| --- " * (len(cells) + 1) + "|"] + lines + [""]

        rr = []
        for m in (methods if a.reference == "main" else []):
            for c in ("G0_M0_N0", "G4_M0_N1"):
                d = [100 * (ctrl[(m, ds, c, s)]["acc"] - main[(m, ds, c, s)]["acc"])
                     for s in seeds if (m, ds, c, s) in ctrl and (m, ds, c, s) in main]
                if d:
                    rr.append(f"| {m} | {c.split('_')[0]} | {fmt(float(np.mean(d)))} | "
                              f"{float(np.median(np.abs(d))):.1f} | {len(d)} |")
        if rr:
            out += ["### Re-run of the reference cells inside the control block", "",
                    "| Method | Cell | Mean re-run minus original | Median absolute | n |",
                    "| --- | --- | --- | --- | --- |"] + rr + [""]

    print("\n".join(out))
    if a.json:
        a.json.write_text(json.dumps(dump, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
