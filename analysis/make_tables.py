from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness.base import match_labels

try:
    from scipy.stats import kendalltau, spearmanr, wilcoxon
    from scipy.stats import t as student_t
except ImportError:
    kendalltau = wilcoxon = spearmanr = student_t = None

CELLS = [
    ("G0_M0_N0", "G0 baseline MCAR + uniform", "baseline"),
    ("G1_M1_N0", "G1 MNAR-y label-dependent", "M axis"),
    ("G2_M2_N0", "G2 MNAR-x feature-dependent", "M axis"),
    ("G3_M3_N0", "G3 MAR-block cohort", "M axis"),
    ("G4_M0_N1", "G4 neighbour mismatch k=1", "N axis"),
    ("G5_M0_N2", "G5 subgroup displacement", "N axis"),
    ("G6_M1_N1", "G6 M1xN1 corner", "corner"),
    ("G7_M2_N1", "G7 M2xN1 corner", "corner"),
    ("C1_M0_N1k5", "C1 neighbour mismatch k=5", "difficulty sweep"),
    ("C2_M0_N1k25", "C2 neighbour mismatch k=25", "difficulty sweep"),
]
BASE = "G0_M0_N0"


BLOCK_METHODS = {
    "main": {"SURE", "ROLL", "DIVIDE", "CAMERA"},
    "nomissing": {"CANDY", "CorreGen", "GCFAgg"},
}

SIMPLE_METHODS = {"S1_singleview", "S2_concat", "S3_completecase"}


def relocate(raw: str | None, runs_root: Path) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    if p.exists():
        return p
    parts = p.parts
    if "runs" in parts:
        tail = Path(*parts[len(parts) - 1 - parts[::-1].index("runs") + 1:])
        cand = runs_root / tail
        if cand.exists():
            return cand
        if tail.parts and tail.parts[0] == "work":
            cand = runs_root.parent / "npy" / Path(*tail.parts[1:])
            if cand.exists():
                return cand
    return None


def load_rows(runs: Path, methods: set[str] | None = None,
              artifacts: str | None = None) -> list[dict]:
    rows = []
    for f in sorted(runs.glob("grid_*.jsonl")):
        if "smoke" in f.name or "discarded" in str(f):
            continue
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") != "ok" or r.get("acc") is None:
                    continue
                if methods and r["method"] not in methods:
                    continue
                if artifacts:
                    if r.get("artifacts") is None:
                        continue
                    if Path(r["artifacts"]).name != Path(artifacts).name:
                        continue
                rows.append(r)
    dedup = {}
    for r in rows:
        dedup[(r["method"], r["dataset"], r["cell"], r["seed"])] = r
    return list(dedup.values())


def agg(rows: list[dict]) -> tuple[float | None, float | None, int]:
    v = [r["acc"] * 100 for r in rows]
    if not v:
        return None, None, 0
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0), len(v)


def table_t2(rows: list[dict], cells: list[str]) -> list[str]:
    by = defaultdict(list)
    for r in rows:
        by[(r["dataset"], r["method"], r["cell"])].append(r)
    datasets = sorted({r["dataset"] for r in rows})
    out = ["# T2 main table -- ACC (mean+/-std over seeds, percentage points)", ""]
    for ds in datasets:
        methods = sorted({r["method"] for r in rows if r["dataset"] == ds})
        present = [c for c in cells if any((ds, m, c) in by for m in methods)]
        out += [f"## {ds}", "",
                "| Method | " + " | ".join(dict(zip([c[0] for c in CELLS],
                                                    [c[1] for c in CELLS]))[c] for c in present) + " |",
                "| --- | " + " | ".join("---" for _ in present) + " |"]
        sota = [m for m in methods if m not in SIMPLE_METHODS]
        simple = [m for m in methods if m in SIMPLE_METHODS]
        for group in (sota, simple):
            if group is simple and simple:
                out.append("| *reference lines* | " + " | ".join("" for _ in present) + " |")
            for m in group:
                cellvals = []
                for c in present:
                    mu, sd, n = agg(by.get((ds, m, c), []))
                    cellvals.append("n/a" if mu is None else f"{mu:.2f}+/-{sd:.2f} ({n})")
                out.append(f"| {m} | " + " | ".join(cellvals) + " |")
        out.append("")
    out.append("**Consistency check for the r=0 block**: with no missingness, S2 "
               "(mean imputation plus concatenation) and S3 (complete cases only) "
               "**must be numerically identical** -- imputation is a no-op and the "
               "complete subset is the whole dataset. Two differing rows mean the block "
               "is not in fact free of missingness.")
    out.append("The parenthesised number is how many seeds entered the mean. The std is "
               "across **protocol seeds**, which is not what the methods' own reported "
               "+/-std measures (that is the spread over internal initials or data splits).")
    return out


def table_t2b(rows: list[dict], cells: list[str]) -> list[str]:
    by = defaultdict(list)
    for r in rows:
        by[(r["dataset"], r["method"], r["cell"])].append(r)
    datasets = sorted({r["dataset"] for r in rows})
    names = dict((c[0], c[1]) for c in CELLS)
    out = ["# T2b simple-baseline floor audit -- external evidence for H3", ""]

    for ds in datasets:
        sota = sorted({r["method"] for r in rows
                       if r["dataset"] == ds and r["method"] not in SIMPLE_METHODS})
        simple = sorted({r["method"] for r in rows
                         if r["dataset"] == ds and r["method"] in SIMPLE_METHODS})
        if not sota or not simple:
            continue
        out += [f"## {ds}", "",
                "| Cell | Strongest reference line | Value | Methods below it (value) |",
                "| --- | --- | --- | --- |"]
        for c in cells:
            best_s, best_v = None, None
            for m in simple:
                mu = agg(by.get((ds, m, c), []))[0]
                if mu is not None and (best_v is None or mu > best_v):
                    best_s, best_v = m, mu
            if best_v is None:
                continue
            below, n_have = [], 0
            for m in sota:
                mu = agg(by.get((ds, m, c), []))[0]
                if mu is None:
                    continue
                n_have += 1
                if mu < best_v:
                    below.append(f"{m} ({mu:.2f})")
            if n_have == 0:
                verdict = "n/a -- no published-method result for this cell yet"
            else:
                verdict = ", ".join(below) if below else f"none ({n_have} methods compared)"
            out.append(f"| {names.get(c, c)} | {best_s} | {best_v:.2f} | {verdict} |")
        out.append("")
    out += ["All reference lines are unsupervised and use the ground truth for no choice "
            "of any kind (S1's view is selected by silhouette score, not by an oracle).",
            "Only comparisons within a cell are meaningful; absolute values across cells "
            "are not comparable."]
    return out


def table_t3(rows: list[dict], cells: list[str]) -> list[str]:
    rows = [r for r in rows if r["method"] not in SIMPLE_METHODS]
    by = defaultdict(list)
    for r in rows:
        by[(r["dataset"], r["method"], r["cell"])].append(r)
    datasets = sorted({r["dataset"] for r in rows})
    out = ["# T3 ranking stability -- the headline evidence for H2", ""]
    if kendalltau is None:
        out += ["> WARNING: scipy unavailable, so Kendall tau and Wilcoxon cannot be "
                "computed; only mean changes are listed below.", ""]

    for ds in datasets:
        all_m = sorted({r["method"] for r in rows if r["dataset"] == ds})
        base_means = {m: agg(by.get((ds, m, BASE), []))[0] for m in all_m}
        methods = [m for m in all_m if base_means[m] is not None]
        missing = [m for m in all_m if base_means[m] is None]
        out += [f"## {ds}", ""]
        if missing:
            out += [f"> no G0 baseline yet, excluded for now: {', '.join(missing)}", ""]
        if not methods:
            out += ["> no method has produced G0 on this dataset yet; skipping.", ""]
            continue
        if len(methods) < 3:
            out += [f"> only {len(methods)} methods have a baseline, so **the rank "
                    "correlation is not statistically meaningful**; absolute changes only.", ""]
        out += ["| Cell | " + " | ".join(f"{m} delta" for m in methods) +
                " | Kendall tau vs G0 | inverted pairs | seed-level mean [95% CI] |"
                " seeds > 0 | exact p (seeds) |",
                "| --- | " + " | ".join("---" for _ in methods) + " | --- | --- | --- | --- | --- |"]
        names = dict((c[0], c[1]) for c in CELLS)
        for c in cells:
            if c == BASE or not any((ds, m, c) in by for m in methods):
                continue
            deltas = []
            rank_base, rank_cur = [], []
            per_seed = defaultdict(dict)
            for m in methods:
                mu = agg(by.get((ds, m, c), []))[0]
                deltas.append("n/a" if mu is None else f"{mu - base_means[m]:+.2f}")
                if mu is not None:
                    rank_base.append(base_means[m])
                    rank_cur.append(mu)
                bseed = {r["seed"]: r["acc"] * 100 for r in by.get((ds, m, BASE), [])}
                cseed = {r["seed"]: r["acc"] * 100 for r in by.get((ds, m, c), [])}
                for s in sorted(set(bseed) & set(cseed)):
                    per_seed[s][m] = cseed[s] - bseed[s]

            tau_s, flip_s, ci_s, pos_s, p_s = "n/a", "n/a", "n/a", "n/a", "n/a"
            if kendalltau is not None and len(rank_cur) >= 3:
                tau = kendalltau(rank_base, rank_cur).statistic
                tau_s = f"{tau:.3f}" + ("" if len(rank_cur) == len(methods)
                                        else f" (n={len(rank_cur)})")
                flips = sum(1 for i in range(len(rank_cur)) for j in range(i + 1, len(rank_cur))
                            if (rank_base[i] - rank_base[j]) * (rank_cur[i] - rank_cur[j]) < 0)
                flip_s = str(flips)
            seed_eff = [st.mean(d.values()) for s, d in sorted(per_seed.items())
                        if len(d) == len(methods)]
            if len(seed_eff) >= 2:
                mu = st.mean(seed_eff)
                pos_s = f"{sum(e > 0 for e in seed_eff)}/{len(seed_eff)}"
                if student_t is not None:
                    h = (student_t.ppf(0.975, len(seed_eff) - 1)
                         * st.stdev(seed_eff) / len(seed_eff) ** 0.5)
                    ci_s = f"{mu:+.2f} [{mu - h:+.2f}, {mu + h:+.2f}]"
                if wilcoxon is not None and any(e != 0 for e in seed_eff):
                    p_s = f"{wilcoxon(seed_eff, method='exact').pvalue:.4f}"
            out.append(f"| {names.get(c, c)} | " + " | ".join(deltas) +
                       f" | {tau_s} | {flip_s} | {ci_s} | {pos_s} | {p_s} |")
        out.append("")

    out += ["**Reading**: tau close to 1 with zero inverted pairs means the ranking did "
            "not change -- H2 then does not hold, and the conclusion becomes 'the "
            "degradation mechanism changes absolute performance but not the ranking' "
            "(the pivot clause in docs/plan.md Section 7).",
            "The seed is the unit of replication: methods within a seed share one "
            "degradation artefact, so their changes are averaged within the seed first. "
            "The interval is a Student t interval over the seed means; the exact two-sided "
            "signed-rank p over n seeds cannot fall below 2/2^n (0.0625 at five seeds), so "
            "it is reported as a description, not as a significance claim."]
    return out


def table_t6(artifacts: Path) -> list[str]:
    out = ["# T6 protocol calibration -- support for H1 and the invariants", "",
           "| Dataset | Cell | Seed | Missing/view | Mismatched | Effective n | "
           "I_miss | E_pat | R_miss | H_conf |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for mf in sorted(artifacts.glob("*/manifest.json")):
        man = json.loads(mf.read_text())
        ds = man["dataset"]
        for cell, per_seed in man.get("cells", {}).items():
            for seed, s in sorted(per_seed.items()):
                out.append(
                    f"| {ds} | {cell} | {seed} | {s['n_missing_per_view']} | "
                    f"{s['n_mismatched_per_view']} | {s['n_instances_with_any_view']} | "
                    f"{s['I_miss']:.3f} | {s['E_pat']:.3f} | "
                    f"{s.get('R_miss', float('nan')):.3f} | {s['H_conf']:.3f} |")
    out += ["",
            "The first three columns are guaranteed identical to that seed's G0 by "
            "`check_invariants(strict=True)` (INV-1 to INV-4).",
            "`I_miss` is the AUC for predicting the class label from the missing "
            "indicator (0.5 expected under MCAR); `E_pat` is the missing-pattern entropy;",
            "`R_miss` is the cross-view missing correlation (pinned structurally at "
            "-r/(1-r) when V=2, see docs/plan.md Section 1.6);",
            "`H_conf` is the detectability of the mismatch (lower is harder to detect)."]
    return out


def table_t4(rows: list[dict], artifacts: Path, runs_root: Path) -> list[str]:
    out = ["# T4 mechanism diagnostic: does the reliability signal collapse (H3)", ""]
    have = [r for r in rows
            if relocate(r.get("reliability_path"), runs_root) is not None]
    if not have:
        out += ["> WARNING: no per-instance reliability scores have been persisted, so "
                "AUC_rel cannot be computed.",
                ">",
                "> Collection is enabled by `MVL_RELIABILITY=1` (see",
                "> `_reliability_from_model` in harness/family_sure.py). It is off by",
                "> default and must first pass a bit-for-bit check confirming that the",
                "> diagnostic does not change the training trajectory."]
        return out
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return out + ["> sklearn is required to compute the AUC."]

    names = dict((c[0], c[1]) for c in CELLS)
    by = defaultdict(list)
    for r in have:
        by[(r["dataset"], r["method"], r["cell"])].append(r)
    out += ["| Dataset | Method | Cell | AUC_rel | Flagged untrustworthy | "
            "True mismatch rate | AUC ceiling | n seeds |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (ds, m, c), rs in sorted(by.items()):
        aucs, flags, prevs, ceils = [], [], [], []
        for r in rs:
            f = artifacts / ds / c / f"seed{r['seed']}.npz"
            if not f.exists():
                continue
            mism = np.load(f)["mismatched"]
            lab = np.asarray(mism).any(axis=1).astype(int)
            score = -np.asarray(np.load(relocate(r["reliability_path"], runs_root))).ravel()
            if len(score) != len(lab) or lab.min() == lab.max():
                continue
            ok = np.isfinite(score)
            if ok.sum() < 10 or lab[ok].min() == lab[ok].max():
                continue
            aucs.append(float(roc_auc_score(lab[ok], score[ok])))
            rel = -score[ok]
            uniq = np.unique(rel)
            prev = float(lab[ok].mean())
            prevs.append(prev)
            if len(uniq) <= 2:
                f = float((rel == uniq.min()).mean()) if len(uniq) == 2 else 0.0
                f = float((rel < 0.5).mean())
                flags.append(f)
                ceils.append((1.0 + (1.0 - f) / max(1.0 - prev, 1e-9)) / 2.0)
        if aucs:
            fl = f"{st.mean(flags):.3f}" if flags else "n/a (continuous)"
            ce = f"{st.mean(ceils):.3f}" if ceils else "1.000"
            out.append(f"| {ds} | {m} | {names.get(c, c)} | {st.mean(aucs):.3f} | {fl} | "
                       f"{st.mean(prevs):.3f} | {ce} | {len(aucs)} |")
    out += ["", "AUC_rel = 0.5 means the signal has no discriminative power over the "
            "injected mismatches.",
            "The label comes from `mismatched` in the degradation artefact and is entirely "
            "independent of any method, so the metric is unaffected by a method's own "
            "self-assessment.",
            "",
            "**A binary signal must be read together with its flag rate.** CAMERA's "
            "`atom_realign` is 0/1, and what fraction of co-observed pairs it declares "
            "untrustworthy says more than the AUC does: a flag rate far above the true "
            "mismatch rate means it is realigning most instances on a criterion that is "
            "close to useless. The 'AUC ceiling' column gives the highest AUC a binary "
            "score could reach at that flag rate, so that 'the ceiling was never high' is "
            "not misread as 'the performance is acceptable'.",
            "SURE's and ROLL's signals are continuous (a neighbour rank) and have no such "
            "ceiling, so their flag-rate column is blank.",
            "",
            "**The differing seed counts are historical, not a choice**: the diagnostic "
            "was added halfway through the main block. All five of CAMERA's seeds carry "
            "it; SURE and ROLL carry it only on the later seeds 3 and 4. Completing it "
            "would mean re-running seeds 0-2, and those two methods are **not "
            "reproducible** (see docs/baselines.md Section 4f), so re-running would change "
            "accuracy figures that are already final -- not worth disturbing the main "
            "table for a gap of order 0.3 that two seeds could not manufacture anyway. "
            "The value of n is reported honestly and the gap is not filled."]
    return out


def table_t5(rows: list[dict], artifacts: Path, runs_root: Path) -> list[str]:
    out = ["# T5 class-level fairness -- H4", ""]
    have = [r for r in rows if relocate(r.get("pred_path"), runs_root) is not None]
    if not have:
        out += ["> WARNING: no persisted prediction files, so this cannot be computed.",
                ">",
                "> `base.run()` now stores per-instance predictions as .npy, but **runs",
                "> completed before that do not have the file** and would have to be",
                "> re-run. Until then this table stays empty; no other quantity may be",
                "> substituted."]
        return out

    data_cache: dict[str, tuple] = {}
    out += ["| Dataset | Cell | Method | High-missing class ACC | Low-missing class ACC | "
            "Gap_class | rho(missing rate, class ACC) | classes high/low |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    rowsm = defaultdict(list)
    for r in have:
        rowsm[(r["dataset"], r["cell"], r["method"])].append(r)
    for (ds, cell, m), rs in sorted(rowsm.items()):
        if not cell.startswith(("G1", "G2", "G6", "G7")):
            continue
        gaps, hi_a, lo_a, rhos, nhi, nlo = [], [], [], [], [], []
        for r in rs:
            root = artifacts / ds
            if ds not in data_cache:
                d = np.load(root / "data.npz", allow_pickle=True)
                data_cache[ds] = (np.asarray(d["y"]).ravel(),)
            (y,) = data_cache[ds]
            mask = np.load(root / cell / f"seed{r['seed']}.npz")["mask"]
            miss_rate = {c: float((~mask[y == c]).mean()) for c in np.unique(y)}
            med = np.median(list(miss_rate.values()))
            hi = {c for c, v in miss_rate.items() if v > med}
            preds = np.load(relocate(r["pred_path"], runs_root))
            for p in np.atleast_2d(preds):
                correct = (match_labels(y, p) == y)
                h = float(correct[np.isin(y, list(hi))].mean()) * 100
                lo = float(correct[~np.isin(y, list(hi))].mean()) * 100
                hi_a.append(h); lo_a.append(lo); gaps.append(h - lo)
                nhi.append(len(hi)); nlo.append(len(miss_rate) - len(hi))
                if spearmanr is not None:
                    cls = sorted(miss_rate)
                    acc_c = [float(correct[y == c].mean()) for c in cls]
                    if len(set(acc_c)) > 1:
                        rhos.append(float(spearmanr([miss_rate[c] for c in cls],
                                                    acc_c).statistic))
        if gaps:
            rho_s = f"{st.mean(rhos):+.3f}" if rhos else "n/a"
            out.append(f"| {ds} | {cell} | {m} | {st.mean(hi_a):.2f} | "
                       f"{st.mean(lo_a):.2f} | {st.mean(gaps):+.2f} | {rho_s} | "
                       f"{int(st.mean(nhi))}/{int(st.mean(nlo))} |")
    out += ["", "High- and low-missing classes are split at the **median of the measured "
            "per-class missing rate** in that cell, which does not depend on anything "
            "recorded at generation time and therefore applies to any missing mechanism. "
            "ACC is counted per class directly from the Hungarian-matched predictions."]
    return out


def main() -> int:
    here = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=here / "runs")
    ap.add_argument("--artifacts", type=Path, default=here / "artifacts")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--block", choices=["main", "nomissing"], default="main")
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="build the tables from these seeds only. The main block uses 5 "
                         "seeds (0-4) and the no-missing block 3 (0 1 2): a cell there takes "
                         "27-34 minutes and completing it to 5 seeds would cost about 15 more "
                         "GPU hours, so it stays at 3 per the reduction lever in docs/plan.md "
                         "Section 5. Extra seeds on disk are not deleted, they simply do not "
                         "enter the table -- within one table every method must use **the same "
                         "set of seeds**, or the means come from different degradation samples "
                         "and cannot be compared pairwise.")
    a = ap.parse_args()

    wanted = set(BLOCK_METHODS[a.block]) | SIMPLE_METHODS
    rows = load_rows(a.runs, wanted, str(a.artifacts))
    seeds = a.seeds if a.seeds is not None else ([0, 1, 2] if a.block == "nomissing" else None)
    if seeds is not None:
        rows = [r for r in rows if r["seed"] in set(seeds)]
    if not rows:
        print(f"no usable results under {a.runs}"); return 1
    cells = [c[0] for c in CELLS]
    print(f"block {a.block}, seeds {seeds if seeds is not None else 'all'}")
    print(f"read {len(rows)} results covering "
          f"{len(set(r['dataset'] for r in rows))} datasets / "
          f"{len(set(r['method'] for r in rows))} methods\n")

    parts = {
        "T2_main.md": table_t2(rows, cells),
        "T2b_floor.md": table_t2b(rows, cells),
        "T3_ranking.md": table_t3(rows, cells),
        "T4_reliability.md": table_t4(rows, a.artifacts, a.runs),
        "T5_fairness.md": table_t5(rows, a.artifacts, a.runs),
        "T6_calibration.md": table_t6(a.artifacts),
    }
    out = a.out or (a.runs / "tables")
    out.mkdir(parents=True, exist_ok=True)
    for name, lines in parts.items():
        text = (f"<!-- block: {a.block} ({sorted(BLOCK_METHODS[a.block])}) | "
                f"artefacts: {a.artifacts.name} -->\n" + "\n".join(lines) + "\n")
        (out / name).write_text(text)
        print(f"  {name}  ({len(lines)} lines)")
    print(f"\nwritten to {out}")
    print("\n".join(parts["T3_ranking.md"][:20]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
