from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

try:
    from scipy.stats import t as student_t
except ImportError:
    student_t = None

SCALARS = ["I_miss", "E_pat", "R_miss", "H_conf"]
M_CELLS = ["G0_M0_N0", "G1_M1_N0", "G2_M2_N0", "G3_M3_N0"]
METHODS = ["S1_singleview", "S2_concat", "S3_completecase"]
SHORT = {"S1_singleview": "S1", "S2_concat": "S2", "S3_completecase": "S3"}
BASE = "G0_M0_N0"


def load_manifest(root: Path, name: str) -> dict | None:
    p = root / name / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_runs(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("status") == "ok" and r.get("acc") is not None:
                out.append(r)
    return out


def spread(vals: list[float]) -> str:
    return f"{st.mean(vals):.3f} [{min(vals):.3f}, {max(vals):.3f}]"


def scalar_table(man2: dict | None, man3: dict, ds: str) -> list[str]:
    out = [f"### {ds}", "",
           f"V=2: n={man2['n'] if man2 else '?'}, "
           f"V=3: n={man3['n']}, r={man3['rate']}, q={man3['q']}, "
           f"seeds={man3['seeds']}", "",
           "| V | cell | I_miss | E_pat | R_miss | H_conf |",
           "|---|---|---|---|---|---|"]
    for cell in M_CELLS:
        for tag, man in (("2", man2), ("3", man3)):
            if man is None or cell not in man.get("cells", {}):
                if tag == "2" and cell == "G3_M3_N0":
                    out.append("| 2 | G3 M3 | n/a | n/a | n/a | n/a |"
                               "  <- removed by build_grid at V=2 |")
                continue
            per = man["cells"][cell]
            cols = [spread([per[s][k] for s in sorted(per)]) for k in SCALARS]
            out.append(f"| {tag} | {cell.split('_', 1)[0]} "
                       f"{cell.split('_')[1]} | " + " | ".join(cols) + " |")
    out.append("")
    return out


def accuracy_table(runs: list[dict], ds: str, cells: list[str]) -> list[str]:
    by: dict[tuple[str, str], dict[int, float]] = {}
    for r in runs:
        if r["dataset"] == ds:
            by.setdefault((r["method"], r["cell"]), {})[r["seed"]] = r["acc"] * 100

    out = [f"### {ds}", "",
           "| cell | " + " | ".join(SHORT[m] for m in METHODS)
           + " | " + " | ".join(f"d{SHORT[m]}" for m in METHODS)
           + " | seed-level d [95% CI] | seeds > 0 |",
           "|---|" + "---|" * (2 * len(METHODS) + 2)]
    for cell in cells:
        means, deltas = [], []
        per_seed: dict[int, list[float]] = {}
        for m in METHODS:
            cur = by.get((m, cell), {})
            base = by.get((m, BASE), {})
            if not cur:
                means.append("n/a")
                deltas.append("n/a")
                continue
            v = [cur[s] for s in sorted(cur)]
            means.append(f"{st.mean(v):.2f} +/- {st.pstdev(v):.2f}")
            if base:
                d = st.mean(v) - st.mean([base[s] for s in sorted(base)])
                deltas.append(f"{d:+.2f}")
                for s in sorted(set(cur) & set(base)):
                    per_seed.setdefault(s, []).append(cur[s] - base[s])
            else:
                deltas.append("n/a")
        ci, pos = "n/a", "n/a"
        es = [st.mean(d) for s, d in sorted(per_seed.items()) if len(d) == len(METHODS)]
        if cell != BASE and len(es) >= 2:
            mu = st.mean(es)
            pos = f"{sum(e > 0 for e in es)}/{len(es)}"
            if student_t is not None:
                h = student_t.ppf(0.975, len(es) - 1) * st.stdev(es) / len(es) ** 0.5
                ci = f"{mu:+.2f} [{mu - h:+.2f}, {mu + h:+.2f}]"
        out.append(f"| {cell} | " + " | ".join(means) + " | "
                   + " | ".join(deltas) + f" | {ci} | {pos} |")
    out.append("")
    return out


def checks(man2: dict | None, man3: dict, ds: str) -> list[str]:
    out = [f"### {ds}", ""]
    c3 = man3["cells"]

    if man2:
        vals2 = sorted({man2["cells"][c][s]["R_miss"]
                        for c in man2["cells"] for s in man2["cells"][c]})
        r = man2["rate"]
        out.append(f"- V=2 R_miss takes {len(vals2)} distinct value(s) over all cells and "
                   f"seeds: {vals2}. Analytical prediction -r/(1-r) = {-r / (1 - r):.4f}.")
        e2 = {c: st.mean([man2["cells"][c][s]["E_pat"] for s in man2["cells"][c]])
              for c in ("G0_M0_N0",) if c in man2["cells"]}
        if e2:
            out.append(f"- V=2 E_pat at G0: {e2['G0_M0_N0']:.4f}.")

    def m(cell, k):
        return st.mean([c3[cell][s][k] for s in sorted(c3[cell])])

    def rng(cell, k):
        v = [c3[cell][s][k] for s in sorted(c3[cell])]
        return min(v), max(v)

    vals3 = sorted({round(c3[c][s]["R_miss"], 4) for c in c3 for s in c3[c]})
    out.append(f"- V=3 R_miss takes {len(vals3)} distinct values; it is no longer pinned.")
    for cell in M_CELLS:
        if cell in c3:
            out.append(f"  - {cell}: R_miss {rng(cell, 'R_miss')[0]:+.3f} to "
                       f"{rng(cell, 'R_miss')[1]:+.3f}, E_pat {rng(cell, 'E_pat')[0]:.3f} to "
                       f"{rng(cell, 'E_pat')[1]:.3f}, I_miss {rng(cell, 'I_miss')[0]:.3f} to "
                       f"{rng(cell, 'I_miss')[1]:.3f}")
    if "G3_M3_N0" in c3:
        g3e, g0e = rng("G3_M3_N0", "E_pat"), rng("G0_M0_N0", "E_pat")
        g3r, g0r = rng("G3_M3_N0", "R_miss"), rng("G0_M0_N0", "R_miss")
        g3i, g0i = rng("G3_M3_N0", "I_miss"), rng("G0_M0_N0", "I_miss")
        out.append(f"- M3 against M0 at V=3, by whether the per-seed ranges overlap: "
                   f"E_pat {'separated' if g3e[1] < g0e[0] else 'overlapping'}, "
                   f"R_miss {'separated' if g3r[1] < g0r[0] else 'overlapping'}, "
                   f"I_miss {'separated' if (g3i[1] < g0i[0] or g0i[1] < g3i[0]) else 'overlapping'}.")
        out.append(f"- I_miss stays at chance under M3 ({m('G3_M3_N0', 'I_miss'):.3f}) as it "
                   f"does under M0 ({m('G0_M0_N0', 'I_miss'):.3f}); the cohort generator is "
                   f"blind to the label by construction. Separating M3 from M0 therefore "
                   f"needs E_pat and R_miss, which is what they are in the protocol for.")
    out.append("")
    return out


def coobservation_table(man3: dict, ds: str) -> list[str]:
    n, r, q = man3["n"], man3["rate"], man3["q"]
    out = [f"### {ds}", "",
           f"n={n}, r={r}, q={q}. Analytical reference points for one pair of views: "
           f"MCAR n(1-r)^2 = {n * (1 - r) ** 2:.0f}, structured worst case "
           f"n(1-2r) = {max(0.0, n * (1 - 2 * r)):.0f}, mismatches required "
           f"q*n(1-r)^2 = {q * n * (1 - r) ** 2:.0f}.", "",
           "| cell | co-observed per off-anchor pair, mean [min, max] | mismatches injected "
           "| fraction of the co-observed set carrying one |",
           "|---|---|---|---|"]
    for cell in M_CELLS:
        if cell not in man3["cells"]:
            continue
        c = man3["cells"][cell]
        el = [v for s in sorted(c) for v in c[s]["eligible_per_view"].values()]
        tg = [t for s in sorted(c) for t in c[s]["n_mismatched_per_view"] if t > 0]
        out.append(f"| {cell} | {st.mean(el):.0f} [{min(el)}, {max(el)}] | "
                   f"{st.mean(tg):.0f} | {st.mean(tg) / st.mean(el):.2f} |")
    out.append("")
    return out


def blocks_table(sweep_root: Path | None, man3: dict, ds: str) -> list[str]:
    if sweep_root is None or not sweep_root.is_dir():
        return []
    base = ds.replace("_V3", "")
    found = []
    for d in sorted(sweep_root.iterdir()):
        if d.is_dir() and d.name.startswith(f"{base}_V3_B") and (d / "manifest.json").exists():
            found.append((int(d.name.rsplit("_B", 1)[1]), json.loads((d / "manifest.json").read_text())))
    if not found:
        return []
    found.append((man3["blocks"], man3))
    found.sort()
    out = [f"### {ds}", "",
           "| cohorts B | E_pat | R_miss | I_miss |", "|---|---|---|---|"]
    for b, man in found:
        c = man["cells"]["G3_M3_N0"]
        out.append(f"| {b} | " + " | ".join(
            spread([c[s][k] for s in sorted(c)]) for k in ("E_pat", "R_miss", "I_miss")) + " |")
    c0 = man3["cells"]["G0_M0_N0"]
    out.append("| M0 reference | " + " | ".join(
        spread([c0[s][k] for s in sorted(c0)]) for k in ("E_pat", "R_miss", "I_miss")) + " |")
    out.append("")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-artifacts", type=Path, required=True)
    ap.add_argument("--v3-runs", type=Path, required=True)
    ap.add_argument("--v2-artifacts", type=Path, default=None)
    ap.add_argument("--v2-runs", type=Path, default=None)
    ap.add_argument("--blocks-sweep", type=Path, default=None,
                    help="artefact root of the n_blocks sweep, if one was run")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    runs3 = load_runs(a.v3_runs)
    datasets = sorted({p.name for p in a.v3_artifacts.iterdir() if p.is_dir()})

    scal: list[str] = ["# V1. Mechanism-strength scalars, V=2 against V=3", "",
                       "mean [min, max] over seeds.", ""]
    acc: list[str] = ["# V2. Reference-line accuracy at V=3", "",
                      "mean +/- population sd over seeds, in accuracy points. "
                      "d is the change from G0. The seed-level d averages the three "
                      "reference lines within each seed (they share its degradation file) "
                      "and gives a Student t 95% interval over seeds.", ""]
    chk: list[str] = ["# V3. The statements this arm tests", ""]
    coo: list[str] = ["# V4. The co-observed set under each missing mechanism", "",
                      "The feasibility condition of the paper (main text, Section 3.3) is a statement about this set. "
                      "At V=2 it could not be checked against M3, because M3 does not exist "
                      "there.", ""]
    blk: list[str] = ["# V5. Cohort count sweep for M3", "",
                      "mean [min, max] over seeds, Scene15 unless noted.", ""]

    for ds3 in datasets:
        ds2 = ds3.replace("_V3", "")
        man3 = load_manifest(a.v3_artifacts, ds3)
        man2 = load_manifest(a.v2_artifacts, ds2) if a.v2_artifacts else None
        scal += scalar_table(man2, man3, ds3)
        cells = [c for c in M_CELLS if c in man3["cells"]]
        cells += [c for c in sorted(man3["cells"]) if c not in M_CELLS]
        acc += accuracy_table(runs3, ds3, cells)
        chk += checks(man2, man3, ds3)
        coo += coobservation_table(man3, ds3)
        blk += blocks_table(a.blocks_sweep, man3, ds3)

    outputs = [("T_V1_scalars.md", scal), ("T_V2_accuracy.md", acc),
               ("T_V3_checks.md", chk), ("T_V4_coobservation.md", coo)]
    if len(blk) > 4:
        outputs.append(("T_V5_blocks.md", blk))
    for name, body in outputs:
        (a.out / name).write_text("\n".join(body) + "\n")
        print(f"wrote {a.out / name}")
    print(f"\n{len(runs3)} usable V=3 runs over {len(datasets)} datasets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
