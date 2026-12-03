from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from degradation import (
    MissingSpec,
    NoiseSpec,
    apply_missing,
    check_invariants,
    coobservation_bound,
    degrade,
    mismatch_detectability,
    missing_correlation,
    missing_informativeness,
    pattern_entropy,
)


def build_grid(r: float, q: float, beta: float, gamma: float, n_blocks: int,
               subgroup: int, n_views: int = 3) -> dict[str, tuple[MissingSpec, NoiseSpec]]:
    m0, n0 = MissingSpec("M0", r), NoiseSpec("N0", q)
    grid = {
        "G0_M0_N0": (m0, n0),
        "G1_M1_N0": (MissingSpec("M1", r, beta=beta), n0),
        "G2_M2_N0": (MissingSpec("M2", r, gamma=gamma), n0),
        "G3_M3_N0": (MissingSpec("M3", r, n_blocks=n_blocks), n0),
        "G4_M0_N1": (m0, NoiseSpec("N1", q, neighbor_rank=1)),
        "G5_M0_N2": (m0, NoiseSpec("N2", q, subgroup_size=subgroup)),
        "G6_M1_N1": (MissingSpec("M1", r, beta=beta), NoiseSpec("N1", q, neighbor_rank=1)),
        "G7_M2_N1": (MissingSpec("M2", r, gamma=gamma), NoiseSpec("N1", q, neighbor_rank=1)),
        "C1_M0_N1k5": (m0, NoiseSpec("N1", q, neighbor_rank=5)),
        "C2_M0_N1k25": (m0, NoiseSpec("N1", q, neighbor_rank=25)),
    }
    if n_views < 3:
        grid.pop("G3_M3_N0", None)
    if r == 0.0:
        for k in list(grid):
            if not k.startswith(("G0", "G4", "G5", "C1", "C2")):
                grid.pop(k)
    return grid


def load_views(path: Path) -> tuple[list[np.ndarray], np.ndarray]:
    d = np.load(path, allow_pickle=True)
    keys = sorted(k for k in d.files if k.startswith("X"))
    if not keys or "y" not in d.files:
        raise ValueError(f"{path} must contain X0, X1, ... and y")
    return [np.asarray(d[k], dtype=np.float64) for k in keys], np.asarray(d["y"]).ravel()


def synthetic(n=900, n_views=3, n_classes=6, dim=30, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_classes, size=n)
    centers = rng.normal(scale=3.0, size=(n_classes, 12))
    z = centers[y] + rng.normal(scale=1.0, size=(n, 12))
    return [z @ rng.normal(size=(12, dim)) + rng.normal(scale=0.6, size=(n, dim))
            for _ in range(n_views)], y


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, help="view data .npz")
    ap.add_argument("--name", default=None, help="dataset name; defaults to the file name")
    ap.add_argument("--demo", action="store_true", help="self-test on synthetic data")
    ap.add_argument("--out", type=Path, default=Path("./artifacts"))
    ap.add_argument("--rate", type=float, default=0.5, help="per-view missing rate r")
    ap.add_argument("--q", type=float, default=0.5, help="mismatch fraction q in the reference cell")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--beta", type=float, default=8.0)
    ap.add_argument("--gamma", type=float, default=4.0)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--subgroup", type=int, default=20)
    ap.add_argument("--require-bound", action="store_true",
                    help="abort when the worst-case guarantee of Eq. (1) fails, even if the "
                         "realised per-seed budgets below are attainable")
    a = ap.parse_args()

    if a.demo:
        views, y, name = *synthetic(), "demo_synthetic"
    elif a.data:
        views, y = load_views(a.data)
        name = a.name or a.data.stem
    else:
        ap.error("either --data or --demo is required")

    n, v_num = views[0].shape[0], len(views)
    cap = (v_num - 1) / v_num
    if a.rate == 0.0:
        print("no-missing block (rate=0): exporting the N-axis cells only, for methods "
              "without a missingness mechanism")
    if a.rate > cap:
        ap.error(f"rate={a.rate} exceeds the ceiling {cap:.3f} (every instance must keep "
                 "at least one observed view)")

    grid = build_grid(a.rate, a.q, a.beta, a.gamma, a.blocks, a.subgroup, v_num)
    if v_num < 3:
        print("note: V=2, so cell G3 (M3 cohort missingness) has been removed -- at two "
              "views M3 and M0 are structurally indistinguishable")

    b = coobservation_bound(n, v_num, max(a.rate, 1e-9), a.q)
    print(f"co-observation  independent ~{b['eligible_mcar']:.0f}  "
          f"disjoint worst case ~{b['eligible_worst_case']:.0f}  "
          f"independent-MCAR budget ~{b['required']:.0f}  "
          f"guarantee holds up to r={b['max_feasible_rate']:.3f}")
    if not b["feasible"]:
        msg = (f"r={a.rate} with q={a.q} exceeds the worst-case guarantee: a missing "
               f"pattern with disjoint missing sets leaves {b['eligible_worst_case']:.0f} "
               f"co-observed instances, fewer than the independent-MCAR budget of "
               f"{b['required']:.0f}.")
        if a.require_bound:
            print(f"\n[ABORT] {msg}\n  --require-bound is set; lower r to <= "
                  f"{b['max_feasible_rate']:.3f} or lower q.", file=sys.stderr)
            return 2
        print(f"note: {msg}\n  The guarantee is conservative. The budget actually used "
              f"is the count realised in the reference cell for each seed, checked "
              f"against every cell below.")

    print("pre-check: co-observation per seed and per cell (with anchor rotation) ...")
    targets: dict[int, np.ndarray] = {}
    anchors: dict[int, int] = {}
    worst_ratio, worst_where = 1.0, ""
    for seed in a.seeds:
        anchor = seed % v_num
        anchors[seed] = anchor
        achievable = np.full(v_num, np.inf)
        binding_v = None
        for cell, (m_spec, _) in grid.items():
            rng = np.random.default_rng(seed)
            mask, _ = apply_missing(views, y, m_spec, rng)
            for v in range(v_num):
                if v == anchor:
                    continue
                e = 2 * int((mask[:, anchor] & mask[:, v]).sum() // 2)
                if e < achievable[v]:
                    achievable[v], binding_v = e, f"{cell}/view{v}"
        achievable[anchor] = 0

        desired = degrade(views, y, MissingSpec("M0", a.rate), NoiseSpec("N0", a.q),
                          seed).n_mismatched_per_view.astype(int)
        tgt = ((np.minimum(desired, achievable.astype(int))) // 2) * 2
        targets[seed] = tgt

        off = [v for v in range(v_num) if v != anchor]
        ratio = float(np.min(tgt[off] / np.maximum(desired[off], 1))) if off else 1.0
        if ratio < worst_ratio:
            worst_ratio, worst_where = ratio, f"seed{seed}/{binding_v}"
        print(f"  seed{seed} anchor=v{anchor}  desired={desired.tolist()}  "
              f"target={tgt.tolist()}" + ("" if ratio >= 1.0 else f"  (reduced to {ratio:.0%})"))

    if worst_ratio < 0.5:
        print(f"\n[ABORT] the target mismatch count had to be reduced too far "
              f"(worst {worst_ratio:.0%} at {worst_where}); that cell would degenerate "
              f"into a meaningless experiment.\n"
              f"  Options: lower r to <= {b['max_feasible_rate']:.3f}, or lower q.",
              file=sys.stderr)
        return 2
    print()

    root = a.out / name
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / "data.npz", y=y,
                        **{f"X{v}": x for v, x in enumerate(views)})
    manifest: dict = {
        "dataset": name, "n": int(n), "n_views": int(v_num),
        "rate": a.rate, "q": a.q, "seeds": a.seeds,
        "beta": a.beta, "gamma": a.gamma, "blocks": a.blocks, "subgroup": a.subgroup,
        "params": {"beta": a.beta, "gamma": a.gamma, "blocks": a.blocks,
                   "subgroup": a.subgroup},
        "n_target": {str(s): targets[s].tolist() for s in a.seeds},
        "anchor": {str(s): anchors[s] for s in a.seeds},
        "coobservation_bound": {k: (float(v) if isinstance(v, float) else v)
                                for k, v in b.items()},
        "binding": worst_where,
        "cells": {},
    }

    print(f"{name}: n={n} V={v_num} r={a.rate} q={a.q} seeds={a.seeds}")
    print(f"{'cell':<14}{'seed':<6}{'INV':<7}{'missing/view':<14}{'mismatched':<14}"
          f"{'I_miss':>8}{'E_pat':>8}{'R_miss':>9}{'H_conf':>9}")

    for seed in a.seeds:
        target = targets[seed]
        ref = degrade(views, y, MissingSpec("M0", a.rate), NoiseSpec("N0", a.q), seed,
                      n_target=target)
        for cell, (m_spec, n_spec) in grid.items():
            d = degrade(views, y, m_spec, n_spec, seed, n_target=target)
            check_invariants(ref, d, strict=True)

            cdir = root / cell
            cdir.mkdir(exist_ok=True)
            np.savez_compressed(cdir / f"seed{seed}.npz", mask=d.mask, perm=d.perm,
                                mismatched=d.mismatched, anchor=np.int64(d.anchor))

            scal = {
                "I_miss": round(missing_informativeness(d.mask, y), 4),
                "E_pat": round(pattern_entropy(d.mask), 4),
                "R_miss": round(missing_correlation(d.mask), 4),
                "H_conf": round(mismatch_detectability(views, d), 4),
                "n_missing_per_view": d.n_missing_per_view.tolist(),
                "n_mismatched_per_view": d.n_mismatched_per_view.tolist(),
                "n_instances_with_any_view": d.n_instances_with_any_view,
                "anchor": d.anchor,
                "eligible_per_view": {
                    str(v): int((d.mask[:, d.anchor] & d.mask[:, v]).sum())
                    for v in range(v_num) if v != d.anchor
                },
            }
            manifest["cells"].setdefault(cell, {})[str(seed)] = scal
            print(f"{cell:<14}{seed:<6}{'pass':<7}"
                  f"{str(scal['n_missing_per_view']):<14}"
                  f"{str(scal['n_mismatched_per_view']):<14}"
                  f"{scal['I_miss']:>8.3f}{scal['E_pat']:>8.3f}"
                  f"{scal['R_miss']:>9.3f}{scal['H_conf']:>9.3f}")

    stale = [d for d in root.iterdir()
             if d.is_dir() and d.name not in grid]
    for d in stale:
        for f in d.glob("*"):
            f.unlink()
        d.rmdir()
        print(f"removed leftover cell directory: {d.name}")

    mpath = root / "manifest.json"
    if mpath.exists():
        prev = json.loads(mpath.read_text())
        merged = dict(prev)
        merged.update({k: v for k, v in manifest.items()
                       if k not in ("seeds", "n_target", "anchor", "cells")})
        merged["seeds"] = sorted(set(prev.get("seeds", [])) | set(manifest["seeds"]))
        for key in ("n_target", "anchor"):
            d = dict(prev.get(key, {})); d.update(manifest[key]); merged[key] = d
        cells = {c: dict(v) for c, v in prev.get("cells", {}).items()}
        for c, per_seed in manifest["cells"].items():
            cells.setdefault(c, {}).update(per_seed)
        merged["cells"] = cells
        manifest = merged
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"\nartefacts written to {root}  ({len(grid)} cells x {len(a.seeds)} seeds this "
          f"run; the manifest now records seeds {manifest['seeds']})")
    print(f"manifest {root / 'manifest.json'} -- the data source for Table T6 of docs/plan.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
