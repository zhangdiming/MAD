from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from degradation import Degradation, check_invariants, mismatch_detectability

REF_CELLS = ("G0_M0_N0", "G4_M0_N1")
DESCRIBE_CELLS = ("G0_M0_N0", "G4_M0_N1", "C1_M0_N1k5", "C2_M0_N1k25", "G5_M0_N2")
CONTROL_CELLS = {
    "X1_M0_CMrand": 1,
    "X2_M0_XNN": 2,
    "X3_M0_Xrand": 3,
    "X4_M0_Srand": 4,
    "X5_M0_SNN": 5,
}
CLEAN_CELL = "Z0_M0_nomis"
SALT = 20261120


def pairs_from_perm(perm_v: np.ndarray, mism_v: np.ndarray) -> list[tuple[int, int]]:
    s = np.flatnonzero(mism_v)
    out = []
    for i in s:
        j = int(perm_v[i])
        if i < j:
            out.append((int(i), j))
    return out


def pair_class_matched_random(ref_pairs, y, rng):
    members = sorted({i for p in ref_pairs for i in p})
    pools: dict[int, list[int]] = {}
    for c in np.unique(y[members]):
        pools[int(c)] = [int(i) for i in rng.permutation([i for i in members if y[i] == c])]
    types = [(int(y[a]), int(y[b])) for a, b in ref_pairs]
    types = [types[t] for t in rng.permutation(len(types))]
    pairs = [(pools[ca].pop(), pools[cb].pop()) for ca, cb in types]
    assert all(len(v) == 0 for v in pools.values())
    return pairs, {"class_pair_types": len(set(tuple(sorted(t)) for t in types))}


def _repair_same_class(pairs, y, rng, max_tries=200000):
    pairs = [list(p) for p in pairs]
    tries = 0
    while tries < max_tries:
        bad = [t for t, (a, b) in enumerate(pairs) if y[a] == y[b]]
        if not bad:
            break
        t = bad[int(rng.integers(len(bad)))]
        u = int(rng.integers(len(pairs)))
        tries += 1
        if u == t:
            continue
        a, b = pairs[t]
        c, d = pairs[u]
        if y[a] != y[c] and y[b] != y[d]:
            pairs[t], pairs[u] = [a, c], [b, d]
        elif y[a] != y[d] and y[b] != y[c]:
            pairs[t], pairs[u] = [a, d], [b, c]
    left = sum(1 for a, b in pairs if y[a] == y[b])
    return [tuple(p) for p in pairs], left, tries


def pair_cross_class_random(members, y, rng):
    p = rng.permutation(members)
    pairs = [(int(p[i]), int(p[i + 1])) for i in range(0, len(p) - 1, 2)]
    pairs, left, tries = _repair_same_class(pairs, y, rng)
    return pairs, {"same_class_left": left, "repair_steps": tries}


def pair_same_class_random(members, y, rng):
    pairs, odd = [], []
    for c in np.unique(y[members]):
        m = rng.permutation([i for i in members if y[i] == c])
        for i in range(0, len(m) - 1, 2):
            pairs.append((int(m[i]), int(m[i + 1])))
        if len(m) % 2:
            odd.append(int(m[-1]))
    odd = [int(i) for i in rng.permutation(odd)]
    forced = [(odd[i], odd[i + 1]) for i in range(0, len(odd) - 1, 2)]
    return pairs + forced, {"forced_cross_class_pairs": len(forced)}


def pair_same_class_nn(members, x, y, rng):
    pairs, odd = [], []
    rounds_max = 0
    for c in np.unique(y[members]):
        pool = np.asarray([i for i in members if y[i] == c])
        rounds = 0
        while len(pool) >= 2:
            rounds += 1
            xp = x[pool]
            kk = int(min(len(pool), 3))
            dist, idx = NearestNeighbors(n_neighbors=kk).fit(xp).kneighbors(xp)
            cand = []
            for t in range(len(pool)):
                for d_, j in zip(dist[t], idx[t]):
                    if j != t:
                        cand.append((float(d_), t, int(j)))
                        break
            cand.sort(key=lambda e: e[0])
            taken = np.zeros(len(pool), dtype=bool)
            for _, a, b in cand:
                if taken[a] or taken[b]:
                    continue
                taken[a] = taken[b] = True
                pairs.append((int(pool[a]), int(pool[b])))
            pool = pool[~taken]
        rounds_max = max(rounds_max, rounds)
        if len(pool) == 1:
            odd.append(int(pool[0]))
    odd = [int(i) for i in rng.permutation(odd)]
    forced = [(odd[i], odd[i + 1]) for i in range(0, len(odd) - 1, 2)]
    return pairs + forced, {"matching_rounds_max": rounds_max,
                            "forced_cross_class_pairs": len(forced)}


def pair_cross_class_nn(members, x, y, rng, k_search=64):
    pool = np.asarray(members)
    pairs: list[tuple[int, int]] = []
    rounds = 0
    while len(pool) >= 2:
        rounds += 1
        xp, yp = x[pool], y[pool]
        kk = int(min(len(pool), k_search + 1))
        dist, idx = NearestNeighbors(n_neighbors=kk).fit(xp).kneighbors(xp)
        cand = []
        for t in range(len(pool)):
            hit = None
            for d_, j in zip(dist[t], idx[t]):
                if j != t and yp[j] != yp[t]:
                    hit = (float(d_), t, int(j))
                    break
            if hit is None:
                other = np.flatnonzero(yp != yp[t])
                if len(other):
                    dd = np.linalg.norm(xp[other] - xp[t], axis=1)
                    m = int(np.argmin(dd))
                    hit = (float(dd[m]), t, int(other[m]))
            if hit is not None:
                cand.append(hit)
        if not cand:
            break
        cand.sort(key=lambda e: e[0])
        taken = np.zeros(len(pool), dtype=bool)
        for _, a, b in cand:
            if taken[a] or taken[b]:
                continue
            taken[a] = taken[b] = True
            pairs.append((int(pool[a]), int(pool[b])))
        if not taken.any():
            break
        pool = pool[~taken]

    left = [int(i) for i in rng.permutation(pool)]
    repaired = forced_same = 0
    while len(left) >= 2:
        a, a2 = left.pop(), left.pop()
        c = y[a]
        best, best_cost = None, np.inf
        for t, (p, q) in enumerate(pairs):
            if y[p] != c and y[q] != c:
                cost = np.linalg.norm(x[a] - x[p]) + np.linalg.norm(x[a2] - x[q])
                if cost < best_cost:
                    best, best_cost = t, cost
        if best is None:
            pairs.append((a, a2))
            forced_same += 1
        else:
            p, q = pairs[best]
            pairs[best] = (a, p)
            pairs.append((a2, q))
            repaired += 1
    return pairs, {"matching_rounds": rounds, "leftover_repairs": repaired,
                   "forced_same_class_pairs": forced_same}


def describe(views, y, deg: Degradation, v: int, rng) -> dict:
    s = np.flatnonzero(deg.mismatched[:, v])
    partner = deg.perm[s, v]
    x = views[v]
    d_pair = np.linalg.norm(x[s] - x[partner], axis=1)
    r = rng.permutation(s)
    d_rand = np.linalg.norm(x[s] - x[r], axis=1)
    return {
        "n_mismatched": int(len(s)),
        "cross_class_fraction": round(float((y[s] != y[partner]).mean()), 4),
        "relative_partner_distance": round(float(d_pair.mean() / d_rand[r != s].mean()), 4),
        "H_conf": round(float(mismatch_detectability(views, deg)), 4),
    }


def as_degradation(mask, perm, mismatched, anchor) -> Degradation:
    return Degradation(mask=mask, perm=perm, mismatched=mismatched,
                       meta={"noise": {"anchor": int(anchor)}})


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def build_control(cell, views, y, g0, g4, v, rng):
    s = np.flatnonzero(g0["mismatched"][:, v])
    if cell == "X1_M0_CMrand":
        pairs, note = pair_class_matched_random(
            pairs_from_perm(g4["perm"][:, v], g4["mismatched"][:, v]), y, rng)
    elif cell == "X2_M0_XNN":
        pairs, note = pair_cross_class_nn(s.tolist(), views[v], y, rng)
    elif cell == "X3_M0_Xrand":
        pairs, note = pair_cross_class_random(s.tolist(), y, rng)
    elif cell == "X4_M0_Srand":
        pairs, note = pair_same_class_random(s.tolist(), y, rng)
    elif cell == "X5_M0_SNN":
        pairs, note = pair_same_class_nn(s.tolist(), views[v], y, rng)
    else:
        raise ValueError(cell)

    n = len(y)
    perm = np.tile(np.arange(n)[:, None], (1, len(views)))
    mism = np.zeros_like(g0["mismatched"])
    for a, b in pairs:
        perm[a, v], perm[b, v] = b, a
        mism[[a, b], v] = True

    assert len(pairs) * 2 == len(s), (cell, len(pairs), len(s))
    assert (mism == g0["mismatched"]).all(), cell
    assert (perm[perm[:, v], v] == np.arange(n)).all(), cell
    assert (perm[s, v] != s).all(), cell
    return perm, mism, note


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True,
                    help="main-block artefact root holding <dataset>/data.npz and G0/G4")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", default=["Scene15", "Reuters", "LandUse21"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--cells", nargs="+", default=list(CONTROL_CELLS))
    ap.add_argument("--with-reference", action="store_true",
                    help="also copy G0 and G4 unchanged into the output root")
    a = ap.parse_args()
    bad = [c for c in a.cells if c not in CONTROL_CELLS and c != CLEAN_CELL]
    if bad:
        ap.error(f"unknown cells {bad}; choose from {list(CONTROL_CELLS) + [CLEAN_CELL]}")

    print(f"{'dataset':<10}{'cell':<14}{'seed':<5}{'cross':>7}{'dist':>7}{'H_conf':>8}  notes")
    for ds in a.datasets:
        src = a.src / ds
        data = np.load(src / "data.npz")
        views = [np.asarray(data[k], dtype=np.float64)
                 for k in sorted(k for k in data.files if k.startswith("X"))]
        y = np.asarray(data["y"]).ravel()
        root = a.out / ds
        root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "data.npz", root / "data.npz")

        src_man = src / "manifest.json"
        src_params = {}
        if src_man.exists():
            sm = json.loads(src_man.read_text())
            src_params = {k: sm[k] for k in ("rate", "q", "beta", "gamma", "blocks",
                                             "subgroup", "n_target", "anchor") if k in sm}
        manifest = {
            "dataset": ds, "n": int(len(y)), "n_views": len(views),
            "role": "diagnostic control cells; pairing built from ground-truth labels "
                    "(INV-5 deliberately not satisfied); labels do not enter any "
                    "method's training objective",
            "source_root": a.src.name,
            "source_params": src_params,
            "source_md5": {}, "reference": {}, "cells": {},
        }
        for seed in a.seeds:
            g0 = np.load(src / "G0_M0_N0" / f"seed{seed}.npz")
            g4 = np.load(src / "G4_M0_N1" / f"seed{seed}.npz")
            for c in REF_CELLS:
                manifest["source_md5"].setdefault(c, {})[str(seed)] = md5(src / c / f"seed{seed}.npz")
            anchor = int(g0["anchor"])
            assert anchor == int(g4["anchor"])
            assert (g0["mask"] == g4["mask"]).all() and (g0["mismatched"] == g4["mismatched"]).all(), \
                f"{ds} seed{seed}: G0 and G4 do not share the mask and mismatched set"
            vs = [v for v in range(len(views)) if v != anchor and g0["mismatched"][:, v].any()]
            assert len(vs) == 1, "control cells are defined for two-view artefacts"
            v = vs[0]
            ref = as_degradation(g0["mask"], g0["perm"], g0["mismatched"], anchor)

            for c in DESCRIBE_CELLS:
                f = src / c / f"seed{seed}.npz"
                if not f.exists():
                    continue
                e = np.load(f)
                d = as_degradation(e["mask"], e["perm"], e["mismatched"], int(e["anchor"]))
                desc = describe(views, y, d, v, np.random.default_rng((seed, 0, SALT)))
                manifest["reference"].setdefault(c, {})[str(seed)] = desc
                if a.with_reference and c in REF_CELLS:
                    (root / c).mkdir(exist_ok=True)
                    shutil.copy2(f, root / c / f"seed{seed}.npz")

            for c in a.cells:
                if c == CLEAN_CELL:
                    n = len(y)
                    perm = np.tile(np.arange(n)[:, None], (1, len(views)))
                    mism = np.zeros_like(g0["mismatched"])
                    (root / c).mkdir(exist_ok=True)
                    np.savez_compressed(root / c / f"seed{seed}.npz", mask=g0["mask"].copy(),
                                        perm=perm, mismatched=mism, anchor=np.int64(anchor))
                    manifest["cells"].setdefault(c, {})[str(seed)] = {
                        "n_mismatched": 0, "cross_class_fraction": 0.0,
                        "relative_partner_distance": 0.0, "H_conf": float("nan"),
                        "invariants": {"mask_equals_G0": True},
                        "construction": {"pairing": "identity"},
                    }
                    print(f"{ds:<10}{c:<14}{seed:<5}{0.0:>7.3f}{0.0:>7.3f}{'--':>8}  "
                          "true pairs, G0 mask")
                    continue
                rng = np.random.default_rng((seed, CONTROL_CELLS[c], SALT))
                perm, mism, note = build_control(c, views, y, g0, g4, v, rng)
                d = as_degradation(g0["mask"].copy(), perm, mism, anchor)
                inv = check_invariants(ref, d, strict=True)
                desc = describe(views, y, d, v, np.random.default_rng((seed, 0, SALT)))
                (root / c).mkdir(exist_ok=True)
                np.savez_compressed(root / c / f"seed{seed}.npz", mask=d.mask, perm=d.perm,
                                    mismatched=d.mismatched, anchor=np.int64(anchor))
                manifest["cells"].setdefault(c, {})[str(seed)] = {
                    **desc, "invariants": {k: bool(x) for k, x in inv.items()},
                    "construction": note,
                }
                print(f"{ds:<10}{c:<14}{seed:<5}{desc['cross_class_fraction']:>7.3f}"
                      f"{desc['relative_partner_distance']:>7.3f}{desc['H_conf']:>8.3f}  {note}")
            for c in DESCRIBE_CELLS:
                r = manifest["reference"].get(c, {}).get(str(seed))
                if r:
                    print(f"{ds:<10}{c:<14}{seed:<5}{r['cross_class_fraction']:>7.3f}"
                          f"{r['relative_partner_distance']:>7.3f}{r['H_conf']:>8.3f}  (existing)")

        mpath = root / "manifest.json"
        if mpath.exists():
            prev = json.loads(mpath.read_text())
            for key in ("source_md5", "reference", "cells"):
                for c, per_seed in manifest[key].items():
                    prev.setdefault(key, {}).setdefault(c, {}).update(per_seed)
            manifest = {**manifest, **{k: prev[k] for k in ("source_md5", "reference", "cells")}}
        mpath.write_text(json.dumps(manifest, indent=2))
    print(f"\nwritten to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
