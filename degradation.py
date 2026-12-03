from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

__all__ = [
    "MissingSpec",
    "NoiseSpec",
    "Degradation",
    "apply_missing",
    "apply_noise",
    "degrade",
    "check_invariants",
    "coobservation_bound",
    "missing_informativeness",
    "pattern_entropy",
    "missing_correlation",
    "mismatch_detectability",
]

_EPS = 1e-12


@dataclass(frozen=True)
class MissingSpec:

    kind: Literal["M0", "M1", "M2", "M3"]
    rate: float
    beta: float = 8.0
    gamma: float = 4.0
    outlier_missing: bool = True
    n_blocks: int = 6


@dataclass(frozen=True)
class NoiseSpec:

    kind: Literal["N0", "N1", "N2"]
    rate: float
    neighbor_rank: int = 1
    subgroup_size: int = 20


@dataclass
class Degradation:

    mask: np.ndarray
    perm: np.ndarray
    mismatched: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def anchor(self) -> int:
        return int(self.meta.get("noise", {}).get("anchor", 0))

    @property
    def n_missing_per_view(self) -> np.ndarray:
        return (~self.mask).sum(axis=0)

    @property
    def n_missing_total(self) -> int:
        return int((~self.mask).sum())

    @property
    def n_mismatched_per_view(self) -> np.ndarray:
        return self.mismatched.sum(axis=0)

    @property
    def n_instances_with_any_view(self) -> int:
        return int((self.mask.sum(axis=1) > 0).sum())


def _gumbel_keys(log_w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    u = rng.random(log_w.shape)
    return log_w - np.log(-np.log(np.clip(u, _EPS, 1 - _EPS)))


def _outlyingness(x: np.ndarray) -> np.ndarray:
    xs = StandardScaler().fit_transform(x)
    d = np.linalg.norm(xs - xs.mean(axis=0, keepdims=True), axis=1)
    order = np.argsort(np.argsort(d, kind="stable"), kind="stable")
    return order / max(len(d) - 1, 1)


def _missing_weights(
    views: Sequence[np.ndarray],
    labels: np.ndarray | None,
    spec: MissingSpec,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    n = views[0].shape[0]
    v_num = len(views)
    meta: dict = {}

    if spec.kind == "M0":
        return np.ones((n, v_num)), meta

    if spec.kind == "M1":
        if labels is None:
            raise ValueError(
                "M1 requires ground-truth labels: label-dependent missingness is "
                "precisely the data-generating process it simulates"
            )
        classes = np.unique(labels)
        hi = rng.permutation(classes)[: max(1, len(classes) // 2)]
        w_cls = {c: (spec.beta if c in set(hi.tolist()) else 1.0) for c in classes}
        w = np.array([w_cls[c] for c in labels], dtype=float)[:, None]
        meta["high_missing_classes"] = sorted(hi.tolist())
        return np.repeat(w, v_num, axis=1), meta

    if spec.kind == "M2":
        w = np.empty((n, v_num))
        for v, x in enumerate(views):
            u = _outlyingness(x)
            if not spec.outlier_missing:
                u = 1.0 - u
            w[:, v] = np.exp(spec.gamma * (2.0 * u - 1.0))
        meta["direction"] = "outlier_missing" if spec.outlier_missing else "typical_missing"
        return w, meta

    raise ValueError(f"weights do not apply to {spec.kind}")


def _column_constrained_mask(
    weights: np.ndarray, m_per_view: int, rng: np.random.Generator
) -> np.ndarray:
    n, v_num = weights.shape
    cap = v_num - 1
    if m_per_view * v_num > n * cap:
        raise ValueError(
            f"infeasible: {m_per_view * v_num} masked entries required, but each row "
            f"admits at most {cap}, giving a ceiling of {n * cap}. "
            f"Lower rate to <= {cap / v_num:.3f}"
        )

    keys = _gumbel_keys(np.log(np.clip(weights, _EPS, None)), rng)
    z = np.zeros((n, v_num), dtype=bool)
    row_cnt = np.zeros(n, dtype=int)
    col_cnt = np.zeros(v_num, dtype=int)

    for idx in np.argsort(-keys, axis=None):
        i, v = divmod(int(idx), v_num)
        if col_cnt[v] >= m_per_view or row_cnt[i] >= cap:
            continue
        z[i, v] = True
        row_cnt[i] += 1
        col_cnt[v] += 1
        if col_cnt.min() >= m_per_view:
            break

    for v in range(v_num):
        guard = 0
        while col_cnt[v] < m_per_view:
            guard += 1
            if guard > 10 * n:
                raise RuntimeError(f"view {v} cannot be filled to {m_per_view}; lower rate")
            free = np.where((~z[:, v]) & (row_cnt < cap))[0]
            if free.size:
                i = int(free[np.argmax(keys[free, v])])
                z[i, v] = True
                row_cnt[i] += 1
                col_cnt[v] += 1
                continue
            sat = np.where((~z[:, v]) & (row_cnt >= cap))[0]
            if not sat.size:
                raise RuntimeError(f"view {v} admits no augmenting move; lower rate")
            i = int(sat[0])
            u = int(np.where(z[i])[0][0])
            j_cand = np.where((~z[:, u]) & (row_cnt < cap))[0]
            j_cand = j_cand[j_cand != i]
            if not j_cand.size:
                raise RuntimeError(f"view {u} has no refill candidate; lower rate")
            j = int(j_cand[np.argmax(keys[j_cand, u])])
            z[i, u] = False
            z[i, v] = True
            z[j, u] = True
            row_cnt[j] += 1
            col_cnt[v] += 1

    return z


def _block_mask(
    n: int, v_num: int, m_per_view: int, spec: MissingSpec, rng: np.random.Generator
) -> tuple[np.ndarray, dict]:
    cap = v_num - 1
    total = m_per_view * v_num
    if total > n * cap:
        raise ValueError(f"infeasible: rate must be <= {cap / v_num:.3f}")

    sizes = rng.integers(1, cap + 1, size=spec.n_blocks)
    patterns = []
    for k in sizes:
        patterns.append(np.sort(rng.permutation(v_num)[:k]))
    block_of = rng.integers(0, spec.n_blocks, size=n)

    z = np.zeros((n, v_num), dtype=bool)
    for i in range(n):
        z[i, patterns[block_of[i]]] = True

    guard = 0
    while z.sum() != total:
        guard += 1
        if guard > 20 * n:
            raise RuntimeError("M3 total-count repair did not converge")
        if z.sum() < total:
            cand = np.where(z.sum(axis=1) < cap)[0]
            i = int(rng.choice(cand))
            v = int(rng.choice(np.where(~z[i])[0]))
            z[i, v] = True
        else:
            cand = np.where(z.sum(axis=1) > 0)[0]
            i = int(rng.choice(cand))
            v = int(rng.choice(np.where(z[i])[0]))
            z[i, v] = False

    moved = 0
    guard = 0
    while True:
        col = z.sum(axis=0)
        resid = col - m_per_view
        if not resid.any():
            break
        guard += 1
        if guard > 50 * n:
            raise RuntimeError("M3 per-view repair did not converge")
        v_over = int(np.argmax(resid))
        v_under = int(np.argmin(resid))
        cand = np.where(z[:, v_over] & (~z[:, v_under]))[0]
        if not cand.size:
            raise RuntimeError("M3 admits no feasible move between columns")
        i = int(rng.choice(cand))
        z[i, v_over] = False
        z[i, v_under] = True
        moved += 1

    meta = {
        "block_patterns": [p.tolist() for p in patterns],
        "instances_perturbed_by_repair": moved,
    }
    return z, meta


def apply_missing(
    views: Sequence[np.ndarray],
    labels: np.ndarray | None,
    spec: MissingSpec,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    n = views[0].shape[0]
    v_num = len(views)
    m = int(round(spec.rate * n))

    if spec.kind == "M3":
        z, meta = _block_mask(n, v_num, m, spec, rng)
    else:
        w, meta = _missing_weights(views, labels, spec, rng)
        z = _column_constrained_mask(w, m, rng)

    meta.update({"kind": spec.kind, "rate": spec.rate, "m_per_view": m})
    return ~z, meta


def _pair_uniform(sel: np.ndarray, rng: np.random.Generator) -> list[tuple[int, int]]:
    p = rng.permutation(sel)
    return [(int(p[i]), int(p[i + 1])) for i in range(0, len(p) - 1, 2)]


def _pair_rank_k(
    sel: np.ndarray, x_sel: np.ndarray, k: int, rng: np.random.Generator
) -> tuple[list[tuple[int, int]], int]:
    pool = np.arange(len(sel))
    pairs: list[tuple[int, int]] = []
    rounds = 0
    while len(pool) >= 2:
        rounds += 1
        k_eff = int(min(max(k, 1), len(pool) - 1))
        nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(x_sel[pool])
        dist, idx = nn.kneighbors(x_sel[pool])
        cand = [(float(dist[t, k_eff]), int(t), int(idx[t, k_eff])) for t in range(len(pool))]
        cand.sort(key=lambda e: e[0])
        taken = np.zeros(len(pool), dtype=bool)
        for _, a, b in cand:
            if a == b or taken[a] or taken[b]:
                continue
            taken[a] = taken[b] = True
            pairs.append((int(sel[pool[a]]), int(sel[pool[b]])))
        pool = pool[~taken]
        if not taken.any():
            break
    return pairs, rounds


def _cycles_by_subgroup(
    sel: np.ndarray, x_sel: np.ndarray, size: int, rng: np.random.Generator
) -> list[np.ndarray]:
    n_groups = int(max(2, min(len(sel) // max(size, 2), len(sel) - 1)))
    km = KMeans(n_clusters=n_groups, n_init=4, random_state=int(rng.integers(1 << 31)))
    g = km.fit_predict(x_sel)

    groups: list[list[int]] = []
    orphans: list[int] = []
    for gid in np.unique(g):
        members = sel[g == gid].tolist()
        (groups if len(members) >= 2 else orphans).append(members if len(members) >= 2 else members[0])
    if len(orphans) >= 2:
        groups.append(orphans)
    elif len(orphans) == 1:
        if groups:
            groups[-1].append(orphans[0])
        else:
            return []
    return [rng.permutation(np.asarray(m)) for m in groups]


def apply_noise(
    views: Sequence[np.ndarray],
    mask: np.ndarray,
    spec: NoiseSpec,
    rng: np.random.Generator,
    n_target: Sequence[int] | None = None,
    anchor: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    n = views[0].shape[0]
    v_num = len(views)
    perm = np.tile(np.arange(n)[:, None], (1, v_num))
    mismatched = np.zeros((n, v_num), dtype=bool)
    meta: dict = {"kind": spec.kind, "rate": spec.rate, "anchor": int(anchor),
                  "per_view": {}}

    for v in range(v_num):
        if v == anchor:
            continue
        elig = np.where(mask[:, anchor] & mask[:, v])[0]
        if n_target is None:
            n_sel = 2 * int(np.floor(spec.rate * len(elig) / 2.0))
        else:
            n_sel = int(n_target[v])
            if n_sel % 2:
                raise ValueError(f"n_target[{v}]={n_sel} must be even (instances are swapped in pairs)")
            if n_sel > len(elig):
                raise ValueError(
                    f"view {v}: target mismatch count {n_sel} exceeds the {len(elig)} "
                    "eligible instances. This missing mechanism leaves too few "
                    "co-observed instances; lower rate, or lower q in the reference cell"
                )
        if n_sel < 2:
            meta["per_view"][v] = {"eligible": int(len(elig)), "selected": 0}
            continue
        sel = rng.permutation(elig)[:n_sel]
        info: dict = {"eligible": int(len(elig)), "selected": int(n_sel)}

        if spec.kind == "N0":
            for a, b in _pair_uniform(sel, rng):
                perm[a, v], perm[b, v] = b, a
                mismatched[[a, b], v] = True

        elif spec.kind == "N1":
            pairs, rounds = _pair_rank_k(sel, views[v][sel], spec.neighbor_rank, rng)
            for a, b in pairs:
                perm[a, v], perm[b, v] = b, a
                mismatched[[a, b], v] = True
            info["matching_rounds"] = rounds
            info["neighbor_rank"] = spec.neighbor_rank

        elif spec.kind == "N2":
            groups = _cycles_by_subgroup(sel, views[v][sel], spec.subgroup_size, rng)
            for members in groups:
                shifted = np.roll(members, 1)
                perm[members, v] = shifted
                mismatched[members, v] = True
            info["n_subgroups"] = len(groups)
        else:
            raise ValueError(spec.kind)

        info["actually_mismatched"] = int(mismatched[:, v].sum())
        meta["per_view"][v] = info

    return perm, mismatched, meta


def degrade(
    views: Sequence[np.ndarray],
    labels: np.ndarray | None,
    missing: MissingSpec,
    noise: NoiseSpec,
    seed: int,
    n_target: Sequence[int] | None = None,
    anchor: int | None = None,
) -> Degradation:
    rng = np.random.default_rng(seed)
    a = seed % len(views) if anchor is None else int(anchor)
    mask, m_meta = apply_missing(views, labels, missing, rng)
    perm, mismatched, n_meta = apply_noise(views, mask, noise, rng, n_target=n_target,
                                           anchor=a)
    return Degradation(
        mask=mask,
        perm=perm,
        mismatched=mismatched,
        meta={"seed": seed, "missing": m_meta, "noise": n_meta},
    )


def check_invariants(ref: Degradation, other: Degradation, strict: bool = True) -> dict:
    checks = {
        "INV-1 marginal missing total": (ref.n_missing_total, other.n_missing_total),
        "INV-2 mismatches per non-anchor view": (
            ref.n_mismatched_per_view.tolist(),
            other.n_mismatched_per_view.tolist(),
        ),
        "INV-3 missing entries per view": (
            ref.n_missing_per_view.tolist(),
            other.n_missing_per_view.tolist(),
        ),
        "INV-4 effective sample size": (ref.n_instances_with_any_view, other.n_instances_with_any_view),
    }
    result = {k: (a == b) for k, (a, b) in checks.items()}
    result["INV-3b missing counts equal across views"] = bool(
        len(set(other.n_missing_per_view.tolist())) == 1
    )
    if strict:
        bad = [k for k, ok in result.items() if not ok]
        if bad:
            detail = "\n".join(
                f"  {k}: ref={checks[k][0]} other={checks[k][1]}" for k in bad if k in checks
            )
            raise AssertionError("invariants not satisfied:\n" + detail)
    return result


def missing_informativeness(
    mask: np.ndarray, labels: np.ndarray, n_splits: int = 5, seed: int = 0
) -> float:
    x = (~mask).astype(float)
    if x.std(axis=0).max() < _EPS:
        return 0.5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for tr, te in skf.split(x, labels):
        if len(np.unique(labels[tr])) < 2:
            continue
        clf = LogisticRegression(max_iter=2000)
        clf.fit(x[tr], labels[tr])
        proba = clf.predict_proba(x[te])
        present = np.unique(labels[te])
        keep = np.isin(clf.classes_, present)
        if keep.sum() < 2:
            continue
        p = proba[:, keep]
        p = p / np.clip(p.sum(axis=1, keepdims=True), _EPS, None)
        try:
            scores.append(
                roc_auc_score(labels[te], p, multi_class="ovr", average="macro",
                              labels=clf.classes_[keep])
            )
        except ValueError:
            continue
    return float(np.mean(scores)) if scores else 0.5


def coobservation_bound(n: int, n_views: int, rate: float, q: float) -> dict:
    mcar = n * (1.0 - rate) ** 2
    worst = max(0.0, n * (1.0 - 2.0 * rate))
    need = q * mcar
    lo, hi = 0.0, (n_views - 1) / n_views
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1 - 2 * mid) >= q * (1 - mid) ** 2:
            lo = mid
        else:
            hi = mid
    return {
        "eligible_mcar": mcar,
        "eligible_worst_case": worst,
        "required": need,
        "feasible": worst >= need,
        "max_feasible_rate": lo,
    }


def pattern_entropy(mask: np.ndarray) -> float:
    from collections import Counter

    v_num = mask.shape[1]
    counts = np.array(list(Counter(map(tuple, (~mask).astype(int).tolist())).values()), float)
    p = counts / counts.sum()
    h = float(-(p * np.log(np.clip(p, _EPS, None))).sum())
    return h / np.log(2 ** v_num - 1)


def missing_correlation(mask: np.ndarray) -> float:
    z = (~mask).astype(float)
    v_num = z.shape[1]
    vals = []
    for i in range(v_num):
        for j in range(i + 1, v_num):
            a, b = z[:, i], z[:, j]
            if a.std() < _EPS or b.std() < _EPS:
                continue
            vals.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(vals)) if vals else float("nan")


def mismatch_detectability(
    views: Sequence[np.ndarray],
    deg: Degradation,
    view: int | None = None,
    n_neighbors: int = 10,
) -> float:
    a = deg.anchor
    v = view if view is not None else next(i for i in range(len(views)) if i != a)
    idx = np.where(deg.mask[:, a] & deg.mask[:, v])[0]
    y = deg.mismatched[idx, v].astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")

    k = int(min(n_neighbors, len(idx) - 1))
    i0 = _nearest_others(views[a][idx], k)
    held = deg.perm[idx, v]
    iv = _nearest_others(views[v][held], k)

    cons = np.empty(len(idx))
    for t in range(len(idx)):
        s0, sv = set(i0[t].tolist()), set(iv[t].tolist())
        cons[t] = len(s0 & sv) / max(len(s0 | sv), 1)
    return float(roc_auc_score(y, -cons))


def _nearest_others(x: np.ndarray, k: int, margin: int = 20) -> np.ndarray:
    m = len(x)
    kk = int(min(k + 1 + margin, m))
    _, cand = NearestNeighbors(n_neighbors=kk, algorithm="brute").fit(x).kneighbors(x)
    out = np.empty((m, k), dtype=np.int64)
    for t in range(m):
        c = cand[t][cand[t] != t]
        d = np.sqrt(((x[c] - x[t]) ** 2).sum(axis=1))
        o = np.lexsort((c, d))
        if kk < m and not d.max() > d[o[k - 1]] * (1 + 1e-9) + 1e-12:
            c = np.delete(np.arange(m), t)
            d = np.sqrt(((x[c] - x[t]) ** 2).sum(axis=1))
            o = np.lexsort((c, d))
        out[t] = c[o[:k]]
    return out


def _synthetic(n=900, n_views=3, n_classes=6, dim=30, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_classes, size=n)
    centers = rng.normal(scale=3.0, size=(n_classes, 12))
    z = centers[y] + rng.normal(scale=1.0, size=(n, 12))
    views = []
    for _ in range(n_views):
        w = rng.normal(size=(12, dim))
        views.append(z @ w + rng.normal(scale=0.6, size=(n, dim)))
    return views, y


def _main() -> None:
    views, y = _synthetic()
    r, q, seed = 0.5, 0.5, 7

    ref = degrade(views, y, MissingSpec("M0", r), NoiseSpec("N0", q), seed)
    tgt = ref.n_mismatched_per_view

    print(f"reference cell G0 = M0/N0   n={views[0].shape[0]}  V={len(views)}  r={r}  q={q}")
    print(f"  missing per view {ref.n_missing_per_view.tolist()}   "
          f"mismatched instances {tgt.tolist()}   effective sample size {ref.n_instances_with_any_view}")
    print(f"  (every other cell injects n_target={tgt.tolist()}, never a fraction)\n")

    def line(tag, d):
        check_invariants(ref, d, strict=True)
        h = mismatch_detectability(views, d)
        print(f"  {tag:<22}{'pass':<6}{str(d.n_missing_per_view.tolist()):<17}"
              f"{str(d.n_mismatched_per_view.tolist()):<15}"
              f"{missing_informativeness(d.mask, y):>8.3f}"
              f"{pattern_entropy(d.mask):>8.3f}{h:>9.3f}")

    header = (f"  {'cell':<22}{'INV':<6}{'missing/view':<17}{'mismatched':<15}"
              f"{'I_miss':>8}{'E_pat':>8}{'H_conf':>9}")

    print("missing axis (N held at N0)")
    print(header)
    for tag, spec in [
        ("G0  M0", MissingSpec("M0", r)),
        ("G1  M1(beta=8)", MissingSpec("M1", r, beta=8.0)),
        ("G2  M2(gamma=4)", MissingSpec("M2", r, gamma=4.0)),
        ("G3  M3(B=6)", MissingSpec("M3", r, n_blocks=6)),
    ]:
        line(tag, degrade(views, y, spec, NoiseSpec("N0", q), seed, n_target=tgt))

    print("\nmismatch axis (M held at M0)")
    print(header)
    for tag, spec in [
        ("G0  N0", NoiseSpec("N0", q)),
        ("    N1(k=50)", NoiseSpec("N1", q, neighbor_rank=50)),
        ("G4  N1(k=25)", NoiseSpec("N1", q, neighbor_rank=25)),
        ("    N1(k=5)", NoiseSpec("N1", q, neighbor_rank=5)),
        ("    N1(k=1)", NoiseSpec("N1", q, neighbor_rank=1)),
        ("G5  N2(s=20)", NoiseSpec("N2", q, subgroup_size=20)),
    ]:
        line(tag, degrade(views, y, MissingSpec("M0", r), spec, seed, n_target=tgt))

    print("\ncorners (M x N interaction)")
    print(header)
    for tag, m_spec, n_spec in [
        ("G6  M1xN1(k=1)", MissingSpec("M1", r), NoiseSpec("N1", q, neighbor_rank=1)),
        ("G7  M2xN1(k=1)", MissingSpec("M2", r), NoiseSpec("N1", q, neighbor_rank=1)),
    ]:
        line(tag, degrade(views, y, m_spec, n_spec, seed, n_target=tgt))

    print("\nAll cells passed the strict INV-1..4 assertions (check_invariants strict=True).")


if __name__ == "__main__":
    _main()
