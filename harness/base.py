from __future__ import annotations

import json
import os
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

__all__ = [
    "Cell",
    "RunSpec",
    "Result",
    "BaselineAdapter",
    "materialize",
    "view_signature",
    "match_views",
    "clustering_metrics",
    "load_cell",
    "REGISTRY",
    "register",
]


@dataclass(frozen=True)
class Cell:
    dataset: str
    cell: str
    seed: int

    def __str__(self) -> str:
        return f"{self.dataset}/{self.cell}/seed{self.seed}"


@dataclass
class RunSpec:

    views: list[np.ndarray]
    labels: np.ndarray
    mask: np.ndarray
    perm: np.ndarray
    mismatched: np.ndarray
    n_clusters: int
    anchor: int
    cell: Cell
    repo_root: Path
    workdir: Path

    @property
    def n(self) -> int:
        return self.views[0].shape[0]

    @property
    def n_views(self) -> int:
        return len(self.views)

    def materialized(self) -> tuple[list[np.ndarray], np.ndarray]:
        return materialize(self.views, self.mask, self.perm)

    def reorder(self, view_order: tuple,
                expected_dims: "Sequence[int] | None" = None
                ) -> tuple[list[int], np.ndarray, np.ndarray]:
        vo = list(view_order) if view_order else list(range(self.n_views))
        if sorted(vo) != list(range(self.n_views)):
            raise ValueError(f"view_order={view_order} is not a permutation of 0..{self.n_views-1}")
        if expected_dims is not None:
            got = [int(np.asarray(self.views[c]).shape[1]) for c in vo]
            exp = [int(d) for d in expected_dims]
            if got != exp:
                raise RuntimeError(
                    f"view dimension mismatch: the repository expects {exp} at its slots, "
                    f"but view_order={tuple(vo)} feeds it {got}. "
                    f"Canonical view dimensions are {[int(np.asarray(v).shape[1]) for v in self.views]}; "
                    f"this mapping must be declared *per dataset* (see BaselineAdapter.view_orders).")
        return vo, self.mask[:, vo], self.perm[:, vo]


@dataclass
class Result:
    method: str
    dataset: str
    cell: str
    seed: int
    status: str = "ok"
    acc: float | None = None
    nmi: float | None = None
    ari: float | None = None
    seconds: float = 0.0
    commit: str | None = None
    reliability_path: str | None = None
    pred_path: str | None = None
    n_internal: int = 1
    internal_kind: str = "single"
    acc_std: float | None = None
    artifacts: str = ""
    note: str = ""

    def as_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def materialize(
    views: Sequence[np.ndarray], mask: np.ndarray, perm: np.ndarray
) -> tuple[list[np.ndarray], np.ndarray]:
    return [np.asarray(x)[perm[:, v]] for v, x in enumerate(views)], mask


def view_signature(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sd = x.std(axis=0)
    keep = sd > 1e-12
    if keep.sum() < 2:
        return np.array([float(keep.sum())])
    c = np.corrcoef(x[:, keep], rowvar=False)
    c = np.nan_to_num(c, nan=0.0)
    return np.sort(np.linalg.eigvalsh(c))[::-1]


def match_views(repo_views: Sequence[np.ndarray],
                canonical_views: Sequence[np.ndarray],
                tol: float = 1e-6) -> list[int]:
    sigs = [view_signature(v) for v in canonical_views]
    vo: list[int] = []
    for i, rv in enumerate(repo_views):
        s = view_signature(rv)
        d = [float(np.linalg.norm(s - t)) if s.shape == t.shape else float("inf")
             for t in sigs]
        order = np.argsort(d)
        best, second = int(order[0]), (int(order[1]) if len(order) > 1 else None)
        if d[best] > tol:
            raise RuntimeError(
                f"repository view {i} matches no canonical view (nearest distance {d[best]:.3g}). "
                "The loading logic or the preprocessing most likely disagrees with our "
                "canonical definition.")
        if second is not None and d[second] <= tol:
            raise RuntimeError(
                f"repository view {i} matches canonical views {best} and {second} equally well, "
                "so the mapping is not determined. The two views' correlation structures are "
                "too similar and another discriminator is needed.")
        vo.append(best)
    if sorted(vo) != list(range(len(canonical_views))):
        raise RuntimeError(f"the inferred mapping {vo} is not a permutation; refusing to use it.")
    return vo


def force_seed_from_env() -> int | None:
    raw = os.environ.get("MVL_FORCE_SEED")
    if not raw:
        return None
    seed = int(raw)
    import random as _random

    import torch
    _random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return seed


def match_labels(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    tu, ty = np.unique(y_true, return_inverse=True)
    pu, py = np.unique(y_pred, return_inverse=True)
    w = np.zeros((len(pu), len(tu)), dtype=np.int64)
    np.add.at(w, (py, ty), 1)
    r, c = linear_sum_assignment(-w)
    sentinel = tu.min() - 1
    lut = np.full(len(pu), sentinel, dtype=tu.dtype)
    lut[r] = tu[c]
    return lut[py]


def clustering_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    tu, ty = np.unique(y_true, return_inverse=True)
    pu, py = np.unique(y_pred, return_inverse=True)
    w = np.zeros((len(pu), len(tu)), dtype=np.int64)
    np.add.at(w, (py, ty), 1)
    r, c = linear_sum_assignment(-w)
    return {
        "acc": float(w[r, c].sum() / len(y_true)),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "ari": float(adjusted_rand_score(y_true, y_pred)),
    }


def load_cell(artifact_root: Path, dataset: str, cell: str, seed: int) -> dict:
    root = Path(artifact_root) / dataset
    data = np.load(root / "data.npz", allow_pickle=True)
    deg = np.load(root / cell / f"seed{seed}.npz")
    views = [np.asarray(data[k], dtype=np.float64)
             for k in sorted(k for k in data.files if k.startswith("X"))]
    y = np.asarray(data["y"]).ravel()
    return {
        "views": views,
        "labels": y,
        "mask": deg["mask"],
        "perm": deg["perm"],
        "mismatched": deg["mismatched"],
        "n_clusters": int(len(np.unique(y))),
        "anchor": int(deg["anchor"]) if "anchor" in deg.files else 0,
    }


def git_commit(repo_root: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or None
    except Exception:
        return None


@dataclass
class Integration:

    what: str
    file: str
    verified: bool = False
    optional: bool = False
    note: str = ""


class BaselineAdapter(ABC):

    name: str = ""
    family: str = ""
    repo: str = ""
    entry: str = ""
    exposes_reliability: bool | None = None
    internal_kind: str = "single"
    view_orders: dict = {}
    view_order: tuple = ()
    supports_missing: bool = True
    conda_env: str = ""
    integrations: tuple[Integration, ...] = ()

    def check_ready(self, repo_root: Path, strict: bool = True) -> list[str]:
        blockers: list[str] = []
        if not repo_root.exists():
            blockers.append(f"repository directory does not exist: {repo_root} (run setup/clone_all.sh first)")
        cur = os.environ.get("CONDA_DEFAULT_ENV", "")
        if self.conda_env and cur and cur != self.conda_env:
            blockers.append(
                f"wrong environment: currently {cur}, this method needs {self.conda_env}. "
                f"The three environments pin library versions to what each paper declares, "
                f"so results from the wrong environment are unusable (at best a crash, at "
                f"worst a silent version mismatch). Re-run under {self.conda_env}.")
        for it in self.integrations:
            if it.verified or it.optional:
                continue
            blockers.append(f"integration point not implemented: {it.what} -> see {it.file}")
        if strict and blockers:
            raise RuntimeError(f"[{self.name}] not ready:\n  " + "\n  ".join(blockers))
        return blockers

    def order_for(self, dataset: str) -> tuple:
        return self.view_orders.get(dataset, self.view_order)

    def pending_optional(self) -> list[str]:
        return [f"{it.what} -> see {it.file}"
                for it in self.integrations if not it.verified and it.optional]

    @abstractmethod
    def fit_predict(self, spec: RunSpec) -> tuple[np.ndarray, np.ndarray | None]:
        pass

    def run(self, spec: RunSpec) -> Result:
        res = Result(method=self.name, dataset=spec.cell.dataset,
                     cell=spec.cell.cell, seed=spec.cell.seed,
                     commit=git_commit(spec.repo_root))
        t0 = time.time()
        try:
            pred, rel = self.fit_predict(spec)
            preds = np.atleast_2d(np.asarray(pred))
            pdir = spec.workdir / "preds"
            pdir.mkdir(parents=True, exist_ok=True)
            pfile = pdir / f"{self.name}_seed{spec.cell.seed}.npy"
            np.save(pfile, preds.astype(np.int32))
            res.pred_path = str(pfile)
            mets = [clustering_metrics(spec.labels, p) for p in preds]
            res.n_internal = len(mets)
            for k in ("acc", "nmi", "ari"):
                setattr(res, k, float(np.mean([m[k] for m in mets])))
            if len(mets) > 1:
                res.acc_std = float(np.std([m["acc"] for m in mets], ddof=1))
                res.internal_kind = self.internal_kind
            if rel is not None:
                p = spec.workdir / f"reliability_{self.name}_{spec.cell.seed}.npy"
                p.parent.mkdir(parents=True, exist_ok=True)
                np.save(p, np.asarray(rel))
                res.reliability_path = str(p)
        except NotImplementedError as e:
            res.status, res.note = "no_code", str(e)
        except Exception as e:
            res.status, res.note = "failed", f"{type(e).__name__}: {e}"
            if os.environ.get("MVL_TRACEBACK"):
                import traceback
                traceback.print_exc()
        res.seconds = round(time.time() - t0, 2)
        return res


REGISTRY: dict[str, BaselineAdapter] = {}


def register(cls: type[BaselineAdapter]) -> type[BaselineAdapter]:
    if not cls.name:
        raise ValueError(f"{cls.__name__} has no name set")
    if cls.name in REGISTRY:
        raise ValueError(f"duplicate registration: {cls.name}")
    REGISTRY[cls.name] = cls()
    return cls
