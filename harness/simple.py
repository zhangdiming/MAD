from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .base import BaselineAdapter, RunSpec, register


def _standardize(x: np.ndarray, observed: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if not observed.any():
        return np.zeros_like(x)
    mu = x[observed].mean(axis=0)
    sd = x[observed].std(axis=0)
    sd[sd < 1e-12] = 1.0
    return (x - mu) / sd


def _mean_impute(x: np.ndarray, observed: np.ndarray) -> np.ndarray:
    out = x.copy()
    if observed.any():
        out[~observed] = x[observed].mean(axis=0)
    return out


def _prep(x: np.ndarray, observed: np.ndarray) -> np.ndarray:
    return _mean_impute(_standardize(x, observed), observed)


def _kmeans(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x)


class _Simple(BaselineAdapter):
    family = "simple"
    repo = "(implemented in this repository, no external dependency)"
    entry = "harness/simple.py"
    exposes_reliability = False
    integrations = ()

    def check_ready(self, repo_root, strict: bool = True) -> list[str]:
        return []


@register
class SingleView(_Simple):

    name = "S1_singleview"

    def fit_predict(self, spec: RunSpec):
        views, mask = spec.materialized()
        best, best_s, best_pred = None, -np.inf, None
        for v, x in enumerate(views):
            xi = _prep(x, mask[:, v])
            pred = _kmeans(xi, spec.n_clusters, spec.cell.seed)
            s = silhouette_score(xi, pred) if len(np.unique(pred)) > 1 else -1.0
            if s > best_s:
                best, best_s, best_pred = v, s, pred
        return best_pred, None


@register
class ConcatImpute(_Simple):

    name = "S2_concat"

    def fit_predict(self, spec: RunSpec):
        views, mask = spec.materialized()
        z = np.hstack([_prep(x, mask[:, v]) for v, x in enumerate(views)])
        return _kmeans(z, spec.n_clusters, spec.cell.seed), None


@register
class CompleteCase(_Simple):

    name = "S3_completecase"

    def fit_predict(self, spec: RunSpec):
        views, mask = spec.materialized()
        dims = [x.shape[1] for x in views]
        z = np.hstack([_prep(x, mask[:, v]) for v, x in enumerate(views)])
        col_view = np.concatenate([np.full(d, v) for v, d in enumerate(dims)])

        complete = mask.all(axis=1)
        if complete.sum() < spec.n_clusters:
            raise RuntimeError(
                f"only {int(complete.sum())} complete samples, fewer than the {spec.n_clusters} "
                "clusters; S3 is not usable under this missing mechanism (that is a result, "
                "not a failure)"
            )
        km = KMeans(n_clusters=spec.n_clusters, n_init=10,
                    random_state=spec.cell.seed).fit(z[complete])
        pred = np.empty(spec.n, dtype=int)
        pred[complete] = km.labels_
        for i in np.where(~complete)[0]:
            cols = np.isin(col_view, np.where(mask[i])[0])
            if not cols.any():
                pred[i] = 0
                continue
            d = ((km.cluster_centers_[:, cols] - z[i, cols]) ** 2).sum(axis=1)
            pred[i] = int(np.argmin(d))
        return pred, None
