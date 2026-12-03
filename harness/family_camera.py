from __future__ import annotations

import contextlib
import importlib
import os
import sys
from pathlib import Path

import numpy as np

from .base import BaselineAdapter, Integration, RunSpec, register

_INTEGRATIONS = (
    Integration(
        what="restore CAMERA's own normalisation (bypassing load_data drops it)",
        file="the dispatch at datasets.py:67-70 / datasets.py:202 :: data_normalize",
        verified=True,
        note="CAMERA normalises **every** dataset: per-dimension z-score for "
             "Scene15/LandUse21, global z-score for Reuters (normalize='sample' is in "
             "fact one mean/std over the whole matrix). Measured: restoring it changes "
             "NMI on Scene15/G0/seed0 by 2.9 points; see docs/baselines.md Section 4e.",
    ),
    Integration(
        what="set argv before the import (module-level parse_args, which also sets dataset_name)",
        file="run_clustering.py:37-39",
        verified=True,
        note="The same import-time side effect as SURE's run.py.",
    ),
    Integration(
        what="bypass TT_split / get_sn and consume external mask/perm",
        file="datasets.py :: load_data(args) -> (all_data, all_label, all_label_X, "
             "all_label_Y, mask, pair_sample)",
        verified=True,
        note="get_dataset calls the module-global load_data, so patching here suffices; "
             "the data orientation is (n, d).",
    ),
    Integration(
        what="capture the k-means assignment and the ground truth",
        file="evaluation.py :: get_cluster_sols / clustering(x_list, y)",
        verified=True,
        note="clustering returns only scores, so the assignment must come from the "
             "get_cluster_sols it calls.",
    ),
    Integration(
        what="confirm a per-instance reliability score usable as AUC_rel",
        file="model_clustering.py",
        verified=False,
        optional=True,
        note="The community-aware representation may expose a per-instance reliability; "
             "unconfirmed, currently returns None.",
    ),
)


def _repo_preprocess(ds, data_name: str, views: list) -> list:
    mode = "sample" if any(k in data_name for k in ("MNIST", "cub", "Reuters", "Caltech101")) \
        else "dim"
    out = ds.data_normalize([np.ascontiguousarray(np.asarray(v, dtype=np.float32))
                             for v in views], normalize=mode)
    return [np.asarray(x) for x in out]


def _reliability(cap: dict, spec: RunSpec) -> np.ndarray | None:
    batches = cap.get("realign")
    if not batches:
        return None
    flat = np.concatenate([np.asarray(b).ravel() for b in batches])
    if len(flat) == 0 or len(flat) % spec.n != 0:
        return None
    last = flat[-spec.n:].astype(np.float64)
    score = 1.0 - last
    mask = np.asarray(spec.mask)
    score[~(mask[:, 0] & mask[:, 1])] = np.nan
    return score


@contextlib.contextmanager
def _patched(repo: Path, spec: RunSpec, argv: list[str]):
    repo = str(Path(repo).resolve())
    added = repo not in sys.path
    if added:
        sys.path.insert(0, repo)
    saved_cwd, saved_argv = Path.cwd(), sys.argv
    os.chdir(repo)
    try:
        sys.argv = list(argv)
        ds = importlib.import_module("datasets")
        ev = importlib.import_module("evaluation")
        rc = importlib.import_module("run_clustering")
        if getattr(rc, "__spec__", None) is not None:
            rc = importlib.reload(rc)
        net_mod = importlib.import_module("net")
        if not hasattr(net_mod, "np"):
            net_mod.np = np

        cfg_mod = importlib.import_module("configure")
        exp_dims = None
        with contextlib.suppress(Exception):
            exp_dims = cfg_mod.get_default_config(rc.dataset)["Autoencoder"]["in_dims"]
        vo, mask_r, perm_r = spec.reorder(
            Camera().order_for(spec.cell.dataset), exp_dims)
        views = [np.asarray(spec.views[c])[perm_r[:, i]] for i, c in enumerate(vo)]
        views = _repo_preprocess(ds, rc.dataset, views)
        mask = mask_r
        if spec.n_views != 2:
            raise RuntimeError(f"{spec.n_views} views: CAMERA's datasets.py handles two views only")
        y = np.array(spec.labels, copy=True)

        def fake_load_data(a, **kw):
            all_data = [np.ascontiguousarray(views[0]), np.ascontiguousarray(views[1])]
            return (all_data, y, y, y[perm_r[:, 1]],
                    np.asarray(mask).astype(int), spec.n)

        captured: dict = {"preds": []}
        real_sols, real_clu = ev.get_cluster_sols, ev.clustering

        import torch as _torch
        real_cnz = _torch.count_nonzero

        def cap_cnz(x, *aa, **kw):
            if (os.environ.get("MVL_RELIABILITY") and _torch.is_tensor(x)
                    and x.dtype == _torch.bool and x.dim() == 1):
                captured.setdefault("realign", []).append(
                    x.detach().cpu().numpy().copy())
            return real_cnz(x, *aa, **kw)

        _torch.count_nonzero = cap_cnz

        def cap_sols(x, **kw):
            assignments, km = real_sols(x, **kw)
            captured["last_assign"] = np.asarray(assignments)
            return assignments, km

        def cap_clustering(x_list, yy):
            ret = real_clu(x_list, yy)
            captured["gt"] = np.array(yy, copy=True)
            if "last_assign" in captured:
                captured["preds"].append(captured["last_assign"].copy())
            return ret

        orig = (ds.load_data, ev.get_cluster_sols, ev.clustering)
        ds.load_data = fake_load_data
        ev.get_cluster_sols = cap_sols
        ev.clustering = cap_clustering
        try:
            yield rc, captured
        finally:
            ds.load_data, ev.get_cluster_sols, ev.clustering = orig
            _torch.count_nonzero = real_cnz
    finally:
        sys.argv = saved_argv
        os.chdir(saved_cwd)
        if added:
            with contextlib.suppress(ValueError):
                sys.path.remove(repo)


@register
class Camera(BaselineAdapter):
    name = "CAMERA"
    family = "C_camera"
    conda_env = "mvl-mid"
    repo = "https://github.com/XLearning-SCU/2025-TPAMI-CAMERA"
    entry = "run_clustering.py :: main()"
    integrations = _INTEGRATIONS
    exposes_reliability = None
    internal_kind = "single"
    view_orders = {"Scene15": (1, 0), "LandUse21": (0, 1), "Reuters": (0, 1), "CUB": (0, 1),
                   "NoisyMNIST": (0, 1)}
    test_time = 1
    aligned_prop = 0.5
    dataset_idx = {"Scene15": 0, "LandUse21": 1, "Reuters": 3, "CUB": 5, "NoisyMNIST": 2}

    def fit_predict(self, spec: RunSpec) -> tuple[np.ndarray, np.ndarray | None]:
        idx = self.dataset_idx.get(spec.cell.dataset)
        if idx is None:
            raise RuntimeError(f"CAMERA: no index registered for dataset {spec.cell.dataset}")
        argv = [
            "run_clustering.py", "--dataset", str(idx), "--devices", os.environ.get("CUDA_VISIBLE_DEVICES") or "0",
            "--print_num", "50", "--test_time", str(self.test_time),
            "--aligned_prop", str(self.aligned_prop), "--complete_prop", "1.0",
        ]
        with _patched(spec.repo_root, spec, argv) as (rc, cap):
            rc.main()

        preds = cap.get("preds") or []
        if not preds:
            raise RuntimeError("no clustering assignment captured; check that main() reached evaluation.clustering")
        gt = cap.get("gt")
        if len(preds[0]) != spec.n:
            raise RuntimeError(f"prediction length {len(preds[0])} != instance count {spec.n}")
        if gt is not None and not np.array_equal(np.asarray(gt), np.asarray(spec.labels)):
            raise RuntimeError("the evaluation ground truth does not match our instance order; "
                               "refusing to emit a result that cannot be aligned")
        per_run = max(1, len(preds) // self.test_time)
        finals = [preds[i * per_run + per_run - 1] for i in range(self.test_time)
                  if i * per_run + per_run - 1 < len(preds)]
        return np.stack(finals if finals else preds[-1:]), _reliability(cap, spec)
