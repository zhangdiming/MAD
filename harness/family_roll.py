from __future__ import annotations

import contextlib
import importlib
import os
import sys
from pathlib import Path

import numpy as np

from .base import (BaselineAdapter, Integration, RunSpec, force_seed_from_env,
                   register)
from .family_sure import _reliability_from_model
from .family_sure import _repo_preprocess as _sure_preprocess

_INTEGRATIONS = (
    Integration(
        what="restore the repository's own feature preprocessing (bypassing load_data drops it)",
        file="data_loader.py / utils.py :: normalize (the same file as SURE's)",
        verified=True,
        note="The Scene15 branch applies no normalisation; the Reuters branch applies "
             "**column-wise min-max** (the repository's own utils.normalize, not "
             "sklearn's row-wise L2). See docs/baselines.md Section 4e.",
    ),
    Integration(
        what="set argv before the import (test_roll.py calls parse_args at module level)",
        file="test_roll.py",
        verified=True,
        note="The same import-time side effect as SURE's run.py and CAMERA's run_clustering.py.",
    ),
    Integration(
        what="bypass TT_split/get_sn and build the ten-tuple from external mask/perm",
        file="data_loader.py :: load_data(dataset, neg_prop, aligned_prop, complete_prop, "
             "is_noise, NetSeed) -> ten-tuple (one longer than SURE's, with label_aligned)",
        verified=True,
        note="This file carries the ROLL_DATA_DIR path patch; the reproduction runs used "
             "it to generate the NC data, so its semantics are verified.",
    ),
    Integration(
        what="set all_loader to shuffle=False so predictions map back to instance indices",
        file="data_loader.py :: loader_cl()",
        verified=True,
        note="The original shuffle=True affects only the inference traversal order, not "
             "training or any number.",
    ),
    Integration(
        what="capture the predicted labels (Clustering returns only ret, not y_preds)",
        file="Clustering.py :: get_y_preds(y_true, cluster_assignments, n_clusters)",
        verified=True,
        note="Unlike SURE, ROLL's Clustering returns only ret; take the predictions from "
             "the get_y_preds it calls internally.",
    ),
    Integration(
        what="confirm whether the pseudo-label confidence can serve as AUC_rel",
        file="test_roll.py / models.py",
        verified=False,
        optional=True,
        note="ROLL's noise-tolerant pseudo-label learning naturally carries a confidence, "
             "an ideal input for T4; the extraction point is not confirmed.",
    ),
)


@contextlib.contextmanager
def _patched(repo: Path, spec: RunSpec, argv: list[str]):
    repo = str(Path(repo).resolve())
    added = repo not in sys.path
    if added:
        sys.path.insert(0, repo)
    saved_cwd, saved_argv = Path.cwd(), sys.argv
    os.chdir(repo)
    try:
        from torch.utils.data import DataLoader

        sys.argv = list(argv)
        dl = importlib.import_module("data_loader")
        cl = importlib.import_module("Clustering")
        tr = importlib.import_module("test_roll")
        if getattr(tr, "__spec__", None) is not None:
            tr = importlib.reload(tr)

        if spec.n_views != 2:
            raise RuntimeError(f"{spec.n_views} views: ROLL's data_loader handles two views only")
        views, mask = spec.materialized()
        views = _sure_preprocess(dl, spec.cell.dataset, views)
        y = np.array(spec.labels, copy=True)
        perm = spec.perm

        n_mis = int(np.asarray(spec.mismatched).any(axis=1).sum())
        rng = np.random.default_rng(20_000 + spec.cell.seed)
        label_aligned = np.ones_like(y)
        if n_mis:
            label_aligned[rng.choice(spec.n, size=n_mis, replace=False)] = 0

        def fake_load_data(dataset, neg_prop_, aligned_prop, complete_prop, is_noise, NetSeed):
            all_data = [np.ascontiguousarray(views[0].T), np.ascontiguousarray(views[1].T)]
            valid = mask[:, 0] & mask[:, 1]
            v0, v1, noisy_labels, real_labels, _, _ = dl.get_pairs(
                views[0][valid], views[1][valid], neg_prop_, y[valid])
            train_pairs = [np.asarray(v0).T, np.asarray(v1).T]
            pair_labels = noisy_labels if is_noise else real_labels
            return (train_pairs, pair_labels, real_labels, all_data, y,
                    y[perm[:, 0]], y[perm[:, 1]], label_aligned,
                    spec.cell.seed, mask.astype(np.int64))

        def fake_loader_cl(train_bs, neg_prop_, aligned_prop, complete_prop,
                           is_noise, dataset, NetSeed):
            (train_pairs, pair_labels, real_labels, all_data, all_label,
             lab_x, lab_y, lab_aligned, divide_seed, m) = fake_load_data(
                dataset, neg_prop_, aligned_prop, complete_prop, is_noise, NetSeed)
            train_ds = dl.getAllDataset(all_data, lab_aligned, lab_x, lab_y, m)
            all_ds = dl.getAllDataset(all_data, all_label, lab_x, lab_y, m)
            return (
                DataLoader(train_ds, batch_size=train_bs, shuffle=True, drop_last=True),
                DataLoader(all_ds, batch_size=1024, shuffle=False),
                divide_seed,
            )

        captured: dict = {}
        real_preds, real_clu = cl.get_y_preds, tr.Clustering
        real_infer = tr.both_infer

        def cap_infer(model, device, loader, setting, cri=None, return_data=False):
            out = real_infer(model, device, loader, setting, cri, return_data)
            if os.environ.get("MVL_RELIABILITY"):
                r = _reliability_from_model(model, device, loader, spec)
                if r is not None:
                    captured["rel"] = r
            return out

        def cap_preds(y_true, assignments, n_clusters):
            out = real_preds(y_true, assignments, n_clusters)
            captured["y_pred"] = np.array(out, copy=True)
            return out

        def cap_clustering(x_list, gt):
            ret = real_clu(x_list, gt)
            captured["gt"] = np.array(gt, copy=True)
            return ret

        tr.i = 0

        orig = (dl.load_data, getattr(tr, "loader_cl", None), cl.get_y_preds, tr.Clustering,
                tr.both_infer)
        dl.load_data = fake_load_data
        tr.loader_cl = fake_loader_cl
        cl.get_y_preds = cap_preds
        tr.Clustering = cap_clustering
        tr.both_infer = cap_infer
        try:
            yield tr, captured
        finally:
            dl.load_data, cl.get_y_preds, tr.Clustering = orig[0], orig[2], orig[3]
            tr.both_infer = orig[4]
            if orig[1] is not None:
                tr.loader_cl = orig[1]
    finally:
        sys.argv = saved_argv
        os.chdir(saved_cwd)
        if added:
            with contextlib.suppress(ValueError):
                sys.path.remove(repo)


@register
class Roll(BaselineAdapter):
    name = "ROLL"
    family = "A_roll"
    conda_env = "mvl-legacy"
    repo = "https://github.com/sunyuan-cs/2025-CVPR-ROLL"
    entry = "test_roll.py :: main()"
    integrations = _INTEGRATIONS
    exposes_reliability = None
    internal_kind = "single"
    view_order = ()
    dataset_idx = {"Scene15": 0, "Reuters": 1, "CUB": 4}
    neg_prop = 30
    settings = 2

    def fit_predict(self, spec: RunSpec) -> tuple[np.ndarray, np.ndarray | None]:
        force_seed_from_env()
        argv = [
            "test_roll.py", "--data", str(self.dataset_idx[spec.cell.dataset]), "--gpu", os.environ.get("CUDA_VISIBLE_DEVICES") or "0",
            "--settings", str(self.settings),
            "--aligned-prop", "1.0", "--complete-prop", "1.0",
            "--neg-prop", str(self.neg_prop),
        ]
        with _patched(spec.repo_root, spec, argv) as (tr, cap):
            tr.main()

        if "y_pred" not in cap:
            raise RuntimeError("no get_y_preds output captured; check that main() reached the evaluation branch")
        pred, gt = cap["y_pred"], cap.get("gt")
        if len(pred) != spec.n:
            raise RuntimeError(f"prediction length {len(pred)} != instance count {spec.n}")
        if gt is not None and not np.array_equal(gt, np.asarray(spec.labels)):
            raise RuntimeError("the evaluation ground truth does not match our instance order; "
                               "refusing to emit a result that cannot be aligned")
        return pred, cap.get("rel")
