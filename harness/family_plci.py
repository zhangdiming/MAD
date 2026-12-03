from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import sklearn.preprocessing as skp
import yaml

from .base import BaselineAdapter, Integration, RunSpec, register

SCRIPT_FLAGS = {
    "train_type": "Mixture", "test_type": "Mixture", "which_model": "Ours",
    "incomplete_ratio": 0.1, "missing_loss_weight": 0.2, "sparse_topk": 3,
    "sparse_temp": 0.5, "missing_start_epoch": 150, "min_missing_conf": 0.9,
    "shuffle_noisy_view": "view2", "realign_anchor_view": "view1",
    "fp_ratio": 0.0, "missing_rate": 0.0,
}

_INTEGRATIONS = (
    Integration(
        what="bypass _get_mask and _apply_noisy_correspondence; consume external mask/perm",
        file="main_train.py :: load_dataset / dataset_loader.py :: MixtureMultiviewDataset",
        verified=True,
        note="__getitem__ returns (idx, data, mask, label1, label2, id1, id2) with the mask "
             "from self.missing_mask; unobserved entries are zeroed there and the model "
             "selects observed rows by the mask.",
    ),
    Integration(
        what="use the repository's own load_mat for loading and normalisation",
        file="dataset_loader.py :: load_mat(args), data_norm=standard",
        verified=True,
        note="Column-wise skp.scale on all rows, so it commutes with a row permutation. The "
             "result is compared with the scaled canonical view, row by row.",
    ),
    Integration(
        what="one prediction per instance, with the repository's features and k-means",
        file="engine_train.py :: evaluate / model.py :: extract_directional_feature",
        verified=True,
        note="Its own evaluation drops instances below min_missing_conf; see the module note.",
    ),
    Integration(
        what="per-pair reliability score",
        file="model.py :: gamma_global",
        verified=True, optional=True,
    ),
)


def _all_predictions(et, model, dataset, device, args, n: int) -> tuple[np.ndarray, float]:
    import torch
    loader = torch.utils.data.DataLoader(
        dataset, sampler=torch.utils.data.SequentialSampler(dataset),
        batch_size=args.batch_size, num_workers=0, drop_last=False)
    thr = model.min_missing_conf
    model.eval()
    feats, pos, kept = [], [], 0
    with torch.no_grad():
        try:
            for idx, samples, mask, *_ in loader:
                samples = [s.to(device) for s in samples]
                m = mask.to(device)
                model.min_missing_conf = thr
                _, src, tgt = model.extract_directional_feature(samples, m, source_view=0)
                kept += int(src.sum()) + (int(tgt.sum()) if tgt is not None else 0)
                model.min_missing_conf = -1.0
                f, src, tgt = model.extract_directional_feature(samples, m, source_view=0)
                p = [idx[src.cpu()]]
                if tgt is not None and bool(tgt.any()):
                    p.append(idx[tgt.cpu()])
                feats.append(f)
                pos.append(torch.cat(p))
        finally:
            model.min_missing_conf = thr
    pos = torch.cat(pos).numpy()
    if not np.array_equal(np.sort(pos), np.arange(n)):
        raise RuntimeError("the features do not cover every instance exactly once")
    feat = torch.empty_like(torch.cat(feats))
    feat[torch.as_tensor(pos, device=feat.device)] = torch.cat(feats)
    feat = torch.nn.functional.normalize(feat, dim=-1)
    pred = et.run_k_means_pytorch(feat, args).cpu().numpy()
    return np.asarray(pred).astype(np.int64), kept / n


@contextlib.contextmanager
def _patched(repo: Path, spec: RunSpec, cfg_name: str):
    repo = str(Path(repo).resolve())
    added = repo not in sys.path
    if added:
        sys.path.insert(0, repo)
    saved_cwd = Path.cwd()
    workdir = spec.workdir.resolve()
    os.chdir(repo)
    try:
        import torch
        dsl = importlib.import_module("dataset_loader")
        et = importlib.import_module("engine_train")
        mt = importlib.import_module("main_train")

        args = mt.get_args_parser().parse_args([])
        cfg = yaml.safe_load((Path("config") / f"{cfg_name}.yaml").read_text())
        args = argparse.Namespace(**{**vars(args), **cfg, **SCRIPT_FLAGS})
        args.data_path = "data"
        if int(args.n_classes) != spec.n_clusters:
            raise RuntimeError(f"n_classes={args.n_classes} but the data has {spec.n_clusters}")
        if int(args.n_views) != 2 or spec.n_views != 2:
            raise RuntimeError("PLCI handles two views only")
        args.embed_dim = args.encoder_dim[0][-1]
        args.output_dir = str(workdir / f"plci_{spec.cell.dataset}_{spec.cell.cell}_seed{spec.cell.seed}")
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

        base_views, base_y = dsl.load_mat(args)
        base_y = np.asarray(base_y).ravel()
        exp_dims = [int(e[0]) for e in args.encoder_dim]
        vo, mask_r, perm_r = spec.reorder((), exp_dims)
        for i, c in enumerate(vo):
            want = skp.scale(np.asarray(spec.views[c], dtype=np.float32))
            if base_views[i].shape != want.shape or not np.allclose(base_views[i], want, atol=1e-3):
                raise RuntimeError(f"view {i} loaded by PLCI is not the canonical view {c} row by row")
        if not np.array_equal(base_y - base_y.min(), spec.labels - spec.labels.min()):
            raise RuntimeError("labels loaded by PLCI differ from the canonical labels")
        for v in range(2):
            if not np.array_equal(mask_r[perm_r[:, v]], mask_r):
                raise RuntimeError("the mask changes under the permutation; re-indexing is not valid")

        held = [np.ascontiguousarray(np.asarray(base_views[i])[perm_r[:, i]]) for i in range(2)]
        inv0 = np.argsort(perm_r[:, 0])
        lab1, lab2 = base_y[perm_r[:, 0]], base_y[perm_r[:, 1]]
        id1, id2 = np.arange(spec.n), inv0[perm_r[:, 1]]
        mask_t = torch.from_numpy(np.asarray(mask_r)).bool()

        def fake_load_dataset(a, noise_type=None):
            a.n_sample = spec.n
            return dsl.MixtureMultiviewDataset(2, held, lab1, lab2, id1, id2, mask_t)

        state: dict = {"finals": [], "own": [], "kept": [], "gamma": []}
        real_eval, real_load, real_tot = et.evaluate, mt.load_dataset, mt.train_one_time

        def wrap_eval(model, loader, device, epoch, a=None):
            res = real_eval(model, loader, device, epoch, a)
            if epoch + 1 == a.epochs:
                pred, kept = _all_predictions(et, model, loader.dataset, device, a, spec.n)
                g = getattr(model, "gamma_global", None)
                state["last"] = (pred, kept, res["view1_to_view2"],
                                 None if g is None else g[:spec.n].detach().cpu().numpy())
            return res

        def wrap_train_one_time(a, logger):
            state.pop("last", None)
            st = real_tot(a, logger)
            pred, kept, own, g = state["last"]
            state["finals"].append(pred)
            state["kept"].append(float(kept))
            state["own"].append({k: float(v) for k, v in own.items()})
            state["gamma"].append(g)
            return st

        et.evaluate, mt.load_dataset, mt.train_one_time = wrap_eval, fake_load_dataset, wrap_train_one_time
        try:
            yield mt, args, state, perm_r, mask_r, workdir
        finally:
            et.evaluate, mt.load_dataset, mt.train_one_time = real_eval, real_load, real_tot
    finally:
        os.chdir(saved_cwd)
        if added:
            with contextlib.suppress(ValueError):
                sys.path.remove(repo)


@register
class Plci(BaselineAdapter):
    name = "PLCI"
    family = "B_divide"
    repo = "https://github.com/XLearning-SCU/2026-NeurIPS-PLCI"
    entry = "main_train.py :: main(args)"
    conda_env = "mvl-plci"
    integrations = _INTEGRATIONS
    exposes_reliability = True
    internal_kind = "initials"
    config_map = {"Scene15": "Scene15", "LandUse21": "LandUse21", "Reuters": "Reuters"}

    def fit_predict(self, spec: RunSpec) -> tuple[np.ndarray, np.ndarray | None]:
        cfg = self.config_map.get(spec.cell.dataset)
        if cfg is None:
            raise RuntimeError(f"PLCI: no config for dataset {spec.cell.dataset}")
        with _patched(spec.repo_root, spec, cfg) as (mt, args, st, perm_r, mask_r, workdir):
            mt.main(args)
            n_runs = args.train_time
        if len(st["finals"]) != n_runs:
            raise RuntimeError(f"{len(st['finals'])} initials finished, expected {n_runs}")
        out = np.empty((n_runs, spec.n), dtype=np.int64)
        for k, p in enumerate(st["finals"]):
            out[k] = p
        rel = None
        if st["gamma"][-1] is not None:
            rel = np.asarray(st["gamma"][-1], dtype=np.float64)
            rel[~(mask_r[:, 0] & mask_r[:, 1])] = np.nan
        side = workdir / f"own_PLCI_seed{spec.cell.seed}.json"
        side.parent.mkdir(parents=True, exist_ok=True)
        side.write_text(json.dumps({"own_metrics": st["own"], "kept_share": st["kept"]}, indent=1))
        return out, rel
