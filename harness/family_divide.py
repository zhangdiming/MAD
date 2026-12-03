from __future__ import annotations

import argparse
import contextlib
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import yaml

from .base import BaselineAdapter, Integration, RunSpec, register

_COMMON = (
    Integration(
        what="bypass the built-in missingness construction by overwriting IncompleteMultiviewDataset.missing_mask",
        file="dataset_loader.py :: IncompleteMultiviewDataset._get_mask / main_train.load_dataset",
        verified=True,
        note="Confirmed against the source: __getitem__ returns (idx, data, mask, label) "
             "with mask taken from self.missing_mask; overwriting that attribute after "
             "construction suffices and the class needs no change.",
    ),
    Integration(
        what="use the repository's own load_mat for loading and normalisation, applying perm only to its output",
        file="dataset_loader.py :: the data_norm branch at lines 44-53 of load_mat(args)",
        verified=True,
        note="The default data_norm=standard (skp.scale, column-wise) commutes with a row "
             "permutation, so the order is unambiguous.",
    ),
    Integration(
        what="capture the predicted labels",
        file="engine_train.py :: evaluate() -> utils.evaluate(labels_all, kmeans_label)",
        verified=True,
        note="engine_train writes back by index via features_all[i][indexs], so "
             "kmeans_label lines up with instance indices.",
    ),
    Integration(
        what="confirm a per-instance reliability score usable as AUC_rel",
        file="model.py",
        verified=False,
        optional=True,
        note="CorreGen's EM soft correspondence distribution is the most direct candidate; "
             "DIVIDE and CANDY remain to be confirmed.",
    ),
)


@contextlib.contextmanager
def _patched(repo: Path, spec: RunSpec, cfg_name: str, extra: dict,
             adapter_view_order: tuple = ()):
    repo = str(Path(repo).resolve())
    added = repo not in sys.path
    if added:
        sys.path.insert(0, repo)
    saved_cwd = Path.cwd()
    os.chdir(repo)
    try:
        import torch

        dsl = importlib.import_module("dataset_loader")
        mt = importlib.import_module("main_train")

        metric_mod = metric_fn = None
        for mod_name, fn_name in (("utils", "evaluate"), ("eval", "calculate_metrics")):
            try:
                mod = importlib.import_module(mod_name)
            except ImportError:
                continue
            if hasattr(mod, fn_name):
                metric_mod, metric_fn = mod, fn_name
                break
        if metric_mod is None:
            raise RuntimeError(
                "no metric exit found (tried utils.evaluate and eval.calculate_metrics); "
                "this repository's evaluation entry point needs to be confirmed separately")

        args = mt.get_args_parser().parse_args([])
        cfg_path = Path("config") / f"{cfg_name}.yaml"
        if not cfg_path.exists():
            cfg_path = Path(f"{cfg_name}.yaml")
        if not cfg_path.exists():
            raise RuntimeError(f"config file {cfg_name}.yaml not found -- this repository may "
                               "provide no configuration for this dataset")
        cfg = yaml.safe_load(cfg_path.read_text())
        args = argparse.Namespace(**{**vars(args), **cfg, **extra})

        local_data = Path("data/multiview")
        cfg_path_ok = Path(str(getattr(args, "data_path", ""))).exists()
        if local_data.exists():
            args.data_path = str(local_data)
        elif not cfg_path_ok:
            raise RuntimeError(
                f"data_path={getattr(args, 'data_path', None)} from the config does not exist, "
                f"and the repository has no data/multiview symlink; run setup/link_repo_data.sh first")

        args.n_views = spec.n_views
        args.missing_rate = 0.0
        for k in ("m_ratio", "c_ratio", "fp_ratio"):
            if hasattr(args, k):
                setattr(args, k, 0.0)
        args.embed_dim = args.encoder_dim[0][-1]
        folder = "_".join([str(args.dataset), "grid", spec.cell.cell,
                           f"seed{spec.cell.seed}"])
        args.output_dir = os.path.join(str(spec.workdir.resolve()), folder)
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        Path(os.path.join(args.output_dir, "visualize")).mkdir(parents=True, exist_ok=True)
        if int(args.n_classes) != spec.n_clusters:
            raise RuntimeError(
                f"n_classes={args.n_classes} in the config disagrees with the data's "
                f"{spec.n_clusters} classes"
            )

        loaded = dsl.load_mat(args)
        arity = len(loaded)
        if arity not in (2, 5, 9):
            raise RuntimeError(f"unknown load_mat arity {arity}; this repository needs its own adapter branch")
        base_views = loaded[0]
        base_y = loaded[2] if arity == 9 else loaded[1]
        if len(base_views) != spec.n_views:
            raise RuntimeError(f"load_mat returned {len(base_views)} views, not the protocol's {spec.n_views}")
        if base_views[0].shape[0] != spec.n:
            raise RuntimeError(f"load_mat sample count {base_views[0].shape[0]} != the protocol's {spec.n}")
        enc = getattr(args, "encoder_dim", None)
        exp_dims = [int(e[0]) for e in enc] if enc else None
        vo, mask_r, perm_r = spec.reorder(adapter_view_order, exp_dims)
        held = [np.ascontiguousarray(v[perm_r[:, i]]) for i, v in enumerate(base_views)]


        inv0 = np.argsort(np.asarray(perm_r[:, 0]))
        reindexed = arity in (5, 9)
        eval_target = np.asarray(base_y)[perm_r[:, 0]] if reindexed else np.asarray(base_y)

        def fake_load_dataset(a):
            a.n_sample = spec.n
            y_arr = np.asarray(base_y)
            id1 = np.arange(spec.n)
            id2 = inv0[np.asarray(perm_r[:, 1])]
            lab1, lab2 = y_arr[perm_r[:, 0]], y_arr[perm_r[:, 1]]

            if arity == 9:
                n_mis = int(np.asarray(spec.mismatched).any(axis=1).sum())
                rng = np.random.default_rng(10_000 + spec.cell.seed)
                is_align = np.ones_like(y_arr)
                if n_mis:
                    is_align[rng.choice(spec.n, size=n_mis, replace=False)] = 0
                train_ds = dsl.MultiviewDataset(a.n_views, held, lab1, lab2, id1, id2, is_align)
                test_ds = dsl.MultiviewDataset(a.n_views, held, lab1, lab2, id1, id2, is_align)
                return train_ds, test_ds

            if arity == 5:
                return dsl.MultiviewDataset(a.n_views, held, lab1, lab2, id1, id2)
            ds = dsl.IncompleteMultiviewDataset(a.n_views, held, np.asarray(base_y), 0.0)
            ds.missing_mask = torch.from_numpy(np.asarray(mask_r)).bool()
            return ds

        captured: dict = {}
        real_eval = getattr(metric_mod, metric_fn)

        def cap_eval(labels, pred, *a_, **kw):
            lab = np.asarray(labels)
            if "labels" not in captured:
                exp = np.asarray(eval_target) - np.min(base_y)
                if not np.array_equal(lab, exp):
                    raise RuntimeError(
                        "the evaluation ground truth disagrees with the re-indexed labels "
                        "(detected at the first evaluation); refusing to continue training. "
                        "See the slot-0 anchor note in family_divide")
            captured["labels"] = lab
            captured["pred"] = np.asarray(pred)
            return real_eval(labels, pred, *a_, **kw)

        finals: list = []
        real_tot = mt.train_one_time

        def wrap_train_one_time(a, logger):
            st = real_tot(a, logger)
            if "pred" in captured:
                finals.append(np.asarray(captured["pred"]).copy())
            return st

        orig_load, orig_tot = mt.load_dataset, mt.train_one_time
        mt.load_dataset = fake_load_dataset
        setattr(metric_mod, metric_fn, cap_eval)
        mt.train_one_time = wrap_train_one_time
        try:
            yield mt, args, captured, base_y, finals, perm_r, eval_target, reindexed
        finally:
            mt.load_dataset, mt.train_one_time = orig_load, orig_tot
            setattr(metric_mod, metric_fn, real_eval)
    finally:
        os.chdir(saved_cwd)
        if added:
            with contextlib.suppress(ValueError):
                sys.path.remove(repo)


class _DivideFamily(BaselineAdapter):
    family = "B_divide"
    conda_env = "mvl-mid"
    entry = "main_train.py :: main(args)"
    exposes_reliability = None
    integrations = _COMMON
    extra_args: dict = {}

    config_map = {"Scene15": "Scene15", "LandUse21": "LandUse21"}

    def fit_predict(self, spec: RunSpec) -> tuple[np.ndarray, np.ndarray | None]:
        cfg = self.config_map.get(spec.cell.dataset)
        if cfg is None:
            raise RuntimeError(f"{self.name}: no config registered for dataset {spec.cell.dataset}")
        with _patched(spec.repo_root, spec, cfg, self.extra_args,
                      self.order_for(spec.cell.dataset)) as (
                mt, args, cap, base_y, finals, perm_r, eval_target, reindexed):
            mt.main(args)

        if "pred" not in cap:
            raise RuntimeError("the metric function was never called; check that training reached the evaluation branch")
        pred, labels = cap["pred"], cap["labels"]
        if len(pred) != spec.n:
            raise RuntimeError(f"prediction length {len(pred)} != instance count {spec.n}")
        shifted = np.asarray(eval_target) - np.min(base_y)
        if not np.array_equal(labels, shifted):
            raise RuntimeError("the ground truth seen at evaluation disagrees with the expected labels; "
                               "refusing to emit a result that cannot be aligned")
        if not finals:
            raise RuntimeError("no final-epoch prediction was collected for any initial")
        out = np.empty((len(finals), spec.n), dtype=np.int64)
        for k, f in enumerate(finals):
            out[k] = np.asarray(f)
        return out, None

    internal_kind = "initials"


@register
class Divide(_DivideFamily):
    name = "DIVIDE"
    repo = "https://github.com/XLearning-SCU/2024-AAAI-DIVIDE"
    config_map = {"Scene15": "Scene15", "Caltech101": "Caltech101"}


@register
class Candy(_DivideFamily):
    name = "CANDY"
    repo = "https://github.com/XLearning-SCU/2024-NeurIPS-CANDY"
    config_map = {"Scene15": "Scene15", "LandUse21": "LandUse21"}
    supports_missing = False


@register
class CorreGen(_DivideFamily):
    name = "CorreGen"
    repo = "https://github.com/XLearning-SCU/2026-ICLR-CorreGen"
    config_map = {"Scene15": "Scene15", "LandUse21": "LandUse21"}
    view_orders = {"Scene15": (1, 0), "LandUse21": (0, 1)}
    exposes_reliability = True
    supports_missing = False
    conda_env = "mvl-new"
