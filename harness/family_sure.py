from __future__ import annotations

import contextlib
import importlib
import os
import sys
from pathlib import Path

import numpy as np

from .base import (BaselineAdapter, Integration, RunSpec, force_seed_from_env,
                   register)

_COMMON = (
    Integration(
        what="restore the repository's own feature preprocessing (bypassing load_data drops it)",
        file="data_loader.py :: the Reuters_dim10 branch of load_data / utils.py :: normalize",
        verified=True,
        note="The Scene15 branch applies no normalisation; the Reuters branch applies "
             "**column-wise min-max** (the repository's own utils.normalize, not "
             "sklearn's row-wise L2). See docs/baselines.md Section 4e.",
    ),
    Integration(
        what="bypass TT_split's alignment split and get_sn's missingness, consuming external mask/perm instead",
        file="data_loader.py :: load_data(dataset, neg_prop, aligned_prop, complete_prop, is_noise)",
        verified=True,
        note="Confirmed against the source: returns the nine-tuple (train_pairs, "
             "train_pair_labels, train_pair_real_labels, all_data, all_label, "
             "all_label_X, all_label_Y, divide_seed, mask); all_data is (d, n). "
             "The adapter substitutes a function with the same signature.",
    ),
    Integration(
        what="set all_loader to shuffle=False so predictions map back to instance indices",
        file="data_loader.py :: loader()",
        verified=True,
        note="The original shuffle=True affects only the traversal order at inference "
             "time, not training or any number; with False, the order returned by "
             "both_infer is our instance order.",
    ),
    Integration(
        what="capture the predicted labels returned by Clustering",
        file="Clustering.py :: Clustering(x_list, y) -> (y_preds, ret)",
        verified=True,
        note="y_preds is already Hungarian-matched; its metrics are not used, as all "
             "metrics go through the harness.",
    ),
    Integration(
        what="confirm how to extract per-instance reliability scores (input to AUC_rel in T4)",
        file="models.py / sure_inference.py",
        verified=False,
        optional=True,
        note="SURE's noise-robust contrastive loss produces a distance per sample pair, "
             "which maps to a per-instance reliability; the extraction point is not yet "
             "confirmed and this currently returns None.",
    ),
)


_NORMALIZED_DATASETS = frozenset({"Reuters"})


def _repo_preprocess(dl, dataset: str, views: list) -> list:
    if dataset not in _NORMALIZED_DATASETS:
        return views
    fn = getattr(dl, "normalize", None)
    if fn is None:
        raise RuntimeError(
            f"{dataset} needs the repository's own column-wise min-max normalisation, "
            "but no normalize was found in data_loader")
    return [np.asarray(fn(np.asarray(v, dtype=np.float64))) for v in views]


_SKIP_EVAL_NOTE = """Really run the k-means evaluation only for the last tail_k
epochs and return a placeholder for the others. See the comment block above this
constant: what is saved are the evaluations run.py performs unconditionally every
epoch and whose results nothing consumes."""

_DUMMY_RET = {"kmeans": {"accuracy": float("nan"), "NMI": float("nan"), "ARI": float("nan")}}
_DUMMY_PRED = np.zeros(1, dtype=np.int64)


def _dump_state(idx: int, model) -> None:
    import hashlib

    import torch
    h = hashlib.md5()
    for v in model.state_dict().values():
        h.update(np.ascontiguousarray(v.detach().cpu().numpy()).tobytes())
    cpu_rng = hashlib.md5(torch.random.get_rng_state().numpy().tobytes()).hexdigest()[:8]
    cu_rng = hashlib.md5(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()[:8]
    np_rng = hashlib.md5(np.asarray(np.random.get_state()[1]).tobytes()).hexdigest()[:8]
    print(f"[STATE] epoch={idx} params={h.hexdigest()[:12]} "
          f"torch_cpu={cpu_rng} torch_cuda={cu_rng} numpy={np_rng}", flush=True)


def _reliability_from_model(model, device, loader, spec) -> np.ndarray | None:
    import torch

    st_cpu = torch.random.get_rng_state()
    st_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        model.eval()
        scores = np.full(spec.n, np.nan, dtype=np.float64)
        pos = 0
        with torch.no_grad():
            for batch in loader:
                x0, x1 = batch[0].to(device), batch[1].to(device)
                x0 = x0.view(x0.size()[0], -1)
                x1 = x1.view(x1.size()[0], -1)
                h0, h1, _, _ = model(x0, x1)
                c = _euclid(h0, h1)
                b = c.size(0)
                order = c.argsort(dim=1)
                rank = (order == torch.arange(b, device=order.device).unsqueeze(1)).float().argmax(1)
                sc = 1.0 - rank.double() / max(b - 1, 1)
                scores[pos:pos + b] = sc.cpu().numpy()
                pos += b
        if pos != spec.n:
            return None
        both = np.asarray(spec.mask)[:, 0] & np.asarray(spec.mask)[:, 1]
        scores[~both] = np.nan
        return scores
    except Exception:
        return None
    finally:
        torch.random.set_rng_state(st_cpu)
        if st_cuda is not None:
            torch.cuda.set_rng_state_all(st_cuda)


def _euclid(x, y):
    import torch

    m, n = x.size(0), y.size(0)
    xx = torch.pow(x, 2).sum(1, keepdim=True).expand(m, n)
    yy = torch.pow(y, 2).sum(1, keepdim=True).expand(n, m).t()
    d = xx + yy - 2 * x @ y.t()
    return d.clamp(min=1e-12).sqrt()


@contextlib.contextmanager
def _patched(repo: Path, spec: RunSpec, argv: list[str],
             eval_tail: tuple[int, int] | None = None):
    repo = str(Path(repo).resolve())
    added = repo not in sys.path
    if added:
        sys.path.insert(0, repo)
    saved_cwd = Path.cwd()

    os.chdir(repo)
    saved_argv = sys.argv
    try:
        from torch.utils.data import DataLoader

        sys.argv = list(argv)
        dl = importlib.import_module("data_loader")
        run = importlib.import_module("run")
        if getattr(run, "__spec__", None) is not None:
            run = importlib.reload(run)

        views, mask = spec.materialized()
        views = _repo_preprocess(dl, spec.cell.dataset, views)
        if spec.n_views != 2:
            raise RuntimeError(
                f"{spec.n_views} views: SURE/ROLL's data_loader handles two views only (view0/view1)"
            )
        y = np.array(spec.labels, copy=True)
        perm = spec.perm

        def fake_load_data(dataset, neg_prop_, aligned_prop, complete_prop, is_noise):
            all_data = [np.ascontiguousarray(views[0].T), np.ascontiguousarray(views[1].T)]
            all_label = y
            all_label_X, all_label_Y = y[perm[:, 0]], y[perm[:, 1]]

            valid = mask[:, 0] & mask[:, 1]
            v0, v1, noisy_labels, real_labels, _, _ = dl.get_pairs(
                views[0][valid], views[1][valid], neg_prop_, y[valid]
            )
            train_pairs = [np.asarray(v0).T, np.asarray(v1).T]
            pair_labels = noisy_labels if is_noise else real_labels
            return (train_pairs, pair_labels, real_labels, all_data, all_label,
                    all_label_X, all_label_Y, spec.cell.seed, mask.astype(np.int64))

        def fake_loader(train_bs, neg_prop_, aligned_prop, complete_prop, is_noise, dataset):
            (train_pairs, pair_labels, real_labels, all_data, all_label,
             all_label_X, all_label_Y, divide_seed, m) = fake_load_data(
                dataset, neg_prop_, aligned_prop, complete_prop, is_noise)
            train_ds = dl.getDataset(train_pairs, pair_labels, real_labels)
            all_ds = dl.getAllDataset(all_data, all_label, all_label_X, all_label_Y, m)
            return (
                DataLoader(train_ds, batch_size=train_bs, shuffle=True, drop_last=True),
                DataLoader(all_ds, batch_size=1024, shuffle=False),
                divide_seed,
            )

        captured: dict = {"epoch": 0, "skip": False,
                          "last_idx": (eval_tail[0] - 1) if eval_tail is not None
                          else int(dict(zip(argv[1::2], argv[2::2])).get("--epochs", 80))}
        real_clustering = run.Clustering
        real_infer = run.both_infer

        def capture_infer(model, device, loader, setting):
            idx = captured["epoch"]
            captured["epoch"] = idx + 1
            if os.environ.get("MVL_SURE_DEBUG_STATE"):
                _dump_state(idx, model)
            if eval_tail is not None:
                n_total, keep = eval_tail
                captured["skip"] = idx < n_total - keep
            if captured["skip"]:
                model.eval()
                _it = iter(loader)
                del _it
                return None, None, None
            out = real_infer(model, device, loader, setting)
            if os.environ.get("MVL_RELIABILITY") and idx == captured.get("last_idx"):
                captured["rel"] = _reliability_from_model(model, device, loader, spec)
            return out

        def capture_clustering(x_list, gt):
            if captured["skip"]:
                return _DUMMY_PRED, _DUMMY_RET
            _rng_state = np.random.get_state()
            try:
                y_pred, ret = real_clustering(x_list, gt)
            finally:
                np.random.set_state(_rng_state)
            captured["y_pred"] = np.array(y_pred, copy=True)
            captured["gt"] = np.array(gt, copy=True)
            captured.setdefault("history", []).append(np.asarray(y_pred).copy())
            return y_pred, ret

        orig = (dl.load_data, getattr(run, "loader", None), run.Clustering,
                run.both_infer)
        dl.load_data = fake_load_data
        run.loader = fake_loader
        run.Clustering = capture_clustering
        run.both_infer = capture_infer
        try:
            yield run, captured
        finally:
            dl.load_data, run.Clustering, run.both_infer = orig[0], orig[2], orig[3]
            if orig[1] is not None:
                run.loader = orig[1]
    finally:
        sys.argv = saved_argv
        os.chdir(saved_cwd)
        if added:
            with contextlib.suppress(ValueError):
                sys.path.remove(repo)


class _SureFamily(BaselineAdapter):
    family = "A_sure"
    conda_env = "mvl-legacy"
    entry = "run.py :: main()"
    exposes_reliability = None
    integrations = _COMMON

    neg_prop = 30
    settings = 2
    epochs = 80

    dataset_idx = {"Scene15": 0, "Reuters": 2, "NoisyMNIST": 3, "Caltech101": 4}
    dataset_logname = {"Scene15": "Scene15", "Reuters": "Reuters_dim10",
                       "NoisyMNIST": "NoisyMNIST-30000",
                       "Caltech101": "2view-caltech101-8677sample"}

    def _ensure_log_dir(self, spec: RunSpec) -> None:
        name = self.dataset_logname.get(spec.cell.dataset)
        if name:
            (Path(spec.repo_root).resolve() / "log" / name).mkdir(parents=True, exist_ok=True)

    def _argv(self, spec: RunSpec) -> list[str]:
        return [
            "run.py", "--data", str(self.dataset_idx[spec.cell.dataset]), "--gpu", os.environ.get("CUDA_VISIBLE_DEVICES") or "0",
            "--settings", str(self.settings),
            "--aligned-prop", "1.0", "--complete-prop", "1.0",
            "--neg-prop", str(self.neg_prop),
            "--epochs", str(self.epochs),
        ]

    def fit_predict(self, spec: RunSpec) -> tuple[np.ndarray, np.ndarray | None]:
        self._ensure_log_dir(spec)
        force_seed_from_env()
        tail = (self.epochs + 1, self.tail_k) if self.skip_middle_eval else None
        with _patched(spec.repo_root, spec, self._argv(spec), eval_tail=tail) as (run, cap):
            run.main()

        if "y_pred" not in cap:
            raise RuntimeError("no Clustering output captured; check that run.main() reached the evaluation branch")
        pred, gt = cap["y_pred"], cap["gt"]
        if len(pred) != spec.n:
            raise RuntimeError(
                f"prediction length {len(pred)} != instance count {spec.n}; "
                "inference is still shuffling or selecting a subset, so predictions "
                "cannot be mapped back to instance indices"
            )
        if not np.array_equal(gt, np.asarray(spec.labels)):
            raise RuntimeError(
                "the ground-truth order returned at inference does not match our instance order; "
                "the shuffle=False patch did not take effect, refusing to emit a result that "
                "cannot be aligned"
            )
        hist = cap.get("history") or [pred]
        return np.stack(hist[-self.tail_k:]), cap.get("rel")

    tail_k = 5
    internal_kind = "last_epochs"
    skip_middle_eval = os.environ.get("MVL_SURE_SKIP_MIDDLE_EVAL", "") == "1"


@register
class Sure(_SureFamily):
    name = "SURE"
    repo = "https://github.com/XLearning-SCU/2022-TPAMI-SURE"
