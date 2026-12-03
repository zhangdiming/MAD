from __future__ import annotations

import contextlib
import importlib
import os
import sys
from pathlib import Path

import numpy as np

from .base import BaselineAdapter, Integration, RunSpec, register


class _Standalone(BaselineAdapter):
    family = "C_standalone"
    conda_env = "mvl-mid"
    exposes_reliability = None

    def fit_predict(self, spec: RunSpec) -> tuple[np.ndarray, np.ndarray | None]:
        raise NotImplementedError(
            f"{self.name}: integration not implemented. Run setup/clone_all.sh, read "
            f"{', '.join(i.file for i in self.integrations)}, implement the Integration "
            f"entries and set verified=True"
        )


@register
class GCFAgg(_Standalone):
    name = "GCFAgg"
    conda_env = "mvl-legacy"
    supports_missing = False
    repo = "https://github.com/Galaxy922/GCFAggMVC"
    entry = "train.py (the whole script executes at module level; there is no main())"
    exposes_reliability = False
    internal_kind = "single"
    rec_epochs = 200
    fine_tune_epochs = 100
    batch_size = 256
    config_proxy = "Hdigit"
    integrations = (
        Integration(
            what="how to feed missingness to a method that does not accept it -- decision: do not",
            file="dataloader.py",
            verified=True,
            note="Confirmed that no missing or mismatch parameter exists anywhere in this "
                 "repository's source; it is a pure complete-data method. Per the agreed "
                 "approach (the same as CANDY and CorreGen): **it enters only the r=0 "
                 "no-missing block**, the M-axis cells of the main block are marked not "
                 "applicable, and we do not impute on its behalf -- choosing an imputation "
                 "for it would fold our handling into its score, which is inventing a "
                 "method rather than reproducing one. The adapter refuses to run whenever "
                 "the mask is not all ones.",
        ),
        Integration(
            what="write an equivalent Dataset for our npz (the repository's dataloader implements Hdigit only)",
            file="dataloader.py :: load_data(dataset) -> (dataset, dims, view, data_size, class_num)",
            verified=True,
            note="The original raises NotImplementedError for everything but Hdigit. The "
                 "__getitem__ contract is ([x_v0, x_v1], y, idx) with float32 features; "
                 "valid() uses a shuffle=False loader, so predictions map back to instance "
                 "indices naturally.",
        ),
        Integration(
            what="make TransformerEncoderLayer also return the attention matrix S (the README asks for a PyTorch source edit)",
            file="network.py:74 / README.md:31 / Obtain -S.docx",
            verified=True,
            note="The repository README explicitly asks the user to 'modify the code in "
                 "order to obtain S': edit the return value inside TransformerEncoderLayer "
                 "and set need_weights True on multiheadAttention. Without it, "
                 "`commonz, S = self.TransformerEncoderLayer(commonz)` at network.py:74 "
                 "raises ValueError. We do not edit the PyTorch inside the conda "
                 "environment (mvl-legacy is shared by three methods); instead the layer's "
                 "forward is replaced within the context and restored on exit, which is "
                 "semantically equivalent.",
        ),
        Integration(
            what="capture the cluster assignment (valid only prints, it returns nothing)",
            file="metric.py :: valid -> evaluate(labels_vector, y_pred)",
            verified=True,
            note="valid() computes y_pred and only prints it, so capture from the evaluate "
                 "it calls.",
        ),
        Integration(
            what="set argv before the import, and reload for every cell",
            file="train.py",
            verified=True,
            note="train.py **executes entirely at module level** (argparse, model "
                 "construction, both training loops and valid are all module-level, with no "
                 "main()), so importing it trains; running a second cell in the same "
                 "process requires a reload.",
        ),
        Integration(
            what="work around the NameError caused by 'our dataset has no configuration'",
            file="train.py:39-82 (per-dataset if branches set seed and fine_tune_epochs, then setup_seed(seed))",
            verified=True,
            note="train.py defines `seed` and `fine_tune_epochs` only inside the twelve "
                 "hard-coded dataset branches, and line 82 then calls `setup_seed(seed)` "
                 "unconditionally. Passing a dataset name not in that list leaves `seed` "
                 "unassigned and raises NameError -- that is, **this repository has no "
                 "configuration for any of our three datasets**, the same as FreeCSL. "
                 "Decision: pass `--dataset Hdigit` to take the repository's **modal "
                 "configuration** (10 of the 12 branches use seed=10, 8 use "
                 "fine_tune_epochs=100), while the data still comes from the load_data we "
                 "replace; args.dataset is thereafter used only for the model checkpoint "
                 "filename. The paper must state that GCFAgg's hyperparameters were not "
                 "tuned for these datasets and are the original repository's defaults.",
        ),
        Integration(
            what="confirm a per-instance reliability score usable as AUC_rel",
            file="network.py :: GCFAgg's structure-guided similarity S",
            verified=False,
            optional=True,
            note="GCFAgg's S is an instance-to-instance similarity matrix from which a "
                 "per-instance reliability might be derived; unconfirmed, currently returns None.",
        ),
    )

    def fit_predict(self, spec: RunSpec) -> tuple[np.ndarray, np.ndarray | None]:
        views, mask = spec.materialized()
        if not np.asarray(mask).all():
            raise RuntimeError(
                "GCFAgg has no missingness mechanism and can only run in the r=0 no-missing "
                f"block; cell {spec.cell.dataset}/{spec.cell.cell} contains missingness, refusing to run.")
        y = np.array(spec.labels, copy=True).ravel()
        with _gcfagg_patched(spec.repo_root, spec, views, y) as cap:
            pass
        if "y_pred" not in cap:
            raise RuntimeError("no prediction captured from metric.evaluate; check that train.py reached valid()")
        pred = np.asarray(cap["y_pred"]).ravel()
        if len(pred) != spec.n:
            raise RuntimeError(f"prediction length {len(pred)} != instance count {spec.n}")
        gt = cap.get("gt")
        if gt is not None and not np.array_equal(np.asarray(gt).ravel(), y):
            g = np.asarray(gt).ravel()
            bad = int((g != y).sum()) if g.shape == y.shape else -1
            raise RuntimeError(
                "the evaluation ground truth does not match our instance order; refusing to "
                "emit a result that cannot be aligned; "
                f"shapes {g.shape} vs {y.shape}, dtypes {g.dtype} vs {y.dtype}, "
                f"{bad} positions differ, first 8: {g[:8]} vs {y[:8]}, "
                f"gt unique values {np.unique(g)[:20]}, y unique values {np.unique(y)[:20]}")
        return pred, None


@contextlib.contextmanager
def _gcfagg_patched(repo, spec: RunSpec, views, y):
    repo = str(Path(repo).resolve())
    added = repo not in sys.path
    if added:
        sys.path.insert(0, repo)
    saved_cwd, saved_argv = Path.cwd(), sys.argv
    os.chdir(repo)
    cap: dict = {}
    try:
        import torch
        from torch import nn
        from torch.utils.data import Dataset

        dims = [int(np.asarray(v).shape[1]) for v in views]
        xs = [np.ascontiguousarray(np.asarray(v, dtype=np.float32)) for v in views]
        yy = np.asarray(y).astype(np.int64)
        n, k = spec.n, spec.n_clusters

        class _Npz(Dataset):
            def __len__(self):
                return n

            def __getitem__(self, idx):
                return ([torch.from_numpy(x[idx]) for x in xs],
                        yy[idx],
                        torch.from_numpy(np.array(idx)).long())

        dl = importlib.import_module("dataloader")
        mt = importlib.import_module("metric")
        real_eval = mt.evaluate

        real_layer_forward = nn.TransformerEncoderLayer.forward

        def layer_forward(self, src, src_mask=None, src_key_padding_mask=None, **kw):
            attn = {}

            def sa(y):
                out, w = self.self_attn(y, y, y, attn_mask=src_mask,
                                        key_padding_mask=src_key_padding_mask,
                                        need_weights=True)
                attn["w"] = w
                return self.dropout1(out)

            x = src
            if self.norm_first:
                x = x + sa(self.norm1(x))
                x = x + self._ff_block(self.norm2(x))
            else:
                x = self.norm1(x + sa(x))
                x = self.norm2(x + self._ff_block(x))
            return x, attn["w"]

        nn.TransformerEncoderLayer.forward = layer_forward

        def cap_eval(label, pred):
            cap["gt"] = np.array(label, copy=True)
            cap["y_pred"] = np.array(pred, copy=True)
            if os.environ.get("MVL_TRACEBACK"):
                a, b = np.asarray(label), np.asarray(pred)
                print(f"[cap_eval] label unique {np.unique(a)[:20]} first 8 {a[:8]} | "
                      f"pred unique {np.unique(b)[:20]} first 8 {b[:8]}", flush=True)
            return real_eval(label, pred)

        orig_load = dl.load_data
        dl.load_data = lambda name: (_Npz(), dims, len(xs), n, k)
        mt.evaluate = cap_eval

        sys.argv = ["train.py", "--dataset", GCFAgg.config_proxy,
                    "--batch_size", str(GCFAgg.batch_size)]
        try:
            tr = sys.modules.get("train")
            if tr is None:
                importlib.import_module("train")
            else:
                importlib.reload(tr)
            yield cap
        finally:
            dl.load_data = orig_load
            mt.evaluate = real_eval
            nn.TransformerEncoderLayer.forward = real_layer_forward
    finally:
        sys.argv = saved_argv
        os.chdir(saved_cwd)
        if added:
            with contextlib.suppress(ValueError):
                sys.path.remove(repo)


@register
class FreeCSL(_Standalone):
    name = "FreeCSL"
    repo = "https://github.com/zoyadai/2025_CVPR_FreeCSL"
    entry = "main.py"
    exposes_reliability = False
    integrations = (
        Integration(
            what="confirm the imputation-free / alignment-free interface: in what form does it receive missingness",
            file="dataloader.py",
            note="If it drops unobserved entries by index, our mask maps directly; if it "
                 "requires a dense tensor, confirm that the fill value is not treated as a "
                 "valid observation",
        ),
        Integration(
            what="bypass the degradation parameters in config.yaml",
            file="config.yaml",
            note="Every entry in the yaml needs checking; this repository keeps its "
                 "hyperparameters there",
        ),
        Integration(
            what="take the cluster assignment from main.py; evaluate with our base.clustering_metrics",
            file="main.py / Nmetrics.py",
            note="Nmetrics.py is its own evaluation; do not use its numbers, run every "
                 "metric through the harness implementation, or the definition of ACC may "
                 "differ between methods",
        ),
    )
