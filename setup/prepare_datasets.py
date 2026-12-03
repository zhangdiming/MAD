from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.io as sio
import yaml
from scipy import sparse


def to_dense(a) -> np.ndarray:
    if sparse.issparse(a):
        return np.asarray(a.todense())
    a = np.asarray(a)
    return np.asarray(sparse.csr_matrix(a).todense()) if a.dtype == object else a


def main() -> int:
    here = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", type=Path, default=here / "data" / "datasets.yaml")
    ap.add_argument("--mat-dir", type=Path, default=here / "data" / "multiview")
    ap.add_argument("--out", type=Path, default=here / "data" / "canonical")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()

    spec = yaml.safe_load(a.spec.read_text())
    a.out.mkdir(parents=True, exist_ok=True)

    print(f"{'dataset':<12}{'views':<10}{'shapes':<34}{'classes':<9}{'status'}")
    for name, s in spec.items():
        if a.only and name not in a.only:
            continue
        if s.get("views") is None and s.get("view_keys") is None:
            print(f"{name:<12}{'n/a':<10}{'n/a':<34}{'n/a':<9}"
                  f"skipped ({s.get('status', 'structure not yet determined')})")
            continue
        path = a.mat_dir / s["file"]
        if not path.exists():
            print(f"{name:<12}{'n/a':<10}{'n/a':<34}{'n/a':<9}file missing: {path}")
            continue

        mat = sio.loadmat(path)
        if s.get("structure") == "train_test_split":
            views = [np.vstack((mat["x_train"][i], mat["x_test"][i])).astype(np.float64)
                     for i in s["views"]]
            y = np.squeeze(np.hstack((mat["y_train"], mat["y_test"]))).astype(np.int64)
        elif s.get("structure") == "named_views":
            views = [to_dense(mat[k]).astype(np.float64) for k in s["view_keys"]]
            y = np.squeeze(mat[s.get("label_key", "Y")]).astype(np.int64)
        else:
            X_cell = mat["X"][0]
            views = [to_dense(X_cell[i]).astype(np.float64) for i in s["views"]]
            if s.get("transpose"):
                views = [v.T for v in views]
            y = np.squeeze(mat[s.get("label_key", "Y")]).astype(np.int64)

        n = views[0].shape[0]
        assert all(v.shape[0] == n for v in views), f"{name}: views disagree on the sample count"
        assert n == s["n_samples"], f"{name}: sample count {n} != the declared {s['n_samples']}"
        assert len(np.unique(y)) == s["n_classes"], \
            f"{name}: class count {len(np.unique(y))} != the declared {s['n_classes']}"

        out = a.out / f"{name}.npz"
        np.savez_compressed(out, y=y, **{f"X{i}": v for i, v in enumerate(views)})
        print(f"{name:<12}{str(s.get('views', s.get('view_keys'))):<10}"
              f"{str([v.shape for v in views]):<34}{s['n_classes']:<6}-> {out.name}")

    print(f"\ncanonical npz written to {a.out}")
    print("next: python setup/export_degradation.py --data data/canonical/Scene15.npz "
          "--name Scene15 --rate 0.4 --out artifacts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
