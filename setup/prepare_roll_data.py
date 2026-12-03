from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parent.parent


OLD_PATH = "mat = sio.loadmat('/home/sunyuan/MVC/datasets/' + dataset + '.mat')"
NEW_PATH = ("mat = sio.loadmat(os.path.join(\n"
            "        os.environ.get('ROLL_DATA_DIR', './datasets'), dataset + '.mat'))")


def apply_patch(repo: Path) -> str:
    f = repo / "data_loader.py"
    src = f.read_text()
    done = []

    if OLD_PATH in src:
        src = src.replace(OLD_PATH, NEW_PATH)
        done.append("path")
    elif "ROLL_DATA_DIR" not in src:
        raise RuntimeError("the hard-coded path to patch was not found; inspect data_loader.py by hand")

    if not any(line.strip() in ("import os", "import os, sys") for line in src.splitlines()[:30]):
        lines = src.splitlines()
        at = next((i for i, l in enumerate(lines) if l.startswith("import ")), 0)
        lines.insert(at, "import os")
        src = "\n".join(lines) + "\n"
        done.append("import os")

    if done:
        f.write_text(src)
        return "applied: " + " + ".join(done)
    return "already applied, skipped"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--canonical", type=Path, default=ROOT / "data" / "canonical" / "Scene15.npz")
    ap.add_argument("--name", default="Scene15",
                    help="the dataset name ROLL's data_loader expects (Scene15, CUB-V2, ...)")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "roll")
    ap.add_argument("--repo", type=Path, default=ROOT / "baselines" / "ROLL")
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.2, 0.5, 0.8])
    ap.add_argument("--neg-prop", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patch-only", action="store_true",
                    help="apply the patch only (no torch required)")
    a = ap.parse_args()

    print("path patch:", apply_patch(a.repo))
    if a.patch_only:
        return 0
    a.out.mkdir(parents=True, exist_ok=True)

    d = np.load(a.canonical)
    X1, X2, Y = d["X0"], d["X1"], d["y"]
    clean = a.out / f"{a.name}.mat"
    sio.savemat(clean, {"X1": X1, "X2": X2, "Y": Y.reshape(-1, 1)})
    print(f"clean data -> {clean.name}  X1{X1.shape} X2{X2.shape} Y{Y.shape}")

    os.environ["ROLL_DATA_DIR"] = str(a.out)
    sys.path.insert(0, str(a.repo))
    from data_loader import load_data

    for ratio in a.ratios:
        aligned_prop = round(1.0 - ratio, 4)
        out = load_data(a.name, a.neg_prop, aligned_prop, 1.0, True, a.seed)
        all_data, all_label = out[3], out[4]
        name = f"{a.name}_NC_{ratio:g}.mat"
        sio.savemat(a.out / name, {
            "X1": all_data[0].T, "X2": all_data[1].T, "Y": all_label.reshape(-1, 1)})
        print(f"NC={ratio:g} (aligned_prop={aligned_prop}) -> {name}  "
              f"X1{all_data[0].T.shape} X2{all_data[1].T.shape}")

    print(f"\ndone. Set ROLL_DATA_DIR={a.out} when running ROLL.")
    print("note: the first entry of test_roll.py's data_name list is Scene15_NC_0.2,")
    print("      so --data 0 reproduces the paper's Ratio=20% row, not the 50% one.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
