from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.base import clustering_metrics


def slot0_view(method: str, dataset: str) -> int:
    if method == "PLCI":
        return 0
    from harness import family_divide
    cls = {"CANDY": family_divide.Candy, "CorreGen": family_divide.CorreGen}[method]
    order = cls.view_orders.get(dataset, cls.view_order)
    return int(order[0]) if order else 0


def rescore(rec: dict, root: Path) -> dict:
    art = root / rec["artifacts"].strip("./") / rec["dataset"]
    deg = np.load(art / rec["cell"] / f"seed{rec['seed']}.npz")
    y = np.asarray(np.load(art / "data.npz")["y"]).ravel()
    perm, anchor = deg["perm"], int(deg["anchor"])
    if not np.array_equal(perm[:, anchor], np.arange(len(y))):
        raise RuntimeError(f"{rec['cell']} seed {rec['seed']}: the anchor view is not the identity")
    old = np.load(root / rec["pred_path"])
    s0 = slot0_view(rec["method"], rec["dataset"])
    rows = old[:, perm[:, s0]]
    mets = [clustering_metrics(y, p) for p in rows]
    new = dict(rec)
    for k in ("acc", "nmi", "ari"):
        new[k] = float(np.mean([m[k] for m in mets]))
    if len(mets) > 1:
        new["acc_std"] = float(np.std([m["acc"] for m in mets], ddof=1))
    pp = Path(rec["pred_path"])
    new_pp = pp.parent.parent / "preds_anchor" / pp.name
    (root / new_pp).parent.mkdir(parents=True, exist_ok=True)
    np.save(root / new_pp, rows.astype(np.int32))
    if new_pp.is_absolute():
        new_pp = new_pp.relative_to(root.resolve())
    new["pred_path"] = str(new_pp)
    new["acc_superseded"] = rec["acc"]
    new["note"] = (rec.get("note", "") + " re-scored against the anchor instance "
                   "(rescore_anchor.py)").strip()
    if np.array_equal(perm[:, s0], np.arange(len(y))) and abs(new["acc"] - rec["acc"]) > 1e-12:
        raise RuntimeError(f"{rec['cell']} seed {rec['seed']}: slot 0 is the identity, yet the score changed")
    return new


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="glob of the run records")
    ap.add_argument("--methods", nargs="*", default=None,
                    help="re-score only these methods (default: every ok record)")
    ap.add_argument("--out", type=Path, required=True, help="directory for re-scored records")
    ap.add_argument("--root", type=Path, default=Path("."),
                    help="directory that the record paths and artefact names are relative to")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(a.runs))
    if not files:
        raise SystemExit(f"no records match {a.runs}")
    n = changed = 0
    for f in files:
        out = []
        for line in open(f):
            rec = json.loads(line)
            if rec.get("status") == "ok" and (a.methods is None or rec["method"] in a.methods):
                rec = rescore(rec, a.root)
                n += 1
                changed += abs(rec["acc"] - rec["acc_superseded"]) > 1e-12
            out.append(json.dumps(rec))
        (a.out / Path(f).name).write_text("\n".join(out) + "\n")
    print(f"re-scored {n} records from {len(files)} files; {changed} changed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
