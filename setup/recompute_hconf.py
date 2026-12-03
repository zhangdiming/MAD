from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from degradation import Degradation, mismatch_detectability


def load_views(path: Path) -> list[np.ndarray]:
    d = np.load(path, allow_pickle=True)
    return [np.asarray(d[k], dtype=np.float64) for k in sorted(k for k in d.files if k.startswith("X"))]


def hconf(views: list[np.ndarray], npz: Path) -> float:
    e = np.load(npz)
    deg = Degradation(mask=e["mask"], perm=e["perm"], mismatched=e["mismatched"],
                      meta={"noise": {"anchor": int(e["anchor"])}})
    return round(float(mismatch_detectability(views, deg)), 4)


def source_root(folder: Path, name: str) -> Path:
    for base in (folder.parent.parent, folder.parent.parent.parent):
        cand = base / name / folder.name
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"{folder}: source root {name} not found")


def stored(v) -> float | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return float(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", type=Path, help="<root>/<dataset> folders holding manifest.json")
    ap.add_argument("--data", action="append", default=[],
                    help="NAME=PATH: features for a manifest folder named NAME without data.npz")
    ap.add_argument("--record", type=Path, help="JSON file that collects every changed value")
    ap.add_argument("--check", action="store_true", help="print the differences only")
    a = ap.parse_args()
    data = dict(s.split("=", 1) for s in a.data)

    record = json.loads(a.record.read_text()) if a.record and a.record.exists() else {}
    for folder in a.folders:
        mpath = folder / "manifest.json"
        text = mpath.read_text()
        man = json.loads(text)
        dpath = folder / "data.npz"
        if not dpath.exists():
            if folder.name not in data:
                raise FileNotFoundError(f"{folder}: no data.npz; pass --data {folder.name}=PATH")
            dpath = Path(data[folder.name])
        views = load_views(dpath)
        changes, n, worst = {}, 0, 0.0
        for part in ("cells", "reference"):
            for cell, per in man.get(part, {}).items():
                for seed, desc in per.items():
                    old = stored(desc.get("H_conf"))
                    if old is None:
                        continue
                    f = folder / cell / f"seed{seed}.npz"
                    if not f.exists():
                        f = source_root(folder, man["source_root"]) / cell / f"seed{seed}.npz"
                    new = hconf(views, f)
                    n += 1
                    if new != old:
                        changes.setdefault(part, {}).setdefault(cell, {})[seed] = {"previous": old, "current": new}
                        worst = max(worst, abs(new - old))
                        desc["H_conf"] = new
        k = sum(len(s) for p in changes.values() for s in p.values())
        print(f"{folder}: {k} of {n} values changed, largest change {worst:.4f}")
        if changes and not a.check:
            end = "\n" if text.endswith("\n") else ""
            mpath.write_text(json.dumps(man, indent=2, ensure_ascii=False) + end)
            record[str(folder)] = changes
    if a.record and not a.check:
        a.record.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
