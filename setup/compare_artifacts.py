from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def compare(released: Path, new: Path) -> list[str]:
    lines, n_files, n_diff = [], 0, 0
    for f in sorted(released.glob("*/seed*.npz")):
        g = new / f.parent.name / f.name
        if not g.exists():
            lines.append(f"    missing {f.parent.name}/{f.name}")
            continue
        a, b = np.load(f), np.load(g)
        n_files += 1
        bad = []
        for k in sorted(set(a.files) | set(b.files)):
            if k not in a.files or k not in b.files:
                bad.append(f"{k}: only in one file")
            elif not np.array_equal(a[k], b[k]):
                extra = f" ({int((a[k] != b[k]).sum())} of {a[k].size} entries)" if k == "perm" else ""
                bad.append(k + extra)
        if bad:
            n_diff += 1
            lines.append(f"    {f.parent.name}/{f.name}: " + ", ".join(bad))
    return [f"{new}: {n_files} files compared, {n_diff} differ"] + lines


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: compare_artifacts.py <released_dir> <new_dir> [...]")
        return 2
    released = Path(sys.argv[1])
    for new in map(Path, sys.argv[2:]):
        print("\n".join(compare(released, new)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
