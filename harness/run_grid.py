from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness import (family_camera, family_divide, family_roll,
                     family_plci, family_standalone, family_sure, simple)
from harness.base import REGISTRY, Cell, Result, RunSpec, load_cell


def discover(artifacts: Path) -> list[Cell]:
    if not artifacts.is_dir():
        raise SystemExit(
            f"artefact directory not found: {artifacts}\n"
            "Degradation artefacts must be generated first by setup/export_degradation.py, e.g.\n"
            "  python setup/export_degradation.py --data data/canonical/Scene15.npz "
            "--rate 0.4 --q 0.5 --seeds 0 1 2 3 4 --out artifacts")
    cells: list[Cell] = []
    for ds in sorted(p for p in artifacts.iterdir() if p.is_dir()):
        for cd in sorted(p for p in ds.iterdir() if p.is_dir()):
            for f in sorted(cd.glob("seed*.npz")):
                cells.append(Cell(ds.name, cd.name, int(f.stem[4:])))
    return cells


def load_done(path: Path, artifacts: str) -> set[tuple[str, str, str, str, int]]:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") in ("ok", "no_code"):
            if r.get("artifacts") is None:
                continue
            done.add((r["method"], Path(r["artifacts"]).name,
                      r["dataset"], r["cell"], r["seed"]))
    return done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, required=True,
                    help="artefact root produced by export_degradation.py")
    ap.add_argument("--repos", type=Path, default=Path("./baselines"),
                    help="output directory of setup/clone_all.sh")
    ap.add_argument("--out", type=Path, default=Path("./results.jsonl"))
    ap.add_argument("--workdir", type=Path, default=Path("./work"))
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--cells", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--list", action="store_true",
                    help="list registered methods and discovered cells, then exit")
    ap.add_argument("--check", action="store_true",
                    help="report each method's readiness, then exit")
    ap.add_argument("--resume", action="store_true",
                    help="skip combinations already completed in results.jsonl")
    a = ap.parse_args()

    methods = list(REGISTRY) if a.methods is None else a.methods
    unknown = [m for m in methods if m not in REGISTRY]
    if unknown:
        ap.error(f"unregistered methods: {unknown}; registered: {sorted(REGISTRY)}")

    if a.check:
        print(f"{'method':<18}{'family':<14}{'state':<12}blockers")
        for m in sorted(REGISTRY):
            ad = REGISTRY[m]
            bl = ad.check_ready(a.repos / m, strict=False)
            print(f"{m:<18}{ad.family:<14}{'ready' if not bl else 'not ready':<12}"
                  f"{'' if not bl else bl[0]}")
            for extra in bl[1:]:
                print(f"{'':<44}{extra}")
        return 0

    cells = discover(a.artifacts)
    if a.datasets:
        cells = [c for c in cells if c.dataset in a.datasets]
    if a.cells:
        cells = [c for c in cells if c.cell in a.cells]
    if a.seeds:
        cells = [c for c in cells if c.seed in a.seeds]

    if a.list:
        print(f"registered methods ({len(REGISTRY)}): {sorted(REGISTRY)}")
        print(f"discovered {len(cells)} cells:")
        for ds in sorted({c.dataset for c in cells}):
            sub = [c for c in cells if c.dataset == ds]
            print(f"  {ds}: {len(sub)} = {len(sorted({c.cell for c in sub}))} cells x "
                  f"{len(sorted({c.seed for c in sub}))} seeds")
        return 0

    art_name = Path(a.artifacts).name
    done = load_done(a.out, art_name) if a.resume else set()
    a.workdir.mkdir(parents=True, exist_ok=True)
    total = len(methods) * len(cells)
    print(f"planned runs: {total} ({len(methods)} methods x {len(cells)} cells), "
          f"{len(done)} already completed will be skipped\n")
    print(f"{'method':<18}{'cell':<34}{'status':<9}{'ACC':>7}{'NMI':>7}{'ARI':>7}{'sec':>8}")

    n_ok = n_fail = n_skip = 0
    with a.out.open("a") as fh:
        for m in methods:
            ad = REGISTRY[m]
            repo_root = a.repos / m
            for c in cells:
                if (m, art_name, c.dataset, c.cell, c.seed) in done:
                    n_skip += 1
                    continue
                d0 = load_cell(a.artifacts, c.dataset, c.cell, c.seed)
                if not ad.supports_missing and (~d0["mask"]).any():
                    print(f"{m:<18}{str(c):<34}{'n/a':<9}"
                          f"  no missing-view mechanism; skipping a cell that contains missingness")
                    fh.write(json.dumps({
                        "method": m, "dataset": c.dataset, "cell": c.cell, "seed": c.seed,
                        "status": "not_applicable", "acc": None, "nmi": None, "ari": None,
                        "seconds": 0.0,
                        "note": "this method has no missing-view mechanism and does not "
                                "apply to cells containing missingness",
                    }, ensure_ascii=False) + "\n")
                    fh.flush()
                    continue
                d = d0
                spec = RunSpec(cell=c, repo_root=repo_root,
                               workdir=a.workdir / c.dataset / c.cell, **d)
                res: Result = ad.run(spec)
                res.artifacts = str(a.artifacts)
                fh.write(res.as_json() + "\n")
                fh.flush()
                fmt = (lambda x: f"{x:>7.4f}" if x is not None else f"{'-':>7}")
                print(f"{m:<18}{str(c):<34}{res.status:<9}"
                      f"{fmt(res.acc)}{fmt(res.nmi)}{fmt(res.ari)}{res.seconds:>8.1f}"
                      + (f"  {res.note}" if res.note else ""))
                n_ok += res.status == "ok"
                n_fail += res.status in ("failed", "no_code")

    print(f"\ncompleted {n_ok}  failed/not-integrated {n_fail}  skipped {n_skip}  ->  {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
