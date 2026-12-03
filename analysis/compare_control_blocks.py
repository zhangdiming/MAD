from __future__ import annotations

import argparse
import json
from pathlib import Path

KEY = ["G4 - X1", "X2 - X3", "X5 - X4", "X1 - X3", "G4 - X2", "X2 - G0", "G4 - G0",
       "X1 - Z0", "G4 - Z0", "G0 - Z0"]
QUESTION = {
    "G4 - X1": "partner similarity, class damage held at G4's",
    "X2 - X3": "partner similarity, every swap changes the class",
    "X1 - X3": "class damage, random partners",
    "G4 - X2": "class damage, near partners",
    "X2 - G0": "class-changing near partner vs the standard shuffle",
    "G4 - G0": "the paper's original N-axis effect",
    "X5 - X4": "partner similarity, every swap keeps the class",
    "X1 - Z0": "random partners with G4's class mix vs the true partners",
    "G4 - Z0": "nearest-neighbour mismatch vs the true partners",
    "G0 - Z0": "uniform mismatch vs the true partners",
}
DESC = ["G0_M0_N0", "X3_M0_Xrand", "X1_M0_CMrand", "X2_M0_XNN", "G4_M0_N1"]


def sl(c):
    if not c:
        return "--"
    ps = c["per_seed"]
    return (f"{c['mean']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}] "
            f"{sum(x > 0 for x in ps)}/{len(ps)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("blocks", nargs="+", help="label=path/to/report.json")
    a = ap.parse_args()
    blocks = []
    for b in a.blocks:
        lab, path = b.rsplit("=", 1)
        blocks.append((lab, json.loads(Path(path).read_text())))

    datasets = []
    for _, d in blocks:
        for ds in d.get("contrasts", {}):
            if ds not in datasets:
                datasets.append(ds)

    out = ["# Label-controlled contrasts across rate blocks", "",
           "Seed level: published methods averaged within each seed; mean, Student t "
           "95% interval, positive seeds. Per method: mean over seeds [positive seeds].", ""]
    labs = [lab for lab, _ in blocks]
    for ds in datasets:
        out += [f"## {ds}", ""]
        sizes = []
        for lab, d in blocks:
            b = d.get("block", {}).get(ds)
            if b:
                sizes.append(f"{lab}: {', '.join(map(str, b['n_mismatched']))} mismatched of {b['n']}")
        if sizes:
            out += ["Mismatched instances per seed -- " + "; ".join(sizes) + ".", ""]

        out += ["| Cell | " + " | ".join(f"cross-class / distance / H_conf ({l})" for l in labs) + " |",
                "| --- " * (len(labs) + 1) + "|"]
        for c in DESC:
            row = []
            for _, d in blocks:
                v = d.get("descriptors", {}).get(ds, {}).get(c)
                row.append(f"{v['cross_class_fraction']:.2f} / {v['relative_partner_distance']:.2f}"
                           f" / {v['H_conf']:.2f}" if v else "--")
            out.append(f"| {c.split('_')[0]} | " + " | ".join(row) + " |")
        out.append("")

        out += ["| Contrast | Question | " + " | ".join(labs) + " |",
                "| --- | --- | " + "--- | " * len(labs)]
        for k in KEY:
            out.append(f"| {k} | {QUESTION[k]} | "
                       + " | ".join(sl(d.get("contrasts", {}).get(ds, {}).get(k)) for _, d in blocks)
                       + " |")
        out.append("")

        methods = []
        for _, d in blocks:
            for k in KEY:
                for m in d.get("contrasts_by_method", {}).get(ds, {}).get(k, {}):
                    if m not in methods:
                        methods.append(m)
        if methods:
            out += ["| Contrast | Method | " + " | ".join(labs) + " |",
                    "| --- | --- | " + "--- | " * len(labs)]
            for k in KEY:
                for m in methods:
                    cells = []
                    for _, d in blocks:
                        v = d.get("contrasts_by_method", {}).get(ds, {}).get(k, {}).get(m)
                        cells.append(f"{v['mean']:+.1f} [{v['positive']}/{len(v['diffs'])}]"
                                     if v else "--")
                    if any(c != "--" for c in cells):
                        out.append(f"| {k} | {m} | " + " | ".join(cells) + " |")
            out.append("")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
