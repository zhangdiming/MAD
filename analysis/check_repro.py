from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None

TOL_ACC = 2.0
GATE_FRAC = 0.75


def load_results(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def load_reference(path: Path) -> dict:
    text = path.read_text()
    if path.suffix in (".yaml", ".yml"):
        if yaml is None:
            sys.exit("pyyaml is required to read a YAML reference file; or use .json")
        return yaml.safe_load(text)
    return json.loads(text)


def agg(rows: list[dict], metric: str) -> tuple[float | None, float | None, int]:
    vals = [r[metric] for r in rows if r.get("status") == "ok" and r.get(metric) is not None]
    if not vals:
        return None, None, 0
    return (st.mean(vals),
            st.stdev(vals) if len(vals) > 1 else 0.0,
            len(vals))


def fmt(x: float | None, nd: int = 2, pct: bool = True) -> str:
    if x is None:
        return "n/a"
    return f"{x * 100:.{nd}f}" if pct else f"{x:.{nd}f}"


def mode_repro(rows: list[dict], ref: dict, cell: str, out: Path | None) -> int:
    by = defaultdict(list)
    for r in rows:
        if r["cell"] == cell:
            by[(r["method"], r["dataset"])].append(r)

    methods = sorted(ref.keys())
    lines = [
        f"# Table T1 reproduction check (cell `{cell}`)",
        "",
        f"Threshold |delta ACC| <= {TOL_ACC} points; the gate is {GATE_FRAC:.0%} of the "
        f"checkable methods.",
        "",
        "| Method | Dataset | Paper protocol | Paper ACC | Reproduced ACC (mean+/-std, n) | "
        "delta | Verdict |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    verdict: dict[str, str] = {}

    for m in methods:
        spec = ref[m] or {}
        is_third = spec.get("reference_type") == "third_party"
        proto = spec.get("protocol", {})
        proto_s = ", ".join(f"{k}={v}" for k, v in proto.items() if k != "note") or "TBD"
        ds_ref = spec.get("datasets") or {}
        results_for_m: list[str] = []

        if not ds_ref:
            lines.append(f"| {m} | n/a | {proto_s} | n/a | n/a | n/a | no reference value |")
            verdict[m] = "no_reference"
            continue

        for ds, expect in sorted(ds_ref.items()):
            got = by.get((m, ds), [])
            mean, std, n = agg(got, "acc")
            exp_acc = expect.get("acc") if isinstance(expect, dict) else expect
            if exp_acc in (None, "TBD"):
                v, delta_s = "no reference value", "n/a"
            elif mean is None:
                statuses = {r.get("status") for r in got}
                v = "not run" if not got else f"run failed ({'/'.join(sorted(statuses))})"
                delta_s = "n/a"
            elif is_third:
                d = mean * 100 - float(exp_acc)
                delta_s = f"{d:+.2f}"
                v = "third_party"
            else:
                d = mean * 100 - float(exp_acc)
                delta_s = f"{d:+.2f}"
                v = "pass" if abs(d) <= TOL_ACC else "fail"
            results_for_m.append(v)
            lines.append(
                f"| {m} | {ds} | {proto_s} | "
                f"{'n/a' if exp_acc in (None, 'TBD') else f'{float(exp_acc):.2f}'} | "
                f"{fmt(mean)}+/-{fmt(std)} (n={n}) | {delta_s} | {v} |"
            )

        if is_third:
            verdict[m] = "third_party"
            continue
        graded = [v for v in results_for_m if v in ("pass", "fail")]
        if graded:
            verdict[m] = "pass" if all(v == "pass" for v in graded) else "fail"
        elif any(v.startswith("run failed") or v == "not run" for v in results_for_m):
            verdict[m] = "not_run"
        else:
            verdict[m] = "no_reference"

    n_pass = sum(v == "pass" for v in verdict.values())
    n_fail = sum(v == "fail" for v in verdict.values())
    n_noref = sum(v == "no_reference" for v in verdict.values())
    n_notrun = sum(v == "not_run" for v in verdict.values())
    n_third = sum(v == "third_party" for v in verdict.values())
    n_checkable = len(methods) - n_noref - n_third
    need = math.ceil(GATE_FRAC * n_checkable) if n_checkable else 0
    gate_ok = n_checkable > 0 and n_pass >= need

    lines += [
        "",
        "## Gate decision",
        "",
        f"- {len(methods)} methods in total, of which **{n_checkable} are checkable** "
        f"({n_noref} whose papers run no experiment on this dataset, {n_third} with only a "
        f"third-party value)",
        f"- reproduced **{n_pass}/{n_checkable}**; failed {n_fail}; not run {n_notrun}",
        f"- gate >= {need}/{n_checkable} (at {GATE_FRAC:.0%}): "
        f"**{'PASS' if gate_ok else 'FAIL'}**",
        "",
        f"The {n_noref} uncheckable methods still enter the main grid, but their "
        f"reproduction column must say so plainly -- 'the paper runs no experiment on this "
        f"dataset, so there is no published anchor' -- and must not be left blank.",
        "",
        f"The {n_third} methods marked `third_party` are checked against **a value from "
        f"someone else's reproduction**, purely as an order-of-magnitude sanity check; they "
        f"are not graded pass/fail and do not count towards the gate. Agreeing with it means "
        f"our reproduction is close to that third-party reproduction, not that it is close "
        f"to the original method.",
        "",
    ]
    if not gate_ok:
        lines += [
            "What to do when the gate fails (fixed in docs/plan.md Section 7; it may not "
            "be relaxed on the spot):",
            "",
            "1. Examine each failing method: is it a dataset-version or preprocessing "
            "mismatch, or hyperparameters that do not follow the paper?",
            "2. If it still does not reproduce once those are ruled out, **report the "
            "failure to reproduce in the paper** and remove that method from the main "
            "tables;",
            "3. Any reduction of the method set must be stated in the paper; nothing is "
            "dropped silently.",
            "",
        ]
    lines += [
        "## Methods that failed to reproduce (listed individually, to be reported in the paper)",
        "",
    ] + ([f"- {m}: {v}" for m, v in sorted(verdict.items())
          if v not in ("pass", "third_party")] or ["- none"])

    text = "\n".join(lines)
    print(text)
    if out:
        out.write_text(text)
        print(f"\nwritten to {out}", file=sys.stderr)
    return 0 if gate_ok else 1


def mode_grid(rows: list[dict], cell: str, out: Path | None) -> int:
    by = defaultdict(list)
    datasets, methods = set(), set()
    for r in rows:
        if r["cell"] == cell:
            by[(r["method"], r["dataset"])].append(r)
            datasets.add(r["dataset"])
            methods.add(r["method"])

    ds_sorted = sorted(datasets)
    lines = [
        f"# Shared baseline cell `{cell}` (ACC mean+/-std)",
        "",
        "| Method | " + " | ".join(ds_sorted) + " |",
        "| --- | " + " | ".join("---" for _ in ds_sorted) + " |",
    ]
    for m in sorted(methods):
        cells = []
        for ds in ds_sorted:
            mean, std, n = agg(by.get((m, ds), []), "acc")
            if mean is None:
                got = by.get((m, ds), [])
                cells.append("not run" if not got else "failed")
            else:
                cells.append(f"{fmt(mean)}+/-{fmt(std)} (n={n})")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")

    text = "\n".join(lines)
    print(text)
    if out:
        out.write_text(text)
        print(f"\nwritten to {out}", file=sys.stderr)
    return 0


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results.jsonl"))
    ap.add_argument("--reference", type=Path, default=here / "reference" / "published.yaml")
    ap.add_argument("--mode", choices=["repro", "grid"], default="repro")
    ap.add_argument("--cell", default=None,
                    help="defaults to P0_paper_protocol in repro mode, G0_M0_N0 in grid mode")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    if not a.results.exists():
        sys.exit(f"results file not found: {a.results} (run harness/run_grid.py first)")
    rows = load_results(a.results)

    if a.mode == "repro":
        if not a.reference.exists():
            sys.exit(f"reference file not found: {a.reference}")
        return mode_repro(rows, load_reference(a.reference),
                          a.cell or "P0_paper_protocol", a.out)
    return mode_grid(rows, a.cell or "G0_M0_N0", a.out)


if __name__ == "__main__":
    raise SystemExit(main())
