from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load_yaml(p: Path) -> dict:
    return yaml.safe_load(p.read_text())


class Fmt(dict):

    def __missing__(self, k):
        return "{" + k + "}"


def subst(s: str, proto: dict, dsub: dict, ctx: dict) -> str:
    for k, v in (proto or {}).items():
        s = s.replace("{p.%s}" % k, str(v))
    for k, v in (dsub or {}).items():
        s = s.replace("{d.%s}" % k, str(v))
    return s.format_map(Fmt(ctx))


def build_cmd(spec: dict, proto: dict, dsub: dict, ctx: dict) -> str:
    return subst(spec["cmd"], proto, dsub, ctx)


def build_globs(spec: dict, proto: dict, dsub: dict, ctx: dict) -> list[str]:
    return [subst(g, proto, dsub, ctx) for g in (spec.get("log_globs") or [])]


def snapshot_logs(repo: Path, globs: list[str]) -> dict[Path, float]:
    snap = {}
    for g in globs or []:
        for f in repo.glob(g):
            try:
                if f.is_file():
                    snap[f] = f.stat().st_mtime
            except OSError:
                continue
    return snap


def collect_logs(repo: Path, globs: list[str], before: dict[Path, float]) -> tuple[str, list[str]]:
    chunks, used = [], []
    for g in globs or []:
        for f in sorted(repo.glob(g)):
            try:
                if not f.is_file():
                    continue
                mt = f.stat().st_mtime
                if f in before and mt <= before[f]:
                    continue
                chunks.append(f"\n===== {f.relative_to(repo)} =====\n"
                              + f.read_text(errors="replace"))
                used.append(str(f.relative_to(repo)))
            except OSError:
                continue
    return "\n".join(chunks), used


DEFAULT_K = 5


def _scale(v: str) -> float:
    f = float(v)
    return f / 100.0 if f > 1.0 else f


def parse_metrics(text: str, spec: dict, k: int = DEFAULT_K) -> tuple[dict, str]:
    pat = spec.get("summary_regex")
    if pat:
        ms = list(re.finditer(pat, text))
        if ms:
            g = ms[-1].groupdict()
            out = {}
            for n in ("acc", "nmi", "ari"):
                if g.get(n) is None:
                    continue
                raw = float(g[n])
                factor = 100.0 if raw > 1.0 else 1.0
                out[n] = raw / factor
                if g.get(n + "_std") is not None:
                    out[n + "_std"] = float(g[n + "_std"]) / factor
            if out.get("acc") is not None:
                return out, "summary"

    vals: dict[str, list[float]] = {}
    for key in ("regex", "acc_regex"):
        pat = spec.get(key)
        if not pat:
            continue
        ms = list(re.finditer(pat, text))
        if not ms:
            continue
        for m in ms[-k:]:
            for n, v in m.groupdict().items():
                if v is not None and n in ("acc", "nmi", "ari"):
                    vals.setdefault(n, []).append(_scale(v))
    if not vals:
        return {}, "none"
    out = {n: sum(v) / len(v) for n, v in vals.items()}
    n_used = len(next(iter(vals.values())))
    return out, f"mean_last_{n_used}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", type=Path, default=HERE / "p0_runs.yaml")
    ap.add_argument("--reference", type=Path, default=HERE / "reference" / "published.yaml")
    ap.add_argument("--baselines", type=Path, default=ROOT / "baselines")
    ap.add_argument("--data-path", type=Path, default=ROOT / "data" / "multiview")
    ap.add_argument("--experiment-root", type=Path, default=ROOT)
    ap.add_argument("--roll-data", type=Path, default=ROOT / "data" / "roll")
    ap.add_argument("--conda-sh", default=str(Path.home() / "miniconda3/etc/profile.d/conda.sh"))
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "p0_results.jsonl")
    ap.add_argument("--logdir", type=Path, default=ROOT / "runs" / "p0_logs",
                    help="directory for each run's complete output (for diagnosing exit codes afterwards)")
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--tail-k", type=int, default=DEFAULT_K,
                    help="without a summary line, average the last k evaluations")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--include-skipped", action="store_true",
                    help="also run the methods the spec marks skip (ROLL/FreeCSL/GCFAgg)")
    a = ap.parse_args()

    spec_all = load_yaml(a.spec)
    ref = load_yaml(a.reference)
    defaults = spec_all.get("defaults", {})
    methods = spec_all["methods"]
    repeats = a.repeats or defaults.get("repeats", 3)

    todo = []
    for name, s in methods.items():
        if a.methods and name not in a.methods:
            continue
        if s.get("skip") and not a.include_skipped:
            continue
        proto = (ref.get(name) or {}).get("protocol", {}) or {}
        for ds, dsub in (s.get("datasets") or {}).items():
            if a.datasets and ds not in a.datasets:
                continue
            todo.append((name, s, ds, dsub, proto))

    if a.list:
        print(f"{'method':<12}{'env':<12}{'datasets':<12}{'verified':<10}{'skip'}")
        for name, s in methods.items():
            dss = ",".join((s.get("datasets") or {}).keys()) or "n/a"
            print(f"{name:<12}{s.get('env','n/a'):<12}{dss:<12}"
                  f"{str(s.get('verified', False)):<10}{'yes' if s.get('skip') else ''}")
            if s.get("note"):
                print(f"    {' '.join(str(s['note']).split())[:150]}")
        return 0

    done = set()
    if a.resume and a.out.exists():
        for line in a.out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "ok":
                    done.add((r["method"], r["dataset"], r["seed"]))

    ctx = {
        "data_path": str(a.data_path),
        "experiment_root": str(a.experiment_root),
        "repeats": repeats,
        "roll_data": str(a.roll_data),
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES") or "0",
    }

    print(f"planned: {len(todo)} (method x dataset) combinations, {repeats} repetitions each\n")
    n_ok = n_bad = 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("a") as fh:
        for name, s, ds, dsub, proto in todo:
            repo = a.baselines / s["dir"]
            cmd = build_cmd(s, proto, dsub, ctx)
            n_rep = 1 if s.get("external_repeats") is False else repeats

            print(f"-- {name} / {ds}  [env={s['env']}]"
                  f"{'  WARNING: spec not confirmed by an actual run' if not s.get('verified') else ''}")
            print(f"   {cmd}")
            if a.dry_run:
                continue
            if not repo.exists():
                print(f"   repository missing: {repo}")
                continue

            for rep in range(n_rep):
                if (name, ds, rep) in done:
                    print(f"   rep{rep}: already completed, skipping")
                    continue
                env = dict(os.environ)
                for k, v in (s.get("env_vars") or {}).items():
                    env[k] = v.format_map(Fmt(ctx))

                full = (f"source {shlex.quote(a.conda_sh)} && conda activate {s['env']} && "
                        f"cd {shlex.quote(str(repo))} && {cmd}")
                globs = build_globs(s, proto, dsub, ctx)
                before = snapshot_logs(repo, globs)
                t0 = time.time()
                try:
                    proc = subprocess.run(["bash", "-lc", full], capture_output=True,
                                          text=True, timeout=defaults.get("timeout_sec", 10800),
                                          env=env)
                    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
                    rc = proc.returncode
                except subprocess.TimeoutExpired:
                    output, rc = "", -9
                log_text, used_logs = collect_logs(repo, globs, before)
                output += "\n" + log_text

                a.logdir.mkdir(parents=True, exist_ok=True)
                logf = a.logdir / f"{name}_{ds}_rep{rep}.log"
                logf.write_text(f"# cmd: {cmd}\n# rc: {rc}\n\n{output}")

                met, agg = parse_metrics(output, s, k=a.tail_k)
                row = {
                    "method": name, "dataset": ds, "cell": "P0_paper_protocol", "seed": rep,
                    "status": "ok" if met.get("acc") is not None else "failed",
                    "acc": met.get("acc"), "nmi": met.get("nmi"), "ari": met.get("ari"),
                    "acc_std": met.get("acc_std"), "agg": agg,
                    "seconds": round(time.time() - t0, 1),
                    "commit": subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                             capture_output=True, text=True).stdout.strip() or None,
                    "reliability_path": None,
                    "note": ("" if s.get("verified") else "unverified-spec; ")
                            + ("" if not rc else
                               (f"rc={rc} (metrics parsed but the process exited non-zero, see {logf.name})"
                                if met.get("acc") is not None
                                else f"rc={rc} (run failed, see {logf.name})")),
                    "log": str(logf),
                    "used_logs": used_logs,
                    "env": s["env"], "cmd": cmd,
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                flag = "ok " if row["status"] == "ok" else "FAIL"
                n_ok += row["status"] == "ok"
                n_bad += row["status"] != "ok"
                print(f"   rep{rep}: {flag} acc={met.get('acc')} nmi={met.get('nmi')} "
                      f"ari={met.get('ari')}  {row['seconds']}s")
                if row["status"] != "ok":
                    tail = "\n".join(output.strip().splitlines()[-6:])
                    print(f"        tail of the output:\n        " + tail.replace("\n", "\n        "))

    print(f"\ncompleted {n_ok}  failed {n_bad}  ->  {a.out}")
    print("next: python analysis/check_repro.py --results "
          f"{a.out} --mode repro --out T1.md")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
