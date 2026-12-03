# Environment matrix

The torch versions the repositories declare span 1.5 to 2.8 (read from each repository's
requirements or README; commits are in `setup/baseline-versions.txt`), which no single
environment covers. They are split into three conda environments by version, and PLCI,
run separately on the diagnostic cells, has a fourth.

| Environment | Python | torch | Methods served | Basis |
|---|---|---|---|---|
| `mvl-legacy` | 3.9 | 1.12.1 + cu113 | SURE, ROLL, GCFAgg | SURE `pytorch>=1.5.0`; ROLL `pytorch==1.5.0`; GCFAgg `pytorch==1.12.1` |
| `mvl-mid` | 3.11 | 2.2.2 + cu121 | DIVIDE, CANDY, FreeCSL, CAMERA | CANDY's README states py3.11 + torch 2.2.2; FreeCSL `2.1.0+cu121`; CAMERA `2.1.0`; DIVIDE `>=1.13.0` |
| `mvl-new` | 3.12 | 2.8.0 | CorreGen | CorreGen's `requirements.txt` pins torch 2.8.0 / numpy 2.2.6 / sklearn 1.8.0 exactly |
| `mvl-plci` | 3.11 | 2.5.1 + cu124 | PLCI | PLCI's `requirements.txt` recommends Python 3.11 and pins torch 2.5.1 / numpy 2.3.5 / scipy 1.17.0 / sklearn 1.8.0 / PyYAML 6.0.3 / munkres 1.1.4 / matplotlib 3.10.8 / tqdm 4.67.3; it leaves the CUDA build open |

All three also install the harness's dependencies: `numpy scipy scikit-learn munkres
pyyaml`.

## Principles

- **Install the version each repository declares** rather than forcing old code into a
  newer torch for convenience. A publication-grade comparison must not use a version
  that was altered to suit a newer framework (docs/plan.md Section 3).
- ROLL declares `pytorch==1.5.0`, but it is a 2025 work built on SURE's data layer, so it
  is tried first on `mvl-legacy` (1.12.1); a dedicated 1.5 environment would only be
  created if that failed.
- If a method will not run in the environment assigned to it, **create a dedicated
  environment at its version** rather than change its code. Changing code is the last
  resort and must be stated in the paper.
- Every run records the environment name and the commit actually used into
  `results.jsonl`, for the paper's appendix.

## Version pinning (returning to the environment each paper declares)

The repositories span 2022 to 2026, and the numpy/scipy APIs they depend on changed
incompatibly over that period. The approach is to **roll the environment back to the
version of the paper's own year rather than change the code**.

| Environment | Pins | Reason (measured) |
|---|---|---|
| `mvl-legacy` | `numpy==1.23.5` `scipy==1.10.1` `scikit-learn==1.1.3` | SURE's and ROLL's `utils.py::TT_split` uses `np.int`, an alias removed in numpy >= 1.24 |
| `mvl-mid` | `numpy<2` `scipy==1.12.0` `scikit-learn==1.3.0` | DIVIDE and CAMERA use `sparse.csr_matrix(...).A`, an attribute removed in scipy >= 1.14; the combination is taken from CANDY's README |

Both amount to "return to the environment the paper declares or is contemporary with"
and are not modifications of any research code.

## A known environment patch (which must appear in the paper's reproduction notes)

`mvl-legacy`'s torch 1.12.1+cu113 fails to import on this machine's kernel (7.0.0-31-generic):

```
ImportError: libtorch_cpu.so: cannot enable executable stack as shared object requires: Invalid argument
```

The old torch binary carries the exec-stack flag and newer kernels refuse to load it. The
fix is `patchelf --clear-execstack` on the `PT_GNU_STACK` executable bit of
`torch/lib/*.so` (measured: exactly one `.so` needed it). After patching,
`torch 1.12.1+cu113 / cuda True / 2 GPU` works normally.

**This changes only a loading flag on a framework binary. It touches no research code and
changes no numerical behaviour** -- but it is an environment change made in order to run
at all, and the reproduction notes state it. It is built into `bootstrap_envs.sh`.

## Hardware

The runs used 2 x NVIDIA A40 (46 GB), 40 cores, 60 GB RAM, driver 610.57.04. Two cards
run two method lines in parallel; `run_grid.py` assigns cards through
`CUDA_VISIBLE_DEVICES`.

## Seed-level summaries are not version-sensitive

The paper reports effects at the level of the protocol seed: the methods (or reference
lines) in one seed share its degradation artefact, so their changes are averaged within
the seed and summarised across seeds with a Student t interval and a sign count. These
are plain means and a t quantile, and they reproduce to the digit under any recent scipy.
An earlier pooled Wilcoxon test over method-seed pairs was version-sensitive in its last
digits because of tied differences; it is no longer used.
