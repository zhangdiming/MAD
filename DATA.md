# Data and artefacts

This directory contains code only. Neither the datasets nor the experimental artefacts
are distributed with it; where each comes from, and how large it is, is set out below.

## 1. The original datasets

Scene15, LandUse21 and Reuters are the field's standard public datasets and are
**distributed with several of the baseline repositories**, so nothing has to be
downloaded separately once `setup/clone_all.sh` has run:

| File | Shipped with |
|---|---|
| `Scene_15.mat` | CorreGen, `dataset/` |
| `LandUse_21.mat` | CorreGen, `dataset/` |
| `Reuters_dim10.mat` | SURE, `datasets/` |

Symlink them into a shared directory and produce the canonical npz:

```bash
mkdir -p data/multiview
ln -s ../../baselines/CorreGen/dataset/Scene_15.mat      data/multiview/
ln -s ../../baselines/CorreGen/dataset/LandUse_21.mat    data/multiview/
ln -s ../../baselines/SURE/datasets/Reuters_dim10.mat    data/multiview/
bash setup/link_repo_data.sh          # DIVIDE's and CANDY's configs use relative paths
                                      # and need the reverse symlink
python setup/prepare_datasets.py --mat-dir data/multiview --out data/canonical
```

`data/datasets.yaml` is the single authority on view selection. The repositories take
different view subsets, in different orders, from the same `.mat`: CorreGen's and
CAMERA's view0 is SURE's and DIVIDE's view1. Without unifying this, the semantics of the
anchor view break down before any degradation is injected. Both Reuters views are
10-dimensional, so a dimension check is inert there and `harness/base.py::match_views`
uses a content fingerprint instead (the sorted eigenvalues of the view's correlation
matrix), which is invariant to the per-column affine transforms the repositories apply.

## 2. Degradation artefacts

The output of `setup/export_degradation.py`: one `.npz` per (dataset, cell, seed)
containing `mask`, `perm`, `mismatched` and `anchor`, plus `data.npz` and one
`manifest.json` per dataset and block recording the parameters, four cell descriptors
(`I_miss`, `E_pat`, `R_miss`, `H_conf`), and per-seed counts and metadata.

| | Size (file bytes) |
|---|---|
| `artifacts/`, main block at r=0.4, three datasets x five seeds | 7.3 MB (7,270 KB) |
| `artifacts_r0/`, no-missing block at r=0, two datasets x five seeds (seeds 0--2 are run) | 3.2 MB (3,178 KB) |

They are determined by the data, the seed and the code, except where several candidates lie
at equal or nearly equal distance in a neighbour search. The rank-based operator
(`degradation._pair_rank_k`) and the near-partner diagnostic operators
(`setup/export_controls.py`) use scikit-learn's `NearestNeighbors` with distinct selection
rules (`_pair_rank_k` takes position `k_eff`; near cross-class takes the first
different-class candidate with a direct-scan fallback and remainder repair; near same-class
takes the first non-self same-class candidate). With `algorithm="auto"`, scikit-learn uses
brute-force search when a view has more than 15 features (such as Scene15 at 20 and 59, and
LandUse21 at 59 and 40) or when `n_neighbors >= n/2` in a shrinking pool (which can also
occur on 10-dimensional Reuters). Identical feature rows produce exact distance ties, and
some Scene15 pairings changed with the thread count on the same machine. The feature-dependent
missing mechanism ranks equal computed centroid distances with a stable sort (`README.md`,
change 6), and all tested feature-dependent masks matched the release.

We re-exported every released block with this code and compared each file with the released
one, array by array, using `setup/compare_artifacts.py`. Two machines were used, differing
in processor, BLAS library and minor NumPy version: an AMD EPYC machine without AVX-512
(OpenBLAS, default 32 threads) and the Intel Xeon machine with AVX-512 (MKL, default 40
threads) on which the sweeps were run. Every block was re-exported once on the AMD machine
at its default thread count, except NoisyMNIST and Caltech101, whose source data are kept on
the Intel machine and were re-exported there at its default setting. In addition, the main
grids of Scene15, LandUse21 and Reuters were re-exported on the AMD machine with 1 and 32
threads; Reuters on the Intel machine with 1, 16 and 40 threads (and with the original
pre-release script at default threads); the no-missing Scene15 block and `Scene15_V3` on
the Intel machine with 1, 2, 4, 8, 16, 20, 32 and 40 threads; and the cohort-count sweep
copies of seed 4 on the Intel machine with 1 thread.

| Block | Files | Identical in every run | Identical in some runs | Identical in no run |
|---|---|---|---|---|
| main grid, r=0.4, Scene15, LandUse21 and Reuters | 135 | 132 | 0 | 3 |
| full grids exported at r=0.4, NoisyMNIST and Caltech101 | 90 | 90 | 0 | 0 |
| no missing views, r=0, Scene15 and LandUse21 | 50 | 42 | 2 | 6 |
| full grids at r=0.2, q=0.5 and q=0.25, Scene15 and Reuters | 180 | 180 | 0 | 0 |
| diagnostic cells, all four blocks | 210 | 210 | 0 | 0 |
| three views, Scene15_V3 and LandUse21_V3, and the cohort-count sweep | 250 | 246 | 4 | 0 |

Counts cover the comparisons run for each file; the 210 diagnostic files exclude 90 copies
of G0 and G4 verified directly against their source files. Every file that differed in some
run belongs to a nearest-neighbour cell at rank k=5 or k=25 (C1 and C2), and only its
pairing (`perm`) differed, in 4 to 376 entries. Nine files were reproduced in no run:
Reuters C1 seed 4 and C2 seeds 0 and 2 in the main grid, and Scene15 C1 seeds 0, 3 and 4
and C2 seeds 1, 3 and 4 in the block without missing views. Six were reproduced in some
tested runs: in the block without missing views, Scene15 C1 seed 1 (AMD default, and Intel
at 16, 20, 32 and 40 threads) and C2 seed 0 (Intel at 4, 8, 16, 20, 32 and 40 threads);
`Scene15_V3` C2 seed 4 at 1 and 2 Intel threads; and its three B2, B3 and B12 counterparts
in the cohort-count sweep at 1 Intel thread, the only Intel setting tested for those copies.
For the three Reuters files, every tested setting differed from the released file in 86,
204 and 4 permutation entries, respectively (three re-exports on the AMD machine were
bit-identical to one another), and the cause of the difference from the release remains
unresolved. In each of the 11 distinct paths examined for duplicate rows, at least one
affected instance or partner had an identical feature row in that view.

The released files are the ones every method was run on; reproduce the paper's numbers from
them, not from a re-export.

## 3. Run results

The sizes (in file bytes) and counts below are those of the data deposit (`raw-results/`).

| | Size (file bytes) | Used for |
|---|---|---|
| `runs/*.jsonl` | 0.53 MB (527,192 B) | 34 files, 1,195 run records; run metadata and accuracy summaries read by `analysis/make_tables.py` |
| `npy/<dataset>/<cell>/reliability_*.npy` | 13.1 MB (13,140,504 B) | 189 per-instance reliability arrays of the main grid; table T4 |
| `npy/<dataset>/<cell>/preds/*.npy` | 52.4 MB (52,360,168 B) | 881 per-instance prediction arrays (main grid and no-missing methods); table T5 and Supplementary Figure S3 |
| `runs/work/<dataset>/<cell>/preds_anchor/`, `preds/` | 8.4 MB (4.21 + 4.21 MB) | the 66 anchor-rescored prediction arrays of CANDY and CorreGen in the block without missing views, and the 66 they replace (`docs/baselines.md`) |

The run records give `pred_path` and `reliability_path` as `runs/work/...`, the layout of the
machine that ran the sweep. In the deposit the main-grid files are under `npy/` instead, and
`analysis/make_tables.py` looks there when a recorded path does not exist. Training logs
and model checkpoints are not deposited; no table or figure uses them.

**With these files (74.5 MB, about 75 MB) together with `artifacts/` and `artifacts_r0/`,
the tables of the main grid and of the block without missing views can be recomputed
without a GPU** (T4 also reads the reliability arrays and `mismatched`; T5 reads the
prediction arrays, class labels and masks; T6 reads the manifests; Supplementary Figure S3
reads the main-grid masks, class labels and `T5_fairness.md`). The diagnostic blocks keep
their own run records, predictions and reports under `raw-results/control/`, and PLCI under
`raw-results/plci/` (see the README in each).

## 4. A note on uncertainty

Two of the four main-block methods are not reproducible run to run. SURE leaves Python's
random number generator unseeded (deliberately, and its authors say so in a comment), and
ROLL stays non-reproducible even with all three seeds fixed because it does not enable
deterministic GPU kernels. Over 27 repeated cells, SURE's median difference is 1.28
accuracy points with a maximum of 5.20, and ROLL's are 0.60 and 4.12. We did not add
seeding to either: that would change the default behaviour under evaluation and shrink
the error bars in a way that flatters the measurement. Consequently the across-seed
standard deviations of those two methods include run-to-run instability while the others'
do not, and the error bars are not comparable across methods.
