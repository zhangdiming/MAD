# MAD -- a mechanism-aware multi-view degradation protocol

Repository: https://github.com/zhangdiming/MAD

This directory is the code for the paper *Cost of Wrong Cross-View Pairs in
Incomplete Multi-View Clustering: Class Change and Partner Similarity*.

What the paper proposes is not a new model but an **evaluation protocol**: it changes the
**structure** of the degradation while the missing rate and the mismatch count stay
exactly the same, and it reports method-independent scalars that measure mechanism
strength. The core of this directory is therefore `degradation.py` (the protocol itself)
and `harness/` (the layer that connects the protocol to published methods without
modifying them), rather than any network definition.

## Layout

| Path | Contents |
|---|---|
| `degradation.py` | **The protocol itself.** The M-axis and N-axis operators, the assertions for the five invariants, the four mechanism-strength scalars, and the co-observation feasibility bound |
| `setup/export_degradation.py` | Exports the degradation (mask and permutation) once as `.npz` artefacts that every method reads |
| `harness/` | The adapter layer: connects the artefacts to each repository without changing its code; `simple.py` holds the three signal-free reference lines S1-S3 |
| `analysis/` | Table generation (`make_tables.py`), the reproduction gate (`check_repro.py`), and the sweep orchestration (`run_paper_protocol.py`) |
| `figures/` | The scripts that produce the paper's six figures and the three Supplementary Figures |
| `docs/plan.md` | The protocol specification and the pre-registered criteria: invariants, grid design, and the verdict on each of the five hypotheses |
| `docs/baselines.md` | The adapter register and defect record; "see baselines.md Section 4x" in the code comments points here |
| `setup/envs.md` | The environment matrix: the three conda environments of the main comparison and PLCI's, their pinned versions, and why |
| `setup/clone_all.sh` | Fetches the eight baseline repositories and PLCI's at the commits recorded in `setup/baseline-versions.txt` |

## Starting from nothing

The protocol itself needs neither a GPU nor a dataset:

```bash
pip install -r requirements/protocol-only.txt
python degradation.py
```

This runs the whole grid on synthetic data and prints, per cell, the number of missing
entries per view, the number of mismatched instances, and `I_miss / E_pat / H_conf`,
asserting `check_invariants(strict=True)` on every one. That the marginal quantities are
bit-identical across cells while the scalars move with the mechanism is the entire thing
the protocol does.

A full reproduction additionally needs the datasets, the eight repositories and the three
environments; see `DATA.md` and `setup/envs.md`. PLCI, run separately on the diagnostic
cells, needs its own repository and environment; its records and the commands are in
`raw-results/plci/` of the data deposit.

## The protocol's interface

```python
from degradation import (MissingSpec, NoiseSpec, degrade, check_invariants,
                         missing_informativeness, pattern_entropy,
                         missing_correlation, mismatch_detectability,
                         coobservation_bound)

ref = degrade(views, y, MissingSpec("M0", r=0.4), NoiseSpec("N0", q=0.5), seed=0)
tgt = ref.n_mismatched_per_view          # INV-2: an absolute count, not a fraction

g7 = degrade(views, y,
             MissingSpec("M2", r=0.4, gamma=4.0),      # feature-dependent missingness
             NoiseSpec("N1", q=0.5, neighbor_rank=1),  # nearest-neighbour mismatch
             seed=0, n_target=tgt)
check_invariants(ref, g7, strict=True)   # every marginal matches the reference cell
```

`n_target` is the point. Defining the mismatch count as a **fraction** of the co-observed
set lets structured missingness shrink that set, so the cells with the strongest missing
mechanism receive the fewest mismatches and the two axes become entangled. The protocol
instead passes each cell the **absolute** mismatch count measured in the reference cell.

## The nine cells

| Cell | Missing mechanism | Mismatch mechanism |
|---|---|---|
| G0 | M0 MCAR | N0 uniform shuffling -- the literature standard, and the reference for every invariant |
| G1 / G2 | M1 label-dependent / M2 feature-dependent | N0 |
| G4 / C1 / C2 | M0 | N1 neighbour mismatch at k=1 / 5 / 25 |
| G5 | M0 | N2 subgroup displacement |
| G6 / G7 | M1 / M2 | N1 k=1 |

M3 (block-structured missingness) is implemented, but the invariants pin it down at
`V=2`: the two missing indicators are mutually exclusive, their correlation is fixed
analytically at `-r/(1-r)`, and the pattern entropy has only three reachable states. The
grid builder removes it when `V < 3` and prints the reason.

## Reproduction path

```bash
# 1. Fetch the eight baselines and PLCI, pinned to the commits used in the paper, and
#    apply the ROLL data-path patch
bash setup/clone_all.sh

# 2. Create the conda environments (the torch versions the methods declare span 1.12
#    to 2.8; see setup/envs.md)
bash setup/bootstrap_envs.sh

# 3. Produce the canonical npz from the original .mat files -- one view selection and
#    order for everyone, see data/datasets.yaml
python setup/prepare_datasets.py --mat-dir data/multiview

# 4. Export the degradation artefacts (note: to reproduce the reported results, use the
#    deposited degradation files; step 4 generates a new set for comparison; see DATA.md).
#    The main block is r=0.4 over five seeds; the no-missing block uses --rate 0
python setup/export_degradation.py --data data/canonical/Scene15.npz \
       --rate 0.4 --q 0.5 --seeds 0 1 2 3 4 --out artifacts

# 5. Run the grid (the only step that needs a GPU)
python harness/run_grid.py --artifacts artifacts --repos baselines \
       --datasets Scene15 --methods CAMERA --seeds 0 1 2 3 4 \
       --out runs/grid_scene15.jsonl --workdir runs/work

# 6. Produce the tables and the figures (explicit --out matches Figure S3's table lookup)
python analysis/make_tables.py --block main --runs ../raw-results/runs \
       --artifacts ../raw-results/artifacts --out ../raw-results/tables/main
# Figures use Times New Roman if installed; FIGURE_FONT_DIR=<folder of .ttf files> adds fonts
python figures/make_figures_1_2.py ../raw-results figures/out    # Supplementary Figures S1-S2
python figures/make_figures_3_4.py ../raw-results figures/out    # Supplementary Figure S3
# Figures 1-6 read the control-block reports written by analysis/control_reports.sh,
# which are in raw-results/control/reports of the data deposit
python figures/make_figure_overview.py ../raw-results figures/out    # Figure 1
python figures/make_figure_schematics.py ../raw-results figures/out  # Figures 2-3
python figures/make_result_figures.py ../raw-results figures/out     # Figures 4-6
```

```bash
# 7. Optional: the three-view reference-line arm (Supplementary Section B of the paper). No GPU and
#    no baseline repository is needed; among the published methods run on our cells, those
#    that handle missing views take two views at the model level (docs/baselines.md Section 4c-2).
python setup/prepare_datasets.py --mat-dir data/multiview --only Scene15_V3 LandUse21_V3
python setup/export_degradation.py --data data/canonical/Scene15_V3.npz \
       --name Scene15_V3 --rate 0.4 --q 0.5 --seeds 0 1 2 3 4 --out artifacts_v3
python harness/run_grid.py --artifacts artifacts_v3 \
       --methods S1_singleview S2_concat S3_completecase \
       --out runs_v3.jsonl --workdir work_v3
# the cohort-count sweep, scalars only, no runs needed
for B in 2 3 12; do
  python setup/export_degradation.py --data data/canonical/Scene15_V3.npz \
         --name Scene15_V3_B$B --rate 0.4 --q 0.5 --seeds 0 1 2 3 4 \
         --blocks $B --out artifacts_v3_blocks
done
python analysis/make_v3_tables.py --v3-artifacts artifacts_v3 --v3-runs runs_v3.jsonl \
       --v2-artifacts artifacts --blocks-sweep artifacts_v3_blocks --out tables/v3
```

The V=3 datasets are strict extensions of the V=2 canonical ones: views 0 and 1 are the
canonical pair in the canonical order and view 2 is the one no baseline reads, so a
difference between the two blocks is a difference in V and not in the data. The arm
exists because M3, cohort-structured missingness, is not identifiable at two views:
INV-4 makes the missing indicators mutually exclusive, which pins R_miss at -r/(1-r) and
leaves the pattern entropy three reachable states. Measured over the main block's 135
cell-seed combinations, E_pat and R_miss each take exactly one value.

Only step 5 needs a GPU. `run_grid.py --check` reports each method's readiness and
`--list` enumerates the registered methods and the discovered cells; neither starts any
training. To rebuild the main and no-missing tables without a GPU, use the released run
records (`runs/*.jsonl`), the matching `artifacts/` or `artifacts_r0/` directory, and the
deposited reliability and prediction arrays (`DATA.md`, Section 3). Supplementary Figure S3
uses the main-grid masks, class labels and `T5_fairness.md`; the diagnostic figures use the
reports in `raw-results/control/reports/`, and PLCI has separate records in
`raw-results/plci/`.

## Three design constraints

All three were learned the hard way in this study, and `docs/baselines.md` records the
measured comparison for each:

1. **The degradation is generated once, outside every method.** The generators the
   repositories ship differ in view selection, normalisation and parameterisation, and
   without unifying them those differences are confounded with the mechanism itself.
2. **Replacing the data entry point drops the normalisation with it.** The adapters call
   each repository's own normalisation function rather than reimplementing it. Restoring
   this changed CAMERA's NMI by 1.37 points on average across 54 comparable cells.
3. **Withholding the ground truth is not the same as disabling a mechanism.** CAMERA's
   `aligned_prop` is both a data-construction parameter and the switch for the
   realignment stage; setting it to 1.0 silently skips the very mechanism under test.

## Changes made for release relative to the code that ran the sweeps

The paper's results were produced by the code in this directory. Six changes were made
for release. Only the fifth changes a number, the detectability H_conf in the third
decimal:

1. `analysis/make_tables.py` gained `relocate()`. The result files record `pred_path` and
   `reliability_path` as **absolute paths on the machine that ran the sweep**. Once the
   artefacts move to another machine or another directory, T4's and T5's selection
   condition `path.exists()` fails for every row and both tables silently come back
   empty, with no error. Paths are now re-rooted onto `--runs` by the part after their
   last `runs/` component. The resolver accepts both original paths and relocated paths,
   including the data deposit's `npy/<dataset>/<cell>/` layout when a path below
   `runs/work/` is not present at its recorded location.
2. `harness/run_grid.py` prints a clear message when the artefact directory is missing
   instead of raising `FileNotFoundError`.
3. `setup/clone_all.sh` now pins the eight repositories to the commits recorded in
   `setup/baseline-versions.txt` (it previously took HEAD) and applies ROLL's data-path
   patch automatically.
4. `setup/export_controls.py` records the source block of each control folder by its
   folder name (`source_root`), not by its absolute path.
5. `degradation.mismatch_detectability` (H_conf) now ranks candidate neighbours of each
   co-observed instance by directly computed Euclidean distance and row position, falling
   back to ranking all co-observed rows when the farthest candidate lies within the
   boundary tolerance of the tenth neighbour. Scene15, LandUse21 and Reuters contain
   identical feature rows, so the ten nearest neighbours were not always unique, and the
   earlier matrix-product search returned different neighbours for different numbers of
   threads. `setup/recompute_hconf.py` updates changed H_conf fields, leaves unchanged
   manifests in place, and records the 530 changed previous and current values in
   `raw-results/hconf_recompute.json`. The values move by at most 0.0047 on Scene15,
   0.0011 on Reuters and 0.0005 on LandUse21, and not at all on NoisyMNIST and
   Caltech101. Masks, pairings and accuracies are unchanged.
6. `degradation._outlyingness`, which ranks each instance's distance to the view centroid
   for feature-dependent missingness, now uses a stable sort so equal computed distances
   are ordered by input position. The Reuters G2 and G7 masks matched the deposited masks
   in the reported runs on both machines, so no released file changes. `DATA.md`, Section 2,
   reports which released degradation files a re-export reproduces.

In the released run records the machine-specific prefix of every path has been removed. The
paths that remain (`pred_path`, `reliability_path`, `log`) follow the layout of the folder in
which the runs were made, relative to the folder that held `runs/`; removing the prefix
changes no recorded score. In the control blocks, these paths resolve inside
`raw-results/control`, where the reference-line prediction files reside under the matching
`runs/work_ctrl*/` folders. The main-grid predictions are released under
`raw-results/npy/<dataset>/<cell>/`, not under the recorded `runs/work/` paths. The separate
correction of how CANDY, CorreGen and PLCI were scored is described in `docs/baselines.md`.

The code, the comments and the generated tables (`raw-results/tables/`, `v3-arm/tables/`)
are all in English. The released no-missing accuracy table (`tables/nomissing/T2_main.md`)
includes the anchor-rescored CANDY and CorreGen results reported in Supplementary Table S25.
T3 reports seed-level mean changes, 95% intervals, positive-seed counts and an exact
signed-rank p-value across seeds, rather than pooling method-by-seed pairs. Main-grid T4
uses the deposited reliability scores and mismatch indicators, and T5 uses the deposited
cluster predictions, class labels and masks.

## Licence and attribution

The code in this directory is covered by `LICENSE`. The eight baseline repositories and
PLCI's are not distributed here; their sources, commits and licences are in
`THIRD_PARTY.md`.
