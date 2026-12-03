# Adapter harness

```
base.py               Cell / RunSpec / Result / BaselineAdapter / Integration / registry
                      materialize() -- the single point at which a degradation is applied,
                      shared by all three families
                      clustering_metrics() -- one definition of ACC (Hungarian) / NMI / ARI;
                      no repository's own evaluation is used
simple.py             the S1/S2/S3 reference lines, runnable, doubling as the harness's
                      end-to-end self-test
family_sure.py        family A: SURE
family_roll.py        family A': ROLL
family_divide.py      family B: DIVIDE, CANDY, CorreGen
family_camera.py      family C: CAMERA
family_standalone.py  family C: GCFAgg, FreeCSL
family_plci.py        family B: PLCI (diagnostic cells only, reported separately)
run_grid.py           grid runner: resumable, results written to results.jsonl
```

## The readiness gate

Every adapter declares `integrations`: every change point it needs in order to run
through this harness, each recording "which file to look in, and for what".
`check_ready()` refuses to enter a production run while any of them is not marked
`verified=True`.

The purpose of that gate is specific: to stop an adapter that "looks like it runs but
is actually still using the repository's own random degradation" from quietly
contaminating the main tables. The skeleton contains no invented function names or
line numbers -- each is filled in only after the source has been read.

## Usage

```bash
python harness/run_grid.py --artifacts ./artifacts --check          # readiness
python harness/run_grid.py --artifacts ./artifacts --list           # methods and cells
python harness/run_grid.py --artifacts ./artifacts \
    --methods S1_singleview S2_concat S3_completecase --resume
```

## The order in which an adapter is implemented

1. `setup/clone_all.sh` to fetch the code and record the commit
2. Read the files that family's `integrations` list, and confirm exactly where the
   built-in degradation lives
3. Implement `fit_predict`: `spec.materialized()` gives the degraded views and mask ->
   feed the target code -> return cluster labels
4. Set `Integration.verified` True for each point implemented, and fill in `note` with
   exactly what was done
5. Run G0 first and match the paper's number (the reproduction gate) before moving on

## Anchor rotation

The anchor rotates **with the seed**: `anchor = seed % V`. All cells of one seed share
the anchor so that the invariants stay comparable, while rotation across seeds removes
a systematically privileged view. The anchor index is written into the artefact npz and
into `RunSpec.anchor`.

Background: a fixed anchor would make view 0 a permanently clean, privileged view, and
any method leaning on it would be structurally protected along the entire N axis. In
self-testing, S1 selected view 0 by silhouette score and its numbers did not move at
all along the N axis; after rotation it responds normally.

**Note**: SURE's and ROLL's data layer handles two views only (view0/view1). At V=2 the
rotation degenerates into alternating between the two views, which still works, but
those two methods have to accept an input orientation where the anchor is view1.
