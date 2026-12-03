# Label-controlled mismatch cells at another rate setting

The first control block (`setup/queues_ctrl/`, artefact root `artifacts_ctrl`) uses the
main block's rate setting, r = 0.4 and q = 0.5. This directory holds the scripts that
repeat the controls X1-X3 at another setting, so that each contrast can be checked for
the same sign and a comparable size when the rates change.

One block is identified by a tag, for example `r20` for r = 0.2 and q = 0.5.

## 1. Build (machine that exports artefacts)

    PY=/path/to/python bash setup/build_ctrl_block.sh r20 0.2 0.5 <stage> Scene15 Reuters

This writes the following:

- `<stage>/artifacts_r20`: the full protocol grid at the new setting.
- `<stage>/artifacts_r20_ctrl`: G0 and G4 copied from that grid, plus X1-X3 and the
  true-pairs cell Z0 (G0's mask, nothing mismatched). The GPU runs read this root. Blocks
  built before 2026-11-22 got Z0 later, as described in Section 6.
- `<stage>/ctrl_r20_simple.jsonl`: the reference lines S1-S3.
- `setup/queues_ctrl_rate/r20/q_r20_*.txt`: four queue files.

G0 and G4 are re-run inside the block. No main-block run exists at this setting, so
these re-runs are the reference for every contrast.

## 2. Copy to the GPU host

    rsync -a <stage>/artifacts_r20 <stage>/artifacts_r20_ctrl gpu:mvl-degrade/
    rsync -a setup/queues_ctrl_rate/r20 setup/queues_ctrl_rate/*.sh gpu:mvl-degrade/run/ctrl/
    rsync -a <stage>/ctrl_r20_simple.jsonl gpu:mvl-degrade/runs/

## 3. Launch

To launch now, four free GPUs are needed:

    bash ~/mvl-degrade/run/ctrl/launch_block.sh r20 10

To launch after the first control block finishes, run the launcher detached:

    setsid nohup bash ~/mvl-degrade/run/ctrl/launch_block.sh r20 10 --wait \
        > ~/mvl-degrade/runs/launch_r20.log 2>&1 < /dev/null &

To check progress:

    bash ~/mvl-degrade/run/ctrl/status_block.sh r20

## 4. Analyse

    python run/ctrl/analyze_controls.py --runs runs --ctrl-artifacts artifacts_r20_ctrl \
        --ctrl-runs 'runs/ctrl_r20_*.jsonl' --reference rerun \
        --json runs/ctrl_r20_report.json > runs/ctrl_r20_report.md
    python run/ctrl/compare_control_blocks.py "r=.4 q=.5=runs/ctrl_report.json" \
        "r=.2 q=.5=runs/ctrl_r20_report.json" > runs/ctrl_blocks.md

Run-to-run spread is not re-estimated in a new block. The first block's re-runs measure
it at r = 0.4 and q = 0.5.

## 5. A block on other datasets

The same scripts build a block on datasets outside the main grid. Block `ds2` repeats
the main block's setting (r = 0.4, q = 0.5) on two datasets:

| Dataset | Description | Methods with an official configuration |
|---|---|---|
| NoisyMNIST | 30,000 instances, 784 + 784 dimensions, 10 classes | SURE, CAMERA |
| Caltech101 | the 8,677-sample deep-feature set, 4096 + 4096 dimensions, 101 classes | SURE, DIVIDE |

ROLL's own entry point (`test_roll.py`) lists neither dataset, so ROLL is not run on them.
Each dataset needs a canonical npz before the build. `setup/prepare_datasets.py` writes it
from the entries in `data/datasets.yaml`. The build script reads `<SRC>/<dataset>/data.npz`:

    python setup/prepare_datasets.py --mat-dir <dir with the .mat files> --out <stage>/canonical \
        --only NoisyMNIST Caltech101
    mkdir -p <stage>/src/NoisyMNIST <stage>/src/Caltech101
    ln -s <stage>/canonical/NoisyMNIST.npz <stage>/src/NoisyMNIST/data.npz
    ln -s <stage>/canonical/Caltech101.npz <stage>/src/Caltech101/data.npz
    PY=/path/to/python SRC=<stage>/src bash setup/build_ctrl_block.sh ds2 0.4 0.5 <stage> \
        NoisyMNIST Caltech101

The build writes four queues, one per (method, dataset) pair.

Each method must first reproduce its own paper's value on the new dataset, as for the
main grid. The values are in `analysis/reference/published.yaml`, and the tolerance is 2
accuracy points. `gate_then_block.sh` runs the reproduction check and then that pair's
queue on one GPU. A pair whose check fails does not start its control runs. Run one chain
per pair, each detached:

    setsid nohup bash ~/mvl-degrade/run/ctrl/gate_then_block.sh 0 SURE NoisyMNIST \
        ~/mvl-degrade/run/ctrl/ds2/q_ds2_sure.txt \
        > ~/mvl-degrade/runs/ds2_chain_SURE_NoisyMNIST.log 2>&1 < /dev/null &

Analyse the block with `--reference rerun`, as in Section 4, and pass
`--ctrl-artifacts artifacts_ds2_ctrl --ctrl-runs 'runs/ctrl_ds2_*.jsonl'`.

## 6. Adding a cell to an existing block

The same-class nearest-neighbour cell X5_M0_SNN was added to the first block
(r=0.4, q=0.5) after that block had run. `export_controls.py --cells X5_M0_SNN` writes only
the new cell. Earlier cells keep their bytes, and the manifest is merged. Copy the new
cell folder and the merged manifest of each dataset into `artifacts_ctrl/` on the GPU host.
The queues are in `x5/`. Their outputs go to new files `runs/ctrl_x5_*.jsonl`, and the
artefact root stays `artifacts_ctrl`, so the block's report reads them with the old ones:

    bash ~/mvl-degrade/run/ctrl/launch_block.sh x5 10
    python run/ctrl/analyze_controls.py --runs runs --ctrl-artifacts artifacts_ctrl \
        --ctrl-runs 'runs/ctrl_*.jsonl' --reference rerun \
        --json runs/ctrl_report_x5.json > runs/ctrl_report_x5.md

X5 can only be read next to X4 (random same-class partners), so the cell exists only in
the blocks that have X4.

The no-mismatch cell Z0_M0_nomis was added to the first block in the same way. It
keeps G0's missing-view mask and the true pairs. Its queues are in `z0/`, and its
outputs are `runs/ctrl_z0_*.jsonl`. `export_controls.py` writes Z0 only when it is named
in `--cells`. Z0 is the reference for asking whether a mismatch cell beats the true
pairs. A cell that does gains class information from its mismatch. The report lists the
cell first and adds X4 - Z0, X5 - Z0, G4 - Z0 and G0 - Z0. Z0 has no AUC_rel or H_conf,
because it has no mismatched pair to detect.

## 7. A second mismatch fraction

Block `r20q25` repeats block `r20` (r = 0.2, Scene15 and Reuters) at q = 0.25 instead of
q = 0.5. It asks whether the accuracy cost per unit of cross-class fraction stays the same
when the number of mismatched pairs is halved.

    PY=/path/to/python bash setup/build_ctrl_block.sh r20q25 0.2 0.25 <stage> Scene15 Reuters

The two blocks differ only in the mismatch fraction. On the built artefacts, the following
was checked for every seed:

- the missing-view mask equals the mask of block `r20`;
- the mismatch count is half of block `r20`'s (15% of all instances instead of 30%);
- the mismatched set of q = 0.25 lies inside the mismatched set of q = 0.5.

Z0 therefore has the same files in both blocks. Its runs in block `r20q25` repeat the
block-`r20` runs on identical inputs, so their differences measure run-to-run spread at
r = 0.2.

Analyse the block as in Section 4:

    python run/ctrl/analyze_controls.py --runs runs --ctrl-artifacts artifacts_r20q25_ctrl \
        --ctrl-runs 'runs/ctrl_r20q25_*.jsonl' --reference rerun \
        --json runs/ctrl_r20q25_report.json > runs/ctrl_r20q25_report.md
    python run/ctrl/class_damage.py --block "r=0.2, q=0.5" artifacts_r20_ctrl 'runs/ctrl_r20_*.jsonl' \
        --block "r=0.2, q=0.25" artifacts_r20q25_ctrl 'runs/ctrl_r20q25_*.jsonl' ...

