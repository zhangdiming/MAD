# SURE adapter against SURE's own code (NoisyMNIST)

SURE scores low on NoisyMNIST under uniform shuffling in the new-dataset control block. This
check asks whether that comes from SURE or from our adapter. All runs use NoisyMNIST and
SURE's inference setting 2, as the adapter does.

- **B, the adapter**: cell `Z0_M0_nomis`, the uniform-shuffling cell's missing-view mask with
  no mismatch (20% of instances complete, 80% with one view), seeds 0 to 4. The cell is built
  by `make_nomis_cell.py`; the run queue is `q_ds2chk_adapter.txt`.
- **A, SURE's own code**: `run.py --aligned-prop 1.0 --complete-prop 0.2`, the same missing
  pattern and no mismatch, six repetitions. A against B tests the adapter.
- **C, SURE's own code**: `run.py --aligned-prop 0.1 --complete-prop 0.111`, the make-up of
  the uniform-shuffling cell (10% aligned and complete, 10% complete with a shuffled second
  view, 80% one view), with SURE told which pairs are aligned; two repetitions. C against the
  adapter's uniform-shuffling result shows what that knowledge is worth.

`sure_check.sh` ran all three on the GPU host, from `run/ctrl/ds2_chk/` in the working
folder; the paths in it refer to that folder. The records are in
`raw-results/control/runs/sure_own_check.tsv` (A and C) and
`raw-results/control/runs/chk_ds2_sure_nomis.jsonl` (B). `analysis/adapter_checks.py`
summarises them, together with the reproduction gates of the new datasets.
