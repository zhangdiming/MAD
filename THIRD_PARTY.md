# Third-party code and attribution

This directory contains **no** code from any compared method. `setup/clone_all.sh`
fetches them from their official repositories and pins each to the commit this study
used. Copyright in those repositories belongs to their authors; read each repository's
own licence file before use.

| Method | Published | Commit | Repository |
|---|---|---|---|
| SURE | TPAMI 2022 | `2499c7f4` | https://github.com/XLearning-SCU/2022-TPAMI-SURE |
| DIVIDE | AAAI 2024 | `c31e2a8d` | https://github.com/XLearning-SCU/2024-AAAI-DIVIDE |
| CANDY | NeurIPS 2024 | `2a79274c` | https://github.com/XLearning-SCU/2024-NeurIPS-CANDY |
| GCFAgg | CVPR 2023 | `a0e68cc7` | https://github.com/Galaxy922/GCFAggMVC |
| ROLL | CVPR 2025 | `4cae21fd` | https://github.com/sunyuan-cs/2025-CVPR-ROLL |
| CAMERA | TPAMI 2025 | `4b0293b6` | https://github.com/XLearning-SCU/2025-TPAMI-CAMERA |
| FreeCSL | CVPR 2025 | `191fbc60` | https://github.com/zoyadai/2025_CVPR_FreeCSL |
| CorreGen | ICLR 2026 | `c16f9d37` | https://github.com/XLearning-SCU/2026-ICLR-CorreGen |
| PLCI | NeurIPS 2026 | `f12580f2` | https://github.com/XLearning-SCU/2026-NeurIPS-PLCI |

Full hashes and clone timestamps are in `setup/baseline-versions.txt`. PLCI had released
no code when the main grid was run (2026-09-09 to 11). Its repository was created on
2026-10-08, after the last date for adding a method to the main comparison (2026-10-05,
`docs/baselines.md` Section 3). It was run afterwards, on 2026-11-25 and 26, on the
diagnostic cells of Scene15, LandUse21 and Reuters only, after the other results were
known; the paper reports it separately and leaves it out of every average over methods.
PLCI's repository contains no licence file, so nothing from it is redistributed here:
`harness/family_plci.py` is our adapter only, and `setup/clone_all.sh` fetches PLCI
itself from its repository.

## What we did to the third-party code

**No algorithm was modified.** The adapter layer connects to each repository through
`sys.path` injection and function substitution, swapping the degradation artefact into
its data entry point and taking the predictions back out; the repository's own files are
left as they are. There is exactly one exception, and it concerns a data path:

- **ROLL** hard-codes the absolute path `/home/sunyuan/MVC/datasets/` from the author's
  machine and cannot run anywhere else without a patch.
  `setup/patches/ROLL-datapath.patch` changes it to read the environment variable
  `ROLL_DATA_DIR` (falling back to `./datasets`) and touches no algorithmic logic.
  `clone_all.sh` applies it automatically.

Where the adapter layer attaches inside each repository, why it attaches there, and the
measured effect of each choice are recorded in `docs/baselines.md`. The five classes of
adapter defect found and corrected during the study are recorded there too -- three of
them produce plausible but wrong numbers silently, and anyone reusing this protocol
should read that section first.

## Datasets

The three datasets (Scene15, LandUse21, Reuters) are the field's standard public
datasets and are likewise not distributed here; see `DATA.md` for how to obtain them.
