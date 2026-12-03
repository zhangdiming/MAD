# Baseline implementation register

Verified 2026-09-07. The repository file inventories were read one by one through the
GitHub API rather than inferred from search snippets. The baseline list and the venue
labels come from the method column of PLCI (arXiv 2606.04343v1) Table 1.

## 1. Overview

| # | Method | Venue (as labelled by PLCI) | Position | Official repository | Code status |
|---|---|---|---|---|---|
| 1 | SURE | TPAMI'23 | IV + NC unified | [XLearning-SCU/2022-TPAMI-SURE](https://github.com/XLearning-SCU/2022-TPAMI-SURE) | complete |
| 2 | CAMERA | TPAMI'26 | IV + NC unified | [XLearning-SCU/2025-TPAMI-CAMERA](https://github.com/XLearning-SCU/2025-TPAMI-CAMERA) | complete |
| 3 | GCFAgg | CVPR'23 | IV-oriented | [Galaxy922/GCFAggMVC](https://github.com/Galaxy922/GCFAggMVC) | complete |
| 4 | DIVIDE | AAAI'24 | IV-oriented | [XLearning-SCU/2024-AAAI-DIVIDE](https://github.com/XLearning-SCU/2024-AAAI-DIVIDE) | complete |
| 5 | FreeCSL | CVPR'25 | IV-oriented | [zoyadai/2025_CVPR_FreeCSL](https://github.com/zoyadai/2025_CVPR_FreeCSL) | complete |
| 6 | CANDY | NeurIPS'24 | NC-oriented | [XLearning-SCU/2024-NeurIPS-CANDY](https://github.com/XLearning-SCU/2024-NeurIPS-CANDY) | complete |
| 7 | ROLL | CVPR'25 | NC-oriented | [sunyuan-cs/2025-CVPR-ROLL](https://github.com/sunyuan-cs/2025-CVPR-ROLL) | complete |
| 8 | CorreGen | ICLR'26 (Oral) | NC-oriented | [XLearning-SCU/2026-ICLR-CorreGen](https://github.com/XLearning-SCU/2026-ICLR-CorreGen) | complete |
| 9 | **PLCI** | arXiv 2606.04343 | IV + NC unified | **none** on 2026-09-07 (see the update in Section 3) | "code released upon acceptance" |

Search indexes still show the ROLL and CANDY repository descriptions as "code will be
released soon", but reading the API confirms both already have complete code -- the
descriptions are stale and should not be used to judge this.

## 1b. Paper titles and links

Titles and links come from each cloned repository's README (the authoritative source);
only ROLL's and FreeCSL's links were supplemented from a public search.

| Method | Paper title | Venue | Link |
|---|---|---|---|
| SURE | Robust Multi-view Clustering with Incomplete Information | TPAMI 2022 | https://ieeexplore.ieee.org/abstract/document/9723577 |
| CAMERA | Community-aware Multi-view Representation Learning with Incomplete Information | IEEE TPAMI 2025 | https://pengxi.me/wp-content/uploads/2025/11/Community-aware-Multi-view-Representation-Learning-with-Incomplete-Information.pdf |
| GCFAgg | GCFAgg: Global and Cross-View Feature Aggregation for Multi-View Clustering | CVPR 2023 | https://openaccess.thecvf.com/content/CVPR2023/papers/Yan_GCFAgg_Global_and_Cross-View_Feature_Aggregation_for_Multi-View_Clustering_CVPR_2023_paper.pdf |
| DIVIDE | Decoupled Contrastive Multi-View Clustering with High-Order Random Walks | AAAI 2024 | https://arxiv.org/pdf/2308.11164.pdf |
| FreeCSL | Imputation-free and Alignment-free: Incomplete Multi-view Clustering Driven by Consensus Semantic Learning | CVPR 2025 | https://arxiv.org/pdf/2505.11182 |
| CANDY | Robust Contrastive Multi-view Clustering against Dual Noisy Correspondence | NeurIPS 2024 | https://openreview.net/pdf?id=6OvTbDClUn |
| ROLL | ROLL: Robust Noisy Pseudo-label Learning for Multi-View Clustering with Noisy Correspondence | CVPR 2025 | https://openaccess.thecvf.com/content/CVPR2025/papers/Sun_ROLL_Robust_Noisy_Pseudo-label_Learning_for_Multi-View_Clustering_with_Noisy_CVPR_2025_paper.pdf |
| CorreGen | Uncover Underlying Correspondence for Robust Multi-view Clustering | ICLR 2026 (Oral) | https://openreview.net/forum?id=a4S1nQay3b |

Author lists (for BibTeX):

- SURE: Mouxing Yang, Yunfan Li, Peng Hu, Jinfeng Bai, Jian Cheng Lv, Xi Peng
- CAMERA: Haobin Li, Yijie Lin, Peng Hu, Mouxing Yang, Xi Peng
  (the conference version, IJCAI'23 ProImp: Haobin Li, Yunfan Li, Mouxing Yang, Peng Hu,
   Dezhong Peng, Xi Peng -- https://www.ijcai.org/proceedings/2023/0435.pdf)
- GCFAgg: Weiqing Yan, Yuanyang Zhang, Chenlei Lv, Chang Tang, Guanghui Yue, Liang Liao, Weisi Lin
- CorreGen: Haochen Zhou, Guofeng Ding, Mouxing Yang, Peng Hu, Yijie Lin, Xi Peng
- ROLL: Yuan Sun, Yongxiang Li, Zhenwen Ren, Guiduo Duan, Dezhong Peng, Peng Hu
- DIVIDE: Lu, Lin, Yang, Peng, Hu, Peng (from the BibTeX in the official repository)
- CANDY: Guo, Yang, Lin, Peng, Hu (from the BibTeX in the official repository)
- FreeCSL: Dai et al., nine authors (CVPR 2025 open access)

**Two venue years disagree with PLCI's table; the original must be followed when citing:**

| Method | PLCI's label | Repository README / original |
|---|---|---|
| SURE | TPAMI'23 | TPAMI 2022 (IEEE online in 2022; the issue may be 2023) |
| CAMERA | TPAMI'26 | IEEE TPAMI 2025 |

## 2. Code families (which determine how many adapters are needed)

The file inventories show that the eight codebases fall into only **three families**, so
the adaptation effort is far smaller than connecting to each one individually.

**Family A, the SURE lineage** -- entry point `run.py`, data layer `psp_data_loader.py` /
`pvp_data_loader.py` (PSP = partially sample-missing, PVP = partially view-unaligned)

- SURE: `run.py` `sure_inference.py` `models.py` `data_loader.py` `Clustering.py`
  `utils.py` plus `datasets/`
- ROLL: all of the above plus `test_roll.py` `Clustering_warmup.py`
  `Clustering_generate.py` (the ROLL repository ships its own `sure_inference.py`, a
  modified copy of SURE's whose first 88 lines are identical, confirming it is built on
  SURE's code)

**Family B, the DIVIDE lineage** -- entry point
`main_train.py --config_file <dataset>.yaml`, with a uniform layout of `config/`
`dataset_loader.py` `engine_train.py` `model.py` `utils.py`

- DIVIDE / CANDY / CorreGen: their file names correspond one to one and the structures are
  identical
- CorreGen's CLI exposes `--m_ratio` and `--c_ratio`. **Both names are misleading. Corrected
  2026-09-11 by reading the source rather than the README**: `dataset_loader.py:70-78`
  implements `m_ratio` as `data_X[i][inx] = data_X[i][_inx]` together with
  `is_align[inx] = 0`, which permutes rows and is therefore a *mismatch* rate, not a missing
  rate; `c_ratio` (`:81-94`) adds Gaussian noise to the selected rows, which is *feature
  corruption*, not correspondence noise. CorreGen has no missing-view mechanism anywhere in
  the repository. `m_ratio` is still the injection point to intercept, but for the N axis
- Dependencies: torch, numpy, scikit-learn, scipy, munkres;
  `pip install -r requirements.txt`
- Ships Scene15 and LandUse21; other datasets come from a Google Drive link

**Family C, standalone** -- each adapted individually

- GCFAgg: `train.py` `test.py` `network.py` `loss.py` `metric.py` `dataloader.py` plus
  `Requirements.txt`
- FreeCSL: `main.py` `network.py` `dataloader.py` `config.yaml` `Nmetrics.py` plus
  `FreeCSL_dataset/`
- CAMERA: `run_clustering.py` `model_clustering.py` `datasets.py` `configure.py` `net.py`
  `evaluation.py` (it also carries `run_classify.py` and `run_HAR.py`, two branches
  irrelevant here; only the clustering entry point is used)

Adapters required: **three** (one per family), not eight.

## 3. Handling PLCI's absence

PLCI is the main object this study examines, but it is a 2026-06 preprint whose abstract
states that the code will be released on acceptance, and no repository exists.

**Decision: proceed with the eight released baselines and do not wait for PLCI.**

Reason: the central claim is "this field's robustness conclusions rest on an assumption of
random degradation", and eight methods carry that claim amply -- they span TPAMI'23/'26,
CVPR'23/'25, AAAI'24, NeurIPS'24 and ICLR'26, cover both the IV-oriented and NC-oriented
categories, and reach 2026. PLCI is the newest point on that line, not a load-bearing wall.

Parallel actions (zero cost, done immediately):
1. Write to PLCI's corresponding author for the code. That group (XLearning, Sichuan
   University, Xi Peng) has publicly released SURE / CAMERA / DIVIDE / CANDY / CorreGen, so
   the chance of a reply is good.
2. If the code arrives **before 10/05 (the end of Stage B)**, add it as a ninth method in
   the main tables; if later, cite it in the discussion only.
3. **Do not reimplement PLCI ourselves.** A publication-grade comparison must not use a
   reimplementation or a simplified version, and there is no time for one either.

**Update, 2026-11-25.** PLCI was published as a NeurIPS 2026 poster, and its repository
(https://github.com/XLearning-SCU/2026-NeurIPS-PLCI) was created on 2026-10-08. That is after
the date in item 2 and after the main grid was run (2026-09-09 to 11), but before the
diagnostic blocks were run (2026-11-20 to 22). PLCI was not evaluated; the paper cites it and
gives these dates.

**Update, 2026-11-26.** PLCI was then run on the diagnostic cells of Scene15 and Reuters at
all three settings and of LandUse21 at the main setting (240 runs, 2026-11-25 and 26), after the results of the other
methods were known. It passed its reproduction gate on all three datasets (largest
difference 1.8 points, Scene15) and is reported separately: it enters no average over
methods. The adapter is `harness/family_plci.py`; the records, gate logs and reports are
in `raw-results/plci/`, whose README gives the adapter's choices and the commands.
Correction, same day: LandUse21 was run at the main setting only (PLCI has 7 dataset-setting
combinations, not 9), and the first adapter scored rows against the instance in the first
view instead of the anchor instance used for every other method. The records were re-scored
from the saved predictions (`analysis/rescore_anchor.py`); on Scene15 the near-minus-random
difference then has intervals that include zero, so the paper no longer reports a reversal.
The PLCI adapter had copied this mapping from the CANDY and CorreGen adapters
(`harness/family_divide.py`), so their records in the block without missing views were
re-scored the same way, relative to each repository's slot 0 (CorreGen takes Scene15 in the
view order (1, 0)); 13 CANDY and 15 CorreGen records changed. On Scene15 their range over the
five mismatch cells grows from 0.65 to 5.67 points (CANDY) and from 3.02 to 12.67 (CorreGen),
against 13.86 for GCFAgg, which was scored by the anchor all along; under uniform shuffling
CorreGen now falls below the single-view line, as GCFAgg does. A first re-scoring pass had
used canonical view 0 for CorreGen on Scene15 too and was replaced. Both adapters now score
by the anchor.

## 4. Items to verify

- SURE's venue: the repository says TPAMI 2022 while PLCI's table says TPAMI'23 (the
  difference between online publication and the issue). Settle on the IEEE page before
  citing.
- PLCI's setup section states six datasets (Scene15 / LandUse21 / Reuters / CCV20 /
  HandWritten / SUN RGB-D) while its Table 1 extracts as five. The PDF is authoritative,
  and this directly determines how many datasets our main tables need.
- The repositories' licences have not been checked one by one.
- Starred variants: `SURE*` and `CAMERA*` in PLCI's table mean "trained on the completely
  clean corresponding instances only", as a strong baseline. That setting is worth carrying
  over into our tables -- it gives an upper-bound reference under mechanism degradation.

## 4b. Dataset verification (2026-09-08)

The datasets are distributed with the repositories and need no separate download:

| Repository | Data shipped |
|---|---|
| SURE | `datasets/Scene15.mat`, `Reuters_dim10.mat` |
| CorreGen | `dataset/Scene_15.mat`, `LandUse_21.mat` |
| CAMERA | `data/Scene-15.mat`, `LandUse-21.mat`, `cub_googlenet_doc2vec_c10.mat` |
| FreeCSL | `FreeCSL_dataset/`: Caltech-5V, NoisyMNIST, YouTubeFace10_4Views |
| GCFAgg | `data/Hdigit.mat` |
| ROLL / DIVIDE / CANDY | **none**; must be obtained separately (ROLL uses SURE's data format and can point straight at SURE's `datasets/`) |

**A key verification: three repositories' Scene15 is the same file.**

```
4bae3213a27856a6a1e3c3eb830e047d  SURE/datasets/Scene15.mat
4bae3213a27856a6a1e3c3eb830e047d  CorreGen/dataset/Scene_15.mat
4bae3213a27856a6a1e3c3eb830e047d  CAMERA/data/Scene-15.mat
```

The MD5s match exactly and only the file names differ (`Scene15` / `Scene_15` /
`Scene-15`). This rules out the hardest comparability trap of all, "a dataset of the same
name that is actually preprocessed differently". Structure: `X` is a 1x3 cell (**three
views**) and `Y` is a 4485x1 label vector over 15 classes.

**But note**: SURE's and ROLL's `data_loader.py` consume `view0` and `view1` only -- Scene15
has three views and they use two of them. The main grid on this dataset would be V=3 while
those two methods actually see V=2. Which two views they take has to be confirmed and stated
in the paper.

## 4c. Data provenance and view selection (measured 2026-09-08)

### DIVIDE's and CANDY's data need no download

Both READMEs point at Google Drive, but in practice their
`dataset_loader.py::load_mat` is just
`sio.loadmat(os.path.join(args.data_path, 'Scene_15.mat'))` -- **the same file name
CorreGen ships** (and CANDY's README says "This implementation is based on DIVIDE"). So
`data_path` need only point at a shared directory:

```
data/multiview/Scene_15.mat      -> baselines/CorreGen/dataset/Scene_15.mat
data/multiview/LandUse_21.mat    -> baselines/CorreGen/dataset/LandUse_21.mat
data/multiview/Reuters_dim10.mat -> baselines/SURE/datasets/Reuters_dim10.mat
```

The symlinks are created and loading was verified. The only datasets still requiring a
download are Caltech101 (`2view-caltech101-8677sample.mat`), AWA, umpc_food101 and
XMediaNet -- none of which is in the main grid.

Data specifications: Scene15 = 4485 samples / 3 views (20, 59, 40 dims) / 15 classes;
LandUse21 = 2100 samples / 3 views (20, 59, 40 dims) / 21 classes; Reuters_dim10 comes
split into x_train/x_test.

### View selection disagrees between methods -- the second break in cross-method comparability

From the same Scene15 file, the methods take different view subsets in a different
**order** (read from each repository's source):

| Method | Scene15 selection | Views in effect | LandUse21 selection |
|---|---|---|---|
| SURE / ROLL | `X[0][0:2]` | v0 (20), v1 (59) | -- |
| DIVIDE / CANDY | `X[0]`, `X[1]` | v0 (20), v1 (59) | `X[0,1]`, `X[0,2]` -> v1, v2 |
| CorreGen | `X[1]`, `X[0]` | **v1, v0 (reversed)** | `X[0,1]`, `X[0,2]` -> v1, v2 |
| CAMERA | `X[0][1]`, `X[0][0]` | **v1, v0 (reversed)** | `X[0,0]`, `X[0,1]`, `X[0,2]` -> v1, v2 |

Three consequences:

1. **Every method is a two-view method on these benchmarks**; Scene15's v2 (40 dims) is
   never used by any method. (Corrected 2026-09-11: this entry previously recorded CAMERA on
   LandUse21 as an exception reading three views. It is not one. `datasets.py:31-40` loads
   `X[0,0]`, `X[0,1]` and `X[0,2]` into `train_x` and then keeps only two of them,
   `for view in [1, 2]`. There is no exception.) The
   main grid must therefore be designed for **V=2**, not V=3. At V=2 the missing-rate
   ceiling is `(V-1)/V = 0.5`, and with the co-observation constraint it is still
   r <= 0.414, consistent with the r=0.4 already chosen.
2. **An inconsistent view order breaks the semantics of the anchor view outright**: our
   anchor is a view index, and CorreGen's and CAMERA's view0 is somebody else's view1. The
   harness must **normalise the view set and order** and force every adapter to use it; no
   adapter may fall back to a repository's internal view selection.
3. This is the second piece of evidence for Section 5's "comparability is already broken at
   the data layer", and it occurs even earlier than the degradation generation does --
   **before any degradation is injected**, the methods are not reading the same input. Worth
   putting in the paper.

### 4c-2. Could any method run at V >= 3? (audited 2026-09-11)

Section 4c established that every method *reads* two views on these benchmarks. That is a
property of each data loader, which our adapters replace, so on its own it does not settle
whether a method could take three. This audit reads the **models** instead, because that is
what decides it. It matters because M3, the block-structured missing mechanism, is
undefined at V=2 (the invariants pin `R_miss` at `-r/(1-r)` and leave the pattern entropy
three reachable states), so M3 needs a method that accepts V >= 3.

| Method | View-generic model? | Evidence read from source |
| --- | --- | --- |
| SURE | no | `models.py`: every encoder class is `def forward(self, x0, x1)` over `encoder0` / `encoder1`, seven of them |
| ROLL | no | the same `models.py`, inherited from SURE; the same seven `forward(x0, x1)` |
| CAMERA | no | `net.py:74` and `:165` `def encoder(self, x1, x2)` |
| DIVIDE | **no, despite appearances** | encoders are `nn.ModuleList(... for i in range(n_views))`, but the objective is hardcoded to views 0 and 1: `model.py:34-35` `l_inter = (cl(p[0], z_t[1], mp[1]) + cl(p[1], z_t[0], mp[0])) / 2`, `l_intra` likewise |
| CANDY | no, same shape | `model.py:83-84`, the same two lines (family B lineage) |
| CorreGen | **yes** | `model.py:51-54` `for i in range(1, self.n_views)`, and the loss is a double loop `for i ... for j in range(self.n_views)` |
| GCFAgg | **yes** | `network.py:40,58,69` `for v in range(view)`; `Common_view` is `Linear(low_feature_dim*view, high_feature_dim)` and the transformer runs on the concatenated width |
| FreeCSL | **yes** | `network.py:359` `pairs_views = [(m, n) for m in range(view_num) for n in range(m, view_num) if m != n]`, every pair contrasted |

DIVIDE is the trap. It runs at V=3 without error, but the third encoder receives no
gradient (the loss never touches index 2) while `engine_train.evaluate` concatenates all
`n_views` feature blocks before k-means. That is a broken configuration, not DIVIDE as
published, and must not be reported as a V=3 result.

**Consequence for M3.** The M axis needs a method that handles missing views natively. The
four that do -- SURE, ROLL, CAMERA, DIVIDE -- are all two-view models. The two
view-generic ones already integrated, CorreGen and GCFAgg, have no missing-view mechanism
(verified: CANDY's `missing_rate` occurs twice in the whole repository, at
`main_train.py:82` as an argparse default and at `:285` inside an output-directory string;
CorreGen's `m_ratio` is a mismatch rate as recorded in Section 2; GCFAgg's only `mask` is
`loss.py:13` `mask_correlated_samples`, the negative-sample mask of the contrastive loss).
So **M3 cannot be exercised on any published method in the current baseline set**, and the
reason is the model, not the loader.

**FreeCSL is the one route that exists.** It is view-generic *and* handles missing natively
(`miss_vecs` flows through `train_Recon` / `train_Constr` / `train_Graph`), and the
injection point is a single function, `dataloader.get_mask(view_num, alldata_len,
missing_rate)`, the same interception shape as the three existing adapters. Its
`config.yaml` carries published hyperparameters for Caltech-5V (5 views),
YouTubeFace10_4Views (4 views), ALOI-100, NUS-WIDE-OBJECT-10, NoisyMNIST and Yale, and the
repository ships those `.mat` files. The exclusion recorded in Section 3 therefore needs
restating: FreeCSL has no published hyperparameters **for the datasets we chose**, not none
at all. Taking one of its own datasets instead would give the anchor. Costs, recorded so
the decision is made with them in view: `FreeCSL_dataset/*.mat` are Git LFS pointers of 133
bytes and the data is not downloaded (Caltech-5V is 21 MB); none of the three conda
environments has `h5py`, which its loader needs for v7.3 `.mat`; it is a fourth adapter,
outside all three existing families; and a new dataset has to pass the reproduction gate
before its numbers mean anything.

**What needs no new code at all.** `degradation.py` is already V-generic throughout
(`v_num = len(views)`, `_block_mask(n, v_num, m, spec, rng)` with its total-count and
per-view repair loops, `anchor = seed % V`), and so are the three reference lines in
`harness/simple.py` (`enumerate(views)` then `hstack`). The co-observation bound is
V-invariant as well: the constraint `(1 - 2r) >= q(1 - r)^2` involves one *pair* of views,
and V enters only as the `(V-1)/V` ceiling of the bisection, so `r <= 0.414` and the chosen
`r = 0.4` hold at any V. A V=3 M-axis run on S1--S3 alone -- Scene15 and LandUse21 both
ship a third view, 40-dimensional, that no method has ever used -- therefore requires no
adapter, no new dataset, no new environment and no new dependency. It would show whether
`E_pat` and `R_miss` separate M3 from M0 once they are no longer pinned, without claiming
anything about a published method.

### A scipy version trap

DIVIDE and CAMERA use `sparse.csr_matrix(...).A`, an attribute **removed in scipy >= 1.14**,
which raises `AttributeError` outright on the LandUse21 branch. CorreGen already uses
`.toarray()`.

Handling: pin `mvl-mid` to the original combination CANDY's README declares (`numpy<2` /
`scipy==1.12.0` / `scikit-learn==1.3.0`). This is **returning to the environment the paper
declares**, which is more faithful than editing the code and is not a modification of
research code.

## 4d. ROLL's two obstacles and how they were solved (2026-09-08)

**Obstacle 1: a hard-coded path.** Line 19 of `data_loader.py` is the author's local path
`/home/sunyuan/MVC/datasets/`. It is changed to read the `ROLL_DATA_DIR` environment
variable (falling back to `./datasets`), with the `import os` the original file is missing.
The patch is registered in `setup/patches/` and is a pure path patch.

**Obstacle 2: the pre-generated NC data files are missing.** The recipe was read out of the
source, not guessed:

- `test_roll.py` defaults to `--aligned-prop 1`, meaning it **injects no NC at run time**;
  the NC is already baked into the data file.
  (`run.py` imports `models_ori` and is the baseline inherited from SURE, not ROLL proper.)
- Inside `load_data`, `new_b = 1 - aligned_prop` goes to `TT_split`, and whatever falls on
  the test side has its view1 shuffled by `random.sample` -- that is the NC. Hence
  **NC ratio = 1 - aligned_prop**.
- The on-disk format comes from the commented-out saving code around line 219 of
  `data_loader.py`: `{'X1': all_data[0].T, 'X2': all_data[1].T, 'Y': all_label}`

`setup/prepare_roll_data.py` accordingly calls ROLL's **own** `load_data` to generate the NC
files and does not reimplement its noise injection. It also converts the canonical Scene15
into the X1/X2/Y format ROLL expects (ROLL and SURE read Scene15 differently: SURE reads the
`X` cell, ROLL reads `X1`/`X2`).

**Resolved** (2026-09-10): the first entry of `test_roll.py`'s `data_name` list is
`Scene15_NC_0.2`, so `--data 0` reproduces the paper's **Ratio=20%** row rather than the 50%
row at 45.00. `published.yaml` now carries `Scene15_NC0.2: acc 45.65` and the reproduction
gate compares against that row (measured 44.6, a difference of 1.0, pass). This is one of the
two reference values corrected in the gate -- without the correction, the gate would have
compared against the wrong row and still reported "pass".

## 4e. Each method's own feature preprocessing is silently dropped when load_data is bypassed (2026-09-10)

`datasets.yaml` states from the outset that "differing preprocessing is each method's own
choice and is preserved". But families A, A' and C adapt by **replacing `load_data`
wholesale**, which swaps out the repository's loading *and* its normalisation -- the result
is that the preprocessing is dropped, not preserved. Family B calls the repository's own
`load_mat` and then applies perm, and is unaffected.

What each repository actually does (all read from the source, never inferred from a function
name):

| Method | Scene15 / LandUse21 | Reuters | Where it is implemented |
| --- | --- | --- | --- |
| SURE | none | column-wise min-max | `utils.normalize`, **not** sklearn's row-wise L2 |
| ROLL | none | column-wise min-max | the same utils as SURE |
| CAMERA | per-dimension z-score (`normalize='dim'`) | global z-score (`normalize='sample'`) | `datasets.py:202`; the `sample` branch uses `torch.mean(x)` with no dim, that is one scalar over the whole matrix -- **the name does not match the implementation, and the implementation is what counts** |
| DIVIDE / CANDY / CorreGen | `args.data_norm` defaults to `standard` = `skp.scale` (column-wise z-score) | as left | `dataset_loader.py:45` |

Handling: each of the three adapters calls **the repository's own** normalisation function to
restore it (`_repo_preprocess`) rather than reimplementing it, which would drift.

The order is unambiguous: all three conventions depend only on the set of values in each
column (min-max, column z-score) or on the whole set of elements (global z-score), so all
commute with the row permutation `materialize` applies; and `materialize` **does not zero
anything** (each repository applies the mask itself), so there is no question of imputed
zeros entering the statistics.

Scope and measurement: only CAMERA is affected among the completed results (SURE and ROLL do
not normalise Scene15 anyway). Comparing A and B at the same cell and seed (CAMERA is
deterministic once the data is fixed), Scene15/G0_M0_N0/seed0:

| | ACC | NMI | ARI |
| --- | --- | --- | --- |
| normalisation dropped | 0.3489 | 0.3051 | 0.1652 |
| normalisation restored | 0.3505 | 0.3338 | 0.1824 |

ACC differs by only 0.16 points (far below the roughly 2.5-point spread between seeds), while
NMI and ARI differ by 2.9 and 1.7 points. CAMERA's Scene15 and LandUse21 cells, 54 in total,
were re-run on that basis (`runs/grid_camera_v2.jsonl`); the old results were moved to
`runs/superseded/` and take no part in the tables.

**A rule for any method integrated later**: an adapter that replaces a repository's data
entry point must first establish what preprocessing that repository applies to the target
dataset and call it back explicitly; and if it genuinely applies none, the Integration entry
must say "confirmed: no preprocessing" rather than being left blank.

### End-to-end verification of the data pipeline (2026-09-10)

A conclusion only holds if what went in really is that data, so every dataset was compared bit
for bit against the repository's own loading path. For Reuters (the dataset carrying the
strongest conclusion):

```
Reading the .mat the way SURE's own data_loader.load_data does, against our canonical
npz plus the adapter's preprocessing
view 0: (18758, 10) vs (18758, 10), max absolute difference 0.000e+00
view 1: (18758, 10) vs (18758, 10), max absolute difference 0.000e+00
labels identical: True
```

The degradation artefacts are reproducible too: regenerating seed 0 from the default operator
parameters gives files bit-identical to the stored ones (9 of 9 cells on Scene15 and 9 of 9 on
Reuters, comparing mask / perm / mismatched / anchor). Together these show that "SURE falls
below the simple baselines on Reuters" is not an artefact of the pipeline.

## 4i. One of our parameters had quietly switched off CAMERA's realignment mechanism (2026-09-10)

`model_clustering.py:235`:

```python
if args.aligned_prop == 1.0:
    fusion_out.extend(torch.cat([z1_eval, z2_eval], dim=1).cpu().numpy())
    continue                      # the entire "MA-based Alignment" block is skipped
```

What is skipped is the core of how CAMERA handles mismatch: compute each view's community
assignment (`max_img_index` / `max_txt_index`), take
`atom_realign = (max_img_index != max_txt_index) & both_existing_idx`, and re-pair those
instances.

Our adapter had always passed `--aligned_prop 1.0`, intending only "the data is already
degraded by the protocol, do not degrade it again" (by analogy with `--complete_prop 1.0`),
and switched the whole mechanism off as a side effect. What is more, **every one of our cells
contains mismatch** (q=0.5), so declaring aligned_prop=1.0 contradicted the data in the first
place.

The flag has only two effects on the clustering path: the switch at line 235, and the `!= 0`
at line 76 (choosing `get_index` versus `get_index_completely`). The data comes entirely from
the `load_data` we replace, so it **carries no information about quantity** -- any value in
(0,1) is equivalent. It was changed to 0.5 purely as the "enable realignment" switch, not as a
way of telling CAMERA the mismatch ratio.

**CAMERA gets worse once it is enabled** (Scene15/G0_M0_N0/seed0; CAMERA is deterministic):

| | ACC | NMI | ARI |
| --- | --- | --- | --- |
| realignment off (all earlier results) | 0.3505 | 0.3338 | 0.1824 |
| realignment on (the correct configuration) | 0.3253 | 0.3018 | 0.1567 |

That is a result, not a fault: its realignment was tuned under its own protocol, where it
**knows** which part is unaligned (the instances after `pair_sample`). Under uniform random
mismatch with no indication of which pairs are bad, the mechanism is counterproductive.
Following the agreed information-parity handling we do not give it that prior
(`pair_sample = n`), but we **must let its own detector run** -- withholding the ground truth
and preventing the mechanism from working are two different things.

**Parity check**: SURE's and ROLL's reconstruction is controlled by `settings != 1` (we pass
settings=2) and has been on throughout; had CAMERA alone been off, the comparison would not be
fair. This was checked one by one.

CAMERA's entire main block was re-run on that basis (`runs/grid_camera_v3.jsonl`).

### A full sweep: does any parameter we set double as a mechanism switch?

This class of error raises nothing and merely produces a plausible-looking number, so every
repository was checked rather than sampled:

| Method | Parameter we set | Does it do anything beyond constructing the data? |
| --- | --- | --- |
| SURE | `--settings 2` | **yes, and it is what we want**: in `sure_inference.py`, `setting != 0` enables missing imputation and `setting != 1` enables realignment; 2 enables both |
| SURE | `--aligned-prop 1.0` `--complete-prop 1.0` | no; both flow only into the `loader` we replace |
| ROLL | as SURE | as SURE (they share sure_inference); settings=2 enables both mechanisms |
| CAMERA | `--aligned_prop` | **yes**: the `== 1.0` at `model_clustering.py:235` skips the whole realignment block -- the problem in this section, now changed to 0.5 |
| CAMERA | `--complete_prop 1.0` | no; flows only into the `load_data` we replace |
| DIVIDE / CANDY / CorreGen | `missing_rate` `m_ratio` `c_ratio` `fp_ratio` set to 0 | no: outside `dataset_loader.py` they appear **only in the construction of an output directory name**. Inside it they are not what their names say -- see Section 2 on CorreGen's `m_ratio` (a mismatch rate) and `c_ratio` (feature corruption) |
| GCFAgg | -- | this repository has no missing or mismatch parameter at all |

CAMERA is the only case where one parameter is both a data-construction parameter and a
mechanism switch.
**The rule**: for every method integrated from now on, ask of each degradation-related
parameter "besides constructing data, what else does it control?" and write the answer into
the Integration entry; when the answer is "nothing", say that it was checked.

## 4f. The methods differ in reproducibility, so their error bars mean different things (2026-09-10)

Re-running the same cell with the same configuration changes SURE's ACC by **2.5 points**
(0.3291 vs 0.3040). The cause is at `SURE/run.py:177-182`:

```python
seed = 0
# random.seed(seed) #  Uncomment this line if you want to keep the same PVP/PSP data construction
np.random.seed(seed)
torch.manual_seed(seed); torch.cuda.manual_seed(seed)
```

numpy and torch are both fixed; only Python's `random` is **deliberately commented out**, with
a note explaining why. And the negative-pair construction in `data_loader.get_pairs` uses
exactly Python's `random` -- so the **set of training pairs** differs every run. This is not a
bug; it is the authors' default.

Per method:

| Method | Reproducible | Evidence | Source of randomness |
| --- | --- | --- | --- |
| SURE | **no** (+/-2.5 points) | same configuration re-run: 0.3291 / 0.3040 / 0.3331 | `random` unseeded, so the negative pairs differ every time |
| ROLL | **no** (up to 4.1 points) | `grid_roll` vs `grid_roll_v2`: **not one** of 27 cells is bit-identical; and **even with all three seeds fixed**, two identical runs differ by 1.9 points (0.4816 vs 0.4624, a controlled experiment) | one layer is `test_roll.py:312-318`, which sets np and torch but **not Python's `random`** (it shares `get_pairs` with SURE); but the layer remaining after that is not an RNG at all -- `torch.use_deterministic_algorithms` is unset, and non-deterministic GPU reductions (atomic adds) are enough to grow to 2 points over 150 epochs |
| CAMERA | yes | `ab_camera_norm` vs `grid_camera_v2`: all three metrics identical to 12 decimal places at the same cell | the seeds are reset to config seed=1 inside each test_time loop |
| DIVIDE / CANDY / CorreGen | yes | re-runs are bit-identical (hence `external_repeats=false`) | `args.seed` increments per initial |
| GCFAgg | yes | -- | `train.py:82 setup_seed(seed)`, with seed supplied by the dataset branch (see the note in family_standalone) |

NOTE: an earlier version of this table recorded ROLL as reproducible on the grounds that it
sets `np.random.seed` and `torch.manual_seed` -- **that was inferred from the code rather than
measured**. Comparing 27 cells in practice, not one matched. "Is it reproducible" is always
settled by measurement.

**Effect on the error bars**: **two** of the four main-block methods (SURE and ROLL) vary by
2.5-4 points between runs, the same order as the effects we report (-2.4 to -7.7 points on the
M axis). At 3 seeds the standard error of the mean is about 1.4 points, so **a rank inversion
between methods less than about 3 points apart is unreliable**, and T3's tau must be read
together with that fact. docs/plan.md Section 5 pre-registers 5 seeds, and 3 is the reduction
lever it names ("non-corner cells in stage B from 5 seeds to 3").

We report the standard deviation across protocol seeds. For a method like SURE that sets no
seed, each protocol seed is also a fresh run of the method, so that standard deviation
**includes both** the protocol's randomness and the method's own run-to-run instability --
which is honest and is not deducted. But it means something different again from CAMERA's
self-reported +/-std (which measures the data split) and DIVIDE's (which measures model
initialisation); the three are not comparable and the paper must label each.

**An engineering conclusion that follows**: "skip the intermediate evaluations we do not use"
(see `skip_middle_eval` in family_sure) only holds once the evaluation is transparent to the
RNG -- sklearn's KMeans with `random_state=None` draws from numpy's global stream, and numpy
**is** seeded here, so one fewer k-means call changes the random numbers training subsequently
sees. The adapter therefore saves and restores the `np.random` state around the real Clustering
call. With that layer added, skipping is provably neutral: Clustering's only side effect is
cancelled, and the only unseeded generator, Python's `random`, is consumed once while loading
the data, before the first evaluation.

**The skip must also cover `both_infer`** -- skipping only k-means saves little. Of the 40
seconds an epoch costs on a Reuters cell, training accounts for 5 and the other 25 are inside
`sure_inference.both_infer`: a **per-sample Python loop** (`for i in range(test_num)`, doing a
few small GPU index operations each time) over all 18758 samples every epoch. Its output feeds
only the Clustering call that immediately follows, and if that is skipped this is equally pure
waste.

**This is where a pitfall appeared that only measurement could find.** After skipping
`both_infer` the metrics changed (ACC 0.2911 -> 0.2808), even though it contains no random
number at all and an eval-mode forward pass was measured to consume no RNG and to update no
batch-norm statistics. Adding a per-epoch state fingerprint (a parameter md5 plus the three RNG
states) located the divergence at **torch's CPU RNG at epoch 1**, with cuda and numpy still in
agreement; and the CPU state with the skip on at epoch 3 was exactly the state with it off at
epoch 2 -- the classic signature of one missing random draw shifting everything by one.

The source is not in the method's code but in PyTorch itself: `DataLoader.__iter__` performs
one `torch.empty((), dtype=int64).random_()` to generate `_base_seed` when the iterator is
constructed, **even with shuffle=False**. `both_infer` iterates all_loader once per epoch and
so consumes one CPU random number per epoch; skipping it draws one fewer, and the random stream
training subsequently sees (dropout and so on) shifts as a whole.

The fix is to construct the iterator with `iter(loader)` in the skip branch without traversing
any data -- the draw then happens exactly as torch implements it, without relying on our guess
about how many draws occur, and it will not break on a torch upgrade.

**Final verification** (`MVL_FORCE_SEED=7`, Scene15/G0_M0_N0/seed0, with separate workdirs on
the two sides so the predictions cannot overwrite each other):

```
OFF acc=0.291059085842 nmi=0.284223586665 ari=0.139952121728   637.4s
ON  acc=0.291059085842 nmi=0.284223586665 ari=0.139952121728   162.0s
metrics bit-identical: True   predictions (5, 4485) bit-identical: True   3.93x faster
```

All three metrics agree to 12 decimal places and the 5x4485 prediction matrix is identical.

**The lesson**: on the first comparison both sides wrote to the same `pred_path`, so the later
run overwrote the earlier one and "the predictions are identical" was a vacuous truth -- a
wrong conclusion was very nearly drawn from it. Whenever two runs' outputs are compared, the
output paths must be separated first.

## 4g. An array captured from inside a repository must be copied (2026-09-10)

The alignment check failed while smoke-testing GCFAgg: the ground truth we captured had unique
values `0..14`, while the dataset's labels are `1..15`. Yet printing the same array
**before** the call showed `1..15`.

The cause is in `GCFAgg/metric.py :: purity`:

```python
for k in range(labels.shape[0]):
    y_true[y_true == labels[k]] = ordered_labels[k]     # relabels in place
```

It rewrites **the caller's array** in place. Our capture used `np.asarray(label)`, and
`np.asarray` **does not copy** an input that is already an ndarray, so it was the very same
memory. By the time `evaluate()` returned, the ground truth we had "captured" had been changed
to start at 0 and the check failed out of nowhere.

Handling: every capture in every adapter now uses `np.array(x, copy=True)`, and the
`spec.labels` handed to repository code is a copy as well. The latter matters more -- if some
repository relabels in place, what is corrupted is `spec.labels` itself, and that is **the
evaluation reference for the entire cell**. (Nothing went wrong this time only by luck:
clustering metrics do Hungarian matching and are invariant to a bijective relabelling; the next
in-place operation need not be a bijection.)

**The rule**: every numpy array crossing the adapter boundary -- going out or coming back --
must be a copy.

## 4h. Where T4's reliability signal comes from (2026-09-10)

T4 needs **the method's own** per-instance reliability, not a criterion we add -- otherwise
what is measured is how good our criterion is, not whether the method's reliability signal
collapses. Confirmed source by source:

| Method | Signal | Where | Type |
| --- | --- | --- | --- |
| SURE | the **rank** of the given pairing within its row of `C = euclidean_dist(h0, h1)` | `sure_inference.both_infer`: it replaces instance i's partner with `argsort(C[i, :])[0]`, so the rank is how much it trusts the given pairing | continuous |
| ROLL | as above | ROLL's `both_infer` is SURE's, so the two compare directly | continuous |
| CAMERA | `atom_realign` = the two views disagree on this instance's community | `model_clustering.py:245`, immediately followed by the re-pairing it drives | binary |
| DIVIDE | **none** | `kernel_affinity` is an affinity matrix **within** a view, not a cross-view reliability; the model's forward pass produces no per-instance weight either | -- |
| GCFAgg | not extracted | the structure-guided similarity S is an instance-to-instance matrix, and deriving a per-instance reliability from it would require a definition of our own; abandoned | -- |

Having both kinds of signal (neighbour rank versus label consistency) is deliberate: with only
one kind, "AUC_rel collapses" could be a property of that kind of signal rather than a
consequence of the mechanism.

Three implementation requirements, all learned the hard way:

1. **Defined only on instances observed in both views**, with everything else NaN.
   `materialize` does not zero anything (each repository applies the mask itself), so a
   "missing" instance still carries its real features in the array and, if not excluded, is
   scored as "matched very well". Measured: without the exclusion SURE's overall AUC_rel is
   **0.29** (an apparently strong inversion, and a very tempting false conclusion); on the
   co-observed set it is **0.60**. Mismatches are only ever injected into the co-observed set,
   so the restriction discards no positives.
2. **The diagnostic must be transparent to the RNG.** Iterating a DataLoader an extra time
   consumes one CPU random number, so the whole block is wrapped in `get_rng_state` /
   `set_rng_state` (the same pitfall as Section 4f).
3. **Nothing may be enabled until an on/off comparison is bit-identical.** The comparison has
   to hold the method's own randomness down with `MVL_FORCE_SEED` first -- ROLL's first
   comparison failed only because `force_seed_from_env()` had not been added to it, so the two
   sides' Python `random` differed for reasons unrelated to the diagnostic.

   NOTE: **ROLL cannot be verified this way.** Even with the seed added it is not bit-identical,
   and a control experiment (the diagnostic off on both sides) is not identical either --
   showing the residual non-determinism comes from the GPU rather than from our change. ROLL's
   diagnostic therefore rests on a **transfer argument**: it uses the same
   `_reliability_from_model` as SURE (read-only, with the RNG state saved and restored around
   it), and the SURE side was verified bit-identical. That is indirect evidence rather than
   direct verification, and the paper must say so.

CorreGen and CANDY run the no-missing block only; what T4 should take for them is a separate
question.

## 5. A key design consequence: the degradation must be generated once, outside every codebase

Family B's code ships `--m_ratio` / `--c_ratio`, family A has its own PSP/PVP construction, and
family C's members each have their own. **If every codebase generated its own degradation, the
eight methods would not be receiving the same corrupted data at all**, and the main tables'
cross-method comparison would be void immediately.

Hence the first principle of adaptation: generate (mask, perm) once with `degradation.py`
**outside every codebase**, write it to `.npz`, and let each adapter only read and apply it,
never calling a repository's internal random degradation. `setup/export_degradation.py` is the
script that produces those artefacts.

This is incidentally another argument for the paper: current practice lets each codebase
generate its own degradation, so comparability is already broken at the data layer.

## 4k. CUB as a fourth main-block dataset: accession attempt (2026-09-12)

**Why CUB.** The official-configuration survey (Section 4c-2 and the datasets.yaml
notes) found no dataset that all four missing-capable methods support. CUB is the only
one with two -- ROLL (`CUB-V2`, `--data 4`, SUREfccub 1024/300, lr 1e-4) and CAMERA
(`cub_googlenet`, dataset id 5, configure.py in_dims [1024, 300]) -- and the data is
already on disk (`CAMERA/data/cub_googlenet_doc2vec_c10.mat`, 600 x 1024 GoogLeNet,
600 x 300 doc2vec, 10 classes of 60). Both papers report it: ROLL CVPR 2025 Table 1
(Ratio 0/20/50/80%: 82.90 / 81.03 / 77.63 / 78.40 ACC) and CAMERA TPAMI 2026 Table 1
(Missing / Unaligned / Complete: 74.1 / 75.7 / 81.4). Both describe the same
construction: first ten CUB categories, GoogLeNet and doc2vec features.

**What was built.** `data/datasets.yaml` CUB entry (label key `gt`, labels 1..10);
`prepare_datasets.py` honours `label_key`; `link_repo_data.sh` exposes the CAMERA file
in the shared directory; CAMERA adapter `view_orders["CUB"] = (0, 1)`,
`dataset_idx["CUB"] = 5`; ROLL adapter `dataset_idx["CUB"] = 4` (no normalisation,
confirmed from the CUB-V2 branches of its data_loader); `prepare_roll_data.py` takes
`--name`, and `CUB-V2.mat` / `CUB-V2_NC_0.2.mat` / `CUB-V2_NC_0.5.mat` were generated
with ROLL's own load_data; `p0_runs.yaml` rows `CAMERA: CUB {idx: 5}` and
`ROLL: CUB_NC0.2 {idx: 4}`; `published.yaml` rows with the paper values. Degradation
artefacts were exported (`artifacts/CUB`, 9 cells x 5 seeds, all invariants passing;
co-observed set 120 per seed, 60 mismatches injected; I_miss 0.488 at M0, 0.612 / 0.567
at M1 / M2; H_conf 0.548 < 0.625 < 0.728 < 0.747 for k = 1 / 5 / 25 / uniform).

**Reproduction gate, run twice** (`runs/p0_cub.jsonl`, `runs/p0_cub_r2.jsonl`; logs
under `runs/p0_logs*/`):

| Method | Setting | Paper ACC | Pass 1 (standard: CAMERA test_time 3, ROLL internal 5) | Pass 2 (CAMERA test_time 10, ROLL a second run) | Verdict at tolerance 2 |
| --- | --- | --- | --- | --- | --- |
| CAMERA | Missing, complete_prop 0.5 | 74.1 / 68.1 / 56.3 | 71.28 (std 3.61) / 68.11 / 56.24 -- **fail by 2.8** | 72.92 (std 2.67) / 67.79 / 56.01 -- pass by 1.2 | depends on the repeat count |
| ROLL | NC 0.2 | 81.03 / 76.81 / 68.11 | 77.67 / 76.03 / 66.52 -- **fail by 3.4** | 77.57 / 76.58 / 67.22 -- **fail by 3.5** | fail, and stable across runs |

Reading these honestly:

- CAMERA's ten single-run ACC values were 66.3, 74.8, 72.7, 75.8, 73.2, 75.8, 72.7,
  72.5, 70.8, 74.5. The first three are what pass 1 averaged; the 66.3 is the outlier
  that produced the fail. NMI and ARI agree with the paper to 0.1 in both passes. At
  n = 600 the run-to-run standard deviation of a single k-means evaluation (2.7 to 3.6
  points) exceeds the gate tolerance, so a three-repeat mean has a standard error of
  about 2 points and the gate cannot discriminate at that repeat count. Whether to
  grade CAMERA on ten repeats is a **decision to be made explicitly and disclosed**,
  not something this file decides: the ten-repeat figure happens to be the favourable
  one, and the project has a recorded history (plan.md Section 8.3b) of favourable
  post-hoc adjustments.
- ROLL's shortfall is not variance: two independent runs of its five-repeat internal
  loop agree to 0.1 point and both sit 3.4 to 3.5 below the paper. The likely cause is
  the data file. The paper does not describe any CUB preprocessing, and the
  repository ships no CUB file; the `CUB-V2_NC_0.2.mat` used here was generated from
  the CAMERA-shipped features (GoogLeNet values 0 to 15, doc2vec -0.5 to 0.5, no
  normalisation) through ROLL's own load_data. If the authors' `CUB-V2.mat` carries
  differently scaled features, the gap would follow. This cannot be resolved without
  the authors' file. Under the paper's rule (first-party value reproduced within two
  points) ROLL is **not admissible on CUB** as things stand.

**Consequence.** With ROLL out, CUB would enter the main block carrying CAMERA alone --
the same shape as LandUse21, which the study already flags as thin. Adding a second
single-method dataset does not address the scale concern it was meant to address, and
the CAMERA admission itself rests on a repeat-count choice that has to be declared.
No grid runs were started on CUB pending that decision. Everything above is
reproducible from the commands in Section 4k of this file and the two jsonl files.

**Decision (2026-09-12): CUB is not admitted.** ROLL fails the gate reproducibly and
CAMERA's admission would rest on a repeat count chosen after seeing the result. The
CUB entries in `data/datasets.yaml`, the adapters, `p0_runs.yaml` and `published.yaml`
are kept so the attempt is reproducible, but `artifacts/CUB`, `data/canonical/CUB.npz`,
the ROLL CUB-V2 files and both gate result files were moved out of the result tree
(to `attempts/` on the run machine, mirrored under `raw-results/attempts/` in the
project archive) so that no table or macro generator globbing `artifacts/*` can pick
them up. After the move, the six main-block tables and all 131 macros regenerate
identically. Section 9 of the manuscript states the outcome in one sentence.

## 4l. FreeCSL on its own dataset: gate attempt (2026-09-24)

**Why FreeCSL.** Section 4c-2 established that FreeCSL is the only published method in
reach that is view-generic and handles missing views natively, so it is the only route
to measuring the block-structured mechanism M3 on a published method. It has no
published hyperparameters for our datasets, but its `config.yaml` has them for its own.
Caltech-5V was chosen: five views, 1400 instances, 7 classes, 21 MB.

**What was run.** Repository commit `191fbc6`, unmodified. A separate working directory
symlinks `network.py`, `dataloader.py`, `Nmetrics.py` and `config.yaml` from the
repository and holds `main_gate.py`, a copy of `main.py` that differs in one line (the
dataset name in the `dataset` dict). `Caltech-5V.mat` was fetched from the repository's
Git LFS store (the checkout holds a 133-byte pointer) and its sha256 matches the pointer
oid `6dc2773c...cae9b`. The run is the README command: the Caltech-5V entry of
`config.yaml`, seed 42, missing rates 0.1 / 0.3 / 0.5 / 0.7, and the "Final results"
line after training. Note that FreeCSL's missing rate is the fraction of instances with
at least one missing view (the last r*n instances each lose a random subset of views),
not the per-view rate r of this protocol.

**Environment.** A new environment with the versions the README declares: Python 3.10,
torch 2.1.0+cu121, numpy 1.26.2, scipy 1.13.1, scikit-learn 1.6.0, pandas 2.2.3, h5py
3.12.1, munkres 1.1.4, PyYAML 6.0.2, tqdm 4.67.1, plus openpyxl for the result
spreadsheet. torchvision, matplotlib and seaborn are declared but never imported and
were omitted. A first run in a clone of `mvl-mid` (torch 2.2.2, scikit-learn 1.3.0,
whose KMeans default `n_init` differs from 1.6.0) is kept as a record only.

**Result (ACC, %; reference: the paper's Table 2).**

| r   | paper | run A | run B | delta A / B   |
|-----|-------|-------|-------|---------------|
| 0.1 | 91.57 | 91.86 | 92.50 | +0.29 / +0.93 |
| 0.3 | 88.86 | 85.00 | 85.43 | -3.86 / -3.43 |
| 0.5 | 88.36 | 85.29 | 85.07 | -3.07 / -3.29 |
| 0.7 | 83.64 | 79.21 | 78.64 | -4.43 / -5.00 |

The paper's text gives 84.56 at r = 0.7 where its Table 2 gives 83.64; the table value
is used. Runs A and B are the same command on two GPUs and differ by up to 0.64 points,
so FreeCSL is not bit-reproducible despite its fixed seed and disabled cuDNN. The best
of the six per-epoch evaluations does not reach the paper value at r >= 0.3 either, so
the shortfall is not an epoch-selection effect.

**Decision (2026-09-24): FreeCSL is not admitted.** It passes the two-point tolerance
at r = 0.1 only and misses by 3.1 to 5.0 points at the other three rates, in two
independent runs under the declared environment -- the rule under which CUB was not
admitted (Section 4k). Admitting it on the one passing rate would select the anchor
after seeing the result. No MAD grid runs were started. The run logs, both environment
freezes, the one-line diff and the data checksum are kept under `attempts/freecsl/` on
the run machine and mirrored under `raw-results/attempts/freecsl/` in the project
archive. Section 8 of the manuscript states the outcome.
