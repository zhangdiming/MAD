# Mechanism-aware degradation protocol and baseline reproduction -- experimental design

- Drafted 2026-09-07 | **finalised 2026-09-10** (all experiments complete) | mode: design + results
- Basis: a close reading of PLCI (that literature note is an internal project document and
  is not part of the code package)
- **Result data sources**: `tables/main/` (6 tables, 765 runs) and `tables/nomissing/`
  (180 runs), produced by `analysis/make_tables.py` from `runs/*.jsonl`. Every number in
  this file can be regenerated with that command.
- **Every known defect in the adapter layer, and its correction, is in `baselines.md`
  Sections 4e-4i.** Two conclusions reached mid-project were later overturned; Section 7.1
  lists what was wrong with each rather than keeping only the conclusion.

> **Role in the code package.** This file is the protocol specification and the
> pre-registered criteria, written while the study was under way and finalised with the
> experiments. "See plan.md Section x" in the code comments points here. It records the
> design and the verdicts, not how to run anything; for that see the `README.md` at the
> root. The `tables/` and `runs/` it refers to are experimental artefacts and are not
> distributed with the code; see `DATA.md`.

---

## 0. Central claim and falsifiable hypotheses

**H (main):** the robustness conclusions of low-quality multi-view learning methods were
obtained under an assumption of **uniformly random degradation**; once the degradation
becomes mechanism-aware (class- or feature-dependent missingness, similarity-driven
mismatch) while **the marginal degradation rates stay identical**, the relative ranking of
methods no longer holds.

**H1 (protocol):** a family of degradation operators can be constructed that changes the
*structure* of the degradation under **exactly the same marginal rates** as the current
protocol, and a measurable scalar can characterise its "mechanism strength".

**H2 (falsification):** at matched marginal rates, the Kendall tau of the method ranking
drops significantly against the current protocol, or rank inversions appear.

**H3 (mechanism):** the drop in performance is attributable to **a collapse of the
instance-level reliability signal** rather than to the task becoming harder overall --
methods that rely on the signal "a mismatched pair looks dissimilar" (PLCI / SURE / ROLL /
DIVIDE) should drop significantly more than methods that do not.

**H4 (consequence):** MNAR missingness produces **uneven performance across classes**, with
the high-missing classes systematically less accurate than the low-missing ones, so the
random protocol conceals a fairness problem.

**H5 (external validity, optional):** on data with genuinely structured missingness, the
ranking given by the mechanism-aware protocol is closer to the true ranking than the random
protocol's.

> H3 is the centre of gravity of this design. Without H3, H2 is just "re-run the leaderboard
> under a different setting"; with H3 the paper has a mechanistic explanation, which is what
> corresponds to the SI's fifth topic, Explainability and Robustness.

### 0.1 Measured verdicts (filled in 2026-09-10, after all experiments finished)

| Hypothesis | Verdict | Evidence |
|---|---|---|
| **H1 protocol** | **holds** | T6: `I_miss` at the M0 cells is 0.499-0.501 **as a per-cell mean** (exactly chance) against 0.595-0.633 at M1/M2; the **raw per-seed ranges** are 0.485-0.507 and 0.572-0.649 respectively (both conventions must be given; the mean alone makes the separation look cleaner than it is). `H_conf` is monotone in the neighbour radius k (k=1 < k=5 < k=25 < random) consistently across all three datasets |
| **H2 ranking** | **partly holds** | Rank inversions do occur (3 of 8 Scene15 cells, 6 of 8 Reuters cells), but each is a **single** inversion among 3-4 methods; the main effect is in absolute performance rather than in wholesale reordering. See Section 7.1 |
| **H3 mechanism** | **direction contradicted, but the mechanistic explanation stands once rewritten** | see below |
| **H4 fairness** | **partly holds (the direction flips with the mechanism, but no cell agrees across all three datasets)** | Sign of rho: 14-15 of 17 rows negative at the MNAR-y cells, 13-14 of 17 positive at the MNAR-x cells -- the direction does flip with the mechanism; but Reuters is an exception in both directions, and at Scene15/G1 the two conventions disagree in sign on three rows. See Section 6 |
| **H5 external validity** | **not done** | No data with genuinely structured missingness was obtained; removed per the contingency in Section 7 |

**What H3 has to be rewritten to say.** The pre-registered direction was "methods that rely
on 'a mismatched pair looks dissimilar' drop more under similarity-driven mismatch". The
measurement is **the opposite**: under similarity-driven mismatch (N1) **every method
improves** (+0.4 to +10.9 points). The reason is that replacing an instance with its near
neighbour is both harder to notice (`H_conf` and AUC_rel both fall) and changes less of the
information. **Detectability and harm move in the same direction**, whereas the
pre-registered hypothesis assumed "harder to detect = more harmful".

The mechanistic explanation therefore takes a new form: the **uniform random mismatch used
throughout the literature sits exactly at the corner that is both most harmful and most
detectable**, and separating those two dimensions is what makes it possible to see where a
method's robustness actually comes from. The part of H3 that genuinely stands is that
"the strength of the reliability signal determines the stability of performance", and it
holds **across methods** (T4, Scene15: ROLL's signal AUC **0.747-0.963** and almost flat
across the nine cells; SURE **0.519-0.657** and a 12-point swing; CAMERA **0.492-0.580**
(near chance), where enabling its realignment changes accuracy by **-0.25 points on average
over 54 comparable cells** (range -4.97 to +3.01), that is, no net benefit).

---

## 1. Protocol specification

### 1.1 Invariants (the fairness foundation of the whole design)

Every mechanism operator must satisfy:

- **INV-1, identical marginal missing rate**: the fraction of missing entries over the whole
  dataset equals r, **bit-for-bit** with the MCAR baseline.
- **INV-2, identical marginal mismatch count**: the **absolute number** of instances with an
  injected mismatch equals that of the reference cell (G0) exactly.
  NOTE: it must not be defined as a fraction q -- the size of the eligible set (instances
  observed in both the anchor view and view v) varies with the missing mechanism, so
  sampling a fraction would inject more mismatches at M1/M2. The reference implementation
  enforces this with `degrade(n_target=ref.n_mismatched_per_view)`.
  The size of the eligible set is itself a consequence of the missing mechanism, must be
  recorded in T6 as an audited quantity, and must not be equalised away.
- **INV-3, identical missing count per view**: each view loses the same number of entries,
  which prevents the confound of "one view being weakened as a whole".
- **INV-4, identical effective sample size**: the number of instances keeping at least one
  observed view is the same.
- **INV-5, no use of test labels**: similarity for the N operators may be computed from the
  **original features** only, never from ground-truth labels (otherwise the protocol itself
  leaks a supervision signal, which a reviewer will certainly attack). The M operators do use
  labels, because what they simulate is exactly "missingness depends on the label" -- that is
  part of the **data-generating process** rather than an input to any model, and the paper
  must distinguish and explain the two explicitly.

INV-1 to INV-4 must be written as assertions in the protocol code, with a verification table
in the paper's appendix.

### 1.2 Missing operators (M axis)

| Code | Mechanism family | Definition | Parameters | Difference from MCAR |
|---|---|---|---|---|
| **M0** | MCAR | each view loses round(r*n) entries, drawn without replacement with equal weights, at most V-1 per instance. **The current standard protocol** | r | the baseline |
| **M1** | MNAR-y (class-dependent) | the missing probability depends on the ground-truth class: half the classes take p_hi and half p_lo, weighted to average r | r, class ratio beta = p_hi/p_lo | the missing indicator correlates with the label |
| **M2** | MNAR-x (feature-dependent) | the missing probability varies monotonically with how outlying the sample is within that view (the quantile of its distance to the view centroid) | r, monotone strength gamma, direction (outlying or typical more likely to be dropped) | the missing indicator correlates with the observed values |
| **M3** | MAR-block (cohort structure) | instances are divided into cohorts, each losing a **fixed combination of views** (a mosaic pattern), with cohort sizes set so that the total is r | r, number of cohorts B | the missing-pattern entropy is very low, matching real omics data |

**Mechanism-strength scalars (two, complementary)**

- `I_miss` = the AUC for predicting the class label from the missing-indicator vector
  (logistic regression, 5-fold). Expected to be 0.5 under M0.
- `E_pat` = the normalised entropy of the distribution over missing patterns.

Both must be reported: self-testing confirms that **`I_miss` is insensitive to M3** (cohort
missingness is unrelated to the label and `I_miss` stays near 0.5), so M3's mechanism strength
can only show up as a drop in `E_pat`. Reporting one scalar alone would miss the entire M3
axis. **This must be measured and reported, never assumed.**

### 1.3 Mismatch operators (N axis)

| Code | Mechanism | Definition | Parameters | Difference from random shuffling |
|---|---|---|---|---|
| **N0** | uniform random shuffling | for a fraction q of complete instances, permute their cross-view correspondence at random. **The current standard protocol** | q | the baseline |
| **N1** | similarity-driven (hard negatives) | for a fraction q of instances, replace the correspondence in view v with that instance's k-th nearest neighbour **in view v's feature space** | q, neighbour rank k | as k approaches 1 the mismatched pair becomes highly similar and detectability is lowest |
| **N2** | systematic subgroup displacement | select several neighbourhood subgroups (feature-space clusters) and permute **within** each subgroup | q, subgroup size s | produces contiguous blocks of mismatch, which random shuffling never generates |

**Mechanism-strength scalar** `H_conf` = the AUC for detecting injected mismatches from
cosine similarity (the lower the value, the harder the mismatch is to tell apart). N0 is
expected near the ceiling and N1 falls as k approaches 1. **This must be measured; it is the
paper's central calibration curve.**

> Key design intent: `H_conf` locates "random shuffling" at **a specific position** on a
> measurable difficulty axis rather than treating it as a neutral default. That is the only
> route from "the protocol is unrealistic" as a qualitative criticism to a quantitative
> conclusion.
>
> Self-test prediction at design time (2026-09-07): random shuffling is **not** an endpoint
> of the difficulty axis but a **mixture** -- it occasionally pairs an instance with a near
> neighbour (producing a few hard-to-detect mismatches), so its `H_conf` should sit slightly
> below N1 at large k.
>
> **That prediction was overturned by measurement (2026-09-10).** Per-cell mean `H_conf`:
>
> | Dataset | G4 (k=1) | C1 (k=5) | C2 (k=25) | G0 (random) |
> |---|---|---|---|---|
> | Scene15 | 0.523 | 0.568 | 0.612 | **0.650** |
> | LandUse21 | 0.563 | 0.613 | 0.679 | **0.689** |
> | Reuters | 0.579 | 0.678 | 0.777 | **0.816** |
>
> On all three datasets **k=1 < k=5 < k=25 < random, strictly monotone**, and random
> shuffling has the highest `H_conf` on every one. The original reasoning overweighted the
> rare event of "happening to draw a near neighbour": an instance drawn uniformly at random
> is on average far away. It is therefore legitimate to write that "random shuffling is the
> easiest to detect on this protocol's three datasets", with the monotonicity as evidence --
> while keeping the distinction that k provides **controlled** difficulty and random
> shuffling does not, which is where N1's design value lies.

### 1.4 A hard ceiling on the missing rate (found by protocol self-testing, 2026-09-07)

A mismatch can only be injected into an instance **observed in both views**, and how many
such instances there are depends on how missingness correlates across views:

| Missing structure | Co-observed instances for a pair of views |
|---|---|
| MCAR (views independent) | approximately n(1-r)^2 -- **the maximum** |
| cohort or block (views anti-correlated) | at worst max(0, n(1-2r)) -- **the minimum** |

For M3 to carry the same number of mismatches as M0, n(1-2r) >= q*n(1-r)^2 is required.
**At q = 0.5 this gives r <= 0.414.**

Consequence: **the missing rates of 0.5 and 0.7 in common use in the literature leave no
co-observed samples at all under any structured missingness** (at r = 0.5 the worst-case
co-observed count is exactly 0). MCAR independence raises co-observation and so happens to
conceal this constraint.

- Protocol decision: the main grid uses **r = 0.4** throughout (the same for every cell; it
  may not be tuned per cell), with q = 0.5.
- If r = 0.5/0.7 has to be reported, it can be reported for M0/M1/M2 only, stating explicitly
  that M3 is undefined at that rate.
- The constraint is itself an argument in the paper: the parameter range of the standard
  protocol is propped up by the MCAR assumption.
- `coobservation_bound()` and the pre-checks in `export_degradation.py` abort an infeasible
  configuration before any data is generated.

### 1.6 M3 is inert at two views (measured on real data, 2026-09-08)

Running Scene15 revealed that at V=2, **M3 and M0 are structurally indistinguishable**.

All three scalars lose their resolution simultaneously:

| Scalar | M0 | M3 | Comment |
|---|---|---|---|
| `I_miss` | 0.499 | 0.498 | M3's missingness is unrelated to the label, so no difference is expected here |
| `E_pat` | 0.960 | 0.960 | at V=2 there are only 3 possible patterns, leaving the normalised entropy no room |
| `R_miss` | -0.667 | -0.667 | **pinned by the constraints, independent of mechanism** |

`R_miss` has an analytical solution: at V=2 with at most one view missing per instance
(INV-4), the two views' missing indicators are **mutually exclusive**, so `E[ab]=0` and
`E[a]=E[b]=r`, giving

```
corr = -r^2 / (r(1-r)) = -r/(1-r) = -0.4/0.6 = -0.667
```

This is determined entirely by `V=2 + INV-4 + a fixed missing count per view` and no missing
mechanism can change it.

**Root cause**: at V=2 the only remaining degree of freedom in the missing pattern is "who is
missing which view". M1 and M2 change exactly that (`I_miss` rises from 0.499 to 0.60), which
is why they work; M3's mechanism is "a cohort shares a fixed combination of missing views",
and with only two single-view combinations available that mechanism has no room to express
itself.

**Handling**: `build_grid` removes G3 automatically when V < 3 and prints the reason. The main
grid on Scene15 and LandUse21 therefore has **9 cells** (G0/G1/G2/G4/G5/G6/G7 plus C1/C2)
rather than 10.

**The cost must be stated plainly**: M3 is the one of the three missing mechanisms closest to
real medical and omics mosaic missingness, and every baseline on the standard datasets is a
two-view method (baselines.md Section 4c), so **M3 cannot be tested with the available
baselines**. The core claim (MNAR versus MCAR, that is M1/M2 versus M0) is unaffected; what is
affected is how strongly the work connects to the omics setting. Keeping M3 would require a
method that accepts three views, or demoting M3 to a purely protocol-side illustrative result.

### 1.6b The second route was taken: M3 at V=3 on the reference lines (run 2026-09-11)

The first route is closed. A model-level audit of all eight repositories (baselines.md
Section 4c-2) shows that every method which accepts missing views -- SURE, ROLL, CAMERA,
DIVIDE -- is two-view in its model, not merely in its data loader. The two view-generic
repositories already integrated, CorreGen and GCFAgg, have no missing-view mechanism at
all. So the second route was taken: M3 is constructed and measured at V=3 on the three
reference lines of `harness/simple.py`, which are view-generic, and no claim is made about
a published method.

Scene15_V3 and LandUse21_V3 (data/datasets.yaml) are strict extensions of the V=2
canonical sets: views 0 and 1 are the canonical pair in the canonical order, view 2 is the
40-dimensional (Scene15) or 20-dimensional (LandUse21) view no baseline reads. Verified
byte-identical for views 0, 1 and y. 10 cells x 5 seeds x 2 datasets of artefacts, 300
reference-line runs, all invariants passing including on G3.

What it settled:

1. **The degeneracy is total, not partial.** Over the main block's 135 cell-seed
   combinations (3 datasets x 9 cells x 5 seeds), `E_pat` takes exactly one value, 0.960,
   and `R_miss` exactly one, -0.667. Two of the four scalars carry zero information at
   V=2. Section 1.6 had shown this on one cell pair; it holds everywhere.
2. **At V=3 both scalars move, and E_pat identifies M3.** `E_pat` is 0.995-0.996 under M0
   and 0.902-0.988 under M3, separating them in 10 of 10 dataset-seed pairs; `R_miss`
   separates in 8 of 10. `I_miss` stays at chance under both (0.488-0.511), exactly as
   Section 1.3 predicted it would -- which is the empirical case for carrying four scalars
   rather than one.
3. **The cohort count is a dial.** Sweeping B over 2, 3, 6, 12 on Scene15 moves `E_pat`
   monotonically 0.914 -> 0.929 -> 0.950 -> 0.962 towards M0's 0.995. The default B=6 is
   not a special point, and it is not the strongest setting.
4. **The feasibility bound is approached in practice, not only in principle.** On Scene15
   the co-observed set per off-anchor pair is 1458 at worst under M0 against the MCAR
   reference n(1-r)^2 = 1615, and falls to 950 under M3 against the analytical worst case
   n(1-2r) = 897. At V=2 this could not be checked against M3 at all, because M3 does not
   exist there. This is the first direct evidence for the bound of Section 1.5b.
5. **The mechanism is detectable yet inert on these baselines.** Against the M0 cell, M3
   moves the three reference lines by at most 3.32 accuracy points on Scene15 and 2.29 on
   LandUse21 at the worst seed, p = 0.8040 and p = 0.5995 pooled by seed. The same arm
   reproduces the N-axis effect on the same lines (up to +10.72 and +7.19 points,
   p = 0.0015 in both datasets), so the null is not an insensitivity of the measurement.
   These three lines use no cross-view reliability signal by construction; whether a
   published method would respond to M3 is still unmeasured.

Reproduce with `analysis/make_v3_tables.py`; step 7 of the README gives the full command
sequence. No GPU and no baseline repository is required.

### 1.7 Two methods have no missingness mechanism -- the no-missing block (decided 2026-09-09)

Checking the source confirmed that two of the eight baselines **have no missing-view mechanism
at all**:

| Method | Evidence |
|---|---|
| CANDY (NeurIPS'24) | `missing_rate` appears exactly twice in the whole repository: the parser declaration and an output directory name; it never affects the data or the model. The Dataset has no mask field and `__getitem__` returns `(idx, data, label1, label2, id1, id2)`. Its only degradation switch is `fp_ratio` |
| GCFAgg (CVPR'23) | no missing or mismatch parameter exists anywhere in the source; a pure complete-data method |

**Handling: add a "no-missing block" (r = 0) and run those methods there only.**

- Main block (r = 0.4): G0-G7 plus C1/C2, containing missingness, for the other six methods
- No-missing block (r = 0): the N-axis cells only (the r=0 versions of G0/G4/G5/C1/C2),
  answering half the question, namely whether the mismatch mechanism changes the conclusion

The two blocks differ in marginal degradation (at r=0 every instance is co-observed, so the
same q injects more mismatches) and **must never be compared in one table**; comparisons stay
within a block. For a method with `supports_missing=False`, `run_grid` writes
`status="not_applicable"` on a cell containing missingness and skips it rather than leaving a
blank.

**Why we do not impute on their behalf**: mean imputation or zero filling are both **design
decisions made on the method's behalf**, the choice materially affects the result, and it is
not what those two papers claim. Recording "this method has no missingness mechanism" honestly
is more truthful than inventing a configuration they never used.

Incidentally, two strong 2023-2024 baselines under the label "low-quality multi-view learning"
do not handle missingness at all -- which is itself a fact worth putting in the paper: the
label spans methods of very uneven capability and is not a homogeneous family.

### 1.5 The grid actually run (factorial reduction)

A full cross of 4x3 = 12 cells x 6 datasets x 9 methods x 5 seeds = 3240 runs is not feasible.
A cross-plus-corners design is used instead:

| Cell | M | N | Purpose |
|---|---|---|---|
| G0 | M0 | N0 | reproduction baseline (Stage A) |
| G1 / G2 / G3 | M1 / M2 / M3 | N0 | missing mechanism, single factor |
| G4 / G5 | M0 | N1 / N2 | mismatch mechanism, single factor |
| G6 / G7 | M1 / M2 | N1 | corners: do the two mechanisms interact and amplify? |

Seven new cells. Run counts are in Section 5.

---

## 2. Datasets

**Three datasets in the end** (six were planned). The reduction was not about cost but about
**which datasets the repositories support**:

| Dataset | Samples | Views (canonical order) | Classes | Status |
|---|---|---|---|---|
| Scene15 | 4485 | 20 + 59 dims | 15 | all four main-block methods run |
| LandUse21 | 2100 | 59 + 40 dims | 21 | CAMERA only |
| Reuters | 18758 | 10 + 10 dims | 6 | SURE / ROLL / CAMERA |
| CCV20 / HandWritten / SUN RGB-D | -- | -- | -- | not included (see below) |
| a real structured-missingness dataset (H5) | -- | -- | -- | not obtained; removed per the contingency in Section 7 |

**The method x dataset support matrix** (a limitation that must go into the paper; these are
not runs we omitted):

| | Scene15 | LandUse21 | Reuters |
|---|---|---|---|
| SURE / ROLL | yes | no config in the repository | yes |
| DIVIDE | yes | no config | no config |
| CAMERA | yes | yes | yes |
| CANDY / CorreGen / GCFAgg (no-missing block) | yes | yes | not included (a CANDY cell takes about 2 hours) |

`run_grid` records "no config" combinations **honestly as `failed` rather than skipping them
silently**, so lines such as `SURE/LandUse21 0/45 failed 27` in `runs/` are expected and are
excluded by this matrix when the tables are built.

**Consequence**: LandUse21 has only one main-block method, so **the ranking analysis (T3) is
meaningless on that dataset** and only the absolute changes (T2) and the floor audit (T2b) are
reported. Reuters has only three methods, where a single rank inversion gives tau=0.333 and is
**not directly comparable** with Scene15 (four methods, one inversion giving tau=0.667) -- T3
therefore labels the number of participating methods per cell.

The canonical view selection is in `data/datasets.yaml`. Both Reuters views are 10-dimensional,
so the dimension check is inert there and the content fingerprint in `base.match_views` (the
correlation matrix's eigenvalues) carries it instead.

---

## 3. Baseline matrix

**The implementation register is in `baselines.md` (verified repository by repository,
2026-09-07). In summary:**

- **All eight baselines have official code**: SURE (TPAMI'23) / CAMERA (TPAMI'26) /
  GCFAgg (CVPR'23) / DIVIDE (AAAI'24) / FreeCSL (CVPR'25) / CANDY (NeurIPS'24) /
  ROLL (CVPR'25) / CorreGen (ICLR'26)
- **PLCI has no code** ("released upon acceptance"), so it is removed from the main tables and
  cited in the discussion instead; a request was sent, and it would have been included had the
  code arrived before 10/05
- The eight codebases fall into only **three families** (the SURE lineage, the DIVIDE lineage,
  and standalone), so three adapters were written rather than eight
- The degradation must be generated once outside every codebase
  (`setup/export_degradation.py`); a repository's own `--m_ratio` / `--c_ratio` random
  degradation must never be used, or the eight methods do not receive the same data

Configuration principle: **always use the official public code and the paper's
hyperparameters.** A method with no public code is excluded outright and the exclusion is
stated in the paper; **a simplified, reimplemented or proxy version must never take part in a
publication-grade comparison.**

**Final method set: 8 -> 7, split across two blocks** (decided 2026-09-10).

| Baseline | Block | Per-instance reliability score | Measured status |
|---|---|---|---|
| SURE (TPAMI'22) | main | **yes** (continuous: the given pairing's rank within its row of `euclidean_dist(h0,h1)`) | Scene15 45 / Reuters 45 |
| ROLL (CVPR'25) | main | **yes** (the same definition, so the two compare directly) | Scene15 45 / Reuters 45 |
| DIVIDE (AAAI'24) | main | no (`kernel_affinity` is an affinity **within** a view) | Scene15 45 |
| CAMERA (TPAMI'25) | main | **yes** (binary: `atom_realign`) | 45 on each of three datasets |
| CANDY (NeurIPS'24) | **no-missing** | not extracted | 15 on each of two datasets |
| CorreGen (ICLR'26) | **no-missing** | not extracted | 15 on each of two datasets |
| GCFAgg (CVPR'23) | **no-missing** | no | 15 on each of two datasets |
| ~~FreeCSL (CVPR'25)~~ | **excluded** | -- | the paper gives no hyperparameters for any of our datasets |
| ~~PLCI~~ | excluded | -- | no code ("released upon acceptance"); the request went unanswered |
| S1 best single view, k-means | reference line | no | 45 on each of three datasets plus 15 in the no-missing block |
| S2 concatenation + mean imputation | reference line | no | as above |
| S3 complete-case subset | reference line | no | as above |

**Why CANDY / CorreGen / GCFAgg enter the no-missing block only**: none of the three has any
missing or mismatch parameter in its source; they are pure complete-data methods. The agreed
handling is **not to impute on their behalf** -- choosing an imputation for them would fold our
handling into their score. The M-axis cells of the main block are marked not applicable
(`run_grid` writes `status=not_applicable`).

**Why GCFAgg is kept while FreeCSL is excluded**: their situations are similar (neither
repository has a configuration for our datasets -- GCFAgg defines `seed` and
`fine_tune_epochs` only inside twelve hard-coded dataset branches, and passing any other name
raises NameError outright). The difference is that GCFAgg has a **third-party reproduced value**
on our datasets (CANDY's paper, Table 2) usable as an order-of-magnitude sanity check, while
FreeCSL has no anchor of any kind. The paper must state that GCFAgg uses the original
repository's modal configuration (seed=10, fine_tune_epochs=100) and was **not tuned for these
datasets**.

**Preprocessing for S1-S3**: the three reference lines are our implementations, so their
preprocessing is our responsibility -- a z-score computed from **observed rows only**
(standardising from observed rows avoids mixing imputed values into the statistics). Without it,
the 59-dimensional view would simply overwhelm the 20-dimensional one, while every published
method normalises; holding the control group back would only manufacture a gap of our own
making.

**S2 == S3 is a consistency check**: at r=0 imputation is a no-op and the complete subset is
the whole dataset, so the two rows **must be numerically identical**. T2's footnote states this
in falsifiable form -- two differing rows mean the block is not in fact free of missingness.

S1-S3 are the key landing point of this design: three simple baselines that use **no
reliability signal whatsoever** under mechanism degradation, so if their relative position
rises, H3 gains evidence independent of any internal diagnostic.

---

## 4. Metrics

**Primary metrics (kept comparable):** ACC / NMI / ARI, reported as mean +/- std over
**5 seeds in the main block** and **3 seeds in the no-missing block** (the reason for the two
different conventions is in Section 5).

**Diagnostic metrics (new here):**

| Metric | Definition | Claim it serves |
|---|---|---|
| `Delta_mech` | the difference for one method between (G_i) and (G0), with the marginal rates already matched | H2 |
| `tau_rank` | Kendall tau of the method ranking between G_i and G0 | **the headline number for H2** |
| `AUC_rel` | the AUC with which a method's internal reliability or confidence score detects injected mismatches (only for methods that expose one) | **the mechanistic evidence for H3** |
| `Gap_class` | the difference in per-class ACC between high- and low-missing classes | H4 |
| `I_miss` / `H_conf` | the mechanism-strength scalars of Sections 1.2 and 1.3 | H1, protocol self-calibration |

**Statistical tests:** ranking changes use a Wilcoxon signed-rank test across datasets;
single-cell differences use bootstrap confidence intervals over 5 seeds. A claim such as "the
ranking flipped" will certainly be asked for statistical evidence, so a version without the
tests should not be submitted.

---

## 5. Run budget (actual values filled in 2026-09-10)

**Actual runs** (completed 2026-09-10, after de-duplication):

| Block | Contents | Runs |
|---|---|---|
| main | 9 cells x **5 seeds** x (feasible method x dataset combinations) | **765** |
| no-missing | 5 cells x **3 seeds** x 6 methods x 2 datasets | **180** |
| reproduction | each method under its own paper's protocol, without adapters | see T1 |
| **total** | | **945** |

**The seed convention differs between the two blocks and both must be stated:**
- **5 seeds in the main block** -- 5 is what was pre-registered. The reason 5 is necessary is
  measured: SURE's and ROLL's **run-to-run** variation has a median of 0.6-1.3 points and a
  **maximum of 4.1-5.2** (27 repeated cells, Section 8.1), the same order as the effects being
  reported; at 3 seeds the standard error of the mean is about 1.4 points. Two conclusions
  reached mid-project with 3 seeds were later overturned by the 5-seed data (Section 7.1),
  which is the direct cost and benefit of this decision.
- **3 seeds in the no-missing block** -- it is a secondary analysis, and a CANDY or CorreGen
  cell takes 27-34 minutes, so going to 5 seeds would cost about 15 more GPU hours. This uses
  reduction lever 1 as planned in this section.
- Within one table every method must use **the same set of seeds** (otherwise the means come
  from different degradation samples and cannot be compared pairwise), which
  `make_tables --seeds` enforces. Extra seeds on disk are kept but do not enter the tables.

**Reductions actually used**: 1, the no-missing block from 5 seeds to 3; 3, dropping stage D
(H5, real data); 4, six datasets to three -- but the reason for 4 was not cost, it was the
repositories' dataset support (Section 2). Stage C (the difficulty sweep k in {1, 5, 25}) was
**not** cut; it was folded into the main grid as the three columns G4 / C1 / C2 and is the
source of the evidence for monotonicity along the N axis.

**Measured wall-clock per cell** (for anyone estimating a reproduction): CAMERA 1.3-5 min,
ROLL 1.9-11 min, SURE 5 min (Scene15) or 8.5 min (Reuters, with the useless intermediate
evaluations skipped), DIVIDE 7 min, GCFAgg 1.3 min, CorreGen 17 min, CANDY 14-34 min.

---

## 6. Result tables (every template now filled)

### T1 reproduction baseline (each method under **its own paper's protocol**)

NOTE: reproduction cannot use G0 against a published number. G0 is our own shared baseline
(r=0.4, q=0.5) and coincides with no paper's setting; the parameterisations also differ
(`align_prop` / `missing_rate` / `m_ratio` / `aligned_prop`). The reproduction sweep runs each
repository with the command in its own README and compares against the published value -- and
**needs no adapter**, which is required only for G0-G7. Protocols and reference values are in
`analysis/reference/published.yaml`.

**The gate's denominator is the number of checkable methods, not 8**: FreeCSL's paper does not
evaluate Scene15, and GCFAgg's does not either and reports PUR rather than ARI. Neither has a
first-party reference value and neither can be checked -- with 8 as the denominator the gate
could at best be tied, and any single failure to reproduce would sink it, which is not a gate
but a certainty.
**Final handling**: FreeCSL is excluded (Section 3), and GCFAgg enters the no-missing block
only, with a third-party value as an order-of-magnitude sanity check.
Six checkable methods, a gate at 75% = **>= 5/6**, measured 6/6.

**Measured (2026-09-09): all 6 of 6 checkable methods pass; the gate of >= 5/6 is met.**

| Method | Dataset | Published ACC | Reproduced ACC | Difference | Verdict |
|---|---|---|---|---|---|
| SURE | Scene15 | 40.32 | 40.26 (n=3) | -0.06 | pass |
| DIVIDE | Scene15 | 46.80 | 45.11 | -1.69 | pass |
| CorreGen | Scene15 | 41.23 | 41.43 | +0.20 | pass |
| CorreGen | LandUse21 | 31.13 | 30.52 | -0.61 | pass |
| CAMERA | Scene15 | 44.90 | 44.09 | -0.81 | pass |
| ROLL | Scene15 (NC=0.2) | 45.65 | 44.64 | -1.01 | pass |
| CANDY | Scene15 (FP=50%) | 41.3 | 41.21 | -0.09 | pass |
| GCFAgg | -- | third-party value only | -- | -- | not graded (see below) |
| FreeCSL | -- | no anchor | -- | -- | excluded |

The threshold is |difference| <= 2 accuracy points. **GCFAgg is marked `third_party`**: the
value comes from CANDY's reproduction and serves only as an order-of-magnitude sanity check;
it is **not graded pass/fail and does not count towards the gate** -- agreeing with it means
our reproduction is close to that third-party reproduction, not that it is close to GCFAgg
itself.

Two mistakes were made here and corrected; they are recorded so that the mid-project notes are
not misread later:
- **The wrong ROLL reference row.** It was initially compared against the 50% row, which is
  only 0.31 points from the 20% row and is almost impossible to spot. The two are now named
  separately as `Scene15_NC0.2`.
- **CANDY's `missing_rate` is a dead parameter**, and the comparison was initially made
  against Table 3's incomplete setting. Against Table 2's FP Ratio = 50% row it is 41.21 vs
  41.3.

### The tables' final form and their data source

Every template is now filled from actual runs. **This file no longer duplicates the complete
numbers** -- the only authority is:

```bash
python analysis/make_tables.py --runs runs --artifacts artifacts    --out tables/main
python analysis/make_tables.py --runs runs --artifacts artifacts_r0 --block nomissing --out tables/nomissing
```

| Table | Contents | Difference from the template |
|---|---|---|
| T1 | reproduction check | filled, see above |
| T2 | main table, ACC (mean+/-std over 5 seeds) | G3 removed (Section 1.6: at two views M3 and M0 are structurally indistinguishable); two new columns C1/C2 (N1 at k=5/25, the former stage C); S1-S3 moved into their own block as **reference lines** |
| **T2b** | **simple-baseline floor audit (new)** | the template had no table carrying the pre-registered criterion of Section 3; added |
| T3 | ranking stability | a new column for the number of methods ranked -- tau is not comparable across different method counts |
| T4 | reliability signal | new columns for the **flag rate** and the **AUC ceiling** (required for a binary signal, see below) |
| T5 | class-level fairness | a new column for **Spearman rho (per-class missing rate, per-class ACC)**, which does not depend on a median split point |
| T6 | protocol calibration | per cell and per seed, including the invariant check |

### T2b, the simple-baseline floor audit (new table, carrying the pre-registered criterion of Section 3)

For each cell it gives the strongest reference line (the maximum of S1/S2/S3) and any method
falling below it. S1-S3 also appear in T2 as reference lines but **not in T3's ranking
statistics** -- they barely move across cells, so including them would inflate tau and would
change what "whether the order among published methods changes with the mechanism" measures.

### Three conventions in T4 (which will be misread if not stated)

1. **The signal must be the method's own**, not a criterion we add, or what is measured is how
   good our criterion is. SURE and ROLL use "the given pairing's rank within its row of
   `euclidean_dist(h0,h1)`" (continuous, and the same ruler for both); CAMERA uses
   `atom_realign` (binary); DIVIDE has no such signal; GCFAgg's was not extracted. See
   `baselines.md` Section 4h.
2. **A binary signal must be read together with its flag rate and its AUC ceiling.** CAMERA
   declares **70.5-84.0%** of co-observed pairs to need realignment (Scene15 70.5-80.8 /
   LandUse21 74.5-82.5 / Reuters 73.1-84.0) while the true mismatch rate is only 50%; at that
   flag rate a binary signal's theoretical maximum AUC is only **0.660-0.795**. Without the
   ceiling, "the ceiling was never high" is misread as "the performance is acceptable".
   (An earlier draft had 76-83% and 0.67-0.77, stale values from the 3-seed stage, since
   updated to 5 seeds.)
3. **The diagnostic is defined only on instances observed in both views** (everything else is
   NaN). `materialize` does not zero anything (each repository applies the mask itself), so a
   "missing" instance still carries its real features in the array -- and without excluding
   them the overall AUC comes out at 0.29, an **apparently strong inversion** that is an
   artefact; on the co-observed set it is 0.60.

### Limits on reading T5 (which must go into the paper)

The median-split `Gap_class` and the continuous Spearman rho **disagree in sign on three rows
at Scene15/G1: DIVIDE, ROLL and S3** -- showing that the gap in that cell is driven by which
classes happen to fall on each side of the median rather than by any monotone relationship
(with 15 classes at similar missing rates the split point is arbitrary anyway).
**That cell must be reported as inconclusive**, and the Gap column alone must not be cherry-picked.

**What holds is "the sign flips with the missing mechanism", not consistency at any one cell.**
Counting the sign of rho row by row:

| Cell | LandUse21 | Scene15 | Reuters | Total |
|---|---|---|---|---|
| G1 MNAR-y | 4/4 negative | 5/7 negative | 5/6 negative | **14/17 negative** |
| G6 (M1xN1) | 4/4 negative | 6/7 negative | 5/6 negative | **15/17 negative** |
| G2 MNAR-x | 0/4 negative | 0/7 negative | **4/6 negative** | 13/17 positive |
| G7 (M2xN1) | 0/4 negative | 0/7 negative | 3/6 negative | 14/17 positive |

That is: under class-dependent missingness (M1) the high-missing classes **tend to** lose out,
and under feature-dependent missingness (M2) they **tend to** gain, so the direction does flip
with the mechanism. **But no cell agrees across all three datasets**, and Reuters is the
principal exception in both directions (rho at G2 spans -0.406 to +0.760). Only "tend to" can
be written, never "consistently".

An earlier draft of this section read "what holds across datasets is that the high-missing
classes **consistently** gain under MNAR-x (rho +0.11 to +0.34)". That range came only from
Scene15 and LandUse21 -- it **happened to exclude the Reuters data that refutes it**, and
Reuters' T5 had not been checked at the time. This was one of the three severe problems found
by the consistency audit of 2026-09-10, and is recorded here so the same class of error is not
repeated.

---

## 7. Execution priorities and timeline (deadline 2026-10-31)

| Priority | Task | Claim defended | Cost | Depends on | Placement | Stop / pivot condition |
|---|---|---|---|---|---|---|
| P0 | get all 8 codebases running + reproduce **each paper's own protocol** (T1) | all | medium | -- | main text / appendix | < 5/6 reproduce -> reduce the method set and say so in the paper |
| P0 | implement the protocol + INV assertions + calibration (T6) | H1 | low | -- | main text / appendix | the invariants cannot be met -> the protocol is invalid and must be redesigned |
| P1 | Stage B, the main grid (T2, T3) | H2 | high | P0 | main text | **tau_rank >= 0.8 in every cell -> no inversions; see the pivot below** |
| P1 | reliability diagnostic (T4) | H3 | low | Stage B | main text | no difference in drop between the two groups -> report honestly that H3 does not hold |
| P2 | difficulty sweep C (the k axis of T4) | H1, H3 | medium | Stage B | main text | over budget -> reduce to one dataset |
| P2 | class-level fairness (T5) | H4 | low | Stage B | main text | -- |
| P3 | real data, stage D | H5 | medium | data availability | appendix | not obtained by 10/05 -> remove |
| P3 | a mechanism-aware method | constructive contribution | high | Stage B | if time allows | not started by 10/12 -> not this round, list as future work |

**Weekly plan**

| Week | Dates | Contents | Delivery gate |
|---|---|---|---|
| W1 | 09/08-09/14 | environments, the 8 codebases, reproduction under each paper's protocol at 3 seeds | T1 filled, >= 5/6 checkable methods pass |
| W2 | 09/15-09/21 | protocol implementation, INV assertions, mechanism-strength calibration | T6 filled, protocol frozen and tagged |
| W3-W4 | 09/22-10/05 | Stage B, the full grid, plus S1-S3 | T2 filled |
| W5 | 10/06-10/12 | T3/T4/T5 statistics and diagnostics; decision on real data | headline conclusions finalised |
| W6 | 10/13-10/19 | write the manuscript; produce the figures and tables | complete first draft |
| W7 | 10/20-10/26 | numeric consistency audit, submission-package check, slack | submission-ready |
| -- | 10/27-10/31 | submit | **not to be used as buffer** |

**The pivot decision at the end of W4 (written down in advance on 2026-09-07 and preserved
verbatim):** if tau_rank >= 0.8 in every cell (that is, the ranking is essentially unchanged),
H2 does not hold. In that case **do not manufacture inversions**; instead demote the claim to
"the degradation mechanism significantly changes absolute performance and class-level fairness
but does not change the ranking", and shift the paper's centre of gravity to T5 (fairness),
T6 (the protocol contribution) and a mechanism-aware method.

---

## 7.1 How the pivot clause actually resolved (2026-09-10)

### The clause was **not triggered**, but that is not grounds for declaring H2 to hold

| Dataset | Methods ranked | tau=1.000 (no inversion) | tau<0.8 (an inversion) |
|---|---|---|---|
| Scene15 | 4 | 5 cells | 3 cells (tau=0.667, one inversion each) |
| Reuters | 3 | 2 cells | 6 cells (tau=0.333, one inversion each) |

The clause requires tau >= 0.8 in **every** cell before H2 is declared not to hold; some cells
are below 0.8, so it was not triggered.
**But the criterion has lost its resolution here**: pre-registration assumed 8-9 methods, where
tau is fine-grained. In the end each dataset has only 3-4 methods, so **a single inversion lands
directly on 0.667 or 0.333**. In other words, "tau < 0.8" is under this design almost equivalent
to "at least one inversion occurred", and the threshold is a formality.

**The honest reading**: rank inversions do occur, but each is a **single** inversion rather than
a reordering; and in the same data, the change in absolute performance is both large and stable
(up to +10.9 points along the N axis, p < 0.0001). The paper is therefore written as **the main
effect being in absolute performance with the ranking only locally perturbed**, with tau's
resolution problem written into the limitations.

### The actual headline conclusions

| # | Conclusion | Evidence |
|---|---|---|
| 1 | **The N axis (mismatch mechanism) has a large, stable effect; the M axis (missing mechanism) is method-dependent and not significant in aggregate** | Scene15: the **four pure N-axis cells** (G4/G5/C1/C2) give p from <0.0001 to 0.0192, and the **two corners** (G6/G7, where M and N change together) give p=0.0001/0.0003; the M axis gives p=0.154/0.076. Reuters agrees in direction with **one exception**: the corner G7 reaches only p=**0.107**, not significant (the other N-related cells are p 0.0003-0.0256) |
| 2 | **With the mismatch count identical and only the mechanism changed, performance differs by up to 8-11 points** | Nearest-neighbour mismatch (k=1) against uniform random mismatch: Scene15 **+1.27 to +8.25** (CAMERA +8.25 / DIVIDE +7.12 / SURE +7.03 / **ROLL +1.27**), Reuters **+4.66 to +10.85**. An earlier draft wrote "+7.0 to +8.3", **excluding the one non-conforming method, ROLL** -- and ROLL's small magnitude is part of conclusion 4 and must not be dropped |
| 3 | **The "uniform random shuffling" used throughout the literature sits exactly at the corner that is most harmful and most detectable** | `H_conf` and AUC_rel are both monotone in k, while ACC is monotone in the opposite direction |
| 4 | **The strength of the reliability signal determines the stability of performance (across methods)** | Scene15: ROLL AUC_rel **0.747-0.963** and almost flat across the nine cells (44.98-47.92); SURE **0.519-0.657** and a swing of 25.29-37.88; CAMERA **0.492-0.580** (near chance), where enabling its realignment averages **-0.25** points over 54 comparable cells (range -4.97 to +3.01), that is, no net benefit |
| 5 | **A published method falls below a naive baseline, and **mostly** in one mechanism** | SURE falls below at **MNAR-x**: by **3.50** points on Scene15 and **6.82** on Reuters. **But not only at that cell** -- Reuters' **G0** (MCAR + random mismatch, the literature-standard setting) also falls below, by **2.54** points. Its AUC_rel at G2 is 0.534, the lowest **among the pure M-axis cells**; the lowest across all nine cells is G7's 0.519 |
| 6 | **A negative control from the no-missing block (numbers are for Scene15)** | **Scene15**: GCFAgg (no correspondence-noise mechanism) swings **13.86** points across the five cells and falls below the single-view baseline; CANDY swings **0.65** and CorreGen **3.02**. **On LandUse21 the magnitudes are much smaller and the order reverses**: GCFAgg 5.94, CANDY 1.70, **CorreGen 0.69** (steadier than CANDY). What can be written is that the method without a protective mechanism swings most; Scene15's specific magnitudes must not be treated as general |

### Two conclusions overturned mid-project (kept on record so the notes are not misread later)

| Mid-project statement | Final | What was wrong |
|---|---|---|
| "the M-axis effect is significant (p=0.0039 / 0.0078)" | **does not hold** (p=0.154 / 0.076) | it rested on a CAMERA that had **lost its normalisation** (`baselines.md` Section 4e), and on 3 seeds only |
| "SURE falls below the floor at both MNAR cells, G1 and G2" | **only G2** | at 3 seeds G1 was 27.46 vs 27.66, **a margin of 0.2 points**; at 5 seeds it is 28.28 vs 27.66. Precisely the kind of borderline judgement more seeds are meant to rule out |

### Three classes of "silent configuration error" found in the same period (none raises an error; each simply produces a plausible-looking number)

1. **Bypassing `load_data` drops each method's own normalisation with it** (Section 4e) --
   CAMERA's NMI was systematically about 1.4 points low.
2. **`--aligned_prop 1.0` also switches off CAMERA's realignment mechanism** (Section 4i) -- one
   parameter that is both a "data-construction parameter" and a "mechanism switch".
   **Withholding the ground truth and preventing the mechanism from working are two different
   things**: information parity requires the former and does not require the latter.
3. **The `--resume` key and the table filter were missing the "block" dimension** (the two
   blocks share cell names) -- old main-block results masqueraded as no-missing cells, so CANDY
   ran only 5 of 15 with no error anywhere.

**A rule for anyone reproducing this**: anywhere a cell name is used as a key it must carry the
block as well; and for every adapter that replaces a repository's data entry point, ask of each
degradation-related parameter "besides constructing data, what else does it control?" -- and
when the answer is "nothing", write down that it was checked.

### Not done, and abandoned

- **H5 (data with genuinely structured missingness)**: not obtained; removed per this section's
  contingency rather than demoted to an appendix.
- **P3, a mechanism-aware method**: not this round; listed as future work.
- **Difficulty sweep C**: not cut; folded into the main grid (G4 / C1 / C2).

---

### Reference implementation

- `degradation.py` -- the M0-M3 and N0-N2 operators, the strict INV-1 to INV-4 assertions, the
  self-calibration scalars (`I_miss` / `E_pat` / `H_conf`), and the `coobservation_bound()`
  feasibility analysis. `python degradation.py` runs a self-test on synthetic data.
- `setup/export_degradation.py` -- exports the protocol as the `.npz` artefacts every adapter
  shares, plus `manifest.json` (the data source for T6), with two feasibility pre-checks.
  `--demo` self-tests offline.
- `setup/clone_all.sh` -- fetches the 8 baseline codebases and records their commits.
- `baselines.md` -- the implementation register, the family taxonomy, and how PLCI's absence
  was handled.
- `data/datasets.yaml` -- **the canonical view selection** (the single authority for the main
  grid); `setup/prepare_datasets.py` produces the canonical npz from it and reconciles the
  sample and class counts.
- `setup/link_repo_data.sh` -- creates the data symlinks DIVIDE's and CANDY's configs expect
  (their configs override `--data_path`, and a symlink is less invasive than editing a config).
- `analysis/p0_runs.yaml` + `analysis/run_paper_protocol.py` -- **the reproduction sweep**: each
  method under its own paper's protocol, without adapters, feeding
  `check_repro.py --mode repro` directly. Every spec carries a `verified` flag, and results
  from an unconfirmed spec are marked `unverified-spec`.
- `harness/` -- the adapter interface layer: `base.py` (the single degradation application point
  and the evaluation), the family skeletons, `run_grid.py` (the resumable grid runner), and
  `simple.py` (S1/S2/S3). Every adapter declares its `integrations` list, and `check_ready()`
  refuses to run until each is `verified`.

## 8. The limits of what these results support

Every number in this file comes from an actual run and can be regenerated from `runs/*.jsonl`
with the two commands in Section 6. The following limits **must be reported alongside the
results**:

### 8.1 The error bars mean different things for different methods and are not comparable

| Method | Reproducible? | Evidence |
|---|---|---|
| SURE | **no** | 27 repeated cells: \|delta ACC\| **median 1.28 points, maximum 5.20**. The authors **deliberately commented out** `random.seed` (leaving a note), so the negative pairs differ every run |
| ROLL | **no** | 27 repeated cells: \|delta ACC\| **median 0.60 points, maximum 4.12**. And it **stays non-reproducible with all three seeds fixed** (a controlled experiment gave 1.9 points between two identical runs); the residual non-determinism comes from the GPU (`torch.use_deterministic_algorithms` is not set) |
| CAMERA | yes | all three metrics identical to 12 decimal places across runs (measured) |
| DIVIDE / CANDY / CorreGen | yes | re-runs are bit-identical |
| GCFAgg | yes | `setup_seed` is supplied by the dataset branch |

**We do not add seeding to SURE or ROLL** -- that would change the methods' default behaviour
and artificially shrink the error bars, which would look like cherry-picking. The across-seed
standard deviation **honestly includes** that instability, and it means something different
again from CAMERA's self-reported +/-std (which measures the data split) and DIVIDE's (which
measures model initialisation).

### 8.2 Four adapter-layer decisions (each to be stated in the reproducibility appendix)

1. **Each method's own preprocessing is preserved**, with the adapter explicitly calling the
   repository's own normalisation function (Section 4e).
2. **Information parity**: no method is told where the real mismatches are; CorreGen's
   `is_align` and ROLL's `label_aligned` receive "the right count at the wrong positions" (the
   standard assumption in the noisy-correspondence literature).
3. **But a method's own detection mechanism is never switched off** (Section 4i).
4. **The metric rule**: prefer the method's own summary line, otherwise average the last 5
   evaluations; **never take the best epoch**.

### 8.3 Known gaps

- **T4's seed counts are uneven**: the diagnostic was added halfway through the main block.
  CAMERA carries it on all 5 seeds, SURE and ROLL only on seeds 3 and 4, and ROLL not at all on
  Reuters. Completing it would mean re-running methods that are not reproducible and would
  change accuracy figures that are already final, so it is not completed and n is reported
  honestly in the table.
- **T5's two conventions contradict each other at Scene15/G1** (see Section 6); that cell is
  reported as inconclusive.
- **LandUse21 has only one main-block method**, so T3 is meaningless there.
- **GCFAgg's hyperparameters were not tuned for these datasets**; the original repository's
  modal configuration is used.

### 8.3b This file went through one consistency audit (2026-09-10)

After it was finalised, every number was reconciled against `runs/*.jsonl` one by one, which
found **3 severe, 4 important and 6 moderate** problems. All were corrected, with a record of
"an earlier draft read ..." left in place. The three severe ones were:

1. "high-missing classes **consistently** gain under MNAR-x (rho +0.11 to +0.34)" -- that range
   **excluded the Reuters data that refutes it** (Section 6);
2. "enabling CAMERA's realignment actually costs **-2.5 points**" -- from a **single cell**; the
   mean over 54 cells is -0.25 (Section 7.1, conclusion 4);
3. "G2 is exactly where SURE's AUC_rel is **lowest**" -- the lowest overall is G7's 0.519
   (Section 7.1, conclusion 5).

**The common pattern**: whenever the data contained a non-conforming object (ROLL, Reuters, G7,
LandUse21), the draft's ranges and wording tended to exclude it, and all three times in the
favourable direction. **A range must therefore always state which objects it covers**, and
words such as "across datasets" require checking every dataset first.

### 8.4 One methodological lesson

Two conclusions were overturned by later data (Section 7.1), and both times the root cause was
**an insufficient sample size compounded by a silent configuration error**. Pre-registering 5
seeds was right; dropping to 3 mid-project to save time cost two wrong conclusions in the
interim notes.
**A pre-registered reduction lever belongs on a secondary analysis, never on the cells that
carry a headline conclusion.**
