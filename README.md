# tclock

Donor-level inference for shifts in transcriptional timing in paired
time-course perturbation experiments.

A perturbation often changes the timing of a transcriptional programme: a
knockout delays a response, a drug stalls a differentiation. `tclock` measures
that as one number in units of time, for the design in which a few donors each
give a perturbed and a control sample at every timepoint. It

1. places each bulk or pseudobulk sample on a reference path built from the
   other donors, and estimates the paired difference in position with **the
   donor as the unit of replication**, an exact sign-flip test, and the smallest
   P value the design can give reported beside every P value;
2. tests whether the arms differ in something other than timing, by the
   **agreement in direction between donors** of the part of the difference that
   the path cannot express;
3. calibrates the profiles of a **pooled screen** against control cells
   resampled to the same number of cells.

Author: Ariana Rahman

## Install

```bash
pip install -e .            # numpy, scipy, pandas
pip install -e '.[dev]'     # and pytest
pytest -q                   # 40 tests
```

`requirements.txt` lists the exact versions with which the results of the paper
were produced, under Python 3.13; to work with those, run
`pip install -r requirements.txt` first. The tests also pass under Python 3.10
with numpy 1.26, scipy 1.15 and pandas 2.3.

## Use

The package works on a matrix of log expression, genes by samples, centred per
gene and then within donor. The example below builds a toy experiment with six
donors in which the perturbed samples are six hours behind their controls, and
runs both analyses. It takes a few seconds.

```python
import numpy as np
from tclock import make_path, place, estimate, deviation_vectors, alignment, alignment_p

rng = np.random.default_rng(1)
times = np.array([0.0, 24.0, 72.0, 168.0, 240.0])
donors = ["d1", "d2", "d3", "d4", "d5", "d6"]
n_genes = 3000

# A toy trajectory: every gene follows its own course between the timepoints.
knots = rng.normal(size=(n_genes, len(times))).cumsum(axis=1)

def state(t):
    return np.array([np.interp(t, times, k) for k in knots])

# Each donor gives a control and a perturbed sample at every timepoint. From
# 24 h onwards the perturbed sample is six hours behind its control.
samples, donor, time, arm = [], [], [], []
for d in donors:
    offset = rng.normal(scale=0.5, size=n_genes)          # the donor's own level
    for t in times:
        for a, delay in (("control", 0.0), ("perturbed", 6.0 if t > 0 else 0.0)):
            samples.append(state(t - delay) + offset
                           + rng.normal(scale=0.3, size=n_genes))
            donor.append(d); time.append(t); arm.append(a)
X = np.array(samples).T                                   # genes by samples
donor, time, arm = np.array(donor), np.array(time), np.array(arm)

# Centre every gene, then centre within donor.
X = X - X.mean(axis=1, keepdims=True)
for d in donors:
    X[:, donor == d] -= X[:, donor == d].mean(axis=1, keepdims=True)

# Place the samples of each donor on a path built from the other donors,
# with both arms pooled.
def held_out_path(d):
    ref = np.stack([X[:, (donor != d) & (time == t)].mean(axis=1) for t in times],
                   axis=1)
    return make_path(ref, times)

position = np.empty(len(donor))
for d in donors:
    position[donor == d], _ = place(held_out_path(d), X[:, donor == d])

# The paired shift, with the donor as the unit.
pert = (arm == "perturbed") & (time > 0)
ctrl = (arm == "control") & (time > 0)
print(estimate(position[pert], position[ctrl], cluster=donor[pert]))

# Do the donors share a difference that the path cannot express?
directions = []
for d in donors:
    V = deviation_vectors(held_out_path(d), X[:, pert & (donor == d)],
                          X[:, ctrl & (donor == d)])
    v = V.mean(axis=1)
    directions.append(v / np.linalg.norm(v))
U = np.column_stack(directions)
p, floor, exact = alignment_p(U)
print(f"agreement in direction {alignment(U):+.3f}, P = {p:.3f} (floor {floor:.3f})")
```

```
-5.68 [-6.31, -5.06] 95% t CI, 24/24 pairs in 6 units, p = 0.03125 (floor 0.03125)
agreement in direction -0.003, P = 0.750 (floor 0.031)
```

The delay is found, and the direction test, correctly, finds nothing beyond it.

`estimate` returns a `PairedResult` with `shift`, `ci_low`, `ci_high`,
`p_value`, `p_floor`, `n_pairs`, `n_units` and `same_direction`.

**Pass `cluster` whenever one donor contributes several pairs.** The differences
are then averaged within each donor, and the test and the interval are computed
on the donors. The exact two-sided sign-flip test cannot return less than
`2 / 2**n` for `n` donors: 0.25 for three, 0.031 for six, 0.016 for seven. A
result at that floor is as extreme as the design can show, and with three donors
no P value below 0.25 is possible.

When every donor is placed on the same path, `test_departure(path, treated,
control, cluster=...)` runs the direction test in one call, and `decompose`
gives the share of the mean difference that lies along the path.

### Pooled screens

In a pooled screen the profile of a perturbation is the sum of the cells that
carry its guide, and its position on the path depends on how many cells that is.
Score each perturbation against control groups of its own size:

```python
from tclock import PooledCalibration

# cells: the number of cells in each resampled control group
# values: the position (or residual) each of those groups received
cal = PooledCalibration.from_placements(cells, values, statistic="position")
z = cal.z(position_of_knockout, cells_in_knockout)
```

`scripts/run_screen.py` shows the whole procedure on a published screen.

## What to report

- the shift with its 95% interval on donor means;
- the exact P value together with the smallest value the design could give;
- the estimate against a pooled reference and against a control-only reference;
- the difference at every timepoint, because the mean over timepoints
  summarises a difference that is rarely constant.

## Limits

- **The size of a shift is less certain than its sign.** In the comparisons of
  the paper, every estimate whose interval excluded zero kept its sign against
  either reference and with 200 to 5000 genes, while its size changed by up to
  2.6-fold with the number of genes.
- **The reference matters.** A path built from both arms makes the sign-flip
  test exact, but it runs between the arms, and in simulation it overstated a
  constant delay by 9 to 18% on a ten-day T-cell course and by up to 40% on a
  one-day monocyte course. A path built from the control arm alone was within
  4%. Where the two disagree on size, the control-only estimate is the better
  guide.
- **A position is a time along the sampled path.** Control samples of held-out
  donors were placed at their sampling times (rank correlation 0.97 to 0.98 in
  nine series). With a sample's own timepoint removed from the path, about half
  were placed between the neighbouring timepoints and the rest on one of them,
  with a mean error of 31% of the gap. RAPToR's spline reference was no closer,
  and on the comparisons of the paper it gave shifts of the same sign and of
  different size. Sample the window in which the arms are expected to differ.
- **Distance from the path is not a test of a departure.** Against a
  control-only path the perturbed arm is further from the path by construction,
  and against either path a pure delay changes the distance. Use the direction
  test.
- **The direction test needs a pooled path and at least six donors**, and it
  cannot tell a departure from a delay along a bend of the trajectory that falls
  between two sampled timepoints.
- A path ends at its last timepoint, so differences there are understated.

## Reproducing the paper

Every table and figure of the paper is written by a script in `scripts/` from
the files deposited by the original authors. Put those files in one folder,
`data/` at the top of the repository or the folder named by `TCLOCK_DATA`, under
the names they have in GEO:

| Series | File | Used for |
|---|---|---|
| GSE266618 | `GSE266618_counts.csv.gz`, `GSE266618_series_matrix.txt.gz` | RHOG knockout, CAR T cells |
| GSE272885 | `GSE272885_02a_dkotrna_txcounts.txt.gz` | NR4A1, SOCS3 and double knockout, CAR T cells |
| GSE305767 | `GSE305767_allSample_raw_counts.txt.gz` | GSK-J4, motor neuron differentiation |
| GSE209876 | `GSE209876_RAW.tar`, unpacked into `GSE209876_RAW/` | Rab35 siRNA, hepatocytes |
| GSE165998 | `GSE165998_Raw_counts_matrix.txt.gz` | DMOG, monocytes |
| GSE231458 | `GSE231458_all_samples.fragments_per_gene.txt.gz` | oleic acid, CD4 T cells |
| GSE168126 | `GSE168126_Raw_counts_matrix.txt.gz` | NICD3, airway epithelium |
| GSE263761 | the nine `GSE263761_CROPseq_KO150_*_filtered_feature_bc_matrix.h5` | pooled screen, macrophages |
| GSE210498 | `GSE210498_counts_JUNB_WT_Mut_RNA_seq.txt.gz` | a series examined and not included |
| Traxler et al. 2025 | `S05_CROP-seq_large.xlsx` from https://medical-epigenomics.org/papers/traxler2025/ | published results of the screen |

Run the scripts from the top of the repository, after `pip install -e .`:

```bash
export PYTHONPATH=scripts
python scripts/run_estimates.py
```

| Script | Writes to `results/` | In the paper |
|---|---|---|
| `dataset_summary.py` | `datasets.csv` | Table 1, Table S1 |
| `run_estimates.py` | `estimates.csv`, `per_timepoint.csv`, `unit_shifts.csv` | Fig. 3, Tables S2, S3, S8 |
| `placements.py` | `placements.csv`, `path_projection.csv` | Fig. 1, Fig. S1 |
| `pooled.py` | `pooled.csv` | Supplementary Section S2, the two CAR T-cell studies combined |
| `donor_correlation.py` | `donor_correlation.csv` | Table S5 |
| `read_depth.py` | `read_depth.csv` | Table S9 |
| `coverage_sweep.py` | `coverage_sweep.csv` | Fig. 2a,b, Table S4 |
| `recovery.py` | `recovery.csv`, `timepoint_spacing.csv` | Fig. 2c,d, Tables S6, S7 |
| `departure_benchmark.py` | `departure_benchmark.csv` | Fig. 4a, Table S10 |
| `run_departure.py` | `departure.csv` | Fig. 4b,c, Table S11 |
| `reference_span.py` | `reference_span.csv` | Supplementary Section S4 |
| `compare_cellalign.py`, `cellalign.R` | `cellalign_comparison.csv`; with `null`, `cellalign_nulls.csv` | Fig. 5, Table S12 |
| `compare_genes2genes.py` | `genes2genes_comparison.csv` | Table S12 |
| `mixed_models.py`, `mixed_models.R` | `mixed_models.csv` | Table S15 |
| `second_trajectory.py` | `second_trajectory.csv`, `second_trajectory_recovery.csv` | Table S16 |
| `compare_raptor.py`, `raptor.R` | `raptor_comparison.csv`, `raptor_positions.csv`; with `held_out`, `raptor_held_out.csv` | Tables S17, S18 |
| `held_out_timepoint.py` | `held_out_timepoint.csv`, `held_out_timepoint_summary.csv` | Table S18 |
| `run_screen.py` | `screen_positions.csv`, `screen_scores.csv`, `screen_summary.csv` | Fig. 6, Table S13 |
| `screen_published.py` | `screen_vs_published.csv`, `screen_published_sets.csv` | Fig. 6c, Table S14 |
| `unpaired_clones.py` | `unpaired_clones.csv` | Supplementary Section S7 |
| `figure1_method.py` to `figure6_screen.py`, `figureS1_timepoints.py` | `figures/`, as PDF, PNG and TIFF | Figs 1 to 6, Fig. S1 |
| `make_tables.py` | `tables/` | the supplementary tables, in LaTeX |

`datasets.py` loads the seven series into one shape, `simulate.py` builds the
simulated experiments, and `figstyle.py` holds the style of the figures. The
result tables the paper was written from are in `results/`, so the figure and
table scripts run as the repository stands. When regenerating, run
`run_estimates.py` before `pooled.py`, `run_screen.py` before
`screen_published.py`, and `held_out_timepoint.py` before
`compare_raptor.py held_out`.

Every script fixes its seed, so a rerun reproduces the tables. The simulation
scripts (`coverage_sweep.py`, `recovery.py`, `departure_benchmark.py`,
`mixed_models.py` and `second_trajectory.py`) are the slow ones and can take
hours on one core; set `N_PROC` to the number of cores to run their cells in
parallel, and `OMP_NUM_THREADS=1` so that the processes do not compete for the
same cores. The figure
scripts need matplotlib and Pillow, `run_screen.py` needs h5py, and
`screen_published.py` needs openpyxl.

### cellAlign and Genes2Genes

`compare_cellalign.py` calls `cellalign.R`, which needs R with cellAlign.
cellAlign is not on CRAN; install it from its source:

```bash
conda create -y -n r --override-channels -c conda-forge \
    r-base=4.3 r-ggplot2 r-reshape2 r-pheatmap r-dtw r-rcpp
curl -sL https://codeload.github.com/shenorrLab/cellAlign/tar.gz/refs/heads/master | tar xz
conda run -n r R CMD INSTALL cellAlign-master
```

Set `TCLOCK_RSCRIPT` to that environment's `Rscript` if it is not the one on
your path. The offsets in the paper were produced with R 4.3.3, cellAlign 0.1.0
and dtw 1.23.1.

`compare_genes2genes.py` needs Python 3.10 and `anndata==0.10.8`:

```bash
conda create -y -n g2g --override-channels -c conda-forge python=3.10
conda run -n g2g pip install 'genes2genes==0.2.0' 'anndata==0.10.8'
```

The alignments in the paper were produced with Python 3.10.22, genes2genes
0.2.0, anndata 0.10.8, numpy 1.26.4, pandas 2.3.3 and scipy 1.15.3.

### Mixed models and RAPToR

`mixed_models.py` calls `mixed_models.R`, which needs R with lme4, lmerTest
and pbkrtest:

```bash
conda create -y -n rstat --override-channels -c conda-forge \
    r-base r-lme4 r-lmertest r-pbkrtest
```

The table in the paper was produced with R 4.6.2, lme4 2.1.0, lmerTest 3.2.1
and pbkrtest 0.5.5.

`compare_raptor.py` calls `raptor.R`, which needs R with RAPToR. RAPToR is not
on CRAN; install it from its source:

```bash
conda create -y -n raptor --override-channels -c conda-forge -c bioconda \
    r-base=4.5 'bioconductor-limma>=3.60' r-ica r-mgcv r-data.table r-rlang \
    r-beeswarm r-rdpack r-r.rsp
curl -sL https://codeload.github.com/LBMC/RAPToR/tar.gz/refs/heads/master | tar xz
conda run -n raptor R CMD INSTALL RAPToR-master
```

The tables in the paper were produced with R 4.5.3, RAPToR 1.2.1, mgcv 1.9.4
and limma 3.68.5. For either script, set `TCLOCK_RSCRIPT` to the `Rscript` of
its environment.

## Layout

```
src/tclock/    path.py        the reference path and placement
               estimate.py    the paired shift, its exact test and its interval
               departure.py   the direction test and the share along the path
               calibrate.py   calibration for pooled screens
tests/         40 unit tests
scripts/       one script per table and figure of the paper
results/       the tables those scripts wrote
requirements.txt   the package versions used for the paper
```

`figures/` and `tables/` are written when the figure and table scripts are run,
and are not kept in the repository.

## Archive

Releases are archived on Zenodo. Version 0.1.0 is at
https://doi.org/10.5281/zenodo.25673253, and that record links to later
versions. The paper names the version it was written from.

## Licence

MIT. See `LICENSE`.
