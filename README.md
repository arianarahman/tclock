# tclock

Donor-level inference for perturbation effects measured along a transcriptional trajectory.

Author: Ariana Rahman

A perturbation is often read as a displacement along a reference trajectory, in pseudotime or in real hours. `tclock` computes that displacement for paired samples and, more to the point, does the inference on it correctly. Two things in current practice are wrong, and this package is built around fixing them.

- **The unit of replication is the donor, not the pair.** Timepoints within one donor share that donor's response, so six pairs from three donors carry three units of information. Over 150 simulated experiments per design, four interval methods cover between 0.75 and 0.91 where 0.95 is claimed, and they differ from one another by two or three points: the interval method was never the problem. Clustering by donor restores coverage to 0.89 to 0.97, at the cost of an exact permutation floor of 2/2^n.
- **The off-path distance should not be tested.** With seven donors and a fair reference it rejects on a comparison containing no perturbation 90% of the time, on a pure delay 100% of the time, and on a large genuine departure only 10% of the time. Power that falls as the effect grows is the signature of a statistic measuring the wrong quantity. `test_departure` replaces it with the agreement in direction between per-donor deviation vectors, which is exact under a sign-flip null and invariant to the magnitudes that bias the distance.

## Install

```bash
pip install -e ".[dev]"
pytest
```

Requires Python 3.9 or later, with NumPy, SciPy and pandas. The test suite has 36 cases and runs in a few seconds.

## Use

```python
from tclock import make_path, place, estimate, test_departure, decompose

path = make_path(X_reference, times, n_genes=2000)        # held-out donors, arms pooled
result = estimate(path, X_treated, X_control, cluster=donors)
print(result.shift, result.ci, result.p)

dep = test_departure(path, X_treated, X_control, cluster=donors)
print(dep.alignment, dep.p)                               # needs six or more donors
```

Two options change the answer and are exposed rather than hidden. `center_genes` is `False` by default, which keeps the estimate scale-free and is what every bulk result uses; set it `True` for pooled single-cell profiles. `reference_arms` may be `"pooled"` or `"control"`; **use `"pooled"`**, because against a control-only path the perturbed samples are further off by construction and every residual comparison becomes significant for that reason alone.

## Reading the two numbers

`estimate` returns a position shift, in the units of the reference times. `test_departure` asks separately whether the perturbed samples left the trajectory. Three rules come out of the simulations and the datasets:

1. Report the clustered interval first and the permutation p value beside it as the assumption-free bound. Below six donors that p value cannot fall under 0.25 whatever the effect, so a three-donor experiment makes a statement about the sampled pairs and not about donors.
2. The estimator understates. A true shift of 3, 6, 12, 24 and 48 hours is recovered as 44%, 52%, 63%, 77% and 71% of the truth, so quote the measured value with that curve beside it.
3. Read `decompose`'s along-path share against `k/d`, never raw. The path spans at most as many dimensions as it has timepoints, out of thousands of genes, so an unrelated direction is already 88% to 99% off-path. The enrichment over `k/d` is the usable quantity.

## When the method applies

- Reference intervals no larger than the shift you hope to detect. With a 12 hour shift injected, 0/72/240 hours recovers none of it while 0/24/72 hours recovers 72%. The number of timepoints is not the condition; the spacing is.
- Both arms from the same cell source, and the control carrying the same manipulation. Transfection alone moves the clock as far as a knockdown does, in the other direction.
- The reference built from the same cells as the samples placed on it. A dense path from a different cell system places a study's own 24 hour controls at 1.2 hours.
- Six or more donors, if the departure test is to be used at all.
- For pooled single-cell profiles, enough cells rather than enough reads. Downsampling to roughly 25,000 reads per sample leaves the effect intact, while profiles built from tens of cells invert: calibrate against hundreds of resampled control groups of matched size with `PooledCalibration`.

## Layout

| Path | What it holds |
|---|---|
| `src/tclock/path.py` | the reference trajectory and the placement of samples on it |
| `src/tclock/estimate.py` | paired differences, clustered intervals, exact sign-flip tests |
| `src/tclock/departure.py` | the direction-based departure test and the corrected decomposition |
| `src/tclock/calibrate.py` | calibration of pooled-screen profiles against matched control groups |
| `tests/` | 36 tests covering the stated invariances, the permutation floors and the decomposition |
| `scripts/` | one script per table, each fixing a seed so the tables reproduce exactly |
| `results/` | the tables themselves, as committed |

## Reproducing the tables

Every script expects the published count matrices in a directory given by the `RAW` environment variable, downloads not included. The accessions are GSE266618, GSE272885, GSE305767, GSE209876, GSE165998, GSE231458, GSE168126, GSE263761 and GSE263759, all from the NCBI Gene Expression Omnibus. `scripts/compare_cellalign.py` additionally needs R with the cellAlign package, and `scripts/compare_genes2genes.py` needs Python 3.10 with `anndata==0.10.8`.

## Citation

Rahman A, Islam MT. Donor-level inference for perturbation effects measured along a transcriptional trajectory. Manuscript in preparation, 2026.
