"""The screen scores against the numbers its own authors published.

Traxler et al. give, in their supplementary table S5, two per-knockout results
that were derived without reference to a trajectory. The first is differential
expression against wild-type cells for the knockouts whose cells their Mixscape
classification could tell apart from controls, 28 of the library. The second is
the set of knockouts a classifier could recognise from the transcriptome at each
timepoint: 25 at six hours and 12 at twenty-four.

Each is compared with the calibrated position and residual scores across every
knockout scored, so nothing is selected after the fact. Writes
results/screen_vs_published.csv, and results/screen_published_sets.csv with
each knockout's membership of those sets, which the screen figure reads.

Needs S05_CROP-seq_large.xlsx from the supplementary website of that paper
(https://medical-epigenomics.org/papers/traxler2025/) in the data folder.

Author: Ariana Rahman
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "results")
DATA = os.environ.get("TCLOCK_DATA", os.path.join(HERE, "data"))
S5 = os.path.join(DATA, "S05_CROP-seq_large.xlsx")


def published():
    dea = pd.read_excel(S5, sheet_name="DEA_KO_effect_in_time_points",
                        keep_default_na=False, na_values=[""])
    rna = dea[(dea["Assay"] == "RNA") & (dea["Adjusted P-value"] < 0.05)]
    detectable = sorted(dea["KO"].unique())
    de_genes = rna.groupby("KO")["Gene"].nunique()
    sets = {}
    for label, sheet in (("recognised at 6 h", "crossprediction_Listeria_6h"),
                         ("recognised at 24 h", "crossprediction_Listeria_24h")):
        x = pd.read_excel(S5, sheet_name=sheet, index_col=0)
        sets[label] = [i.replace(" KO", "") for i in x.index]
    return detectable, de_genes, sets


if __name__ == "__main__":
    S = pd.read_csv(os.path.join(OUT, "screen_scores.csv"), index_col=0,
                    keep_default_na=False, na_values=[""])
    detectable, de_genes, sets = published()
    S["de_genes"] = de_genes.reindex(S.index)
    S["detectable"] = S.index.isin(detectable)
    sets["differential expression reported"] = detectable
    rows = []
    for score, col in (("position", "Z_position"), ("residual", "Z_residual")):
        mag = S[col].abs()
        for label, members in sets.items():
            inside = mag[S.index.isin(members)]
            outside = mag[~S.index.isin(members)]
            u = stats.mannwhitneyu(inside, outside, alternative="greater")
            rows.append(dict(score=score, comparison=f"{label}, against the rest",
                             n_in=len(inside), n_out=len(outside),
                             median_in=round(float(inside.median()), 3),
                             median_out=round(float(outside.median()), 3),
                             statistic="Mann-Whitney U, one-sided",
                             value=round(float(u.statistic), 1),
                             p_value=float(u.pvalue)))
        d = S[S.detectable & S.de_genes.notna()]
        r = stats.spearmanr(d[col].abs(), d.de_genes)
        rows.append(dict(score=score,
                         comparison="genes differentially expressed, within the "
                                    "knockouts that have any reported",
                         n_in=len(d), n_out=0, median_in=np.nan,
                         median_out=np.nan, statistic="Spearman rho",
                         value=round(float(r.statistic), 3),
                         p_value=float(r.pvalue)))
        filled = S.de_genes.fillna(0)
        r = stats.spearmanr(mag, filled)
        rows.append(dict(score=score,
                         comparison="genes differentially expressed, all "
                                    "knockouts, none reported counted as zero",
                         n_in=len(S), n_out=0, median_in=np.nan,
                         median_out=np.nan, statistic="Spearman rho",
                         value=round(float(r.statistic), 3),
                         p_value=float(r.pvalue)))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "screen_vs_published.csv"), index=False)
    pd.DataFrame({
        "target": S.index,
        "differential_expression_reported": S.detectable.values,
        "genes_differentially_expressed": S.de_genes.values,
        "recognised_6h": S.index.isin(sets["recognised at 6 h"]),
        "recognised_24h": S.index.isin(sets["recognised at 24 h"]),
    }).to_csv(os.path.join(OUT, "screen_published_sets.csv"), index=False)
    pd.set_option("display.width", 220, "display.max_colwidth", 80)
    print(R.to_string(index=False))
    top = S.reindex(S.Z_residual.abs().sort_values(ascending=False).index).head(10)
    print("\nten largest residual scores, and whether the authors recognise them "
          "at 24 h:")
    print(top.assign(recognised=top.index.isin(sets["recognised at 24 h"]))[
        ["Z_residual", "Z_position", "de_genes", "recognised"]].round(2).to_string())
