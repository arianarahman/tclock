"""One row per comparison: what was loaded and what was kept.

Writes results/datasets.csv, the table of samples, units, timepoints and genes
behind every comparison.

Author: Ariana Rahman
"""
import os

import pandas as pd

from datasets import comparisons

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")

if __name__ == "__main__":
    rows = []
    for c in comparisons():
        m = c.meta
        rows.append(dict(
            dataset=c.label, accession=c.accession, samples=len(m),
            units=m.unit.nunique(),
            perturbed_samples=int((m.arm == c.treated).sum()),
            control_samples=int((m.arm == c.control).sum()),
            reference_timepoints=", ".join(f"{t:g}" for t in c.times),
            paired_timepoints=", ".join(f"{t:g}" for t in c.paired_times),
            time_unit=c.time_unit, span=c.span, genes_kept=len(c.L)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "datasets.csv"), index=False)
