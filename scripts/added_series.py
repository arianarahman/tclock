"""The estimator applied, unchanged, to series chosen by their design.

The twelve comparisons of the primary analysis come from series that were at
hand while the method was built. To see the method on data that had no part in
that, the sample sheets of 807 GEO series were read for their design (human,
RNA-seq, 30 to 300 samples), and a series was taken when at least six donors
each gave a perturbed and a control sample at three or more common timepoints
of a time course with four or more. Of the 28 series whose sheets showed
donors, timepoints and arms, nine met the rule; results/added_series_rule.csv
gives the outcome for each. Three of the nine are in the primary analysis
(GSE165998, GSE231458, GSE168126). One is a circadian time course
(GSE205677), on which a position is not unique because the path returns on
itself, and was left out for that reason before it was run. The other five
are analysed here:

    GSE129486   synovial fibroblasts of seven patients, TNF with IL-17A at
                1 or 10 ng/mL against TNF alone, nine timepoints in 24 h
    GSE146532   bronchial epithelial cells of fifteen subjects, rhinovirus 1A
                against mock infection, four timepoints
    GSE327348   macrophages of six donors, SM14 against its vehicle, LPS
                against untreated cells, and vehicle against untreated cells,
                five timepoints
    GSE210223   bronchial epithelial cultures of fourteen donors, SARS-CoV-2
                against mock inoculation, four timepoints in 14 days
    GSE299837   the same design in nine further donors

The comparisons were written down before any was run, each perturbed arm
against the control its authors gave it, and every one is reported. All
settings are those of the primary analysis.

Writes to results/, with the layout of the table each mirrors:

    added_estimates.csv, added_per_timepoint.csv, added_unit_shifts.csv
                                      as run_estimates.py
    added_departure.csv               as run_departure.py
    added_held_out_timepoint.csv, added_held_out_timepoint_summary.csv
                                      as held_out_timepoint.py

and, with the argument raptor (needs R with RAPToR, see README),

    added_raptor_comparison.csv, added_raptor_positions.csv,
    added_raptor_held_out.csv, added_raptor_components.csv
                                      as compare_raptor.py

Author: Ariana Rahman
"""
import os
import sys

import pandas as pd

from datasets import added_comparisons
from run_estimates import OUT, run as run_estimates
from run_departure import run as run_departure
from held_out_timepoint import known_time, by_series


def save(table, name):
    table.to_csv(os.path.join(OUT, f"added_{name}.csv"), index=False)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1:] == ["raptor"]:
        from compare_raptor import compare, components, held_out
        summary, positions = compare(added_comparisons())
        save(summary, "raptor_comparison")
        save(positions, "raptor_positions")
        held_out(added_comparisons, "added_")
        save(components(added_comparisons()), "raptor_components")
        sys.exit()
    estimates, by_time, by_unit = run_estimates(list(added_comparisons()))
    save(estimates, "estimates")
    save(by_time, "per_timepoint")
    save(by_unit, "unit_shifts")
    print()
    save(pd.DataFrame([run_departure(c, mode) for c in added_comparisons()
                       for mode in ("pooled", "control")]), "departure")
    d = known_time(added_comparisons)
    save(d.round(4), "held_out_timepoint")
    s = by_series(d)
    save(s, "held_out_timepoint_summary")
    print()
    print(s.T.to_string())
