"""Write the LaTeX tables of the supplement from the result tables.

Every number in the supplementary tables is read from the CSV files that the
analysis scripts write, so nothing is retyped.

Author: Ariana Rahman
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.environ.get("TCLOCK_RESULTS", os.path.join(HERE, "results"))
OUT = os.environ.get("TCLOCK_TABLES", os.path.join(HERE, "tables"))

NAMES = {
    "GSE266618 CD8 RHOG knockout": "RHOG knockout, CD8",
    "GSE266618 CD4 RHOG knockout": "RHOG knockout, CD4",
    "GSE272885 NR4A1 knockout": "NR4A1 knockout",
    "GSE272885 SOCS3 knockout": "SOCS3 knockout",
    "GSE272885 NR4A1+SOCS3 knockout": "NR4A1 + SOCS3 knockout",
    "GSE305767 motor neurons, GSK-J4": "GSK-J4",
    "GSE209876 hepatocytes, Rab35 vs scrambled": "Rab35 vs scrambled siRNA",
    "GSE209876 hepatocytes, scrambled vs mock": "Scrambled siRNA vs lipid only",
    "GSE209876 hepatocytes, Rab35 vs mock": "Rab35 siRNA vs lipid only",
    "GSE165998 monocytes, DMOG": "DMOG",
    "GSE231458 CD4 T cells, oleic acid": "Oleic acid",
    "GSE231458 CD4 T cells, oleic acid, with the unlisted donor":
        "Oleic acid, ten donors",
    "GSE168126 airway epithelium, NICD3": "NICD3",
}
ORDER = list(NAMES)
ADDED = {
    "GSE129486 fibroblasts, IL-17A 1 ng/mL with TNF":
        ("IL-17A 1 ng/mL with TNF vs TNF", "GSE129486"),
    "GSE129486 fibroblasts, IL-17A 10 ng/mL with TNF":
        ("IL-17A 10 ng/mL with TNF vs TNF", "GSE129486"),
    "GSE146532 bronchial epithelium, rhinovirus":
        ("Rhinovirus vs mock infection", "GSE146532"),
    "GSE327348 macrophages, SM14 vs vehicle":
        ("SM14 vs vehicle", "GSE327348 Veh"),
    "GSE327348 macrophages, LPS vs untreated":
        ("LPS vs untreated", "GSE327348 Unt"),
    "GSE327348 macrophages, vehicle vs untreated":
        ("Vehicle vs untreated", "GSE327348 Unt"),
    "GSE210223 bronchial epithelium, SARS-CoV-2":
        ("SARS-CoV-2 vs mock, first donors (days)", "GSE210223"),
    "GSE299837 bronchial epithelium, SARS-CoV-2":
        ("SARS-CoV-2 vs mock, further donors (days)", "GSE299837"),
}
FILES = {
    "GSE266618": ("GSE266618\\_counts.csv.gz", 3),
    "GSE272885": ("GSE272885\\_02a\\_dkotrna\\_txcounts.txt.gz", 6),
    "GSE305767": ("GSE305767\\_allSample\\_raw\\_counts.txt.gz", 6),
    "GSE209876": ("GSE209876\\_RAW.tar", 9),
    "GSE165998": ("GSE165998\\_Raw\\_counts\\_matrix.txt.gz", 7),
    "GSE231458": ("GSE231458\\_all\\_samples.fragments\\_per\\_gene.txt.gz", 9),
    "GSE168126": ("GSE168126\\_Raw\\_counts\\_matrix.txt.gz", 6),
}


def read(name):
    return pd.read_csv(os.path.join(RESULTS, name))


def num(x, nd=2, plus=False):
    """A number in math mode, so that the minus sign is a minus sign."""
    if pd.isna(x):
        return "--"
    s = f"{x:+.{nd}f}" if plus else f"{x:.{nd}f}"
    if float(s) == 0 and s.startswith(("-", "+")) and not plus:
        s = s[1:]
    return f"${s}$"


def interval(r, nd=2, low="ci_low", high="ci_high", est="shift"):
    return (f"{num(r[est], nd, True)} [{num(r[low], nd, True)}, "
            f"{num(r[high], nd, True)}]")


def pval(p):
    if pd.isna(p):
        return "--"
    if p >= 0.095:
        return f"{p:.2f}"
    if p >= 0.001:
        return f"{p:.3f}" if p >= 0.01 else f"{p:.4f}"
    mant, exp = f"{p:.1e}".split("e")
    return f"${mant}\\times10^{{{int(exp)}}}$"


def write(name, spec, header, rows, note=None, size="\\footnotesize",
          colsep="3.5pt"):
    lines = [size + "\\sffamily", f"\\setlength{{\\tabcolsep}}{{{colsep}}}",
             f"\\begin{{tabular}}{{{spec}}}", "\\toprule", header + "\\\\",
             "\\midrule"]
    rule = ("\\addlinespace", "\\midrule", "\\cmidrule")
    lines += [r if r.startswith(rule) else r + "\\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    if note:
        lines += ["", "\\vspace{2pt}", "{\\footnotesize\\sffamily " + note + "}"]
    with open(os.path.join(OUT, name + ".tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", name)


def datasets():
    d = read("datasets.csv").set_index("dataset")
    rows = []
    for k in ORDER:
        if k not in d.index:
            continue
        r = d.loc[k]
        f, m = FILES[r.accession]
        unit = "h" if r.time_unit == "hours" else "d"
        rows.append(" & ".join([
            NAMES[k], r.accession, f"\\texttt{{{f}}}", str(r.samples),
            str(r.units), f"{r.reference_timepoints} {unit}",
            f"{r.paired_timepoints} {unit}", str(m), f"{r.genes_kept:,}"]))
    write("s1_datasets", "@{}llp{63mm}rrllrr@{}",
          "Comparison & Series & Supplementary file used & Samples & Units & "
          "Reference times & Paired times & $m$ & Features",
          rows, colsep="2.6pt")


def estimates():
    e = read("estimates.csv")
    e = e[(e.statistic == "position") & (e.units == "donor")]

    def cell(k, ref, rule, genes):
        r = e[(e.dataset == k) & (e.reference == ref) & (e.timepoints == rule)
              & (e.n_genes == genes)]
        if not len(r):
            return "--"
        r = r.iloc[0]
        nd = 2
        return interval(r, nd)

    rows = []
    for k in ORDER:
        if k not in set(e.dataset):
            continue
        unit = e[e.dataset == k].time_unit.iloc[0]
        rows.append(" & ".join([
            NAMES[k] + (" (h)" if unit == "hours" else " (d)"),
            cell(k, "pooled", "all paired timepoints", 2000),
            cell(k, "pooled", "after baseline", 2000),
            cell(k, "pooled", "late timepoints", 2000),
            cell(k, "control", "all paired timepoints", 2000),
            cell(k, "pooled", "all paired timepoints", 200),
            cell(k, "pooled", "all paired timepoints", 500),
            cell(k, "pooled", "all paired timepoints", 5000)]))
    write("s3_sensitivity", "@{}llllllll@{}",
          "Comparison & Primary & After baseline & Later timepoints & "
          "Control-only reference & 200 genes & 500 genes & 5000 genes",
          rows)

    p = e[(e.reference == "pooled") & (e.timepoints == "all paired timepoints")
          & (e.n_genes == 2000)].set_index("dataset")
    rows = []
    for k in ORDER:
        if k not in p.index:
            continue
        r = p.loc[k]
        rows.append(" & ".join([
            NAMES[k], "h" if r.time_unit == "hours" else "d",
            interval(r), num(100 * r["shift"] / r.span, 1, True),
            f"{int(r.same_direction)}/{int(r.n_pairs)}", str(int(r.n_units)),
            pval(r.p_value), pval(r.p_floor)]))
    write("s2_primary", "@{}lllrrrrr@{}",
          "Comparison & Unit & Shift [95\\% interval] & \\% of span & "
          "Pairs & Units & Exact $P$ & Floor", rows)


def per_timepoint():
    d = read("per_timepoint.csv")
    rows = []
    for k in ORDER:
        g = d[d.dataset == k]
        if k.endswith("unlisted donor") or not len(g):
            continue
        for i, r in enumerate(g.itertuples()):
            rows.append(" & ".join([
                NAMES[k] if i == 0 else "",
                f"{r.time:g} {'h' if r.time_unit == 'hours' else 'd'}",
                num(r.control_position), num(r.treated_position),
                num(r.mean_difference, 2, True), num(r.sd),
                f"{int(r.same_direction_as_mean)}/{int(r.n_units)}",
                num(r.at_an_end)]))
        rows.append("\\addlinespace[2pt]")
    write("s8_per_timepoint", "@{}llrrrrrr@{}",
          "Comparison & Timepoint & Control & Perturbed & Difference & SD & "
          "Same sign & At an end", rows[:-1])


def read_depth():
    d = read("read_depth.csv")
    rows = []
    for rule in ("all paired timepoints", "late timepoints"):
        g = d[d.timepoints == rule]
        for i, r in enumerate(g.itertuples()):
            rows.append(" & ".join([
                ("Every paired timepoint" if rule.startswith("all")
                 else "72 and 168 h") if i == 0 else "",
                f"{r.median_reads / 1e6:.2f}", str(r.draws),
                f"{num(r.shift, 2, True)} [{num(r.ci_low, 2, True)}, "
                f"{num(r.ci_high, 2, True)}]",
                f"{int(r.intervals_excluding_zero)}/{int(r.draws)}"]))
        rows.append("\\addlinespace[2pt]")
    write("s9_read_depth", "@{}lrrlr@{}",
          "Pairs & Median reads (millions) & Draws & "
          "Mean shift [mean interval] (h) & Intervals excluding zero",
          rows[:-1])


def donor_correlation():
    d = read("donor_correlation.csv")
    rows = [" & ".join([NAMES[r.dataset], str(r.n_donors), str(r.n_pairs),
                        num(r.intraclass_correlation, 2, True),
                        pval(r.permutation_p), num(r.width_pairs_as_units),
                        num(r.width_donor_as_unit)]) for r in d.itertuples()]
    write("s5_donor_correlation", "@{}lrrrrrr@{}",
          "Comparison & Donors & Pairs & ICC & Permutation $P$ & "
          "Width, pairs as units & Width, donor as unit", rows)


def coverage():
    d = read("coverage_sweep.csv")
    rows = []
    for (shift, n), g in d.groupby(["true_shift", "n_donors"], sort=False):
        for i, r in enumerate(g.itertuples()):
            rows.append(" & ".join([
                f"{num(shift, 0)} h, {n} donors" if i == 0 else "",
                f"{r.donor_spread_h:g}", num(r.intraclass_correlation),
                num(r.target, 2, True),
                num(r.coverage_donor_as_unit, 3),
                num(r.coverage_pairs_as_units, 3),
                num(r.coverage_pairs_percentile, 3),
                num(r.coverage_pairs_bca, 3),
                num(r.coverage_pairs_permutation, 3),
                num(r.width_donor_as_unit), num(r.width_pairs_as_units),
                num(r.signflip_rejects_donor_as_unit, 3),
                num(r.signflip_rejects_pairs_as_units, 3)]))
        rows.append("\\addlinespace[2pt]")
    write("s4_coverage", "@{}lrrrrrrrrrrrr@{}",
          "Shift, donors & $\\tau$ (h) & ICC & Target (h) & "
          "\\multicolumn{5}{c}{Coverage of the 95\\% interval} & "
          "\\multicolumn{2}{c}{Mean width (h)} & "
          "\\multicolumn{2}{c}{Sign-flip $P\\le0.05$}\\\\\n"
          "\\cmidrule(lr){5-9}\\cmidrule(lr){10-11}\\cmidrule(l){12-13}\n"
          " & & & & Donor, $t$ & Pair, $t$ & Pair, perc. & Pair, BCa & "
          "Pair, inv. & Donor & Pair & Donor & Pair", rows[:-1])


def recovery():
    d = read("recovery.csv")
    labels = ["24 h", "72 h", "168 h", "240 h", "after 0 h"]
    rows = []
    for ref, name in (("pooled", "Both arms pooled"), ("control", "Control arm only")):
        for i, (shift, g) in enumerate(d[d.reference == ref].groupby(
                "true_shift", sort=False)):
            g = g.set_index("pairs_at")
            cells = [name if i == 0 else "", num(shift, 0)]
            for lab in labels:
                cells.append(f"{num(g.loc[lab].estimated, 1, True)} "
                             f"({100 * g.loc[lab].recovered:.0f}\\%)")
            cells.append(f"{100 * g.loc['after 0 h'].on_a_timepoint:.0f}\\%")
            rows.append(" & ".join(cells))
        rows.append("\\addlinespace[2pt]")
    write("s6_recovery", "@{}lrrrrrrr@{}",
          "Reference & True shift (h) & At 24 h & At 72 h & At 168 h & "
          "At 240 h & All four & On a timepoint", rows[:-1])

    d = read("timepoint_spacing.csv")
    rows = []
    for name, g in d.groupby("reference_times", sort=False):
        g = g.set_index("n_donors")
        rows.append(" & ".join(
            [name + " h", g.pairs_at.iloc[0] + " h"]
            + [f"{num(g.loc[n].estimated, 1, True)} "
               f"({100 * g.loc[n].recovered:.0f}\\%)" for n in (3, 6)]
            + [f"{100 * g.loc[n].interval_excludes_zero:.0f}\\%" for n in (3, 6)]
            + [f"{100 * g.loc[n].on_a_timepoint:.0f}\\%" for n in (3, 6)]))
    write("s7_spacing", "@{}llrrrrrr@{}",
          "Reference timepoints & Pairs at & "
          "\\multicolumn{2}{c}{Estimate (h), share recovered} & "
          "\\multicolumn{2}{c}{Interval excludes zero} & "
          "\\multicolumn{2}{c}{Samples on a timepoint}\\\\\n"
          "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(l){7-8}\n"
          " & & 3 donors & 6 donors & 3 donors & 6 donors & 3 donors & 6 donors",
          rows)


def departure():
    d = read("departure_benchmark.csv")
    label = {"identical arms": "Identical arms",
             "timing differs by donor": "Donors differ in timing, no shift on average",
             "delay": "Delay of 12 h",
             "delay, unsampled bend": "Delay of 12 h along an unsampled bend",
             "departure 0.1": "Departure of 0.1",
             "departure 0.2": "Departure of 0.2",
             "delay and departure": "Delay of 12 h and departure of 0.2"}
    rows = []
    for case in label:
        g = d[d.case == case].set_index("reference")
        rows.append(" & ".join(
            [label[case]]
            + [num(g.loc[r].mean_residual_difference, 4, True)
               for r in ("pooled", "control")]
            + [num(g.loc[r].residual_test_rate, 3) for r in ("pooled", "control")]
            + [num(g.loc[r].mean_alignment, 3, True)
               for r in ("pooled", "control")]
            + [num(g.loc[r].alignment_test_rate, 3)
               for r in ("pooled", "control")]))
    write("s10_departure_sim", "@{}lrrrrrrrr@{}",
          "Simulated situation & \\multicolumn{2}{c}{Distance difference} & "
          "\\multicolumn{2}{c}{Distance test rejects} & "
          "\\multicolumn{2}{c}{Agreement $A$} & "
          "\\multicolumn{2}{c}{Direction test rejects}\\\\\n"
          "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}"
          "\\cmidrule(l){8-9}\n"
          " & Pooled & Control & Pooled & Control & Pooled & Control & Pooled "
          "& Control", rows)

    d = read("departure.csv")
    rows = []
    for k in ORDER:
        g = d[d.dataset == k].set_index("reference")
        if not len(g):
            continue
        cells = [NAMES[k], str(int(g.loc["pooled"].n_units))]
        for ref in ("pooled", "control"):
            r = g.loc[ref]
            cells += [f"{num(r.residual_difference, 3, True)} "
                      f"[{num(r.residual_ci_low, 3, True)}, "
                      f"{num(r.residual_ci_high, 3, True)}]", pval(r.residual_p)]
        for ref in ("pooled", "control"):
            r = g.loc[ref]
            cells += [num(r.alignment, 3, True), pval(r.alignment_p)]
        r = g.loc["pooled"]
        cells += [num(r.along_path_fraction, 3), num(r.along_enrichment, 1)]
        rows.append(" & ".join(cells))
    write("s11_departure_real", "@{}lrlrlrrrrrrr@{}",
          "Comparison & Units & \\multicolumn{2}{c}{Distance difference, pooled} "
          "& \\multicolumn{2}{c}{Distance difference, control-only} & "
          "\\multicolumn{2}{c}{$A$, pooled} & "
          "\\multicolumn{2}{c}{$A$, control-only} & "
          "\\multicolumn{2}{c}{Along the path}\\\\\n"
          "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}"
          "\\cmidrule(lr){9-10}\\cmidrule(l){11-12}\n"
          " & & Mean [95\\% interval] & $P$ & Mean [95\\% interval] & $P$ & "
          "$A$ & $P$ & $A$ & $P$ & Share & Fold", rows)


def alignment_methods():
    c = read("cellalign_comparison.csv")
    names = {"GSE266618 CD8 RHOG knockout": "RHOG knockout, CD8",
             "GSE266618 CD4 RHOG knockout": "RHOG knockout, CD4",
             "GSE272885 NR4A1 knockout": "NR4A1 knockout",
             "GSE272885 SOCS3 knockout": "SOCS3 knockout",
             "GSE272885 NR4A1+SOCS3 knockout": "NR4A1 + SOCS3 knockout",
             "GSE165998 DMOG monocytes": "DMOG"}
    e = read("estimates.csv")
    e = e[(e.statistic == "position") & (e.units == "donor")
          & (e.reference == "pooled") & (e.n_genes == 2000)
          & (e.timepoints == "all paired timepoints")].set_index("dataset")
    key = {"GSE165998 DMOG monocytes": "GSE165998 monocytes, DMOG"}
    rows = []
    for r in c.itertuples():
        t = e.loc[key.get(r.dataset, r.dataset)]
        rows.append(" & ".join([
            names[r.dataset], num(r.implied_offset, 1, True),
            num(r.implied_offset_median, 1, True),
            f"{100 * r.frac_path_query_behind:.0f}\\%", interval(t, 1)]))
    write("s12_cellalign", "@{}lrrrl@{}",
          "Comparison & cellAlign offset, mean (h) & Median (h) & "
          "Matched points behind & tclock shift [95\\% interval] (h)", rows)

    study = {"GSE266618": "GSE266618, CD8", "GSE272885": "GSE272885",
             "GSE165998": "GSE165998"}
    nulls = read("cellalign_nulls.csv")
    rows, last = [], None
    for r in nulls.itertuples():
        acc = r.dataset.split()[0]
        who = r.dataset.split(" vs ")[0].replace(acc, "").strip()
        who = who.replace("CD8 ", "").replace("CD4 ", "")
        name = study.get(acc, acc)
        if "CD4" in r.dataset:
            name = "GSE266618, CD4"
        if last is not None and name != last:
            rows.append("\\addlinespace[2pt]")
        rows.append(" & ".join([name if name != last else "",
                                who[0].upper() + who[1:],
                                num(r.implied_offset, 1, True),
                                num(r.implied_offset_median, 1, True),
                                f"{100 * r.frac_path_query_behind:.0f}\\%"]))
        last = name
    write("s12b_cellalign_nulls", "@{}llrrr@{}",
          "Study & Query & Offset, mean (h) & Median (h) & Matched points behind",
          rows)

    g = read("genes2genes_comparison.csv")
    rows = [" & ".join([names.get(r.dataset, r.dataset), str(int(r.matches)),
                        str(int(r.insertions)), str(int(r.deletions)),
                        num(r.implied_offset, 1), f"{r.pct_genes_perfect_match:.0f}\\%"])
            for r in g.itertuples()]
    write("s12c_genes2genes", "@{}lrrrrr@{}",
          "Comparison & Matched bins & Insertions & Deletions & Offset (h) & "
          "Genes matched at every bin", rows)


def screen():
    s = read("screen_scores.csv")
    pub = read("screen_published_sets.csv").set_index("target")
    s = s.set_index("target") if "target" in s.columns else s.set_index(s.columns[0])
    s["absr"] = s.Z_residual.abs()
    top = pd.concat([s.sort_values("Z_position").head(8),
                     s.sort_values("Z_position").tail(4)])
    rows = []
    for t, r in top.iterrows():
        rec = pub.recognised_24h.get(t, False) if t in pub.index else False
        rows.append(" & ".join([
            f"\\textit{{{t}}}", str(int(r.lanes)), f"{r.cells:.0f}",
            num(r.raw_shift, 1, True), num(r.Z_position, 2, True),
            pval(r.q_position), num(r.Z_residual, 1, True), pval(r.q_residual),
            "yes" if bool(rec) else "no"]))
    rows.insert(8, "\\addlinespace[2pt]")
    write("s13_screen", "@{}lrrrrrrrl@{}",
          "Knockout & Lanes & Mean cells & Raw shift (h) & Position $Z$ & "
          "FDR & Residual $Z$ & FDR & Recognised at 24 h", rows)

    v = read("screen_vs_published.csv")
    rows = []
    for r in v.itertuples():
        rows.append(" & ".join([
            r.score.capitalize(), r.comparison[0].upper() + r.comparison[1:],
            str(r.n_in), str(r.n_out) if r.n_out else "--",
            num(r.median_in, 2), num(r.median_out, 2),
            ("Spearman $\\rho$ " + num(r.value, 2)) if "Spearman" in r.statistic
            else "Mann--Whitney, one-sided", pval(r.p_value)]))
    write("s14_screen_published", "@{}lp{58mm}rrrrlr@{}",
          "Score & Comparison & $n$ in & $n$ out & Median in & Median out & "
          "Statistic & $P$", rows)



def mixed_models():
    d = read("mixed_models.csv")
    rows = []
    for (shift, n), g in d.groupby(["true_shift", "n_donors"], sort=False):
        for i, r in enumerate(g.itertuples()):
            rows.append(" & ".join([
                f"{num(shift, 0)} h, {n} donors" if i == 0 else "",
                f"{r.donor_spread_h:g}", num(r.intraclass_correlation),
                num(r.coverage_donor_means, 3),
                num(r.coverage_random_intercept, 3),
                num(r.coverage_random_slope, 3),
                num(r.coverage_random_slope_kenward_roger, 3),
                num(r.width_donor_means, 1), num(r.width_random_intercept, 1),
                num(r.width_random_slope, 1),
                num(r.width_random_slope_kenward_roger, 1),
                num(r.excludes_zero_donor_means, 3),
                num(r.rejects_random_intercept, 3),
                num(r.rejects_random_slope, 3),
                num(r.rejects_random_slope_kenward_roger, 3),
                f"{100 * r.singular_random_slope:.0f}\\%"]))
        rows.append("\\addlinespace[2pt]")
    write("s15_mixed_models", "@{}lrrrrrrrrrrrrrrr@{}",
          "Shift, donors & $\\tau$ (h) & ICC & "
          "\\multicolumn{4}{c}{Coverage of the 95\\% interval} & "
          "\\multicolumn{4}{c}{Mean width (h)} & "
          "\\multicolumn{4}{c}{Interval excludes zero} & Singular\\\\\n"
          "\\cmidrule(lr){4-7}\\cmidrule(lr){8-11}\\cmidrule(lr){12-15}\n"
          " & & & Donor & Int. & Slope & Slope, KR & Donor & Int. & Slope & "
          "Slope, KR & Donor & Int. & Slope & Slope, KR & slope fits",
          rows[:-1], colsep="3pt")


def second_trajectory():
    d = read("second_trajectory.csv")
    rows = []
    for (shift, n), g in d.groupby(["true_shift", "n_donors"], sort=False):
        for i, r in enumerate(g.itertuples()):
            rows.append(" & ".join([
                f"{num(shift, 0)} h, {n} donors" if i == 0 else "",
                f"{r.donor_spread_h:g}", num(r.intraclass_correlation),
                num(r.target, 2, True),
                num(r.coverage_donor_as_unit, 3),
                num(r.coverage_pairs_as_units, 3),
                num(r.width_donor_as_unit), num(r.width_pairs_as_units),
                num(r.excludes_zero_donor_as_unit, 3),
                num(r.excludes_zero_pairs_as_units, 3),
                num(r.signflip_rejects_donor_as_unit, 3),
                num(r.signflip_rejects_pairs_as_units, 3)]))
        rows.append("\\addlinespace[2pt]")
    write("s16_second_trajectory", "@{}lrrrrrrrrrrr@{}",
          "Shift, donors & $\\tau$ (h) & ICC & Target (h) & "
          "\\multicolumn{2}{c}{Coverage} & "
          "\\multicolumn{2}{c}{Mean width (h)} & "
          "\\multicolumn{2}{c}{Interval excludes zero} & "
          "\\multicolumn{2}{c}{Sign-flip $P\\le0.05$}\\\\\n"
          "\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}"
          "\\cmidrule(l){11-12}\n"
          " & & & & Donor & Pair & Donor & Pair & Donor & Pair & Donor & Pair",
          rows[:-1])
    d = read("second_trajectory_recovery.csv")
    at = [c for c in d.columns if c.startswith("estimated_at_")]
    rows = []
    for reference, g in d.groupby("reference", sort=False):
        for i, r in enumerate(g.itertuples()):
            rows.append(" & ".join(
                [{"pooled": "Both arms pooled", "control": "Control arm only"}
                 [reference] if i == 0 else "", num(r.true_shift, 0),
                 f"{num(r.estimated, 2, True)} ({100 * r.recovered:.0f}\\%)"]
                + [num(getattr(r, c), 2, True) for c in at]
                + [f"{100 * r.on_a_timepoint:.0f}\\%"]))
        rows.append("\\addlinespace[2pt]")
    write("s16b_second_trajectory_recovery", "@{}lr" + "r" * (len(at) + 2) + "@{}",
          "Reference & Simulated shift (h) & Mean after 0 h (recovered) & "
          + " & ".join(c.replace("estimated_at_", "At ").replace("h", " h")
                       for c in at) + " & On a timepoint", rows[:-1])


def raptor():
    d = read("raptor_comparison.csv")
    p, c = (d[d.reference == k].set_index("dataset") for k in ("pooled", "control"))
    rows = []
    for name in ORDER:
        if name not in p.index:
            continue
        a, b = p.loc[name], c.loc[name]
        u = "h" if a.time_unit == "hours" else "d"
        rows.append(" & ".join([
            NAMES[name], u,
            interval(a, 2, "raptor_ci_low", "raptor_ci_high", "raptor_shift"),
            pval(a.raptor_p_value),
            interval(a, 2, "tclock_ci_low", "tclock_ci_high", "tclock_shift"),
            pval(a.tclock_p_value),
            interval(b, 2, "raptor_ci_low", "raptor_ci_high", "raptor_shift"),
            interval(b, 2, "tclock_ci_low", "tclock_ci_high", "tclock_shift"),
            num(a.position_rank_correlation, 2)]))
    write("s17_raptor", "@{}lllrlrllr@{}",
          " & & \\multicolumn{4}{c}{Reference from both arms pooled} & "
          "\\multicolumn{2}{c}{Reference from the control arm} & \\\\\n"
          "\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}\n"
          "Comparison & Unit & RAPToR ages & $P$ & tclock positions & $P$ & "
          "RAPToR ages & tclock positions & Rank corr.", rows, colsep="3pt")

    # The four choices in which the two procedures differ, changed one at a
    # time from RAPToR as recommended, on the pooled reference.
    g = read("raptor_components.csv").set_index(
        ["dataset", "input", "interpolation", "correlation", "genes"])["shift"]
    walk = [("RAPToR", "spline", "spearman", "all"),
            ("RAPToR", "polyline", "spearman", "all"),
            ("tclock", "spline", "spearman", "all"),
            ("RAPToR", "spline", "pearson", "all"),
            ("RAPToR", "spline", "spearman", "2000"),
            ("tclock", "tclock", "tclock", "tclock")]
    rows = []
    for name in ORDER:
        if (name,) + walk[0] not in g.index:
            continue
        u = "h" if p.loc[name].time_unit == "hours" else "d"
        rows.append(" & ".join([NAMES[name], u]
                               + [num(g[(name,) + k], 2, True) for k in walk]))
    write("s17b_raptor_choices", "@{}llrrrrrr@{}",
          " & & & \\multicolumn{4}{c}{One choice changed to that of tclock} & "
          "\\\\\n\\cmidrule(lr){4-7}\n"
          "Comparison & Unit & RAPToR as recommended & Polyline & Input & "
          "Pearson & 2000 genes & tclock", rows)


def known_time():
    d = read("held_out_timepoint.csv")
    r = read("raptor_held_out.csv")
    d = d.merge(r[["series", "unit", "time", "raptor_age_held_out"]],
                on=["series", "unit", "time"], how="left")
    edge = 0.02 * d.gap
    d["raptor_between"] = ((d.raptor_age_held_out > d.previous + edge)
                           & (d.raptor_age_held_out < d.following - edge))
    rows = []
    for series, g in d.groupby("series", sort=False):
        u = "h" if g.time_unit.iloc[0] == "hours" else "d"
        h = g.dropna(subset=["position_timepoint_held_out"])
        ours = (h.position_timepoint_held_out - h.time).abs()
        theirs = (h.raptor_age_held_out - h.time).abs()
        rows.append(" & ".join([
            f"{series} ({u})", str(g.unit.nunique()), str(len(g)),
            num((g.position_timepoint_sampled - g.time).abs().mean(), 2),
            num(g.time.corr(g.position_timepoint_sampled, method="spearman"), 2),
            str(len(h)), str(int(h.between_neighbours.sum())),
            num(ours.mean(), 2), f"{100 * (ours / h.gap).mean():.0f}\\%",
            str(int(h.raptor_between.sum())),
            num(theirs.mean(), 2), f"{100 * (theirs / h.gap).mean():.0f}\\%",
            num((h.following - h.time).combine(h.time - h.previous, min).mean(), 2)]))
    h = d.dropna(subset=["position_timepoint_held_out"])
    rows.append("\\midrule")
    rows.append(" & ".join([
        "All series", "", str(len(d)), "", "", str(len(h)),
        str(int(h.between_neighbours.sum())), "",
        f"{100 * ((h.position_timepoint_held_out - h.time).abs() / h.gap).mean():.0f}\\%",
        str(int(h.raptor_between.sum())), "",
        f"{100 * ((h.raptor_age_held_out - h.time).abs() / h.gap).mean():.0f}\\%", ""]))
    write("s18_known_time", "@{}lrrrrrrrrrrrr@{}",
          " & & & \\multicolumn{2}{c}{Timepoint in the path} & "
          "\\multicolumn{8}{c}{Timepoint held out of the path}\\\\\n"
          "\\cmidrule(lr){4-5}\\cmidrule(l){6-13}\n"
          " & & & \\multicolumn{2}{c}{tclock} & & "
          "\\multicolumn{3}{c}{tclock} & \\multicolumn{3}{c}{RAPToR} & \\\\\n"
          "\\cmidrule(lr){4-5}\\cmidrule(lr){7-9}\\cmidrule(lr){10-12}\n"
          "Control series (unit) & Units & Samples & Error & Rank corr. & "
          "Samples & Between & Error & Of gap & Between & Error & Of gap & "
          "Nearest", rows)
    rows = []
    for series, g in d.groupby("series", sort=False):
        u = "h" if g.time_unit.iloc[0] == "hours" else "d"
        for i, (t, h) in enumerate(g.groupby("time")):
            def cell(v, spread=True):
                if v.isna().all():
                    return ["--", "--"] if spread else ["--"]
                out = [num(v.mean(), 2)]
                if spread:
                    out.append(f"{num(v.min(), 2)} to {num(v.max(), 2)}")
                return out
            between = ("--" if h.gap.isna().all() else
                       f"{h.previous.iloc[0]:g} and {h.following.iloc[0]:g}")
            rows.append(" & ".join(
                [f"{series} ({u})" if i == 0 else "", f"{t:g}", str(len(h))]
                + cell(h.position_timepoint_sampled) + [between]
                + cell(h.position_timepoint_held_out)
                + cell(h.raptor_age_held_out)))
        rows.append("\\addlinespace[1.5pt]")
    write("s18b_known_time_placements", "@{}lrrrlrrlrl@{}",
          " & & & \\multicolumn{2}{c}{Timepoint in the path} & "
          "\\multicolumn{5}{c}{Timepoint held out of the path}\\\\\n"
          "\\cmidrule(lr){4-5}\\cmidrule(l){6-10}\n"
          " & & & \\multicolumn{2}{c}{tclock position} & & "
          "\\multicolumn{2}{c}{tclock position} & "
          "\\multicolumn{2}{c}{RAPToR age}\\\\\n"
          "\\cmidrule(lr){4-5}\\cmidrule(lr){7-8}\\cmidrule(l){9-10}\n"
          "Control series (unit) & Sampled at & Samples & Mean & Range & "
          "Neighbours & Mean & Range & Mean & Range", rows[:-1],
          size="\\scriptsize")


def added_series():
    e = read("added_estimates.csv")
    e = e[(e.statistic == "position") & (e.units == "donor")
          & (e.timepoints == "all paired timepoints") & (e.n_genes == 2000)]
    d = read("added_departure.csv")
    d = d[d.reference == "pooled"].set_index("dataset")
    # The rank correlation of the control samples with their sampling times,
    # from the placements themselves and not from the rounded summary.
    k = read("added_held_out_timepoint.csv").groupby("series")[
        ["time", "position_timepoint_sampled"]].apply(
        lambda g: g.time.corr(g.position_timepoint_sampled, method="spearman"))
    r = read("added_raptor_comparison.csv")
    rows = []
    for name, (label, series) in ADDED.items():
        a = e[(e.dataset == name) & (e.reference == "pooled")].iloc[0]
        b = e[(e.dataset == name) & (e.reference == "control")].iloc[0]
        ra = r[(r.dataset == name) & (r.reference == "pooled")].iloc[0]
        rb = r[(r.dataset == name) & (r.reference == "control")].iloc[0]
        rows.append(" & ".join([
            label, str(int(a.n_units)), interval(a), pval(a.p_value),
            pval(a.p_floor), interval(b),
            num(ra.raptor_shift, 2, True), num(rb.raptor_shift, 2, True),
            num(d.loc[name].alignment, 2), pval(d.loc[name].alignment_p),
            num(k.loc[series], 2)]))
        if name.endswith(("10 ng/mL with TNF", "rhinovirus", "vehicle vs untreated")):
            rows.append("\\addlinespace[2pt]")
    write("s19_added_series", "@{}lrlrrlrrrrr@{}",
          " & & \\multicolumn{4}{c}{Shift, tclock} & "
          "\\multicolumn{2}{c}{Shift, RAPToR} & "
          "\\multicolumn{2}{c}{Direction} & Control\\\\\n"
          "\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n"
          "Comparison & Units & Pooled reference & $P$ & Floor & "
          "Control-only reference & Pooled & Control-only & $A$ & $P$ & "
          "rank corr.", rows, colsep="3pt")


def calibration():
    s = read("calibration_summary.csv")
    g = s[s.grouping == "gap between neighbouring reference timepoints"]
    rows = [" & ".join([
        r.group.replace(" h", ""), str(r.n_designs), str(r.n_placements),
        num(r.mean_abs_error_nearest_timepoint, 2),
        num(r.tclock_mean_error, 2, True), num(r.tclock_mean_abs_error, 2),
        f"{100 * r.tclock_share_between_neighbours:.0f}\\%"])
        for r in g.itertuples()]
    write("s20_calibration_gap", "@{}rrrrrrr@{}",
          "Gap (h) & Designs & Placements & Nearer timepoint (h) & "
          "Mean error (h) & Mean absolute error (h) & Between neighbours", rows)

    label = {"one timepoint left out": "All other timepoints",
             "every other timepoint": "0, 4, 8, 12, 24 h"}
    g = s[s.grouping.isin(["design", "design and time window"])]
    rows = []
    for r in g.itertuples():
        design, _, window = r.group.partition("; ")
        if not window and rows:
            rows.append("\\addlinespace[2pt]")
        rows.append(" & ".join([
            "" if window else label.get(design, design),
            window.replace(" to ", "--") if window else "All",
            str(r.n_placements), num(r.mean_gap, 1),
            num(r.mean_abs_error_nearest_timepoint, 2),
            num(r.tclock_mean_error, 2, True), num(r.tclock_mean_abs_error, 2),
            f"{100 * r.tclock_share_between_neighbours:.0f}\\%",
            num(r.raptor_mean_error, 2, True), num(r.raptor_mean_abs_error, 2),
            f"{100 * r.raptor_share_between_neighbours:.0f}\\%"]))
    write("s20b_calibration_designs", "@{}llrrrrrrrrr@{}",
          " & & & & & \\multicolumn{3}{c}{tclock} & "
          "\\multicolumn{3}{c}{RAPToR}\\\\\n"
          "\\cmidrule(lr){6-8}\\cmidrule(l){9-11}\n"
          "Reference timepoints & Sample taken at & Placements & Mean gap (h) & "
          "Nearer timepoint (h) & Mean error & Abs.\\ error & Between & "
          "Mean error & Abs.\\ error & Between", rows)


def known_shift():
    k = read("known_shift.csv")
    rows = []
    for name, g in k.groupby("construction", sort=False):
        a = g[g.reference == "pooled"].iloc[0]
        b = g[g.reference == "control"].iloc[0]
        share = lambda x: f"{100 * x / a.true_shift:.0f}\\%"
        rows.append(" & ".join([
            name[0].upper() + name[1:], a.reference_timepoints,
            num(a.true_shift, 0, True),
            interval(a), share(a["shift"]),
            interval(b), share(b["shift"]),
            interval(a, 2, "raptor_ci_low", "raptor_ci_high", "raptor_shift"),
            share(a.raptor_shift),
            interval(b, 2, "raptor_ci_low", "raptor_ci_high", "raptor_shift"),
            share(b.raptor_shift),
            num(a.alignment, 3), pval(a.alignment_p)]))
    write("s21_known_shift", "@{}llrlrlrlrlrrr@{}",
          " & & & \\multicolumn{4}{c}{tclock} & \\multicolumn{4}{c}{RAPToR} & "
          "\\multicolumn{2}{c}{Direction}\\\\\n"
          "\\cmidrule(lr){4-7}\\cmidrule(lr){8-11}\\cmidrule(l){12-13}\n"
          "Shifted arm & Path through (h) & True & Pooled reference & & "
          "Control-only reference & & Pooled reference & & "
          "Control-only reference & & $A$ & $P$", rows, colsep="3pt")


def ablation():
    d = read("ablation.csv")
    variants = ["as in the primary analysis", "path not held out",
                "no centring within donor"]
    rows = []
    for group, title in (("primary", "The twelve comparisons"),
                         ("shift known by design", "Shifts known by design")):
        g = d[d.set == group]
        rows.append("\\multicolumn{5}{@{}l}{\\textbf{%s}}" % title)
        for name in g.dataset.drop_duplicates():
            r = {v: g[(g.dataset == name) & (g.variant == v)].iloc[0]
                 for v in variants}
            a = r[variants[0]]
            nd = 2
            if group == "primary":
                label = f"{NAMES[name]} ({'h' if a.time_unit == 'hours' else 'd'})"
                cells = [interval(r[v], nd) for v in variants]
            else:
                label = name.split("TNF arm, ")[1]
                label = label[0].upper() + label[1:] + " (h)"
                cells = [f"{interval(r[v], nd)}, {100 * r[v]['shift'] / a.true_shift:.0f}\\%"
                         for v in variants]
            rows.append(" & ".join([label, str(int(a.n_units))] + cells))
        if group == "primary":
            rows.append("\\addlinespace[3pt]")
    write("s22_ablation", "@{}lrlll@{}",
          "Comparison & Units & As in the primary analysis & "
          "Path not held out & No centring within donor", rows)


def replicate_labels():
    d = read("replicate_labels.csv")
    kind = {"GSE266618": "Donors named", "GSE165998": "Donors named"}
    d["named"] = d.series.str.split().str[0].map(kind).fillna("Replicates numbered")
    rows = []
    for _, r in d.sort_values("named", kind="stable").iterrows():
        p = "0.0001" if r.p_value <= 0.0001 else f"{r.p_value:.3f}"
        rows.append(f"{r.series} & {r.named} & {r.units} & {r.samples} & "
                    f"${r.agreement:.3f}$ & ${r.null_sd:.3f}$ & {p}")
    write("s23a_replicate_labels", "@{}llrrrrr@{}",
          "Series & Sample sheet & Units & Samples & Agreement & "
          "s.d.\\ of the null & $P$", rows)

    d = read("replicate_relabelled.csv")
    rows = []
    for _, r in d.iterrows():
        unit = "h" if r.time_unit == "hours" else "d"
        rows.append(f"{NAMES[r.dataset]} ({unit}) & {interval(r)} & "
                    f"${r.median_shift:+.2f}$ & "
                    f"${r.low_shift:+.2f}$ to ${r.high_shift:+.2f}$ & "
                    f"{100 * r.all_units_agree:.0f}\\% & "
                    f"{100 * r.excludes_zero:.0f}\\%")
    write("s23b_replicate_matchings", "@{}lllllr@{}",
          "Comparison & As deposited & Median & Range & "
          "All units agree & Interval excludes zero", rows)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    import sys
    todo = sys.argv[1:] or ["datasets", "estimates", "coverage",
                            "donor_correlation", "recovery", "per_timepoint",
                            "read_depth", "departure", "alignment_methods",
                            "screen", "mixed_models", "second_trajectory",
                            "raptor", "known_time", "added_series",
                            "calibration", "known_shift", "ablation",
                            "replicate_labels"]
    for name in todo:
        globals()[name]()
