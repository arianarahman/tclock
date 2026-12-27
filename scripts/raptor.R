# Stage the samples of one comparison with RAPToR (Bulteau and Francesconi,
# Nature Methods 2022).
#
# Called by compare_raptor.py with a working directory that holds expr.csv
# (genes by samples) and meta.csv (sample, unit, time, role, in which role is
# "control" or "perturbed"), and the reference to use, "pooled" or "control".
# For every donor or replicate, a reference is built from the samples of all
# the others, as RAPToR's documentation describes: the expression matrix is
# reduced to the principal components that hold 99% of its variance, each
# component is fitted against time with a cubic regression spline that has as
# many knots as there are timepoints, and the fit is interpolated to 801
# equally spaced times. The samples of the unit left out are then staged by
# their Spearman correlation with that reference. Writes ages.csv with one
# estimated age per sample.
#
# With a third argument, "held_out", only control samples are used and every
# control sample of an interior timepoint is staged on a reference built from
# the control samples of the other units at the other timepoints, so that its
# age has to be read between the two neighbouring timepoints.
#
# Author: Ariana Rahman

suppressPackageStartupMessages(library(RAPToR))

args <- commandArgs(trailingOnly = TRUE)
work <- args[1]
reference <- args[2]

expr <- as.matrix(read.csv(file.path(work, "expr.csv"), row.names = 1,
                           check.names = FALSE))
meta <- read.csv(file.path(work, "meta.csv"), stringsAsFactors = FALSE)
meta <- meta[match(colnames(expr), meta$sample), ]

held_out <- length(args) >= 3 && args[3] == "held_out"

# Stage the query samples on a reference interpolated from the others.
stage <- function(in_ref, in_query) {
  X <- expr[, in_ref, drop = FALSE]
  p <- data.frame(age = meta$time[in_ref])
  pca <- stats::prcomp(t(X), center = TRUE, scale = FALSE)
  nc <- sum(summary(pca)$importance[3, ] < 0.99) + 1
  k <- length(unique(p$age))
  m <- ge_im(X = X, p = p, nc = nc,
             formula = sprintf("X ~ s(age, bs = 'cr', k = %d)", k))
  ref <- make_ref(m, n.inter = 801, t.unit = "time")
  query <- expr[, in_query, drop = FALSE]
  staged <- suppressMessages(ae(samp = query, refdata = ref, nb.cores = 1,
                                verbose = FALSE))
  data.frame(sample = colnames(query),
             age = staged$age.estimates[, "age.estimate"],
             components = nc, knots = k)
}

out <- NULL
for (u in unique(meta$unit)) {
  if (!held_out) {
    in_ref <- meta$unit != u
    if (reference == "control") in_ref <- in_ref & meta$role == "control"
    out <- rbind(out, stage(in_ref, meta$unit == u))
    next
  }
  control <- meta$role == "control"
  times <- sort(unique(meta$time[control]))
  for (t in times[-c(1, length(times))]) {
    in_query <- control & meta$unit == u & meta$time == t
    if (!any(in_query)) next
    out <- rbind(out, stage(control & meta$unit != u & meta$time != t, in_query))
  }
}
write.csv(out, file.path(work, "ages.csv"), row.names = FALSE)
