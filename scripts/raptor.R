# Stage the samples of one comparison with RAPToR (Bulteau and Francesconi,
# Nature Methods 2022).
#
# Called by compare_raptor.py with a working directory that holds cpm.csv
# (counts per million, genes by samples, not centred), expr.csv (the matrix
# tclock works on: log2 counts per million centred per gene and within each
# donor or replicate) and meta.csv (sample, unit, time, role, in which role is
# "control" or "perturbed"), and the reference to use, "pooled" or "control".
#
# RAPToR is given the input its documentation asks for. The counts per million
# are quantile-normalised and transformed by log(x + 1), the reference and the
# samples to be staged separately, and no gene is centred, because RAPToR
# compares the levels of genes within a sample. For every donor or replicate a
# reference is built from the samples of all the others: the expression matrix
# is reduced to the principal components that hold 99% of its variance, each
# component is fitted against time with a cubic regression spline that has as
# many knots as there are timepoints, and the fit is interpolated to 801
# equally spaced times. The samples of the unit left out are then staged by
# their Spearman correlation with that reference. Writes ages.csv with one
# estimated age per sample.
#
# With a third argument:
#
#   held_out   only control samples are used, and every control sample of an
#              interior timepoint is staged on a reference built from the
#              control samples of the other units at the other timepoints, so
#              that its age has to be read between the neighbouring timepoints.
#
#   jobs       jobs.csv names, for each job, the samples that form the
#              reference and the samples to stage (columns job, sample, role).
#              With a fourth argument n, the genes of a job are those above
#              one count per million in at least n of its reference samples,
#              so that the samples to stage take no part in choosing them.
#              Writes ages_jobs.csv. Used by calibration.py.
#
#   grid       the two procedures differ in four things, and each sample is
#              staged under every combination of them, to show which of the
#              four moves an estimate:
#                input           RAPToR's (above) or tclock's centred matrix
#                interpolation   RAPToR's spline or a straight line between
#                                the means of neighbouring timepoints
#                correlation     Spearman or Pearson
#                genes           every gene or the 2000 whose timepoint means
#                                vary most in the reference
#              The combination of tclock's four choices is tclock's own
#              procedure. Writes ages_grid.csv, one row per sample and
#              combination. The age is the reference time of the highest
#              correlation, which is how RAPToR's ae() takes its estimate.
#
# Author: Ariana Rahman

suppressPackageStartupMessages({
  library(RAPToR)
  library(limma)
})

args <- commandArgs(trailingOnly = TRUE)
work <- args[1]
reference <- args[2]
mode <- if (length(args) >= 3) args[3] else "stage"

read_matrix <- function(name) {
  as.matrix(read.csv(file.path(work, name), row.names = 1, check.names = FALSE))
}
cpm <- read_matrix("cpm.csv")
meta <- read.csv(file.path(work, "meta.csv"), stringsAsFactors = FALSE)
meta <- meta[match(colnames(cpm), meta$sample), ]
N_GRID <- 801

# The input RAPToR's documentation describes, for one set of samples.
as_raptor_input <- function(X) {
  log1p(normalizeBetweenArrays(X, method = "quantile"))
}

# RAPToR's reference: a spline through the principal components.
spline_reference <- function(X, age) {
  pca <- stats::prcomp(t(X), center = TRUE, scale = FALSE)
  nc <- sum(summary(pca)$importance[3, ] < 0.99) + 1
  k <- length(unique(age))
  m <- ge_im(X = X, p = data.frame(age = age), nc = nc,
             formula = sprintf("X ~ s(age, bs = 'cr', k = %d)", k))
  ref <- make_ref(m, n.inter = N_GRID, t.unit = "time")
  list(expr = ref$interpGE, time = ref$time, components = nc, knots = k)
}

# tclock's reference: straight lines between the means of the timepoints, on
# a grid with the same number of points between every two timepoints.
timepoint_means <- function(X, age) {
  times <- sort(unique(age))
  M <- sapply(times, function(t) rowMeans(X[, age == t, drop = FALSE]))
  list(M = M, times = times)
}
polyline_reference <- function(X, age) {
  tm <- timepoint_means(X, age)
  n <- length(tm$times)
  at <- seq(0, n - 1, length.out = N_GRID)
  lo <- pmin(floor(at), n - 2)
  w <- at - lo
  expr <- sweep(tm$M[, lo + 1, drop = FALSE], 2, 1 - w, "*") +
    sweep(tm$M[, lo + 2, drop = FALSE], 2, w, "*")
  rownames(expr) <- rownames(X)
  list(expr = expr, time = tm$times[lo + 1] * (1 - w) + tm$times[lo + 2] * w)
}

# The reference time at which each sample correlates best.
best_time <- function(query, ref, method) {
  if (method == "spearman") {
    query <- apply(query, 2, data.table::frank)
    expr <- apply(ref$expr, 2, data.table::frank)
  } else {
    expr <- ref$expr
  }
  ref$time[apply(stats::cor(expr, query), 2, which.max)]
}

stage <- function(in_ref, in_query, rows = rep(TRUE, nrow(cpm))) {
  ref <- spline_reference(as_raptor_input(cpm[rows, in_ref, drop = FALSE]),
                          meta$time[in_ref])
  query <- as_raptor_input(cpm[rows, in_query, drop = FALSE])
  staged <- suppressMessages(suppressWarnings(
    ae(samp = query, refdata = ref$expr, ref.time_series = ref$time,
       nb.cores = 1, verbose = FALSE)))
  data.frame(sample = colnames(query),
             age = staged$age.estimates[, "age.estimate"],
             components = ref$components, knots = ref$knots)
}

grid <- function(in_ref, in_query, centred) {
  out <- NULL
  age <- meta$time[in_ref]
  for (input in c("RAPToR", "tclock")) {
    if (input == "RAPToR") {
      X <- as_raptor_input(cpm[, in_ref, drop = FALSE])
      query <- as_raptor_input(cpm[, in_query, drop = FALSE])
    } else {
      X <- centred[, in_ref, drop = FALSE]
      query <- centred[, in_query, drop = FALSE]
    }
    refs <- list(spline = spline_reference(X, age),
                 polyline = polyline_reference(X, age))
    varying <- order(apply(timepoint_means(X, age)$M, 1, stats::var),
                     decreasing = TRUE)[1:2000]
    for (interpolation in names(refs)) {
      for (genes in c("all", "2000")) {
        rows <- if (genes == "all") seq_len(nrow(X)) else varying
        ref <- list(expr = refs[[interpolation]]$expr[rows, , drop = FALSE],
                    time = refs[[interpolation]]$time)
        for (correlation in c("spearman", "pearson")) {
          out <- rbind(out, data.frame(
            sample = colnames(query), input = input,
            interpolation = interpolation, correlation = correlation,
            genes = genes,
            age = best_time(query[rows, , drop = FALSE], ref, correlation)))
        }
      }
    }
  }
  out
}

out <- NULL
if (mode == "jobs") {
  jobs <- read.csv(file.path(work, "jobs.csv"), stringsAsFactors = FALSE)
  min_reference <- if (length(args) >= 4) as.integer(args[4]) else 0
  for (j in unique(jobs$job)) {
    mine <- jobs[jobs$job == j, ]
    in_ref <- meta$sample %in% mine$sample[mine$role == "reference"]
    rows <- rowSums(cpm[, in_ref, drop = FALSE] > 1) >= min_reference
    staged <- stage(in_ref,
                    meta$sample %in% mine$sample[mine$role == "query"], rows)
    out <- rbind(out, cbind(job = j, staged))
  }
  write.csv(out, file.path(work, "ages_jobs.csv"), row.names = FALSE)
  quit(save = "no")
}
if (mode == "grid") {
  centred <- read_matrix("expr.csv")[rownames(cpm), colnames(cpm)]
}
for (u in unique(meta$unit)) {
  if (mode == "held_out") {
    control <- meta$role == "control"
    times <- sort(unique(meta$time[control]))
    for (t in times[-c(1, length(times))]) {
      in_query <- control & meta$unit == u & meta$time == t
      if (!any(in_query)) next
      out <- rbind(out, stage(control & meta$unit != u & meta$time != t, in_query))
    }
    next
  }
  in_ref <- meta$unit != u
  if (reference == "control") in_ref <- in_ref & meta$role == "control"
  if (mode == "grid") {
    out <- rbind(out, grid(in_ref, meta$unit == u, centred))
  } else {
    out <- rbind(out, stage(in_ref, meta$unit == u))
  }
}
write.csv(out, file.path(work, if (mode == "grid") "ages_grid.csv" else "ages.csv"),
          row.names = FALSE)
