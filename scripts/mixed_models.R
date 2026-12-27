# Linear mixed models fitted to the positions of simulated experiments.
#
# Called by mixed_models.py with two arguments: a CSV of positions (columns
# experiment, donor, hours, arm, position) and the path of the CSV to write.
# For every experiment two models are fitted by REML with lme4:
#
#   intercept   position ~ arm * timepoint + (1 | donor)
#   slope       position ~ arm * timepoint + (1 | donor) + (0 + arm | donor)
#
# The arm is coded -0.5 for control and +0.5 for perturbed and the timepoint
# has sum-to-zero contrasts, so the coefficient of the arm is the mean paired
# difference over the timepoints, the quantity that tclock estimates. The
# first model gives every donor the same effect of the perturbation. The
# second lets the effect differ between donors.
#
# For each model the script writes the estimate, its standard error, the
# degrees of freedom by Satterthwaite's method (lmerTest) and, for the second
# model, by the method of Kenward and Roger (pbkrtest), the P value, the 95%
# interval and whether the fit was singular.
#
# Author: Ariana Rahman

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
  library(pbkrtest)
})

args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
d$arm <- ifelse(d$arm == "Pert", 0.5, -0.5)
d$donor <- factor(d$donor)
d$timepoint <- factor(d$hours)
contrasts(d$timepoint) <- contr.sum(nlevels(d$timepoint))

quiet <- function(expr) suppressMessages(suppressWarnings(expr))

row_of <- function(fit, ddf) {
  co <- quiet(coef(summary(fit, ddf = ddf)))["arm", ]
  half <- qt(0.975, co[["df"]]) * co[["Std. Error"]]
  c(estimate = co[["Estimate"]], se = co[["Std. Error"]], df = co[["df"]],
    p = co[["Pr(>|t|)"]], low = co[["Estimate"]] - half,
    high = co[["Estimate"]] + half)
}

one <- function(x) {
  x <- droplevels(x)
  contrasts(x$timepoint) <- contr.sum(nlevels(x$timepoint))
  m1 <- quiet(lmer(position ~ arm * timepoint + (1 | donor), data = x))
  m2 <- quiet(lmer(position ~ arm * timepoint + (1 | donor) + (0 + arm | donor),
                   data = x))
  a <- row_of(m1, "Satterthwaite")
  b <- row_of(m2, "Satterthwaite")
  k <- tryCatch(row_of(m2, "Kenward-Roger"), error = function(e) b * NA)
  names(a) <- paste0("intercept_", names(a))
  names(b) <- paste0("slope_", names(b))
  names(k) <- paste0("slope_kr_", names(k))
  c(experiment = x$experiment[1], a, b, k,
    slope_singular = as.numeric(isSingular(m2)))
}

out <- do.call(rbind, lapply(split(d, d$experiment), one))
write.csv(out, args[2], row.names = FALSE)
