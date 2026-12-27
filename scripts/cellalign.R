# Global alignment of two arms with cellAlign (Alpert et al., Nature Methods 2018).
# Author: Ariana Rahman
#
# Reads one directory per comparison, written by compare_cellalign.py:
#   ref.csv  genes x reference samples, log2 CPM, donor-centred
#   qry.csv  genes x query samples, the same genes in the same order
#   pt.csv   sample, arm, pt   (pseudotime already scaled to [0, 1])
# Writes align.csv: the warp path, and the mean offset it implies.
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]; numPts <- as.integer(args[2]); winSz <- as.numeric(args[3])
suppressMessages(library(cellAlign))

ref <- as.matrix(read.csv(file.path(dir, "ref.csv"), row.names = 1, check.names = FALSE))
qry <- as.matrix(read.csv(file.path(dir, "qry.csv"), row.names = 1, check.names = FALSE))
pt  <- read.csv(file.path(dir, "pt.csv"), stringsAsFactors = FALSE)
ptRef <- setNames(pt$pt, pt$sample)[colnames(ref)]
ptQry <- setNames(pt$pt, pt$sample)[colnames(qry)]

iR <- interWeights(expDataBatch = ref, trajCond = ptRef, winSz = winSz, numPts = numPts)
iQ <- interWeights(expDataBatch = qry, trajCond = ptQry, winSz = winSz, numPts = numPts)
sR <- scaleInterpolate(iR)
sQ <- scaleInterpolate(iQ)

al <- globalAlign(sR$scaledData, sQ$scaledData,
                  scores = list(ref = iR$traj, query = iQ$traj),
                  sigCalc = FALSE, numPerm = 20)

i1 <- al$align[[1]]$index1    # reference index
i2 <- al$align[[1]]$index2    # query index
gridR <- iR$traj; gridQ <- iQ$traj
d <- gridR[i1] - gridQ[i2]    # negative: query matched to earlier reference states
write.csv(data.frame(ref_pt = gridR[i1], qry_pt = gridQ[i2], d = d),
          file.path(dir, "align.csv"), row.names = FALSE)
cat(sprintf("PATHLEN %d MEAN_D %.6f MEDIAN_D %.6f FRAC_NEG %.4f DIST %.4f\n",
            length(d), mean(d), median(d), mean(d < 0), al$normalizedDistance))
