# outrider_bench.R -- the original R OUTRIDER pipeline, parameterised for the
# scale grid.  Identical to axolotl/axo/script/outrider_pred.R except that
# iterations / q / result-table writing are arguments.
#
# usage:
#   Rscript outrider_bench.R <counts.tsv> <norm_out> <res_out> \
#           <iterations> <q0> <write_results> [convergence]
#
#   iterations     max autoencoder iterations (OUTRIDER default 15)
#   q0             encoding dimension; 0 = OUTRIDER's estimateBestQ()
#   write_results  1 = also write results(ods, all=TRUE) like the original script
#   convergence    optional; default 0 = run exactly <iterations> (OUTRIDER's
#                  own default is 1e-5, which stops early: 753 samples stopped
#                  at 7 of 8).  Pass 1e-5 to reproduce the stock behaviour.
#
# Timings: OUTRIDER prints a timestamped line per iteration, so the log alone
# is enough to separate fit time from I/O.

args <- commandArgs(trailingOnly = TRUE)
ctsFile <- args[1]
normOut <- args[2]
resOut  <- args[3]
iterations <- as.integer(args[4])
q0 <- as.integer(args[5])
writeResults <- as.integer(args[6])
conv <- if (length(args) >= 7 && nzchar(args[7])) as.numeric(args[7]) else 0

suppressPackageStartupMessages({
    library(OUTRIDER)
    library(dplyr)
})

cat(sprintf("# run %s  host=%s  threads=%s\n", format(Sys.time()),
            Sys.info()[["nodename"]], Sys.getenv("OMP_NUM_THREADS")))
cat(sprintf("# R %s  OUTRIDER %s  iterations=%d q0=%s convergence=%g\n",
            getRversion(), as.character(packageVersion("OUTRIDER")),
            iterations, if (q0 > 0) q0 else "auto", conv))

cat(sprintf("# read %s\n", ctsFile))
t_read <- Sys.time()
ctsTable <- read.table(ctsFile, check.names = FALSE, header = TRUE, row.names = 1)
cat(sprintf("# matrix %d genes x %d samples  (read %.1f s)\n",
            nrow(ctsTable), ncol(ctsTable),
            as.numeric(difftime(Sys.time(), t_read, units = "secs"))))

ods <- OutriderDataSet(countData = ctsTable)
ods <- filterExpression(ods, minCounts = TRUE, filterGenes = TRUE)
ods <- estimateSizeFactors(ods)

t_fit <- Sys.time()
# convergence=0 disables OUTRIDER's early stop, so "iterations" is exact and
# comparable with outsemble's bench_scale.py (which does the same).
if (q0 > 0) {
    ods <- OUTRIDER(ods, q = q0, BPPARAM = SerialParam(),
                    iterations = iterations, convergence = conv)
} else {
    ods <- OUTRIDER(ods, BPPARAM = SerialParam(),
                    iterations = iterations, convergence = conv)
}
t_fit_end <- Sys.time()
cat(sprintf("# FIT_SECONDS %.1f\n",
            as.numeric(difftime(t_fit_end, t_fit, units = "secs"))))
cat(sprintf("# dim_q %d\n", metadata(ods)$dim_q))

t_w <- Sys.time()
write.table(counts(ods, normalized = TRUE) %>% round(2), file = normOut,
            sep = "\t", quote = FALSE)
cat(sprintf("# WRITE_NORM_SECONDS %.1f\n",
            as.numeric(difftime(Sys.time(), t_w, units = "secs"))))

if (writeResults == 1) {
    t_w <- Sys.time()
    write.table(results(ods, all = TRUE), file = resOut, sep = "\t", quote = FALSE)
    cat(sprintf("# WRITE_RES_SECONDS %.1f\n",
                as.numeric(difftime(Sys.time(), t_w, units = "secs"))))
}
cat(sprintf("# done %s\n", format(Sys.time())))
