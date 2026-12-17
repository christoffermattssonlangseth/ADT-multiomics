# Optional native backend for the same contrast and classical empirical Bayes prior.
suppressPackageStartupMessages(library(limma))

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 4L)
mode <- args[[1L]]
expression <- as.matrix(read.delim(args[[2L]], header = FALSE, na.strings = "nan"))
if (mode == "paired") {
    # Columns contain ADT minus baseline for each subject. This is equivalent
    # to the fixed subject-blocked design on the available complete pairs.
    design <- matrix(1, ncol(expression), 1L)
    coefficient <- 1L
} else {
    stopifnot(mode == "independent")
    treated <- as.integer(strsplit(args[[4L]], "", fixed = TRUE)[[1L]])
    stopifnot(length(treated) == ncol(expression))
    design <- cbind(1, treated)
    coefficient <- 2L
}
fit <- lmFit(expression, design)
if ("legacy" %in% names(formals(eBayes))) {
    fit <- eBayes(fit, legacy = TRUE)
} else {
    fit <- eBayes(fit)
}
effect <- fit$coefficients[, coefficient]
margin <- qt(0.975, df = fit$df.total) *
    fit$stdev.unscaled[, coefficient] * sqrt(fit$s2.post)
result <- data.frame(
    log2FC = effect, CI95_low = effect - margin, CI95_high = effect + margin,
    t = fit$t[, coefficient], p = fit$p.value[, coefficient],
    q = p.adjust(fit$p.value[, coefficient], method = "BH"),
    residual_df = fit$df.residual, prior_df = fit$df.prior,
    prior_variance = fit$s2.prior
)
write.table(result, args[[3L]], quote = FALSE, sep = "\t", row.names = FALSE)
