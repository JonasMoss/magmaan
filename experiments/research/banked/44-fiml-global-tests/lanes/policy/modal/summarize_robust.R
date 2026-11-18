# Summarize a robust-score policy run: Rscript summarize_robust.R <run-dir> <frozen-2026-10-29-run-dir>
args <- commandArgs(TRUE)
rows <- do.call(rbind, lapply(Sys.glob(file.path(args[1], "cells/*/replications.csv")), read.csv))
cat("rows", nrow(rows), "fit_ok", sum(rows$fit_ok), "\n")
rej <- function(p, ok) { p[!ok] <- NA; u <- is.finite(p); c(rate = 100 * mean(p[u] <= .05), usable = sum(u)) }
key <- c("model_id", "expected_df", "distribution", "missingness", "n")
cells <- unique(rows[key])
cells <- cells[order(cells$expected_df, cells$distribution, cells$missingness, cells$n), ]
cols <- c(ExpExp_peba4 = "p_expH0_exp_peba4", ObsExp_peba4 = "p_obsH0_exp_peba4",
          rob_exp = "p_expH0_exp_rob", rob_obs = "p_obsH0_exp_rob", rob_sat = "p_obsH1_obsH1_rob",
          LR_peba4 = "p_lr_peba4", MLR = "p_mlr")
out <- cells
for (nm in names(cols)) {
  out[[nm]] <- NA_real_
  out[[paste0(nm, "_n")]] <- NA_integer_
}
out$max_cond_obs <- NA_real_
for (i in seq_len(nrow(cells))) {
  z <- merge(cells[i, ], rows)
  for (nm in names(cols)) {
    r <- rej(z[[cols[[nm]]]], z$fit_ok)
    out[i, nm] <- r[["rate"]]; out[i, paste0(nm, "_n")] <- r[["usable"]]
  }
  out$max_cond_obs[i] <- max(z$obsH0_exp_rob_condition, na.rm = TRUE)
}
write.csv(out, file.path(args[1], "robust_rates.csv"), row.names = FALSE)
show <- out[, c(key, names(cols), "rob_obs_n", "max_cond_obs")]
show$model_id <- sub("_.*", "", show$model_id)
print(format(show, digits = 3), row.names = FALSE)
# Agreement with the frozen run on the existing arms (same data).
old <- read.csv(file.path(args[2], "replications.csv"))
m <- merge(rows, old, by = c("cell_id", "rep"), suffixes = c("", ".old"))
cat("\nmatched", nrow(m), "of", nrow(rows), "; max |diff| expH0_exp_stat",
    max(abs(m$expH0_exp_stat - m$expH0_exp_stat.old), na.rm = TRUE), "\n")
