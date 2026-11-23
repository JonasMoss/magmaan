library(magmaanlab)

utils::data("HolzingerSwineford1939", package = "lavaan")

df <- as.data.frame(HolzingerSwineford1939)
model <- "visual  =~ x1 + x2 + x3
          textual =~ x4 + x5 + x6
          speed   =~ x7 + x8 + x9"

fit <- fit_model(model, df, estimator = "ML", se = "none", test = "none")
stopifnot(inherits(fit$raw_data, "magmaan_complete_data"))

types <- c("std", "sb", "ss", "mv", "sf", "all", "pall",
           "eba2", "peba", "peba2", "peba4", "peba6", "pols")
grid <- expand.grid(type = types, ug = c(FALSE, TRUE), base = c("ml", "rls"),
                    stringsAsFactors = FALSE)
tests <- apply(grid, 1L, function(r) {
  paste(c(r[["type"]], if (identical(r[["ug"]], "TRUE")) "ug", r[["base"]]),
        collapse = "_")
})
expected_type <- sub("^peba$", "peba2", sub("^pols$", "pols2", types))
expected <- apply(expand.grid(type = expected_type, ug = c(FALSE, TRUE),
                              base = c("ml", "rls"),
                              stringsAsFactors = FALSE),
                  1L, function(r) {
                    paste(c(r[["type"]], if (identical(r[["ug"]], "TRUE")) "ug",
                            r[["base"]]), collapse = "_")
                  })

tab <- fmg_tests(fit, tests = tests)
stopifnot(inherits(tab, "magmaan_fmg_tests"))
stopifnot(identical(tab$label, expected))
stopifnot(all(c("df", "base_statistic", "method", "param", "ug",
                "eigenvalues", "lambdas", "lambdas_reference") %in% names(tab)))
stopifnot(all(tab$df == tab$df[[1L]]), tab$df[[1L]] > 0L)
stopifnot(all(tab$base %in% c("ml", "rls")))
stopifnot(all(is.finite(tab$p_value)), all(tab$p_value >= 0), all(tab$p_value <= 1))
stopifnot(all(lengths(tab$eigenvalues) >= tab$df))
stopifnot(all(lengths(tab$lambdas) == tab$df))

pv <- fmg_pvalues(fit, tests = tests)
stopifnot(identical(names(pv), tab$label))
stopifnot(isTRUE(all.equal(unname(pv), tab$p_value, tolerance = 1e-12)))

pv_explicit_data <- fmg_pvalues(fit, data = df, tests = tests[seq_len(6L)])
stopifnot(isTRUE(all.equal(unname(pv_explicit_data), tab$p_value[seq_len(6L)],
                           tolerance = 1e-12)))

fm <- fit_measures(fit, fmg = c("sb_rls", "peba4_rls"))
stopifnot(is.finite(fm$cfi), is.finite(fm$rmsea))
stopifnot(inherits(fm$fmg, "magmaan_fmg_tests"))
stopifnot(identical(fm$fmg$label, c("sb_rls", "peba4_rls")))

fit_group <- fit_model(model, df, estimator = "ML", groups = "school",
                     meanstructure = TRUE, se = "none", test = "none")
group_tests <- c("sb_ug_rls", "peba2_ug_rls", "peba4_rls", "pols2_rls")
tab_group <- fmg_tests(fit_group, tests = group_tests)
stopifnot(inherits(tab_group, "magmaan_fmg_tests"))
stopifnot(identical(tab_group$label, group_tests))
stopifnot(all(is.finite(tab_group$p_value)),
          all(tab_group$p_value >= 0), all(tab_group$p_value <= 1))
stopifnot(all(lengths(tab_group$eigenvalues) >= tab_group$df))
stopifnot(all(lengths(tab_group$lambdas) == tab_group$df))

pv_group_df <- fmg_pvalues(fit_group, data = df, tests = group_tests)
pv_group_list <- fmg_pvalues(fit_group, data = fit_group$raw_data$X,
                             tests = group_tests)
stopifnot(isTRUE(all.equal(unname(pv_group_df), tab_group$p_value,
                           tolerance = 1e-12)))
stopifnot(isTRUE(all.equal(unname(pv_group_list), tab_group$p_value,
                           tolerance = 1e-12)))

df_missing <- df
df_missing$x1[1L] <- NA_real_
err_missing <- tryCatch(fmg_tests(fit, data = df_missing), error = conditionMessage)
stopifnot(grepl("missing observed values", err_missing, fixed = TRUE))

fiml_data <- df_to_fiml_data(df_missing, model_spec(model))
err_fiml <- tryCatch(fmg_tests(fit, data = fiml_data), error = conditionMessage)
stopifnot(grepl("FIML/missing-data", err_fiml, fixed = TRUE))

# Nested complete-data FMG accepts both the ML likelihood-ratio difference and
# Browne's RLS residual-statistic difference. The model estimates remain ML;
# `_rls` changes only the asymptotically equivalent source statistic.
model_h0_complete <- "visual  =~ x1 + a*x2 + a*x3
                      textual =~ x4 + x5 + x6
                      speed   =~ x7 + x8 + x9"
fit_h0_complete <- fit_model(model_h0_complete, df, estimator = "ML",
                           se = "none", test = "none")
nested_tests <- c("std_ml", "std_rls", "sb_ml", "sb_ug_ml", "ss_rls",
                  "peba4_rls", "peba4_ug_rls", "pall_ml", "all_ml")
tab_nested <- fmg_nested(fit, fit_h0_complete, data = df,
                         tests = nested_tests)
rls_manual <-
  magmaanlab:::infer_rls_chi2_fit(
    fit_h0_complete, magmaanlab:::model_implied(fit_h0_complete))$statistic -
  magmaanlab:::infer_rls_chi2_fit(
    fit, magmaanlab:::model_implied(fit))$statistic
stopifnot(inherits(tab_nested, "magmaan_fmg_tests"))
stopifnot(identical(tab_nested$label, nested_tests))
stopifnot(identical(tab_nested$base,
                    c("ml", "rls", "ml", "ml", "rls", "rls", "rls",
                      "ml", "ml")))
stopifnot(max(abs(tab_nested$base_statistic[tab_nested$base == "rls"] -
                  rls_manual)) < 1e-10)
stopifnot(identical(tab_nested$ug,
                    grepl("_ug_", tab_nested$label, fixed = TRUE)))
stopifnot(identical(fmg_nested(fit, fit_h0_complete, data = df,
                              tests = "sb")$label,
                    "sb_ml"))
# This pair has df_diff = 1, fewer degrees of freedom than pEBA-4 has blocks.
# magmaan clamps the block count to df, so peba4 degenerates to pEBA-1, which is
# exactly the scaled-shifted statistic. Asserted so the degeneration is documented
# behaviour rather than an accident. NOTE: semTests 1.0.0 now hard-errors on this
# case instead ("pEBA cannot use more blocks than the test degrees of freedom"),
# so magmaan is deliberately the lenient one here; see project/backlog/todo.md.
stopifnot(abs(tab_nested$p_value[tab_nested$label == "peba4_rls"] -
              tab_nested$p_value[tab_nested$label == "ss_rls"]) < 1e-12)
cat("Nested complete-data biased/unbiased ML/RLS FMG workflow: ok\n")

# Continuous ULS/GLS/WLS model pairs use the estimator's quadratic-form
# difference and the same restriction-map spectrum. ULS defaults to
# normal-theory Gamma, matching lavaan; GLS/WLS default to empirical Gamma.
# WLS fit objects do not retain their caller-supplied weight, so pass it again.
W_adf <- solve(magmaan_core$robust_empirical_gamma(
  as.matrix(df[, paste0("x", 1:9)])
))
for (estimator in c("ULS", "GLS", "WLS")) {
  spec_h1_ls <- model_spec(model)
  spec_h0_ls <- model_spec(model_h0_complete)
  weight_ls <- if (identical(estimator, "WLS")) W_adf else NULL
  fit_h1_ls <- fit_model(
    spec_h1_ls, df_to_data(df, spec_h1_ls, scaling = "n-1"),
    estimator = estimator, W = weight_ls, se = "none", test = "none"
  )
  fit_h0_ls <- fit_model(
    spec_h0_ls, df_to_data(df, spec_h0_ls, scaling = "n-1"),
    estimator = estimator, W = weight_ls, se = "none", test = "none"
  )
  tab_nested_ls <- fmg_nested(
    fit_h1_ls, fit_h0_ls, data = df,
    tests = c("sb", "peba2"), A.method = "delta", weight = weight_ls
  )
  stopifnot(identical(tab_nested_ls$label, c("sb_ls", "peba2_ls")))
  stopifnot(all(tab_nested_ls$base == "ls"),
            all(is.finite(tab_nested_ls$p_value)))
}
cat("Nested continuous ULS/GLS/WLS FMG workflow: ok\n")

# ---- FIML (missing-data) FMG: first-principles UGamma spectrum --------------
# magmaan computes the missing-data UGamma spectrum from its own saturated-model
# EM information and ACOV (no semTests-style rescale hack; semTests' FIML support
# is unsound and is intentionally NOT matched). Under FIML only the biased
# Gamma-hat and the ML/LRT base are defined.
spec_f <- model_spec(model, meanstructure = TRUE)
df_na <- df
set.seed(11)
for (j in paste0("x", 1:9)) df_na[sample(nrow(df_na), 28L), j] <- NA_real_
fit_fiml <- magmaan_core$fit_fiml(spec_f, df_to_fiml_data(df_na, spec_f),
              control = list(max_iter = 8000, ftol = 1e-12, gtol = 1e-8))
stopifnot(identical(fit_fiml$estimator, "FIML"), isTRUE(fit_fiml$fiml))

tab_f <- fmg_tests(fit_fiml)
stopifnot(inherits(tab_f, "magmaan_fmg_tests"))
stopifnot(all(tab_f$base == "ml"), all(!tab_f$ug))
stopifnot(all(is.finite(tab_f$p_value)), all(tab_f$p_value >= 0), all(tab_f$p_value <= 1))
# RLS and unbiased gamma are refused under FIML.
stopifnot(grepl("RLS",
  tryCatch(fmg_tests(fit_fiml, tests = "peba4_rls"), error = conditionMessage)))
stopifnot(grepl("unbiased",
  tryCatch(fmg_tests(fit_fiml, tests = "sb_ug"), error = conditionMessage)))

if (requireNamespace("lavaan", quietly = TRUE)) {
  # Missing-data scalar oracle: lavaan's plain Yuan-Bentler test with
  # unstructured H1 information exposes the same saturated-space first moment
  # that magmaan computes as sum(FIML FMG eigenvalues). This is distinct from
  # lavaan's default MLR/Mplus trace and from lavInspect("UGamma"), which follows
  # the older SB accessor path.
  sp_f <- magmaanlab:::infer_fiml_fmg_spectrum(fit_fiml)
  lav_yb <- lavaan::cfa(model, df_na, missing = "fiml", estimator = "MLR",
                        test = "yuan.bentler",
                        h1.information = "unstructured",
                        meanstructure = TRUE)
  lav_tests <- lavaan::lavInspect(lav_yb, "test")
  lav_trace <- lav_tests$yuan.bentler$trace.UGamma
  stopifnot(is.finite(lav_trace))
  stopifnot(abs(sp_f$trace_xcheck - lav_trace) < 5e-5)

  # Validation oracle (NOT semTests): on COMPLETE data the FIML spectrum must
  # reproduce lavaan's unstructured UGamma element-for-element (the
  # h1.information = "unstructured" convention natural to FIML's EM h1 model),
  # and the FIML LRT base must match lavaan's chisq.
  fit_fc <- magmaan_core$fit_fiml(spec_f, df_to_fiml_data(df, spec_f),
              control = list(max_iter = 10000, ftol = 1e-13, gtol = 1e-9))
  sp_c <- magmaanlab:::infer_fiml_fmg_spectrum(fit_fc)
  lav_u <- lavaan::cfa(model, df, estimator = "ML", test = "satorra.bentler",
                       meanstructure = TRUE, h1.information = "unstructured")
  ev_l <- sort(Re(eigen(lavaan::lavInspect(lav_u, "UGamma"),
                        only.values = TRUE)$values),
               decreasing = TRUE)[seq_len(sp_c$df)]
  ev_m <- sort(sp_c$biased, decreasing = TRUE)
  stopifnot(max(abs(ev_m - ev_l)) < 1e-5)
  stopifnot(abs(sp_c$chi2_lrt - unname(lavaan::fitMeasures(lav_u, "chisq"))) < 1e-5)
  cat(sprintf("FIML FMG trace vs lavaan Yuan-Bentler H1 trace: ok (|d| = %.1e)\n",
              abs(sp_f$trace_xcheck - lav_trace)))
  cat(sprintf("FIML FMG vs lavaan unstructured UGamma: ok (%d cells, max|d| = %.1e)\n",
              sp_c$df, max(abs(ev_m - ev_l))))
}

# Multi-group FIML (the spectra are block-diagonal across groups).
spec_mg <- model_spec(model, group = "school",
                      group_labels = levels(HolzingerSwineford1939$school),
                      meanstructure = TRUE)
dfg <- df[, c(paste0("x", 1:9), "school")]
fit_mg <- magmaan_core$fit_fiml(spec_mg,
            df_to_fiml_data(dfg, spec_mg, group = "school"),
            control = list(max_iter = 12000, ftol = 1e-13, gtol = 1e-9))
stopifnot(fit_mg$ngroups == 2L)
tab_mg <- fmg_tests(fit_mg)
stopifnot(inherits(tab_mg, "magmaan_fmg_tests"))
stopifnot(all(tab_mg$base == "ml"), all(is.finite(tab_mg$p_value)))
cat("FIML FMG (single + multi-group) workflow: ok\n")

# ---- Two-stage ML (ML2S) FMG ------------------------------------------------
# The two-stage spectrum and Stage-2 ML base chi-square are attached to the fit
# as $ml2s; fmg_tests() applies the same eigenvalue-tail transforms to that
# triple. Under ML2S, as under FIML, only the biased Gamma-hat is defined.
# Unsuffixed tests use ML; an explicit _rls uses the full fitted-moment
# residual quadratic (means plus covariances) with the same spectrum.
fit_2s <- fit_model(model, df_na, estimator = "ML2S")
stopifnot(identical(fit_2s$estimator, "ML2S"), !is.null(fit_2s$ml2s),
          length(fit_2s$ml2s$eigvals) == fit_2s$ml2s$df)
tab_2s <- fmg_tests(fit_2s, tests = c("std", "sb", "ss", "mv", "sf", "all",
                                      "pall", "peba2", "peba4", "peba6", "pols"))
stopifnot(inherits(tab_2s, "magmaan_fmg_tests"))
stopifnot(all(tab_2s$base == "ml"), all(!tab_2s$ug))
stopifnot(all(is.finite(tab_2s$p_value)),
          all(tab_2s$p_value >= 0), all(tab_2s$p_value <= 1))
stopifnot(all(tab_2s$df == fit_2s$ml2s$df), fit_2s$ml2s$df > 0L)
# The SB transform must reproduce the two-stage mean-scaled p-value exactly.
p_sb_2s <- tab_2s$p_value[tab_2s$method == "sb"]
p_sb_ref <- pchisq(fit_2s$ml2s$chisq_scaled, fit_2s$ml2s$df, lower.tail = FALSE)
stopifnot(abs(p_sb_2s - p_sb_ref) < 1e-8)
# Default tests resolve; _ug is refused and an explicit _rls base resolves.
stopifnot(nrow(fmg_tests(fit_2s)) == 5L)
stopifnot(grepl("unbiased",
  tryCatch(fmg_tests(fit_2s, tests = "sb_ug"), error = conditionMessage)))
tab_2s_bases <- fmg_tests(fit_2s, tests = c("peba4_ml", "peba4_rls"))
stopifnot(identical(tab_2s_bases$base, c("ml", "rls")),
          all(is.finite(tab_2s_bases$base_statistic)),
          identical(tab_2s_bases$eigenvalues[[1L]],
                    tab_2s_bases$eigenvalues[[2L]]))
cat("ML2S (two-stage) FMG workflow: ok\n")

# Nested differences use the same FMG tail transforms on the Satorra-2000
# difference spectrum. FIML uses the saturated EM information convention; ML2S
# uses the two-stage convention (complete-data NT weight + EM-ACOV meat).
model_h0 <- "visual  =~ x1 + a*x2 + a*x3
             textual =~ x4 + x5 + x6
             speed   =~ x7 + x8 + x9"
fit_nf_h1 <- fit_model(model, df_na, estimator = "FIML")
fit_nf_h0 <- fit_model(model_h0, df_na, estimator = "FIML")
nt_f <- nestedTest(fit_nf_h1, fit_nf_h0, method = "restriction_map")
tab_nf <- fmg_nested(fit_nf_h1, fit_nf_h0)
stopifnot(identical(nt_f$computation, "fiml_eta"))
stopifnot(inherits(tab_nf, "magmaan_fmg_tests"))
stopifnot(all(is.finite(tab_nf$p_value)))
stopifnot(abs(tab_nf$p_value[tab_nf$method == "sb"] - nt_f$p_scaled) < 1e-8)
stopifnot(grepl("complete-data ML", tryCatch(
  fmg_nested(fit_nf_h1, fit_nf_h0, tests = "peba4_rls"),
  error = conditionMessage)))

fit_n2s_h0 <- fit_model(model_h0, df_na, estimator = "ML2S")
nt_2s <- nestedTest(fit_2s, fit_n2s_h0, method = "restriction_map")
tab_n2s <- fmg_nested(fit_2s, fit_n2s_h0)
stopifnot(identical(nt_2s$computation, "ml2s_eta"))
stopifnot(inherits(tab_n2s, "magmaan_fmg_tests"))
stopifnot(all(is.finite(tab_n2s$p_value)))
stopifnot(abs(tab_n2s$p_value[tab_n2s$method == "sb"] - nt_2s$p_scaled) < 1e-8)
stopifnot(grepl("complete-data ML", tryCatch(
  fmg_nested(fit_2s, fit_n2s_h0, tests = "peba4_rls"),
  error = conditionMessage)))
cat("Nested FIML/ML2S FMG workflow: ok\n")

# Oracle parity: magmaan's FMG p-values must match semTests::pvalues() value-for-
# value over the full test x gamma x base grid. semTests reads the UGamma spectra
# and base statistics off a lavaan robust fit; magmaan computes them itself, so an
# agreement to ~1e-8 exercises the entire chain (base stats, biased AND unbiased
# Du-Bentler gamma, every eigenvalue-tail transform). Guarded so the example still
# runs where semTests is absent.
if (requireNamespace("semTests", quietly = TRUE) &&
    requireNamespace("lavaan", quietly = TRUE)) {
  fit_l <- lavaan::sem(model, df, estimator = "ML", test = "satorra.bentler",
                       meanstructure = FALSE)
  # std ignores the gamma flavour and semTests names it std_<base> only, so omit
  # std_ug; every other method depends on the spectrum and is tested both ways.
  ug_types <- c("sb", "ss", "sf", "all", "pall", "eba2", "eba3", "eba4",
                "peba2", "peba4", "peba6", "pols2")
  g <- expand.grid(type = ug_types, ug = c(FALSE, TRUE), base = c("ml", "rls"),
                   stringsAsFactors = FALSE)
  parity_tests <- c("std_ml", "std_rls",
                    apply(g, 1L, function(r)
                      paste(c(r[["type"]], if (identical(r[["ug"]], "TRUE")) "ug",
                              r[["base"]]), collapse = "_")))
  pv_m <- fmg_pvalues(fit, tests = parity_tests)
  # semTests 1.0.0's validate_tests() requires is.character(tests); earlier
  # versions tolerated a list. `parity_tests` is already a character vector.
  pv_s <- semTests::pvalues(fit_l, tests = parity_tests)
  common <- intersect(names(pv_m), names(pv_s))
  stopifnot(setequal(names(pv_m), names(pv_s)))
  stopifnot(max(abs(pv_m[common] - pv_s[common])) < 1e-6)
  cat(sprintf("FMG vs semTests parity: ok (%d cells, max|d| = %.1e)\n",
              length(common), max(abs(pv_m[common] - pv_s[common]))))

  # The nested parity pair is deliberately NOT `model_h0_complete`, which has
  # df_diff = 1. semTests 1.0.0 refuses pEBA with more blocks than degrees of
  # freedom ("pEBA cannot use more blocks than the test degrees of freedom"), so
  # peba4 needs df_diff >= 4 to be comparable at all. Tying the two free loadings
  # in each factor (3) plus two residual variances (2) gives df_diff = 5.
  model_h0_parity <- "visual  =~ x1 + a*x2 + a*x3
                      textual =~ x4 + b*x5 + b*x6
                      speed   =~ x7 + c*x8 + c*x9
                      x1 ~~ d*x1
                      x2 ~~ d*x2
                      x3 ~~ d*x3"
  fit_h0_parity <- fit_model(model_h0_parity, df, estimator = "ML",
                           se = "none", test = "none")
  lav_h1 <- lavaan::sem(model, df, estimator = "MLM",
                        meanstructure = FALSE)
  lav_h0 <- lavaan::sem(model_h0_parity, df, estimator = "MLM",
                        meanstructure = FALSE)
  nested_parity_tests <- c("std_ml", "std_rls", "sb_ml", "sb_ug_ml",
                           "ss_rls", "peba4_rls", "peba4_ug_rls",
                           "pall_ml", "all_ml")
  # A.method MUST be "delta" here. magmaan's `fmg_nested` defaults to the exact
  # parameter-nesting restriction map, whereas semTests builds its `a` through
  # lavaan's delta machinery (`nested_factor_2000` -> `get_a_matrix`). Comparing
  # exact against delta is apples-to-oranges: it moves the spectrum by up to 13%
  # per eigenvalue (~6% in trace) and the nested tails by ~4e-4 absolute, which
  # an absolute p-value tolerance hides completely once the p-values are
  # themselves ~1e-4. Matching the convention takes this grid from 4.3e-4 to
  # 2.5e-9, so the tolerance below has real teeth in the tail. semTests 2.0.0
  # changed its own default to a weighted map, so both sides name delta
  # explicitly (TASK-179).
  tab_nested_parity <- fmg_nested(fit, fit_h0_parity, data = df,
                                  tests = nested_parity_tests,
                                  A.method = "delta")
  pv_nested_m <- stats::setNames(tab_nested_parity$p_value[
    match(nested_parity_tests, tab_nested_parity$label)], nested_parity_tests)
  pv_nested_s <- stats::setNames(vapply(nested_parity_tests, function(test) {
    unname(semTests::pvalues_nested(lav_h0, lav_h1, method = "2000",
                                    tests = test, A.method = "delta")[[1L]])
  }, numeric(1L)), nested_parity_tests)
  stopifnot(max(abs(pv_nested_m - pv_nested_s)) < 1e-7)
  cat(sprintf("Nested FMG ML/RLS vs semTests parity: ok (max|d| = %.1e)\n",
              max(abs(pv_nested_m - pv_nested_s))))
}

# The Satterthwaite mean.var.adjusted statistic is not in semTests' set, so anchor
# magmaan's `mv` (with the ML base) directly to lavaan's mean.var.adjusted p-value.
if (requireNamespace("lavaan", quietly = TRUE)) {
  lav_mv <- lavaan::sem(model, df, estimator = "ML",
                        test = c("satorra.bentler", "mean.var.adjusted"),
                        meanstructure = FALSE)
  tl <- lavaan::lavInspect(lav_mv, "test")
  pv_mv <- fmg_pvalues(fit, tests = c("mv_ml", "sb_ml"))
  stopifnot(abs(pv_mv[["mv_ml"]] - tl$mean.var.adjusted$pvalue) < 1e-6)
  stopifnot(abs(pv_mv[["sb_ml"]] - tl$satorra.bentler$pvalue) < 1e-6)
  cat("FMG mean.var.adjusted vs lavaan: ok\n")
}

cat("FMG fit-measure/inference workflow: ok\n")
