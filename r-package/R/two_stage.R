# Two-stage missing-data SEM estimator (research comparator).
#
# Stage 1: saturated EM (μ̂_em, Σ̂_em) under MAR + normality, via
#          `magmaan_core$estimate_saturated_em_moments(raw_data)`.
# Stage 2: complete-data ML or GLS on the EM moments — `estimate_ml` /
#          `estimate_gls` with `sample_stats = list(S = cov, mean = mean,
#          nobs = n_obs)`.
#
# For `kind = "ml"` this is the packaged ML2S surface: Stage-1 ACOV
# ingredients feed the Savalei-Bentler corrected SEs and scaled chi-square.
# `kind = "gls"` remains a point-estimate research comparator.
#
# Exposed via `magmaan_core$estimate_two_stage_em` in `zzz_core.R`.
# Not a stable default estimator — currently used as a research
# comparator in experiments / the pairwise-robust-sem paper.

#' @param psd_factor Covariance factor: triangular (default) or square.
estimate_two_stage_em_impl <- function(partable, raw_data,
                                       kind = c("ml", "gls"),
                                       h_step = 1e-4,
                                       optimizer = NULL,
                                       control = NULL,
                                       bounds = NULL,
                                       stage1 = NULL,
                                       stage1_regularization = NULL,
                                       stage2_weight = "nt",
                                       dls_a = 0.5,
                                       covariance_policy = c("ordinary", "psd", "barrier"),
                                       barrier = NULL,
                                       start_eigen_floor = 1e-6,
                                       feasibility_tol = 1e-6,
    psd_factor = c("triangular", "square")) {
  psd_factor <- match.arg(psd_factor)
  kind <- match.arg(kind)
  covariance_policy <- match.arg(covariance_policy)
  stage2_weight <- match.arg(stage2_weight,
                             c("nt", "uls", "dwls", "adf", "dls", "wls"))
  if (identical(stage2_weight, "wls")) stage2_weight <- "adf"

  # Stage 1 (saturated EM moments) depends only on the data, so a caller fitting
  # several models to one dataset can build it once and pass it in via `stage1`
  # (the object returned by `estimate_saturated_em_moments()` / a prior fit's
  # `$stage1`), skipping the redundant rebuild.
  em <- if (is.null(stage1)) {
    saturated_em_moments_impl(raw_data, h_step = h_step, control = control)
  } else stage1

  finpml <- inherits(em, "magmaan_finpml_stage1")
  if (finpml) {
    if (kind != "ml" || stage2_weight != "nt" || covariance_policy != "ordinary" ||
        (!is.null(stage1_regularization) && !identical(stage1_regularization, FALSE)))
      stop("FINPML requires unrestricted Stage-2 ML with the NT weight and no Stage-1 regularization",
           call. = FALSE)
    em <- .align_finpml_stage1(em, raw_data)
  }

  stage1_raw <- NULL
  stage1_regularization_diagnostics <- NULL
  if (!is.null(stage1_regularization) &&
      !identical(stage1_regularization, FALSE)) {
    stage1_raw <- em
    regularized <- regularize_saturated_stage1_impl(
      em, stage1_regularization)
    em <- regularized$stage1
    stage1_regularization_diagnostics <- regularized$diagnostics
  }

  n_blocks <- if (finpml) 1L else length(em$cov)
  if (n_blocks == 0L)
    stop("estimate_two_stage_em: saturated_em_moments returned no blocks",
         call. = FALSE)

  cov_list  <- if (finpml) list(em$cov) else em$cov
  mean_list <- if (finpml) list(em$mean) else em$mean
  nobs <- as.integer(if (finpml) em$n else em$n_obs)

  sample_stats <- list(S = cov_list, mean = mean_list, nobs = nobs)
  if (identical(covariance_policy, "psd") && !is.null(bounds)) {
    stop("estimate_two_stage_em: PSD Stage 2 does not accept theta-space bounds",
         call. = FALSE)
  }
  b <- bounds_arg(bounds, partable, sample_stats, "estimate_two_stage_em")

  # A non-NT Stage-2 weight defines a *weighted* Stage-2 estimator (DWLS / ADF /
  # DLS), not ML. Fit it by the matching moment quadratic; the robust correction
  # below uses the same weight. `kind = "ml", stage2_weight = "nt"` is the
  # lavaan robust.two.stage path.
  weighted_stage2 <- identical(kind, "ml") && !identical(stage2_weight, "nt")

  # Capture caller-unit inputs before fitting; later audits compare this record
  # with the source/transformation and with the fit's retained sample.
  W <- if (weighted_stage2) two_stage_stage2_weight_blocks_impl(em,
    stage2_weight = stage2_weight, dls_a = dls_a) else NULL
  stage2_input <- list(moments = if (finpml) {
      list(mean = mean_list, cov = cov_list, n_obs = nobs, gamma = em$gamma)
    } else em[c("mean", "cov", "n_obs", "acov")],
    stage2_weight = stage2_weight, dls_a = dls_a, weight_blocks = W,
    covariance_policy = covariance_policy, bounds = b,
    transformation = stage1_regularization)

  fit <- if (identical(covariance_policy, "barrier")) {
    barrier <- .covariance_options("barrier", barrier = barrier)$barrier
    fit_moments_barrier_impl(partable, sample_stats,
      estimator = if (weighted_stage2) "WLS" else if (identical(kind, "ml")) "ML" else "GLS",
      W = W, target = barrier$target, weight = barrier$weight,
      optimizer = optimizer, control = control)
  } else if (identical(covariance_policy, "psd") && weighted_stage2) {
    frontier_fit_wls_psd_impl(
      partable, sample_stats, W = W, optimizer = optimizer, control = control,
      psd_factor = psd_factor, start_eigen_floor = start_eigen_floor,
      feasibility_tol = feasibility_tol)
  } else if (identical(covariance_policy, "psd") && identical(kind, "ml")) {
    frontier_fit_ml_psd_impl(
      partable, sample_stats, optimizer = optimizer, control = control,
      psd_factor = psd_factor, start_eigen_floor = start_eigen_floor,
      feasibility_tol = feasibility_tol)
  } else if (identical(covariance_policy, "psd") && identical(kind, "gls")) {
    frontier_fit_gls_psd_impl(
      partable, sample_stats, optimizer = optimizer, control = control,
      psd_factor = psd_factor, start_eigen_floor = start_eigen_floor,
      feasibility_tol = feasibility_tol)
  } else if (weighted_stage2) {
    fit_wls_impl(partable, sample_stats, W = W, optimizer = optimizer,
                 control = control, bounds = b)
  } else {
    switch(kind,
      ml  = fit_ml_impl(partable,  sample_stats, optimizer = optimizer,
                        control = control, bounds = b),
      gls = fit_gls_impl(partable, sample_stats, optimizer = optimizer,
                         control = control, bounds = b)
    )
  }

  fit$estimator <- if (identical(kind, "gls")) "two_stage_gls"
                   else if (identical(stage2_weight, "nt")) "ML2S"
                   else paste0("ML2S_", toupper(stage2_weight))
  fit$stage2_weight <- stage2_weight
  fit$stage2_dls_a <- dls_a
  fit$stage2_input <- stage2_input
  if (identical(covariance_policy, "psd")) fit$covariance_policy <- "psd"
  fit$stage1 <- em
  if (!is.null(stage1_raw)) {
    fit$stage1_raw <- stage1_raw
    fit$stage1_regularization <- stage1_regularization_diagnostics
  }
  fit$raw_data <- raw_data
  fit <- .finish_covariance_fit(fit, if (finpml) "finpml" else "saturated_fiml",
      if (identical(covariance_policy, "ordinary")) "unrestricted" else covariance_policy,
      barrier = if (identical(covariance_policy, "barrier")) barrier else NULL,
      algorithm = optimizer %||% if (identical(covariance_policy, "psd")) "nlopt-slsqp" else "nlopt-lbfgs")
  # Use the C++ fit verdict before composing automatic inference. A failed
  # candidate still owns its moments/weights for explicit numerical auditing;
  # post-fit tail calculations can be prohibitively costly far from an optimum.
  if (isTRUE(fit$converged) && identical(kind, "ml") && identical(covariance_policy, "ordinary")) {
    correction <- estimate_two_stage_em_ml_inference(
      fit, raw_data, h_step = h_step,
      stage2_weight = stage2_weight, dls_a = dls_a)
    fit$ml2s <- correction
    fit$vcov <- correction$vcov
    fit$se <- correction$se
    fit$chisq <- correction$chisq
    fit$df <- correction$df
    fit$chisq_scaled <- correction$chisq_scaled
    fit$scaling_factor <- correction$scaling_factor
  }
  fit
}
