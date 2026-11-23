# Frontier conditional Gaussian spline Stage 1 for block-MAR data.
finpml_stage1 <- function(data, u, v, C = NULL, lambda = NULL, path = NULL,
                          hc2 = FALSE, knots = 6L, eps = 0.1, mu = 0.01) {
  if (inherits(data, "magmaan_fiml_data")) {
    if (length(data$X) != 1L)
      stop("FINPML [Unsupported] requires one continuous group", call. = FALSE)
    data <- .finpml_observed_matrix(data$X[[1L]], data$mask[[1L]])
  }
  if (is.data.frame(data) && all(vapply(data, is.numeric, logical(1))))
    data <- as.matrix(data)
  if (!is.matrix(data) || !is.numeric(data) || is.complex(data))
    stop("FINPML [Unsupported] requires a continuous numeric matrix or data frame",
         call. = FALSE)
  to_columns <- function(x, name) {
    if (is.character(x)) x <- match(x, colnames(data))
    if (!is.numeric(x) || is.complex(x) || anyNA(x) ||
        any(x < 1 | x > ncol(data) | x != trunc(x)))
      stop("FINPML: invalid column selection for ", name, call. = FALSE)
    as.integer(x)
  }
  u <- to_columns(u, "u")
  v <- to_columns(v, "v")
  if (length(u) != 1L || !length(v))
    stop("FINPML [Unsupported] requires one u column and at least one v column",
         call. = FALSE)
  radii <- Filter(Negate(is.null), list(C = C, lambda = lambda, path = path))
  if (length(radii) != 1L)
    stop("FINPML: supply exactly one of C, lambda, or path", call. = FALSE)
  mode <- names(radii)
  values <- radii[[1L]]
  if (!is.numeric(values) || is.complex(values) || !length(values) ||
      (mode != "path" && length(values) != 1L))
    stop("FINPML: C and lambda must be scalars and path a nonempty numeric vector",
         call. = FALSE)
  if (!is.logical(hc2) || length(hc2) != 1L || is.na(hc2))
    stop("FINPML: hc2 must be TRUE or FALSE", call. = FALSE)
  complete <- identical(knots, "complete_distinct")
  if (!complete && (!is.numeric(knots) || is.complex(knots) || length(knots) != 1L ||
      !is.finite(knots) || knots < 0 || knots > .Machine$integer.max ||
      knots != trunc(knots)))
    stop("FINPML: knots must be a nonnegative integer or 'complete_distinct'",
         call. = FALSE)
  if (!is.numeric(eps) || is.complex(eps) || length(eps) != 1L ||
      !is.numeric(mu) || is.complex(mu) || length(mu) != 1L)
    stop("FINPML: eps and mu must be numeric scalars", call. = FALSE)

  data <- .finpml_observed_matrix(data)
  fit <- finpml_stage1_impl(data, u - 1L, v - 1L, mode, values, hc2,
    if (complete) 0L else as.integer(knots), complete, eps, mu)
  options <- list(hc2 = hc2, knots = knots, eps = eps, mu = mu)
  fit$fits <- lapply(fit$fits, function(x) {
    x$knots <- fit$knots
    x$options <- options
    x$data <- data
    names(x$mean) <- colnames(data)
    dimnames(x$cov) <- list(colnames(data), colnames(data))
    class(x) <- c("magmaan_finpml_stage1", "list")
    x
  })
  if (mode != "path") return(fit$fits[[1L]])
  class(fit) <- c("magmaan_finpml_path", "list")
  fit
}

.finpml_observed_matrix <- function(x, mask = NULL) {
  if (!is.null(mask)) x[!mask] <- NA_real_
  x[is.na(x)] <- NA_real_
  storage.mode(x) <- "double"
  rownames(x) <- NULL
  x
}

.align_finpml_stage1 <- function(stage1, raw) {
  if (!is.list(raw) || length(raw$X) != 1L)
    stop("FINPML [Unsupported] requires one group of raw observations", call. = FALSE)
  target <- .finpml_observed_matrix(raw$X[[1L]], raw$mask[[1L]])
  source <- stage1$data
  idx <- seq_len(ncol(source))
  if (!is.null(colnames(target)) && !is.null(colnames(source))) {
    if (anyDuplicated(colnames(source)) || anyDuplicated(colnames(target)))
      stop("FINPML requires unique observed variable names", call. = FALSE)
    idx <- match(colnames(target), colnames(source))
  }
  if (anyNA(idx) || !identical(unname(source[, idx, drop = FALSE]), unname(target)))
    stop("FINPML Stage 1 and Stage 2 must use the same observations and variables",
         call. = FALSE)

  # Reindex the stacked mean and lower-triangle covariance coordinates.
  p <- ncol(source)
  lower <- lower.tri(matrix(0L, p, p), diag = TRUE)
  packed <- matrix(0L, p, p)
  packed[lower] <- p + seq_len(sum(lower))
  packed[!lower] <- t(packed)[!lower]
  moments <- c(idx, packed[idx, idx, drop = FALSE][lower])
  stage1$mean <- stage1$mean[idx]
  stage1$cov <- stage1$cov[idx, idx, drop = FALSE]
  stage1$influence <- stage1$influence[, moments, drop = FALSE]
  stage1$gamma <- stage1$gamma[moments, moments, drop = FALSE]
  stage1$data <- target
  stage1
}

.finpml_nested <- function(H1, H0) {
  if (!isTRUE(H1$converged) || !isTRUE(H0$converged))
    stop("FINPML nested inference requires two converged Stage-2 fits", call. = FALSE)
  if (!identical(H1$stage1, H0$stage1))
    stop("FINPML nested inference requires identical Stage-1 fits", call. = FALSE)
  out <- finpml_nested_inference_impl(H1, H0, H1$stage1)
  class(out) <- c("magmaan_nested_test", "list")
  out
}

.finpml_fmg_specs <- function(specs) {
  for (s in specs) {
    if (isTRUE(s$ug) || identical(s$base, "ml"))
      stop("FINPML FMG tests use the RLS statistic and empirical Stage-1 Gamma",
           call. = FALSE)
  }
  specs
}
