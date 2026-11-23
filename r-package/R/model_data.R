model_spec <- function(syntax,
                       ...,
                       auto_var = TRUE,
                       auto_cov_lv_x = TRUE,
                       auto_cov_y = FALSE,
                       orthogonal = FALSE,
                       auto_fix_first = TRUE,
                       marker = NULL,
                       auto_fix_single = TRUE,
                       std_lv = FALSE,
                       effect_coding = FALSE,
                       fixed_x = TRUE,
                       meanstructure = "default",
                       model_type = c("sem", "growth"),
                       ordered = NULL,
                       parameterization = "delta",
                       group = NULL,
                       group_labels = NULL,
                       group_equal = NULL,
                       group_partial = NULL) {
  dots <- list(...)
  if (length(dots)) {
    stop("model_spec(): unused arguments: ", paste(names(dots), collapse = ", "))
  }
  if (!is.null(group_equal)) group_equal <- as.character(group_equal)
  if (!is.null(group_partial)) group_partial <- as.character(group_partial)
  if (!identical(meanstructure, "default") &&
      !(is.logical(meanstructure) && length(meanstructure) == 1L && !is.na(meanstructure))) {
    stop('model_spec(): `meanstructure` must be "default", TRUE or FALSE', call. = FALSE)
  }
  requested_meanstructure <- meanstructure
  model_type <- match.arg(model_type)
  if (identical(model_type, "growth")) {
    meanstructure <- TRUE
    int_ov_free <- FALSE
    int_lv_free <- TRUE
  } else {
    int_ov_free <- TRUE
    int_lv_free <- FALSE
  }
  parameterization <- match.arg(parameterization, c("delta", "theta"))
  ordered <- if (is.null(ordered)) character() else as.character(ordered)
  group_var <- if (is.null(group)) "" else as.character(group)[1L]
  n_groups <- if (is.null(group_labels)) 1L else length(group_labels)
  if (nzchar(group_var) && n_groups < 1L) n_groups <- 1L

  automatic_means <- identical(meanstructure, "default")
  if (automatic_means) {
    meanstructure <- nzchar(group_var) || n_groups > 1L || length(ordered) > 0L
  }

  if (length(ordered)) meanstructure <- TRUE

  opts <- list(
    auto_var = auto_var,
    auto_cov_lv_x = auto_cov_lv_x,
    auto_cov_y = auto_cov_y,
    orthogonal = orthogonal,
    auto_fix_first = auto_fix_first,
    marker = marker,
    auto_fix_single = auto_fix_single,
    std_lv = std_lv,
    effect_coding = effect_coding,
    fixed_x = fixed_x,
    meanstructure = meanstructure,
    model_type = model_type,
    ordered = ordered,
    parameterization = parameterization,
    group_equal = group_equal,
    group_partial = group_partial
  )
  build_args <- list(
    syntax = syntax,
    auto_var = auto_var,
    auto_cov_lv_x = auto_cov_lv_x,
    auto_cov_y = auto_cov_y,
    orthogonal = orthogonal,
    auto_fix_first = auto_fix_first,
    marker = marker,
    auto_fix_single = auto_fix_single,
    std_lv = std_lv,
    effect_coding = effect_coding,
    fixed_x = fixed_x,
    meanstructure = meanstructure,
    int_ov_free = int_ov_free,
    int_lv_free = int_lv_free,
    n_groups = n_groups,
    group_var = group_var,
    group_labels = group_labels,
    group_equal = group_equal,
    group_partial = group_partial
  )
  partable <- do.call(lavaan_lavaanify, build_args)
  # Let the parser identify intercept syntax; comments and modifiers are not
  # reliably recognized by a second R-level syntax scan.
  if (!meanstructure && any(partable$op == "~1")) {
    meanstructure <- TRUE
    build_args$meanstructure <- TRUE
    partable <- do.call(lavaan_lavaanify, build_args)
  }
  opts$meanstructure <- meanstructure
  attr(partable, "magmaan.ordered") <- ordered
  attr(partable, "magmaan.parameterization") <- parameterization

  out <- list(
    syntax = syntax,
    requested_meanstructure = requested_meanstructure,
    partable = partable,
    options = opts,
    ordered = ordered,
    parameterization = parameterization,
    group_var = group_var,
    group_labels = group_labels,
    group_equal = group_equal,
    group_partial = group_partial
  )
  class(out) <- c("magmaan_model_spec", "list")
  out
}

as_magmaan_model_spec <- function(model) {
  if (inherits(model, "magmaan_fcsem_model_spec")) {
    stop("ordinary SEM helpers do not accept native FC-SEM model specs; ",
         "use fit_ml_fcsem() or magmaan_fcsem()")
  }
  if (inherits(model, "magmaan_model_spec")) {
    if (is_native_fcsem_partable(model$partable)) {
      stop("ordinary SEM helpers do not accept native FC-SEM partables; ",
           "use fit_ml_fcsem() or magmaan_fcsem()")
    }
    return(model)
  }
  if (is.character(model) && length(model) == 1L) return(model_spec(model))
  if (is.data.frame(model)) {
    if (is_native_fcsem_partable(model)) {
      stop("ordinary SEM helpers do not accept native FC-SEM partables; ",
           "use fit_ml_fcsem() or magmaan_fcsem()")
    }
    out <- list(
      syntax = NULL,
      partable = model,
      options = list(),
      ordered = attr(model, "magmaan.ordered", exact = TRUE) %||% character(),
      parameterization = attr(model, "magmaan.parameterization", exact = TRUE) %||% "delta",
      group_var = attr(model, "magmaan.group_var", exact = TRUE) %||% "",
      group_labels = attr(model, "magmaan.group_labels", exact = TRUE)
    )
    class(out) <- c("magmaan_model_spec", "list")
    return(out)
  }
  stop("expected a magmaan model spec, model syntax string, or partable data.frame")
}

.validate_categorical_covariates <- function(pt, caller) {
  if (any(pt$exo != 0L, na.rm = TRUE)) {
    stop(caller, "(): categorical models with fixed observed covariates are unsupported: ",
         "conditional moments (conditional.x) are not implemented", call. = FALSE)
  }
}

.model_spec_has_meanstructure <- function(spec) {
  if (isTRUE(spec$options$meanstructure)) return(TRUE)
  pt <- spec$partable
  is.data.frame(pt) && "op" %in% names(pt) && any(as.character(pt$op) == "~1")
}

.rebuild_model_spec <- function(spec, group = NULL, group_labels = NULL,
                                overrides = list(), caller = "fit_model") {
  if (!is.null(spec$mplus_source)) {
    if (length(overrides)) {
      stop(caller, "(): Mplus construction options cannot be overridden; edit mplus_source instead.", call. = FALSE)
    }
    if ((!is.null(group) && !identical(as.character(group), spec$group_var)) ||
        (!is.null(group_labels) && !identical(as.character(group_labels), spec$group_labels))) {
      stop(caller, "(): [MG03] Mplus grouping is defined by GROUPING; edit mplus_source to change the group variable or labels.", call. = FALSE)
    }
    return(mplus_model(input = spec$mplus_source))
  }
  if (is.null(spec$syntax)) {
    stop(caller, "(): cannot rebuild a lavaan partable without source syntax.",
         call. = FALSE)
  }
  group <- group %||% spec$group_var %||% ""
  if (!nzchar(group)) group <- NULL
  group_labels <- group_labels %||% spec$group_labels
  options <- spec$options %||% list()
  # Re-evaluate an omitted default when a staged call adds groups or items.
  # Older specs without this field retain their stored explicit option.
  if (!is.null(spec$requested_meanstructure)) {
    options$meanstructure <- spec$requested_meanstructure
  }
  do.call(
    model_spec,
    c(list(syntax = spec$syntax, group = group, group_labels = group_labels),
      modifyList(options, overrides))
  )
}

lavaan_compare_partable <- function(x, reference, est_tolerance = NULL,
                                    ustart_tolerance = 1e-12) {
  as_pt <- function(z, arg) {
    if (inherits(z, "magmaan_model_spec")) return(z$partable)
    if (is.list(z) && !is.data.frame(z) && !is.null(z$partable)) return(z$partable)
    if (is.data.frame(z)) return(z)
    stop("lavaan_compare_partable(): `", arg, "` must be a partable data.frame, ",
         "magmaan model spec, or magmaan fit list")
  }
  got <- as_pt(x, "x")
  exp <- as_pt(reference, "reference")

  required <- c("lhs", "op", "rhs", "group", "free", "ustart", "label", "plabel")
  missing_got <- setdiff(required, names(got))
  missing_exp <- setdiff(required, names(exp))
  if (length(missing_got)) {
    stop("lavaan_compare_partable(): `x` is missing columns: ",
         paste(missing_got, collapse = ", "))
  }
  if (length(missing_exp)) {
    stop("lavaan_compare_partable(): `reference` is missing columns: ",
         paste(missing_exp, collapse = ", "))
  }

  text_col <- function(pt, col) {
    if (!col %in% names(pt)) return(rep("", nrow(pt)))
    out <- as.character(pt[[col]])
    out[is.na(out)] <- ""
    out
  }
  int_col <- function(pt, col) {
    if (!col %in% names(pt)) return(rep(0L, nrow(pt)))
    out <- suppressWarnings(as.integer(pt[[col]]))
    out[is.na(out)] <- 0L
    out
  }
  num_col <- function(pt, col) {
    if (!col %in% names(pt)) return(rep(NA_real_, nrow(pt)))
    suppressWarnings(as.numeric(pt[[col]]))
  }

  normalize <- function(pt) {
    data.frame(
      .row = seq_len(nrow(pt)),
      lhs = text_col(pt, "lhs"),
      op = text_col(pt, "op"),
      rhs = text_col(pt, "rhs"),
      user = int_col(pt, "user"),
      block = int_col(pt, "block"),
      group = int_col(pt, "group"),
      free = int_col(pt, "free"),
      exo = int_col(pt, "exo"),
      ustart = num_col(pt, "ustart"),
      label = text_col(pt, "label"),
      plabel = text_col(pt, "plabel"),
      est = num_col(pt, "est"),
      stringsAsFactors = FALSE
    )
  }

  g <- normalize(got)
  e <- normalize(exp)
  key <- function(pt, i, include_group = TRUE) {
    prefix <- if (include_group) paste0("group=", pt$group[[i]], "|") else ""
    paste0(prefix, "op=", pt$op[[i]], "|lhs=", pt$lhs[[i]], "|rhs=", pt$rhs[[i]])
  }
  row_label <- function(pt, i) {
    paste0("[", key(pt, i), ", free=", pt$free[[i]],
           ", label=", pt$label[[i]], ", plabel=", pt$plabel[[i]], "]")
  }
  same_num <- function(a, b, tol) {
    if (is.na(a) || is.na(b)) return(is.na(a) && is.na(b))
    abs(a - b) <= tol
  }
  fixed_zero <- function(pt, i) {
    pt$free[[i]] == 0L &&
      ((!is.na(pt$ustart[[i]]) && abs(pt$ustart[[i]]) <= ustart_tolerance) ||
         (!is.na(pt$est[[i]]) && abs(pt$est[[i]]) <= (est_tolerance %||% 1e-12)))
  }
  score <- function(gi, ei) {
    sum(g[gi, c("user", "block", "group", "free", "exo")] ==
          e[ei, c("user", "block", "group", "free", "exo")]) +
      2L * (g$label[[gi]] == e$label[[ei]]) +
      2L * (g$plabel[[gi]] == e$plabel[[ei]]) +
      as.integer(same_num(g$ustart[[gi]], e$ustart[[ei]], ustart_tolerance))
  }
  best_match <- function(ei, used, include_group) {
    target <- key(e, ei, include_group)
    candidates <- which(!used & vapply(seq_len(nrow(g)), function(gi) {
      identical(key(g, gi, include_group), target)
    }, logical(1)))
    if (!length(candidates)) return(NA_integer_)
    candidates[[which.max(vapply(candidates, score, numeric(1), ei = ei))]]
  }

  failures <- data.frame(category = character(), detail = character(),
                         stringsAsFactors = FALSE)
  add_failure <- function(category, detail) {
    failures <<- rbind(failures, data.frame(category = category, detail = detail,
                                            stringsAsFactors = FALSE))
  }
  add_drift <- function(category, field, gi, ei) {
    add_failure(category, paste0(field, " for ", row_label(e, ei),
                                 ": got=", as.character(g[[field]][[gi]]),
                                 " expected=", as.character(e[[field]][[ei]])))
  }

  used <- rep(FALSE, nrow(g))
  for (ei in seq_len(nrow(e))) {
    gi <- best_match(ei, used, include_group = TRUE)
    if (is.na(gi)) {
      gi <- best_match(ei, used, include_group = FALSE)
      if (is.na(gi)) {
        add_failure("missing row", row_label(e, ei))
        next
      }
      add_failure("group drift", paste0(row_label(e, ei), ": got group=",
                                        g$group[[gi]], " expected group=", e$group[[ei]]))
    }
    used[[gi]] <- TRUE

    if (!identical(g$label[[gi]], e$label[[ei]])) add_drift("label drift", "label", gi, ei)
    if (!identical(g$plabel[[gi]], e$plabel[[ei]])) add_drift("plabel drift", "plabel", gi, ei)
    if (!identical(g$free[[gi]], e$free[[ei]])) add_drift("free-index drift", "free", gi, ei)
    if (!same_num(g$ustart[[gi]], e$ustart[[ei]], ustart_tolerance)) {
      add_failure("ustart drift", paste0(row_label(e, ei), ": got=", g$ustart[[gi]],
                                         " expected=", e$ustart[[ei]]))
    }
    for (field in c("user", "block", "exo")) {
      if (!identical(g[[field]][[gi]], e[[field]][[ei]])) {
        add_drift("metadata drift", field, gi, ei)
      }
    }
    if (!is.null(est_tolerance) && "est" %in% names(got) && "est" %in% names(exp) &&
        !same_num(g$est[[gi]], e$est[[ei]], est_tolerance)) {
      add_failure("estimate drift", paste0(row_label(e, ei), ": got=", g$est[[gi]],
                                           " expected=", e$est[[ei]]))
    }
  }

  for (gi in which(!used)) {
    add_failure(if (fixed_zero(g, gi)) "extra fixed-zero row" else "extra row",
                row_label(g, gi))
  }

  counts <- if (nrow(failures)) table(failures$category) else integer()
  structure(list(ok = nrow(failures) == 0L,
                 failures = failures,
                 counts = counts),
            class = "magmaan_partable_comparison")
}

#' Categorical statistics with conventional or exact first-stage Gamma
#'
#' Exact Gamma requires complete observations and retains exact sampling rows
#' and diagonal-Gamma influence for RDWLS. Both first-stage inference selectors
#' use exact rows on these stats. DWLS stats default to conventional OPG Gamma.
#' @param gamma Gamma source: `"opg"` (default) or `"exact"` for RDWLS.
#' @rdname categorical_gamma
data_ordinal_stats_from_df <- function(x, model, ordered = NULL, group = NULL,
                                       missing = c("listwise", "error", "pairwise"),
                                       pd_gamma = c("overlap", "nominal"),
                                       robust = c("none", "ml", "h_weighted", "dpd", "huber_residual"),
                                       alpha = 0.3,
                                       h_kind = c("wma_hard_cap", "ml", "smooth_cap", "exp_cap"),
                                       h_k = 1.5, h_a = 1.6, h_b = 2.2,
                                       h_lambda = 0.2,
                                       clip = c("hard_huber", "pseudo_huber",
                                                "tukey_biweight", "none"),
                                       k = NULL, full_wls_weight = TRUE, gamma = c("opg", "exact")) {
  missing <- match.arg(missing)
  if (match.arg(gamma) == "exact" && (missing == "pairwise" || anyNA(x))) stop("RDWLS exact Gamma requires complete observations")
  pd_gamma <- match.arg(pd_gamma)
  robust <- match.arg(robust)
  h_kind <- match.arg(h_kind)
  clip <- match.arg(clip)
  if (is.null(k)) {
    k <- if (identical(clip, "tukey_biweight")) 4.685 else 1.345
  }
  if (!is.data.frame(x)) stop("data_ordinal_stats_from_df(): `x` must be a data.frame")
  model <- as_magmaan_model_spec(model)
  ordered <- if (is.null(ordered)) model$ordered else as.character(ordered)
  if (!length(ordered)) stop("data_ordinal_stats_from_df(): `ordered` must name ordered variables")
  .validate_categorical_covariates(model$partable, "data_ordinal_stats_from_df")

  group_var <- if (is.null(group)) model$group_var else as.character(group)[1L]
  if (is.null(group_var) || !nzchar(group_var)) group_var <- ""
  labels <- character()
  if (nzchar(group_var)) {
    if (!group_var %in% names(x)) stop("data_ordinal_stats_from_df(): grouping column not found: ", group_var)
    g <- x[[group_var]]
    if (anyNA(g)) stop("data_ordinal_stats_from_df(): grouping column contains missing values")
    labels <- model$group_labels
    if (is.null(labels) || !length(labels)) labels <- unique(as.character(g))
    labels <- as.character(labels)
  }

  rep <- model_matrix_rep(model$partable)
  ov_by_group <- rep$ov_names
  if (!is.list(ov_by_group)) ov_by_group <- list(ov_by_group)
  if (length(labels) && length(ov_by_group) != length(labels)) {
    stop("data_ordinal_stats_from_df(): model/data group count mismatch")
  }

  make_block <- function(rows, ov, label = NULL) {
    if (!setequal(ordered, ov)) {
      stop("data_ordinal_stats_from_df(): v1 ordinal LS requires all observed variables to be ordered")
    }
    miss_cols <- setdiff(ov, names(x))
    if (length(miss_cols)) stop("data_ordinal_stats_from_df(): data is missing observed variables: ", paste(miss_cols, collapse = ", "))
    block <- x[rows, ov, drop = FALSE]
    cc <- stats::complete.cases(block)
    if (!all(cc) && missing != "pairwise") {
      if (missing == "error") {
        suffix <- if (is.null(label)) "" else paste0(" in group '", label, "'")
        stop("data_ordinal_stats_from_df(): missing observed values", suffix)
      }
      block <- block[cc, , drop = FALSE]
    }
    if (nrow(block) < 2L) stop("data_ordinal_stats_from_df(): fewer than 2 rows")
    mat <- matrix(NA_real_, nrow(block), length(ov), dimnames = list(NULL, ov))
    for (j in seq_along(ov)) {
      v <- block[[ov[[j]]]]
      if (is.factor(v)) {
        counts <- tabulate(as.integer(v), nbins = nlevels(v))
        if (any(counts == 0L)) {
          suffix <- if (is.null(label)) "" else paste0(" in group '", label, "'")
          stop("data_ordinal_stats_from_df(): empty ordinal category for ", ov[[j]], suffix)
        }
        mat[, j] <- as.integer(v)
      } else {
        vals <- sort(unique(v[!is.na(v)]))
        mat[, j] <- match(v, vals)
      }
    }
    mat
  }

  if (nzchar(group_var)) {
    g_chr <- as.character(x[[group_var]])
    if (!all(g_chr %in% labels)) {
      stop("data_ordinal_stats_from_df(): data contains groups outside `group_labels`: ",
           paste(setdiff(unique(g_chr), labels), collapse = ", "))
    }
    X <- Map(function(label, ov) make_block(g_chr == label, ov, label), labels, ov_by_group)
    names(X) <- labels
  } else {
    X <- list(make_block(rep(TRUE, nrow(x)), ov_by_group[[1L]]))
  }
  if (missing == "pairwise") {
    if (!robust %in% c("none", "ml")) {
      stop("data_ordinal_stats_from_df(): missing = \"pairwise\" currently supports only ML ordinal pair statistics")
    }
    out <- data_ordinal_stats_observed_from_raw(
      X, pd_gamma = pd_gamma, full_wls_weight = full_wls_weight)
  } else {
    out <- data_ordinal_stats_from_raw(
      X, robust = robust, alpha = alpha, h_kind = h_kind, h_k = h_k,
      h_a = h_a, h_b = h_b, h_lambda = h_lambda, clip = clip, k = k,
      full_wls_weight = full_wls_weight, gamma = match.arg(gamma)
    )
  }
  out$X <- X
  out$ov_names <- ov_by_group
  out$ordered <- ordered
  out$group_var <- group_var
  out$group_labels <- labels
  for (b in seq_along(out$R)) {
    nm <- ov_by_group[[b]]
    dimnames(out$R[[b]]) <- list(nm, nm)
  }
  class(out) <- c("magmaan_ordinal_data", "list")
  out$deletion <- .deletion_record(x, ov_by_group, group_var, labels, missing)
  out
}

.mixed_ordinal_blocks_from_df <- function(x, model, ordered = NULL, group = NULL,
                                          caller, keep_missing = FALSE) {
  if (!is.data.frame(x)) stop(caller, "(): `x` must be a data.frame")
  model <- as_magmaan_model_spec(model)
  ordered <- if (is.null(ordered)) model$ordered else as.character(ordered)
  if (!length(ordered)) stop(caller, "(): `ordered` must name ordered variables")
  .validate_categorical_covariates(model$partable, caller)

  group_var <- if (is.null(group)) model$group_var else as.character(group)[1L]
  if (is.null(group_var) || !nzchar(group_var)) group_var <- ""
  labels <- character()
  if (nzchar(group_var)) {
    if (!group_var %in% names(x)) {
      stop(caller, "(): grouping column not found: ", group_var)
    }
    g <- x[[group_var]]
    if (anyNA(g)) stop(caller, "(): grouping column contains missing values")
    labels <- model$group_labels
    if (is.null(labels) || !length(labels)) labels <- unique(as.character(g))
    labels <- as.character(labels)
  }

  rep <- model_matrix_rep(model$partable)
  ov_by_group <- rep$ov_names
  if (!is.list(ov_by_group)) ov_by_group <- list(ov_by_group)
  if (length(labels) && length(ov_by_group) != length(labels)) {
    stop(caller, "(): model/data group count mismatch")
  }

  make_block <- function(rows, ov, label = NULL) {
    if (!all(ordered %in% ov)) {
      stop(caller, "(): ordered variables must be observed model variables")
    }
    if (setequal(ordered, ov)) {
      stop(caller, "(): use data_ordinal_stats_from_df() for all-ordinal data")
    }
    miss_cols <- setdiff(ov, names(x))
    if (length(miss_cols)) {
      stop(caller, "(): data is missing observed variables: ",
           paste(miss_cols, collapse = ", "))
    }
    block <- x[rows, ov, drop = FALSE]
    if (!keep_missing) {
      block <- block[stats::complete.cases(block), , drop = FALSE]
    }
    if (nrow(block) < 2L) stop(caller, "(): fewer than 2 rows")

    mat <- matrix(NA_real_, nrow(block), length(ov), dimnames = list(NULL, ov))
    mask <- integer(length(ov))
    for (j in seq_along(ov)) {
      v <- block[[ov[[j]]]]
      if (ov[[j]] %in% ordered) {
        mask[[j]] <- 1L
        if (is.factor(v)) {
          counts <- tabulate(as.integer(v), nbins = nlevels(v))
          if (any(counts == 0L)) {
            suffix <- if (is.null(label)) "" else paste0(" in group '", label, "'")
            stop(caller, "(): empty ordinal category for ", ov[[j]], suffix)
          }
          mat[, j] <- as.integer(v)
        } else {
          vals <- sort(unique(v[!is.na(v)]))
          if (!length(vals)) {
            suffix <- if (is.null(label)) "" else paste0(" in group '", label, "'")
            stop(caller, "(): no observed ordinal categories for ", ov[[j]], suffix)
          }
          mat[, j] <- match(v, vals)
        }
      } else {
        if (!is.numeric(v)) {
          stop(caller, "(): continuous variable is not numeric: ", ov[[j]])
        }
        mat[, j] <- as.numeric(v)
      }
    }
    list(X = mat, ordered_mask = mask)
  }

  if (nzchar(group_var)) {
    g_chr <- as.character(x[[group_var]])
    if (!all(g_chr %in% labels)) {
      stop(caller, "(): data contains groups outside `group_labels`: ",
           paste(setdiff(unique(g_chr), labels), collapse = ", "))
    }
    blocks <- Map(function(label, ov) make_block(g_chr == label, ov, label),
                  labels, ov_by_group)
    X <- lapply(blocks, `[[`, "X")
    ordered_mask <- lapply(blocks, `[[`, "ordered_mask")
    names(X) <- labels
  } else {
    blk <- make_block(rep(TRUE, nrow(x)), ov_by_group[[1L]])
    X <- list(blk$X)
    ordered_mask <- list(blk$ordered_mask)
  }

  list(X = X, ordered_mask = ordered_mask, ov_names = ov_by_group,
       ordered = ordered, group_var = group_var, group_labels = labels,
       deletion = .deletion_record(x, ov_by_group, group_var, labels,
         if (keep_missing) "pairwise" else "listwise"))
}

.stamp_mixed_ordinal_stats <- function(out, ctx) {
  out$deletion <- ctx$deletion
  out$X <- ctx$X
  out$ov_names <- ctx$ov_names
  out$ordered <- ctx$ordered
  out$group_var <- ctx$group_var
  out$group_labels <- ctx$group_labels
  for (b in seq_along(out$R)) {
    nm <- ctx$ov_names[[b]]
    dimnames(out$R[[b]]) <- list(nm, nm)
    names(out$mean[[b]]) <- nm
  }
  class(out) <- c("magmaan_mixed_ordinal_data", "list")
  out
}

#' @rdname categorical_gamma
data_mixed_ordinal_stats_from_df <- function(x, model, ordered = NULL, group = NULL,
                                             missing = c("listwise", "error"),
                                             polyserial = c("ml", "dpd", "huber_residual"),
                                             alpha = 0.3,
                                             clip = c("hard_huber", "pseudo_huber",
                                                      "tukey_biweight", "none"),
                                             k = NULL,
                                             full_wls_weight = TRUE, gamma = c("opg", "exact")) {
  missing <- match.arg(missing)
  if (match.arg(gamma) == "exact" && (missing == "pairwise" || anyNA(x))) stop("RDWLS exact Gamma requires complete observations")
  polyserial <- match.arg(polyserial)
  clip <- match.arg(clip)
  if (is.null(k)) {
    k <- if (identical(clip, "tukey_biweight")) 4.685 else 1.345
  }
  if (!is.data.frame(x)) stop("data_mixed_ordinal_stats_from_df(): `x` must be a data.frame")
  model <- as_magmaan_model_spec(model)
  ordered <- if (is.null(ordered)) model$ordered else as.character(ordered)
  if (!length(ordered)) stop("data_mixed_ordinal_stats_from_df(): `ordered` must name ordered variables")
  .validate_categorical_covariates(model$partable, "data_mixed_ordinal_stats_from_df")

  group_var <- if (is.null(group)) model$group_var else as.character(group)[1L]
  if (is.null(group_var) || !nzchar(group_var)) group_var <- ""
  labels <- character()
  if (nzchar(group_var)) {
    if (!group_var %in% names(x)) stop("data_mixed_ordinal_stats_from_df(): grouping column not found: ", group_var)
    g <- x[[group_var]]
    if (anyNA(g)) stop("data_mixed_ordinal_stats_from_df(): grouping column contains missing values")
    labels <- model$group_labels
    if (is.null(labels) || !length(labels)) labels <- unique(as.character(g))
    labels <- as.character(labels)
  }

  rep <- model_matrix_rep(model$partable)
  ov_by_group <- rep$ov_names
  if (!is.list(ov_by_group)) ov_by_group <- list(ov_by_group)
  if (length(labels) && length(ov_by_group) != length(labels)) {
    stop("data_mixed_ordinal_stats_from_df(): model/data group count mismatch")
  }

  make_block <- function(rows, ov, label = NULL) {
    if (!all(ordered %in% ov)) {
      stop("data_mixed_ordinal_stats_from_df(): ordered variables must be observed model variables")
    }
    if (setequal(ordered, ov)) {
      stop("data_mixed_ordinal_stats_from_df(): use data_ordinal_stats_from_df() for all-ordinal data")
    }
    miss_cols <- setdiff(ov, names(x))
    if (length(miss_cols)) stop("data_mixed_ordinal_stats_from_df(): data is missing observed variables: ", paste(miss_cols, collapse = ", "))
    block <- x[rows, ov, drop = FALSE]
    cc <- stats::complete.cases(block)
    if (!all(cc)) {
      if (missing == "error") {
        suffix <- if (is.null(label)) "" else paste0(" in group '", label, "'")
        stop("data_mixed_ordinal_stats_from_df(): missing observed values", suffix)
      }
      block <- block[cc, , drop = FALSE]
    }
    if (nrow(block) < 2L) stop("data_mixed_ordinal_stats_from_df(): fewer than 2 complete rows")
    mat <- matrix(NA_real_, nrow(block), length(ov), dimnames = list(NULL, ov))
    mask <- integer(length(ov))
    for (j in seq_along(ov)) {
      v <- block[[ov[[j]]]]
      if (ov[[j]] %in% ordered) {
        mask[[j]] <- 1L
        if (is.factor(v)) {
          counts <- tabulate(as.integer(v), nbins = nlevels(v))
          if (any(counts == 0L)) {
            suffix <- if (is.null(label)) "" else paste0(" in group '", label, "'")
            stop("data_mixed_ordinal_stats_from_df(): empty ordinal category for ", ov[[j]], suffix)
          }
          mat[, j] <- as.integer(v)
        } else {
          vals <- sort(unique(v))
          mat[, j] <- match(v, vals)
        }
      } else {
        if (!is.numeric(v)) stop("data_mixed_ordinal_stats_from_df(): continuous variable is not numeric: ", ov[[j]])
        mat[, j] <- as.numeric(v)
      }
    }
    list(X = mat, ordered_mask = mask)
  }

  if (nzchar(group_var)) {
    g_chr <- as.character(x[[group_var]])
    if (!all(g_chr %in% labels)) {
      stop("data_mixed_ordinal_stats_from_df(): data contains groups outside `group_labels`: ",
           paste(setdiff(unique(g_chr), labels), collapse = ", "))
    }
    blocks <- Map(function(label, ov) make_block(g_chr == label, ov, label), labels, ov_by_group)
    X <- lapply(blocks, `[[`, "X")
    ordered_mask <- lapply(blocks, `[[`, "ordered_mask")
    names(X) <- labels
  } else {
    blk <- make_block(rep(TRUE, nrow(x)), ov_by_group[[1L]])
    X <- list(blk$X)
    ordered_mask <- list(blk$ordered_mask)
  }
  out <- data_mixed_ordinal_stats_from_raw(
    X, ordered_mask, polyserial = polyserial, alpha = alpha, clip = clip, k = k,
    full_wls_weight = full_wls_weight, gamma = match.arg(gamma)
  )
  out$X <- X
  out$ov_names <- ov_by_group
  out$ordered <- ordered
  out$group_var <- group_var
  out$group_labels <- labels
  for (b in seq_along(out$R)) {
    nm <- ov_by_group[[b]]
    dimnames(out$R[[b]]) <- list(nm, nm)
    names(out$mean[[b]]) <- nm
  }
  class(out) <- c("magmaan_mixed_ordinal_data", "list")
  out$deletion <- .deletion_record(x, ov_by_group, group_var, labels, missing)
  out
}

data_mixed_ordinal_stats_observed_from_df <- function(x, model, ordered = NULL,
                                                      group = NULL,
                                                      full_wls_weight = TRUE) {
  ctx <- .mixed_ordinal_blocks_from_df(
    x, model, ordered = ordered, group = group,
    caller = "data_mixed_ordinal_stats_observed_from_df",
    keep_missing = TRUE
  )
  out <- data_mixed_ordinal_stats_observed_from_raw(
    ctx$X, ctx$ordered_mask, full_wls_weight = full_wls_weight)
  .stamp_mixed_ordinal_stats(out, ctx)
}

data_mixed_ordinal_stats_hybrid_fiml_from_df <- function(x, model, ordered = NULL,
                                                         group = NULL,
                                                         full_wls_weight = TRUE,
                                                         h_step = 1e-4) {
  ctx <- .mixed_ordinal_blocks_from_df(
    x, model, ordered = ordered, group = group,
    caller = "data_mixed_ordinal_stats_hybrid_fiml_from_df",
    keep_missing = TRUE
  )
  out <- data_mixed_ordinal_stats_hybrid_fiml_from_raw(
    ctx$X, ctx$ordered_mask, full_wls_weight = full_wls_weight,
    h_step = h_step)
  .stamp_mixed_ordinal_stats(out, ctx)
}

# A specification augmented from declared categories (augment_model_spec())
# fits only data with those category counts; name a mismatch instead of
# failing inside the fit. Threshold rows written in syntax keep their own
# checks.
.check_declared_categories <- function(model, ov_by_group, n_levels, ordered_mask = NULL) {
  categories <- if (inherits(model, "magmaan_model_spec")) model$categories else NULL
  if (is.null(categories)) return(invisible(NULL))
  for (b in seq_along(ov_by_group)) {
    for (j in seq_along(ov_by_group[[b]])) {
      if (!is.null(ordered_mask) && !ordered_mask[[b]][[j]]) next
      v <- ov_by_group[[b]][[j]]
      declared <- length(categories[[v]])
      observed <- as.integer(n_levels[[b]][[j]])
      if (declared != observed) {
        stop(sprintf(paste0(
          "ordinal model: the model declares %d categories for %s, but the data ",
          "have %d%s; construct the model with the data's categories"),
          declared, v, observed, if (length(ov_by_group) > 1L) paste0(" in group ", b) else ""),
          call. = FALSE)
      }
    }
  }
  invisible(NULL)
}

# The rows ordinal augmentation adds: per group and ordered variable, in
# variable order, one free threshold row per category boundary and then one
# fixed scale row. Unset columns copy the table's first row. Columns are
# filled whole, because inserting rows one at a time dominated ordinal fit time.
.ordinal_rows <- function(pt, ov_by_group, n_thresholds, thresholds,
                          release_thresholds, preserve_scales = FALSE) {
  per_variable <- lapply(n_thresholds, function(k) as.integer(k) + 1L)
  n_new <- sum(unlist(per_variable))
  rows <- pt[rep(NA_integer_, n_new), names(pt), drop = FALSE]
  if (!n_new) return(rows)
  for (column in names(pt)) rows[[column]] <- rep(pt[[column]][1L], n_new)
  level <- unlist(lapply(n_thresholds, function(k)
    lapply(k, function(n) c(seq_len(n), 0L))), use.names = FALSE)
  is_threshold <- level > 0L
  starts <- unlist(thresholds, use.names = FALSE)
  if (length(starts) != sum(is_threshold)) {
    stop("ordinal augmentation: ", length(starts), " threshold values for ",
         sum(is_threshold), " category boundaries", call. = FALSE)
  }
  group <- rep(seq_along(ov_by_group), vapply(per_variable, sum, integer(1)))
  lhs <- unlist(Map(rep, ov_by_group, per_variable), use.names = FALSE)
  next_free <- if (length(pt$free)) max(pt$free, na.rm = TRUE) else 0L
  existing_scale <- !is_threshold & paste(lhs, group) %in%
    paste(pt$lhs[pt$op == "~*~" & pt$lhs == pt$rhs],
          pt$group[pt$op == "~*~" & pt$lhs == pt$rhs])
  # Only the all-ordinal route historically preserves source scale rows.
  if (preserve_scales && any(existing_scale)) {
    keep <- !existing_scale
    rows <- rows[seq_len(sum(keep)), , drop = FALSE]
    level <- level[keep]
    lhs <- lhs[keep]
    group <- group[keep]
    is_threshold <- is_threshold[keep]
    n_new <- sum(keep)
  }
  rows$id <- nrow(pt) + seq_len(n_new)
  rows$lhs <- lhs
  rows$op <- ifelse(is_threshold, "|", "~*~")
  rows$rhs <- ifelse(is_threshold, paste0("t", level), lhs)
  rows$user <- 0L
  rows$block <- group
  rows$group <- group
  rows$free <- 0L
  rows$free[is_threshold] <- next_free + seq_len(sum(is_threshold))
  rows$exo <- 0L
  rows$ustart <- 1.0
  rows$ustart[is_threshold] <- starts
  # Equated thresholds: a shared label across groups ties (variable, level)
  # the way build ties loadings, so from_lavaan_partable emits the cross-group
  # `==` constraints lavaan's group.equal = "thresholds" does.
  rows$label <- ""
  if (release_thresholds) {
    rows$label[is_threshold] <- paste0(".theq.", lhs[is_threshold], ".t", level[is_threshold])
  }
  rows$plabel <- ""
  rows$plabel[is_threshold] <- paste0(".p", rows$id[is_threshold], ".")
  rows
}

augment_ordinal_partable <- function(model, ordinal_stats) {
  if (!is.null(model$mplus_source) && length(model$ordered)) {
    ov <- ordinal_stats$ov_names
    if (!is.list(ov)) ov <- list(ov)
    counts <- Map(function(names, levels) as.integer(levels[match(model$ordered, names)]),
      ov, ordinal_stats$n_levels)
    pt <- mplus_ordinal_partable_impl(model$mplus_source, counts)
    attr(pt, "magmaan.ordered") <- model$ordered
    attr(pt, "magmaan.parameterization") <- model$parameterization
    return(pt)
  }
  pt0 <- partable_arg(model)
  .validate_categorical_covariates(pt0, "augment_ordinal_partable")
  parameterization <- attr(pt0, "magmaan.parameterization", exact = TRUE) %||% "delta"
  # `group.equal` families lavaan_lavaanify stamped as enum indices (Loadings 0,
  # Thresholds 1, ...). When thresholds are equated across groups, lavaan's
  # Wu-Estabrook identification frees the group-2+ latent-response scale (the
  # ordinal `~~` residual variance) and ties the thresholds; the C++ ordinal
  # prep performs the release, but only if augment leaves the group-2+ scale
  # free here instead of pinning it like the single-group convention.
  ge <- attr(pt0, "magmaan.group_equal", exact = TRUE)
  release_thresholds <- !is.null(ge) && (1L %in% as.integer(ge))
  fix_delta_variances <- function(pt, ov_by_group, n_levels) {
    for (b in seq_along(ov_by_group)) {
      ovs <- ov_by_group[[b]]
      for (j in seq_along(ovs)) {
        binary <- isTRUE(as.integer(n_levels[[b]][[j]]) == 2L)
        # Released scale: leave the group-2+ non-binary ordinal variance free
        # for the C++ release. Binary indicators have no separable scale, so
        # lavaan vetoes the release and they stay fixed like group 1.
        if (release_thresholds && b >= 2L && !binary) next
        idx <- pt$op == "~~" & pt$lhs == pt$rhs & pt$lhs == ovs[[j]] &
          pt$group == b & pt$user == 0L
        pt$free[idx] <- 0L
        pt$ustart[idx] <- 1.0
      }
    }
    free_old <- pt$free
    vals <- sort(unique(free_old[free_old > 0L]))
    if (length(vals)) {
      map <- setNames(seq_along(vals), vals)
      pt$free[free_old > 0L] <- unname(map[as.character(free_old[free_old > 0L])])
    }
    pt
  }
  reorder_delta_free <- function(pt) {
    append_unique <- function(ids, add) unique(c(ids, add[!is.na(add) & add > 0L]))
    ids <- integer()
    groups <- sort(unique(pt$group[pt$group > 0L]))
    for (g in groups) {
      in_group <- pt$group == g
      ids <- append_unique(ids, pt$free[in_group & pt$op == "=~"])
      ids <- append_unique(ids, pt$free[in_group & pt$op == "|"])
      ids <- append_unique(ids, pt$free[in_group & !(pt$op %in% c("=~", "|"))])
    }
    if (length(ids)) {
      map <- setNames(seq_along(ids), ids)
      old <- pt$free
      pt$free[old > 0L] <- unname(map[as.character(old[old > 0L])])
    }
    pt
  }

  pt <- pt0
  ov_by_group <- ordinal_stats$ov_names
  if (!is.list(ov_by_group)) ov_by_group <- list(ov_by_group)
  pt <- fix_delta_variances(pt, ov_by_group, ordinal_stats$n_levels)
  if (any(pt$op == "|")) {
    .check_declared_categories(model, ov_by_group, ordinal_stats$n_levels)
    return(reorder_delta_free(pt))
  }
  rows <- .ordinal_rows(pt, ov_by_group,
                        lapply(ordinal_stats$n_levels, function(z) as.integer(z) - 1L),
                        ordinal_stats$thresholds, release_thresholds, preserve_scales = TRUE)
  out <- reorder_delta_free(rbind(pt, rows))
  attr(out, "magmaan.group_var") <- attr(pt, "magmaan.group_var", exact = TRUE)
  attr(out, "magmaan.group_labels") <- attr(pt, "magmaan.group_labels", exact = TRUE)
  attr(out, "magmaan.ordered") <- ordinal_stats$ordered
  attr(out, "magmaan.parameterization") <- parameterization
  attr(out, "magmaan.group_equal") <- attr(pt, "magmaan.group_equal", exact = TRUE)
  out
}

augment_mixed_ordinal_partable <- function(model, mixed_stats) {
  pt <- partable_arg(model)
  .validate_categorical_covariates(pt, "augment_mixed_ordinal_partable")
  parameterization <- attr(pt, "magmaan.parameterization", exact = TRUE) %||% "delta"
  ge <- attr(pt, "magmaan.group_equal", exact = TRUE)
  release_thresholds <- !is.null(ge) && (1L %in% as.integer(ge))
  intercepts_equal <- !is.null(ge) && (2L %in% as.integer(ge))
  if (!any(pt$op == "~1")) {
    stop("augment_mixed_ordinal_partable(): mixed categorical fitting requires model_spec(..., meanstructure = TRUE)")
  }
  ov_by_group <- mixed_stats$ov_names
  if (!is.list(ov_by_group)) ov_by_group <- list(ov_by_group)
  ordered <- mixed_stats$ordered
  fix_delta_variances <- function(pt) {
    for (b in seq_along(ov_by_group)) {
      ov <- ov_by_group[[b]]
      for (j in seq_along(ov)) {
        if (!ov[[j]] %in% ordered) next
        binary <- isTRUE(as.integer(mixed_stats$n_levels[[b]][[j]]) == 2L)
        idx <- pt$op == "~~" &
          pt$lhs == pt$rhs &
          pt$lhs == ov[[j]] &
          pt$group == b
        if (!(release_thresholds && b >= 2L && !binary)) {
          pt$free[idx] <- 0L
          pt$ustart[idx] <- 1.0
        }
        idx_i <- pt$op == "~1" &
          pt$lhs == ov[[j]] &
          pt$group == b
        if (!(release_thresholds && b >= 2L && !intercepts_equal)) {
          pt$free[idx_i] <- 0L
          pt$ustart[idx_i] <- 0.0
        }
      }
    }
    free_old <- pt$free
    vals <- sort(unique(free_old[free_old > 0L]))
    if (length(vals)) {
      map <- setNames(seq_along(vals), vals)
      pt$free[free_old > 0L] <- unname(map[as.character(free_old[free_old > 0L])])
    }
    pt
  }
  reorder_delta_free <- function(pt) {
    append_unique <- function(ids, add) unique(c(ids, add[!is.na(add) & add > 0L]))
    ids <- integer()
    groups <- sort(unique(pt$group[pt$group > 0L]))
    for (g in groups) {
      in_group <- pt$group == g
      ids <- append_unique(ids, pt$free[in_group & pt$op == "=~"])
      ids <- append_unique(ids, pt$free[in_group & pt$op == "|"])
      ids <- append_unique(ids, pt$free[in_group & !(pt$op %in% c("=~", "|"))])
    }
    if (length(ids)) {
      map <- setNames(seq_along(ids), ids)
      old <- pt$free
      pt$free[old > 0L] <- unname(map[as.character(old[old > 0L])])
    }
    pt
  }
  pt <- fix_delta_variances(pt)
  if (any(pt$op == "|")) {
    .check_declared_categories(model, ov_by_group, mixed_stats$n_levels, mixed_stats$ordered_mask)
    return(reorder_delta_free(pt))
  }
  ordinal <- lapply(mixed_stats$ordered_mask, function(mask) mask != 0L)
  rows <- .ordinal_rows(pt, Map(`[`, ov_by_group, ordinal),
                        Map(function(z, keep) as.integer(z[keep]) - 1L,
                            mixed_stats$n_levels, ordinal),
                        mixed_stats$thresholds, release_thresholds)
  out <- reorder_delta_free(rbind(pt, rows))
  attr(out, "magmaan.group_var") <- attr(pt, "magmaan.group_var", exact = TRUE)
  attr(out, "magmaan.group_labels") <- attr(pt, "magmaan.group_labels", exact = TRUE)
  attr(out, "magmaan.ordered") <- mixed_stats$ordered
  attr(out, "magmaan.parameterization") <- parameterization
  attr(out, "magmaan.group_equal") <- attr(pt, "magmaan.group_equal", exact = TRUE)
  out
}

# The category schema augmentation reads: per group, each observed variable's
# number of categories (0 for continuous ones) and missing threshold values.
.category_schema <- function(ov, ordered, categories) {
  n_levels <- lapply(ov, function(x) vapply(x, function(v)
    if (v %in% ordered) length(categories[[v]]) else 0L, integer(1)))
  list(ov_names = ov, ordered = ordered, n_levels = n_levels,
       thresholds = lapply(n_levels, function(x) rep(NA_real_, sum(pmax(x - 1L, 0L)))))
}

# Add the threshold and scale rows of ordered variables from declared
# categories, as ordinal fits otherwise do from each dataset. The rows depend
# only on category counts, and fits start thresholds from their own data, so
# fitting the result gives the same estimates. Threshold starts stay missing.
augment_model_spec <- function(model, categories) {
  spec <- as_magmaan_model_spec(model)
  ordered <- as.character(spec$ordered)
  if (!length(ordered)) {
    stop("augment_model_spec(): the specification has no ordered variables", call. = FALSE)
  }
  if (!is.list(categories) || is.null(names(categories)) || anyDuplicated(names(categories)) ||
      !setequal(names(categories), ordered)) {
    stop("augment_model_spec(): `categories` must be a list named by the ordered variables",
         call. = FALSE)
  }
  categories <- lapply(categories[ordered], as.character)
  if (any(lengths(categories) < 2L)) {
    stop("augment_model_spec(): each ordered variable needs at least two categories", call. = FALSE)
  }
  ov <- model_matrix_rep(spec$partable)$ov_names
  if (!is.list(ov)) ov <- list(ov)
  if (length(setdiff(ordered, unique(unlist(ov))))) {
    stop("augment_model_spec(): ordered variables must occur in the model", call. = FALSE)
  }
  schema <- .category_schema(ov, ordered, categories)
  schema$ordered_mask <- lapply(ov, function(x) as.integer(x %in% ordered))
  all_ordinal <- all(vapply(ov, function(x) setequal(x, ordered), logical(1)))
  spec$partable <- if (all_ordinal) augment_ordinal_partable(spec, schema) else
    augment_mixed_ordinal_partable(spec, schema)
  spec$categories <- categories
  spec
}

shrink_mixed_ordinal_stats <- function(x, kind = "diagonal", intensity = 0,
                                       estimate_intensity = FALSE) {
  if (!inherits(x, "magmaan_mixed_ordinal_data")) {
    stop("shrink_mixed_ordinal_stats(): `x` must be magmaan mixed ordinal data")
  }
  out <- data_shrink_mixed_ordinal_stats_impl(
    x, kind = kind, intensity = intensity,
    estimate_intensity = estimate_intensity)
  out$X <- x$X
  out$ov_names <- x$ov_names
  out$ordered <- x$ordered
  out$group_var <- x$group_var
  out$group_labels <- x$group_labels
  class(out) <- c("magmaan_mixed_ordinal_data", "list")
  out
}

df_to_data <- function(x, model, group = NULL, missing = c("listwise", "error"),
                       scaling = c("n", "n-1")) {
  missing <- match.arg(missing)
  scaling <- match.arg(scaling)
  if (!is.data.frame(x)) {
    stop("df_to_data(): `x` must be a data.frame")
  }
  model <- as_magmaan_model_spec(model)
  .validate_mplus_groups(model, x)
  group_var <- if (is.null(group)) model$group_var else as.character(group)[1L]
  if (is.null(group_var) || !nzchar(group_var)) group_var <- ""

  if (nzchar(group_var)) {
    if (!group_var %in% names(x)) {
      stop("df_to_data(): grouping column not found: ", group_var)
    }
    g <- x[[group_var]]
    if (anyNA(g)) stop("df_to_data(): grouping column contains missing values")
    labels <- model$group_labels
    if (is.null(labels) || !length(labels)) {
      labels <- unique(as.character(g))
    }
    labels <- as.character(labels)
    if (!all(as.character(g) %in% labels)) {
      stop("df_to_data(): data contains groups outside `group_labels`: ",
           paste(setdiff(unique(as.character(g)), labels), collapse = ", "))
    }
    if (!is.null(model$syntax)) {
      if (!is.null(model$mplus_source)) {
        model <- .rebuild_model_spec(model, group = group_var, group_labels = labels,
                                     caller = "df_to_data")
      } else {
        model <- do.call(model_spec, c(list(syntax = model$syntax,
          group = group_var, group_labels = labels), model$options))
      }
    }
  } else {
    labels <- character()
  }

  rep <- model_matrix_rep(model$partable)
  ov_by_group <- rep$ov_names
  if (!is.list(ov_by_group)) ov_by_group <- list(ov_by_group)

  make_block <- function(rows, ov, label = NULL) {
    miss_cols <- setdiff(ov, names(x))
    if (length(miss_cols)) {
      stop("df_to_data(): data is missing observed variables: ",
           paste(miss_cols, collapse = ", "))
    }
    block <- x[rows, ov, drop = FALSE]
    bad_type <- names(block)[!vapply(block, is.numeric, logical(1))]
    if (length(bad_type)) {
      stop("df_to_data(): observed variables must be numeric: ",
           paste(bad_type, collapse = ", "))
    }
    cc <- stats::complete.cases(block)
    if (!all(cc)) {
      if (missing == "error") {
        suffix <- if (is.null(label)) "" else paste0(" in group '", label, "'")
        stop("df_to_data(): missing observed values", suffix)
      }
      block <- block[cc, , drop = FALSE]
    }
    if (nrow(block) < 2L) {
      suffix <- if (is.null(label)) "" else paste0(" in group '", label, "'")
      stop("df_to_data(): fewer than 2 complete rows", suffix)
    }
    as.matrix(block)
  }

  if (nzchar(group_var)) {
    if (length(ov_by_group) != length(labels)) {
      stop("df_to_data(): model has ", length(ov_by_group),
           " group block(s), but data has ", length(labels), " group label(s)")
    }
    g_chr <- as.character(x[[group_var]])
    X <- Map(function(label, ov) {
      make_block(g_chr == label, ov, label)
    }, labels, ov_by_group)
    names(X) <- labels
  } else {
    X <- list(make_block(rep(TRUE, nrow(x)), ov_by_group[[1L]]))
  }

  ss <- data_sample_stats_from_raw(X)
  if (scaling == "n-1") {
    for (i in seq_along(ss$S)) {
      ss$S[[i]] <- ss$S[[i]] * ss$nobs[[i]] / (ss$nobs[[i]] - 1L)
    }
  }
  for (i in seq_along(ss$S)) {
    nm <- colnames(X[[i]])
    dimnames(ss$S[[i]]) <- list(nm, nm)
    if (!is.null(ss$mean)) names(ss$mean[[i]]) <- nm
  }
  out <- c(ss, list(
    X = X,
    ov_names = ov_by_group,
    group_var = group_var,
    group_labels = labels,
    scaling = scaling
  ))
  class(out) <- c("magmaan_data", "list")
  out$deletion <- .deletion_record(x, ov_by_group, group_var, labels, missing)
  out
}

df_to_fiml_data <- function(x, model, group = NULL) {
  if (!is.data.frame(x)) {
    stop("df_to_fiml_data(): `x` must be a data.frame")
  }
  model <- as_magmaan_model_spec(model)
  .validate_mplus_groups(model, x)
  group_var <- if (is.null(group)) model$group_var else as.character(group)[1L]
  if (is.null(group_var) || !nzchar(group_var)) group_var <- ""

  if (nzchar(group_var)) {
    if (!group_var %in% names(x)) {
      stop("df_to_fiml_data(): grouping column not found: ", group_var)
    }
    g <- x[[group_var]]
    if (anyNA(g)) stop("df_to_fiml_data(): grouping column contains missing values")
    labels <- model$group_labels
    if (is.null(labels) || !length(labels)) {
      labels <- unique(as.character(g))
    }
    labels <- as.character(labels)
    if (!all(as.character(g) %in% labels)) {
      stop("df_to_fiml_data(): data contains groups outside `group_labels`: ",
           paste(setdiff(unique(as.character(g)), labels), collapse = ", "))
    }
    if (!is.null(model$syntax)) {
      if (!is.null(model$mplus_source)) {
        model <- .rebuild_model_spec(model, group = group_var, group_labels = labels,
                                     caller = "df_to_fiml_data")
      } else {
        model <- do.call(model_spec, c(list(syntax = model$syntax,
          group = group_var, group_labels = labels), model$options))
      }
    }
  } else {
    labels <- character()
  }

  rep <- model_matrix_rep(model$partable)
  ov_by_group <- rep$ov_names
  if (!is.list(ov_by_group)) ov_by_group <- list(ov_by_group)

  make_block <- function(rows, ov, label = NULL) {
    miss_cols <- setdiff(ov, names(x))
    if (length(miss_cols)) {
      stop("df_to_fiml_data(): data is missing observed variables: ",
           paste(miss_cols, collapse = ", "))
    }
    block <- x[rows, ov, drop = FALSE]
    bad_type <- names(block)[!vapply(block, is.numeric, logical(1))]
    if (length(bad_type)) {
      stop("df_to_fiml_data(): observed variables must be numeric: ",
           paste(bad_type, collapse = ", "))
    }
    if (!nrow(block)) {
      suffix <- if (is.null(label)) "" else paste0(" in group '", label, "'")
      stop("df_to_fiml_data(): no rows", suffix)
    }
    mat <- as.matrix(block)
    bad_finite <- !is.na(mat) & !is.finite(mat)
    if (any(bad_finite)) {
      suffix <- if (is.null(label)) "" else paste0(" in group '", label, "'")
      stop("df_to_fiml_data(): non-finite observed value", suffix)
    }
    mask <- !is.na(mat)
    dimnames(mask) <- dimnames(mat)
    list(X = mat, mask = mask)
  }

  if (nzchar(group_var)) {
    if (length(ov_by_group) != length(labels)) {
      stop("df_to_fiml_data(): model has ", length(ov_by_group),
           " group block(s), but data has ", length(labels), " group label(s)")
    }
    g_chr <- as.character(x[[group_var]])
    blocks <- Map(function(label, ov) {
      make_block(g_chr == label, ov, label)
    }, labels, ov_by_group)
    names(blocks) <- labels
  } else {
    blocks <- list(make_block(rep(TRUE, nrow(x)), ov_by_group[[1L]]))
  }

  X <- lapply(blocks, `[[`, "X")
  mask <- lapply(blocks, `[[`, "mask")
  if (length(labels)) {
    names(X) <- labels
    names(mask) <- labels
  }
  out <- list(
    X = X,
    mask = mask,
    ov_names = ov_by_group,
    group_var = group_var,
    group_labels = labels,
    nobs = vapply(X, nrow, integer(1))
  )
  class(out) <- c("magmaan_fiml_data", "list")
  out$deletion <- .deletion_record(x, ov_by_group, group_var, labels, "fiml")
  out
}

fcsem_model_spec <- function(syntax, ...) {
  dots <- list(...)
  if (length(dots)) {
    stop("fcsem_model_spec(): unused arguments: ",
         paste(names(dots), collapse = ", "))
  }
  out <- fcsem_model_spec_impl(syntax)
  out$options <- list(composite_mode = "fcsem")
  class(out) <- c("magmaan_fcsem_model_spec", "list")
  out
}

as_fcsem_model_spec <- function(model) {
  if (inherits(model, "magmaan_fcsem_model_spec")) return(model)
  if (inherits(model, "magmaan_model_spec")) {
    stop("native FC-SEM helpers require fcsem_model_spec() or a syntax string; ",
         "ordinary magmaan_model_spec objects are not reinterpreted")
  }
  if (is.character(model) && length(model) == 1L) return(fcsem_model_spec(model))
  stop("expected a native FC-SEM model spec or model syntax string")
}

df_to_fcsem_data <- function(x, model, missing = c("listwise", "error"),
                             scaling = c("n", "n-1")) {
  missing <- match.arg(missing)
  scaling <- match.arg(scaling)
  if (!is.data.frame(x)) {
    stop("df_to_fcsem_data(): `x` must be a data.frame")
  }
  model <- as_fcsem_model_spec(model)
  ov <- model$ov_names
  miss_cols <- setdiff(ov, names(x))
  if (length(miss_cols)) {
    stop("df_to_fcsem_data(): data is missing observed variables: ",
         paste(miss_cols, collapse = ", "))
  }
  block <- x[, ov, drop = FALSE]
  bad_type <- names(block)[!vapply(block, is.numeric, logical(1))]
  if (length(bad_type)) {
    stop("df_to_fcsem_data(): observed variables must be numeric: ",
         paste(bad_type, collapse = ", "))
  }
  cc <- stats::complete.cases(block)
  if (!all(cc)) {
    if (missing == "error") {
      stop("df_to_fcsem_data(): missing observed values")
    }
    block <- block[cc, , drop = FALSE]
  }
  if (nrow(block) < 2L) {
    stop("df_to_fcsem_data(): fewer than 2 complete rows")
  }
  mat <- as.matrix(block)
  if (any(!is.finite(mat))) {
    stop("df_to_fcsem_data(): non-finite observed value")
  }
  X <- list(mat)
  ss <- data_sample_stats_from_raw(X)
  if (scaling == "n-1") {
    ss$S[[1L]] <- ss$S[[1L]] * ss$nobs[[1L]] / (ss$nobs[[1L]] - 1L)
  }
  dimnames(ss$S[[1L]]) <- list(ov, ov)
  if (!is.null(ss$mean)) names(ss$mean[[1L]]) <- ov
  out <- c(ss, list(
    X = X,
    ov_names = list(ov),
    group_var = "",
    group_labels = character(),
    scaling = scaling
  ))
  class(out) <- c("magmaan_fcsem_data", "magmaan_data", "list")
  out$deletion <- .deletion_record(x, list(ov), "", character(), missing)
  out
}

bounds_sample_stats_arg <- function(model, data, caller) {
  if (is.null(data)) {
    stop(caller, "(): this bounds preset requires continuous sample statistics")
  }
  if (is.data.frame(data)) data <- df_to_data(data, model)
  sample_stats_arg(data)
}

bounds_variance <- function(model) {
  bounds_variance_impl(partable_arg(model))
}

bounds_pos_var <- bounds_variance

bounds_standard <- function(model, data) {
  if (missing(data)) stop("bounds_standard(): `data` is required")
  bounds_standard_impl(partable_arg(model),
                       bounds_sample_stats_arg(model, data, "bounds_standard"))
}

bounds_wide <- function(model, data) {
  if (missing(data)) stop("bounds_wide(): `data` is required")
  bounds_wide_impl(partable_arg(model),
                   bounds_sample_stats_arg(model, data, "bounds_wide"))
}

bounds_loading <- function(model, data) {
  if (missing(data)) stop("bounds_loading(): `data` is required")
  bounds_loading_impl(partable_arg(model),
                      bounds_sample_stats_arg(model, data, "bounds_loading"))
}

bounds_is_none <- function(bounds) {
  if (is.null(bounds)) return(TRUE)
  if (!is.character(bounds) || length(bounds) != 1L || is.na(bounds)) {
    return(FALSE)
  }
  key <- trimws(tolower(bounds[[1L]]))
  key <- gsub("_", "-", key, fixed = TRUE)
  key %in% c("none", "no", "false", "unbounded")
}

bounds_arg <- function(bounds, model, data = NULL, caller = "fit") {
  if (bounds_is_none(bounds)) return(NULL)
  if (is.list(bounds)) {
    if (is.null(bounds$lower) || is.null(bounds$upper)) {
      stop(caller, "(): `bounds` list must contain `lower` and `upper`")
    }
    return(bounds)
  }
  if (!is.character(bounds) || length(bounds) != 1L || is.na(bounds)) {
    stop(caller, "(): `bounds` must be NULL, a list(lower, upper), ",
         "or one of 'pos.var', 'standard', 'wide', 'loading'")
  }
  key <- trimws(tolower(bounds[[1L]]))
  key <- gsub("_", "-", key, fixed = TRUE)
  if (key %in% c("none", "no", "false", "unbounded")) return(NULL)
  if (key %in% c("pos.var", "pos-var", "variance", "variance-bounds")) {
    return(bounds_variance(model))
  }
  if (key %in% c("standard")) return(bounds_standard(model, data))
  if (key %in% c("wide", "default")) return(bounds_wide(model, data))
  if (key %in% c("loading", "loadings")) return(bounds_loading(model, data))
  stop(caller, "(): unsupported `bounds` preset '", bounds[[1L]], "'")
}

.twolevel_bounds_arg <- function(bounds, caller = "fit_twolevel") {
  if (bounds_is_none(bounds)) {
    return(list(bounds = NULL, bounds_preset = NULL))
  }
  if (is.list(bounds)) {
    if (is.null(bounds$lower) || is.null(bounds$upper)) {
      stop(caller, "(): `bounds` list must contain `lower` and `upper`")
    }
    return(list(bounds = bounds, bounds_preset = NULL))
  }
  if (!is.character(bounds) || length(bounds) != 1L || is.na(bounds)) {
    stop(caller, "(): `bounds` must be NULL, a list(lower, upper), ",
         "or one of 'pos.var', 'standard', 'wide', 'loading'")
  }
  key <- trimws(tolower(bounds[[1L]]))
  key <- gsub("_", "-", key, fixed = TRUE)
  if (key %in% c("none", "no", "false", "unbounded")) {
    return(list(bounds = NULL, bounds_preset = NULL))
  }
  if (key %in% c("pos.var", "pos-var", "variance", "variance-bounds",
                 "standard", "wide", "default", "loading", "loadings")) {
    return(list(bounds = NULL, bounds_preset = key))
  }
  stop(caller, "(): unsupported `bounds` preset '", bounds[[1L]], "'")
}

# Per-estimator entry points. Each takes an `optimizer` string plus a generic
# `control = list(...)` of solver tuning knobs (the union of OptimOptions and
# Ceres extras; see the C++ `Backend` enum docstring for the supported strings).
fit_ml <- function(model, data, optimizer = "nlopt-lbfgs", control = NULL,
                   bounds = NULL, options = NULL) {
  optimizer_missing <- missing(optimizer)
  marker_options <- options %||% control$fitting_options
  if (!is.null(marker_options) && !inherits(data, "magmaan_ordinal_data")) {
    switched <- .marker_fit_spec(as_magmaan_model_spec(model), data, marker_options, function(m, o) {
      ctl <- control
      if (!is.null(ctl$fitting_options)) ctl$fitting_options <- NULL
      if (!length(ctl)) ctl <- NULL
      if (optimizer_missing) fit_ml(m, data, control = ctl, bounds = bounds, options = o)
      else fit_ml(m, data, optimizer = optimizer, control = ctl, bounds = bounds, options = o)
    })
    if (!is.null(switched)) return(switched)
  }
  if (!is.null(options)) {
    if (inherits(data, "magmaan_ordinal_data")) stop("fitting options currently require complete continuous ML")
    control <- .fitting_control(options, control, if (missing(optimizer)) NULL else optimizer)
    optimizer <- NULL
  }
  if (inherits(data, "magmaan_ordinal_data")) {
    if (!bounds_is_none(bounds)) stop("fit_ml(): ordinal association ML does not accept bounds")
    return(.retain_deletion(fit_ml_ordinal_impl(augment_ordinal_partable(model, data), data,
                               optimizer = optimizer, control = control), data))
  }
  b <- bounds_arg(bounds, model, data, "fit_ml")
  fit <- fit_ml_impl(partable_arg(model), sample_stats_arg(data),
                     optimizer = optimizer, control = control, bounds = b)
  fit <- attach_complete_raw_data(fit, data)
  if (!is.null(options)) fit$options$route <- list(fitter = "fit_ml", args = list(
      options = control$fitting_options,
      control = if (!is.null(control$start)) list(start = control$start) else NULL,
      bounds = bounds))
  fit
}

# Frontier ML over PSD primitive LISREL covariance matrices.
# The returned fit retains the ordinary partable parameterization; the
# Covariance factors used by the optimizer are intentionally not exposed as
# model parameters.
#' @param psd_factor Covariance factor: triangular (default) or square.
frontier_fit_ml_psd <- function(
    model, data, optimizer = "nlopt-slsqp", control = NULL,
    start_eigen_floor = 1e-6, feasibility_tol = 1e-6,
    missing = c("listwise", "error"),
    preconditioning = c("diagonal", "none"),
    psd_factor = c("triangular", "square")) {
  psd_factor <- match.arg(psd_factor)
  missing <- match.arg(missing)
  preconditioning <- match.arg(preconditioning)
  if (is.character(model) && length(model) == 1L) {
    model <- model_spec(model)
  }
  if (is.data.frame(data)) data <- df_to_data(data, model, missing = missing)
  if (inherits(data, "magmaan_ordinal_data")) {
    fit <- .retain_deletion(fit_ml_ordinal_impl(
      augment_ordinal_partable(model, data), data, psd = TRUE,
      optimizer = optimizer, control = control,
      psd_factor = psd_factor, start_eigen_floor = start_eigen_floor, feasibility_tol = feasibility_tol), data)
    return(.finish_frontier_fit(fit, model, "ML", "frontier_fit_ml_psd",
                               .route_args(environment(), sys.function()), missing))
  }
  fit <- frontier_fit_ml_psd_impl(
    partable_arg(model), sample_stats_arg(data),
    optimizer = optimizer, control = control,
    psd_factor = psd_factor, start_eigen_floor = start_eigen_floor,
    feasibility_tol = feasibility_tol,
    diagonal_preconditioning = identical(preconditioning, "diagonal")
  )
  fit <- attach_complete_raw_data(fit, data)
  .finish_frontier_fit(fit, model, "ML", "frontier_fit_ml_psd", .route_args(environment(), sys.function()), missing)
}

# Explicit ordinary-first PSD recovery; selection and warm-start policy live in C++.
# fit is NULL unless an attempt passes both accuracy and admissibility checks.
# Both attempts retain their fit or structured error, even when recovery fails.
#' @param psd_factor Covariance factor: triangular (default) or square.
frontier_fit_ml_psd_fallback <- function(
    model, data, ordinary_optimizer = "nlopt-lbfgs",
    psd_optimizer = "nlopt-slsqp", ordinary_control = NULL, psd_control = NULL,
    start_eigen_floor = 1e-6, feasibility_tol = 1e-6,
    missing = c("listwise", "error"), preconditioning = c("diagonal", "none"),
    psd_factor = c("triangular", "square")) {
  psd_factor <- match.arg(psd_factor)
  missing <- match.arg(missing)
  preconditioning <- match.arg(preconditioning)
  if (is.character(model) && length(model) == 1L) model <- model_spec(model)
  if (is.data.frame(data)) data <- df_to_data(data, model, missing = missing)
  out <- frontier_fit_ml_psd_fallback_impl(
    partable_arg(model), sample_stats_arg(data), ordinary_optimizer, psd_optimizer,
    ordinary_control, psd_control, start_eigen_floor, feasibility_tol,
    identical(preconditioning, "diagonal"), psd_factor = psd_factor)
  args <- .route_args(environment(), sys.function())
  # Each attempt is a first-class fit; the returned fit refits through the
  # whole fallback, since the route that produced it depends on the data.
  for (stage in c("ordinary", "psd")) {
    if (!is.null(out[[stage]]$fit)) {
      f <- attach_complete_raw_data(out[[stage]]$fit, data)
      out[[stage]]$fit <- .finish_frontier_fit(
        f, model, "ML", "frontier_fit_ml_psd_fallback", args, missing,
        extract = "fit", warn = FALSE)
    }
  }
  if (isTRUE(out$converged))
    out$fit <- if (out$fallback_used) out$psd$fit else out$ordinary$fit
  out
}

# Frontier complete-data ML plus a scale-invariant log barrier against
# improper solutions, weight lambda = eta - 1 (or `weight`; default 0.25, see
# experiment research/47).
#
# target = "joint": the multi-information penalty lambda * log det Corr(v_K),
# where v_K stacks the latent and observed variables with a
# non-structurally-zero residual variance. For recursive models it equals
# sum log(1 - R^2) over structural equations plus the residual log-determinant
# of correlation.
#
# target = "determinacy": the latent-determinacy penalty lambda * log det Q,
# Q = Var(eta | y) standardized by Var(eta), over the genuine latents (phantom
# and zero-error single-indicator latents count as observed). It is the joint
# penalty with the observed margin conditioned out: log det Corr(v) =
# log det Q + log det Corr(Sigma). It is zero for models without latent
# variables, and -2 * [TC(eta) + I(eta; y)] in general.
#
# Both are bounded above by zero and are log barriers on every improper
# direction. `fit$fmin` is the UNPENALIZED criterion at the penalized estimate
# (chi-square and fit indices read from it); `fit$penalty` carries the weight,
# P(theta), the penalized criterion, and per-variable terms: log(1 - R^2) per
# equation (joint) or log(1 - rho^2) per latent with rho^2 its factor-score
# determinacy (determinacy, plus total_correlation and mutual_information).
#
# The default optimizer is PORT: its trust region rejects steps across a face
# where the line searches of NLopt's L-BFGS family stall (experiment
# _archive/barrier-optimizer).
frontier_fit_ml_multiinfo <- function(
    model, data, eta = 1.25, weight = NULL, optimizer = "port",
    control = NULL, bounds = NULL, missing = c("listwise", "error"),
    target = c("joint", "determinacy")) {
  missing <- match.arg(missing)
  target <- match.arg(target)
  if (is.character(model) && length(model) == 1L) {
    model <- model_spec(model)
  }
  if (is.data.frame(data)) data <- df_to_data(data, model, missing = missing)
  b <- bounds_arg(bounds, model, data, "frontier_fit_ml_multiinfo")
  fit <- frontier_fit_ml_multiinfo_impl(
    partable_arg(model), sample_stats_arg(data), eta = eta, weight = weight,
    optimizer = optimizer, control = control, bounds = b, target = target
  )
  .warn_nonrecursive_multiinfo(fit, "frontier_fit_ml_multiinfo")
  fit <- attach_complete_raw_data(fit, data)
  .finish_frontier_fit(fit, model, "ML", "frontier_fit_ml_multiinfo", .route_args(environment(), sys.function()), missing)
}

# Frontier sphere-chart estimation (design: papers/global-gauge-sem).
# The estimator is unchanged. The optimizer walks unit-norm loading directions
# (a global slice of each latent's scale orbit) instead of the model's marker
# or std.lv convention, and the result is translated back to the model's own
# identification. Whenever the ordinary estimate exists, the returned fit is
# that estimate, and every post-fit call applies as usual. `fit$gauge`
# reports which latents ran on the sphere, which stayed in the model's chart
# and why, and the sphere-chart solution. When the model's chart does not
# contain the fitted point (a marker loading of zero, or a non-positive
# variance for a std.lv latent), the call signals a
# `magmaan_user_chart_singular` error only after a passing native audit.
# Failed or unchecked endpoints signal a distinct `magmaan_sphere_condition`.
# Their `gauge` field retains the point and audit; frontier_reidentify()
# re-expresses it under another
# identification. `psd = TRUE` composes the sphere with the covariance-honest
# domain of frontier_fit_ml_psd(). With `polish = TRUE` (default) the ordinary
# fit is restarted from the translated sphere solution, so the reported
# estimate meets the ordinary convergence criteria in the model's own chart;
# `fit$gauge$polish` records how far it moved.
# `control$verified_newton = TRUE` selects construction-aware native terminal
# assessment for covariance-only, unboxed ULS/ML. Missing bounds give NA.
# The gauge retains the compatibility assessment and original objective checks.
#' @param psd_factor Covariance factor: triangular (default) or square.
frontier_fit_sphere <- function(model, data, estimator = "ML", groups = NULL,
                                ..., cluster = NULL, ordered = NULL,
                                parameterization = "delta", psd = FALSE,
                                missing = c("listwise", "error"),
                                W = NULL, optimizer = NULL, control = NULL,
                                bounds = NULL,
                                metric = c("unit_free", "raw"),
                                pin_weight = 1, pole_tol = 1e-6,
                                polish = TRUE,
                                start = c("canonical", "user"),
                                start_eigen_floor = 1e-6,
                                feasibility_tol = 1e-6,
                                preconditioning = c("none", "diagonal"),
    psd_factor = c("triangular", "square")) {
  psd_factor <- match.arg(psd_factor)
  missing <- match.arg(missing)
  metric <- match.arg(metric)
  start <- match.arg(start)
  preconditioning <- match.arg(preconditioning)
  estimator <- toupper(as.character(estimator)[1L])
  if (inherits(model,"magmaan_mplus_model_spec") && length(model$ordered) &&
      !estimator %in% c("DWLS","WLS","ULS"))
    stop("[CL18] categorical Mplus fit route '",estimator,
      "' is unsupported: Mplus uses full-information link/integration or weighted least squares; magmaan offers all-ordinal DWLS, WLS or ULS instead",call.=FALSE)
  allowed <- c("ML", "ULS", "GLS", "WLS", "FIML")
  if (!length(estimator) || is.na(estimator) || !estimator %in% allowed) {
    stop("frontier_fit_sphere(): `estimator` must be one of ",
         paste(allowed, collapse = ", "))
  }
  if (isTRUE(psd) && !identical(estimator, "ML")) {
    stop("frontier_fit_sphere(): `psd = TRUE` supports estimator = 'ML' only")
  }
  if (length(ordered)) {
    stop("frontier_fit_sphere(): ordinal data are not supported")
  }
  if (!is.null(cluster)) {
    stop("frontier_fit_sphere(): two-level models are not supported")
  }
  dots <- list(...)
  prep <- .magmaan_prepare_spec(model, data, estimator, groups, dots,
                                ordered = NULL,
                                parameterization = parameterization,
                                caller = "frontier_fit_sphere")
  spec <- prep$spec
  if (!is.null(spec$mplus_source) && length(spec$ordered)) {
    if (any(spec$partable$exo!=0L)) stop("[CT07] conditional categorical Mplus fit route unsupported: Mplus uses conditional WLSMV moments; magmaan offers all-ordinal DWLS without observed covariates instead",call.=FALSE)
    ov <- model_matrix_rep(spec$partable)$ov_names
    if (!is.list(ov)) ov <- list(ov)
    if (any(vapply(ov,function(x) !setequal(x,spec$ordered),logical(1))))
      stop("[CT01] mixed categorical Mplus fit route unsupported: Mplus uses mixed WLSMV moments; magmaan offers all-ordinal DWLS instead",call.=FALSE)
  }
  group_var <- prep$group_var
  if (length(spec$ordered)) {
    stop("frontier_fit_sphere(): ordinal data are not supported")
  }

  if (identical(estimator, "FIML")) {
    if (!bounds_is_none(bounds)) {
      stop("frontier_fit_sphere(): `bounds` are not supported for estimator = 'FIML'")
    }
    if (is.data.frame(data)) data <- df_to_fiml_data(data, spec, group = group_var)
    fit <- frontier_fit_fiml_sphere_impl(
      partable_arg(spec), fiml_data_arg(data),
      optimizer = optimizer %||% "nlopt-lbfgs-slsqp-fallback",
      control = control, metric = metric, pin_weight = pin_weight,
      pole_tol = pole_tol, polish = isTRUE(polish), start = start)
  } else {
    if (is.data.frame(data)) {
      data <- df_to_data(data, spec, group = group_var, missing = missing)
    }
    b <- bounds_arg(bounds, spec, data, "frontier_fit_sphere")
    fit <- frontier_fit_sphere_impl(
      partable_arg(spec), sample_stats_arg(data), estimator = estimator,
      psd = isTRUE(psd), W = W, optimizer = optimizer, control = control,
      bounds = b, metric = metric, pin_weight = pin_weight,
      pole_tol = pole_tol, psd_factor = psd_factor, start_eigen_floor = start_eigen_floor,
      feasibility_tol = feasibility_tol,
      diagonal_preconditioning = identical(preconditioning, "diagonal"),
      polish = isTRUE(polish), start = start)
  }
  if (identical(fit$user_chart, FALSE)) {
    .stop_user_chart_singular(fit$gauge, spec, "frontier_fit_sphere")
  }
  fit <- .retain_deletion(fit, data)
  if (!identical(estimator, "FIML")) fit <- attach_complete_raw_data(fit, data)
  fit <- finalize_magmaan_fit(fit, spec, estimator, missing, "none", "none")
  fit$options$chart <- "sphere"
  fit$options$chart_options <- list(
    psd = isTRUE(psd), metric = metric, pin_weight = pin_weight,
    pole_tol = pole_tol, polish = isTRUE(polish), start = start,
    optimizer = optimizer, control = control,
    bounds = bounds, W = W, groups = groups)
  fit
}

.stop_user_chart_singular <- function(gauge, spec, caller) {
  audit <- gauge$native_audit
  if (!identical(audit$status, "passed")) {
    failed <- identical(audit$status, "failed")
    msg <- paste0(caller, "(): the requested chart cannot report the returned ",
                  "endpoint, and the sphere-native audit ",
                  if (failed) "failed" else "is unchecked",
                  ". This does not establish a chart-singular optimum. ",
                  "The endpoint and audit are in the condition's `gauge` field.")
    cond <- structure(
      class = c(if (failed) "magmaan_sphere_numerical_failure" else "magmaan_sphere_audit_unavailable",
                "magmaan_sphere_condition", "error", "condition"),
      list(message = msg, call = NULL, gauge = gauge, model = spec))
    stop(cond)
  }
  units <- gauge$units
  bad <- unique(units$latent[units$singular])
  msg <- paste0(
    caller, "(): the fitted point lies outside the model's identification ",
    "for latent(s) ", paste(bad, collapse = ", "), ": a marker loading is ",
    "numerically zero or a fixed-variance latent has a numerically zero or ",
    "negative variance, ",
    "so the endpoint cannot be reported reliably in this parameterization ",
    "at the requested chart tolerance. The audited sphere endpoint ",
    "is in the condition's `gauge` field; frontier_reidentify() ",
    "re-expresses it under another identification.")
  cond <- structure(
    class = c("magmaan_user_chart_singular", "magmaan_sphere_condition", "error", "condition"),
    list(message = msg, call = NULL, gauge = gauge, model = spec))
  stop(cond)
}

# Re-express a fitted solution under another identification of the same
# model: `fit` is a magmaan fit, a fitted partable data.frame, a sphere
# report (`fit$gauge`), or a `magmaan_user_chart_singular` condition. `model`
# is the target: a model spec, or syntax passed to model_spec() with `...`
# (for example `std_lv = TRUE`). Errors when the target identification does
# not contain the point, or when `model` describes a different model.
frontier_reidentify <- function(fit, model, ..., pole_tol = 1e-6) {
  from <- if (inherits(fit, "magmaan_sphere_condition") || inherits(fit, "magmaan_user_chart_singular")) {
    fit$gauge$sphere_partable
  } else if (is.data.frame(fit)) {
    fit
  } else if (!is.null(fit$sphere_partable)) {
    fit$sphere_partable
  } else if (!is.null(fit$partable)) {
    fit$partable
  } else {
    stop("frontier_reidentify(): `fit` must be a fit, a fitted partable, a ",
         "sphere report or a magmaan_user_chart_singular condition")
  }
  target <- if (is.character(model) && length(model) == 1L) {
    model_spec(model, ...)
  } else {
    model
  }
  frontier_reidentify_impl(from, partable_arg(target), pole_tol = pole_tol)
}

.warn_nonrecursive_multiinfo <- function(fit, caller) {
  # The determinacy decomposition is exact for every B.
  if (!isTRUE(fit$penalty$recursive) &&
      !identical(fit$penalty$type, "determinacy")) {
    warning(caller, "(): nonrecursive model; the multi-information penalty ",
            "is still <= 0 but its barrier characterization is unproven here",
            call. = FALSE)
  }
  invisible(fit)
}

# Frontier continuous ULS over PSD primitive LISREL covariance matrices.
#' @param psd_factor Covariance factor: triangular (default) or square.
frontier_fit_uls_psd <- function(
    model, data, optimizer = "nlopt-slsqp", control = NULL,
    start_eigen_floor = 1e-6, feasibility_tol = 1e-6,
    missing = c("listwise", "error"),
    psd_factor = c("triangular", "square")) {
  psd_factor <- match.arg(psd_factor)
  missing <- match.arg(missing)
  if (is.character(model) && length(model) == 1L) {
    model <- model_spec(model)
  }
  if (is.data.frame(data)) data <- df_to_data(data, model, missing = missing)
  fit <- frontier_fit_uls_psd_impl(
    partable_arg(model), sample_stats_arg(data),
    optimizer = optimizer, control = control,
    psd_factor = psd_factor, start_eigen_floor = start_eigen_floor,
    feasibility_tol = feasibility_tol
  )
  fit <- attach_complete_raw_data(fit, data)
  .finish_frontier_fit(fit, model, fit$estimator %||% "ULS", "frontier_fit_uls_psd", .route_args(environment(), sys.function()), missing)
}

# Frontier normal-theory GLS over PSD primitive LISREL covariance matrices.
#' @param psd_factor Covariance factor: triangular (default) or square.
frontier_fit_gls_psd <- function(
    model, data, optimizer = "nlopt-slsqp", control = NULL,
    start_eigen_floor = 1e-6, feasibility_tol = 1e-6,
    missing = c("listwise", "error"),
    psd_factor = c("triangular", "square")) {
  psd_factor <- match.arg(psd_factor)
  missing <- match.arg(missing)
  if (is.character(model) && length(model) == 1L) {
    model <- model_spec(model)
  }
  if (is.data.frame(data)) data <- df_to_data(data, model, missing = missing)
  fit <- frontier_fit_gls_psd_impl(
    partable_arg(model), sample_stats_arg(data),
    optimizer = optimizer, control = control,
    psd_factor = psd_factor, start_eigen_floor = start_eigen_floor,
    feasibility_tol = feasibility_tol
  )
  fit <- attach_complete_raw_data(fit, data)
  .finish_frontier_fit(fit, model, fit$estimator %||% "GLS", "frontier_fit_gls_psd", .route_args(environment(), sys.function()), missing)
}

# Frontier caller-fixed WLS/ADF over PSD primitive LISREL covariance matrices.
#' @param psd_factor Covariance factor: triangular (default) or square.
frontier_fit_wls_psd <- function(
    model, data, W, optimizer = "nlopt-slsqp", control = NULL,
    start_eigen_floor = 1e-6, feasibility_tol = 1e-6,
    missing = c("listwise", "error"),
    psd_factor = c("triangular", "square")) {
  psd_factor <- match.arg(psd_factor)
  missing <- match.arg(missing)
  if (is.character(model) && length(model) == 1L) {
    model <- model_spec(model)
  }
  if (is.data.frame(data)) data <- df_to_data(data, model, missing = missing)
  fit <- frontier_fit_wls_psd_impl(
    partable_arg(model), sample_stats_arg(data), W = W,
    optimizer = optimizer, control = control,
    psd_factor = psd_factor, start_eigen_floor = start_eigen_floor,
    feasibility_tol = feasibility_tol
  )
  fit <- attach_complete_raw_data(fit, data)
  .finish_frontier_fit(fit, model, fit$estimator %||% "WLS", "frontier_fit_wls_psd", .route_args(environment(), sys.function()), missing)
}

fit_ml_fisher <- function(model, data, control = NULL, bounds = NULL) {
  b <- bounds_arg(bounds, model, data, "fit_ml_fisher")
  fit <- fit_ml_fisher_impl(partable_arg(model), sample_stats_arg(data),
                            control = control, bounds = b)
  attach_complete_raw_data(fit, data)
}

# Fisher scoring with local SNLLS-style block elimination: same ML objective
# and line search as `fit_ml_fisher`, but the Fisher equation is solved through
# the beta/alpha Schur complement.
fit_ml_fisher_snlls <- function(model, data, control = NULL, bounds = NULL) {
  b <- bounds_arg(bounds, model, data, "fit_ml_fisher_snlls")
  fit <- fit_ml_fisher_snlls_impl(partable_arg(model), sample_stats_arg(data),
                                  control = control, bounds = b)
  attach_complete_raw_data(fit, data)
}

# Normal-theory ML via iteratively reweighted GLS (Fisher scoring). Same
# objective as `fit_ml`, different algorithm — each outer iterate refreshes
# the expected Fisher information weight W(θ_k) = ½D'(Σ(θ_k)⁻¹⊗Σ(θ_k)⁻¹)D
# and solves an inner GLS subproblem; mean structures use the current mean
# residual to adjust the frozen inner covariance target. An Armijo line search
# on F_ML guards the step. `optimizer` names the *inner* LS solver; the default
# "port-nls" (NL2SOL adaptive trust region) sees the residual structure directly.
# Pass outer-loop knobs through `control` as `irls_max_outer`, `irls_ftol`,
# `irls_gtol`, `irls_armijo_c`, `irls_armijo_max_backtracks`; the inner
# solver reads `max_iter` / `ftol` / `gtol` from the same list.
fit_ml_irls <- function(model, data, optimizer = "port-nls", control = NULL,
                        bounds = NULL) {
  b <- bounds_arg(bounds, model, data, "fit_ml_irls")
  fit <- fit_ml_irls_impl(partable_arg(model), sample_stats_arg(data),
                          optimizer = optimizer, control = control, bounds = b)
  attach_complete_raw_data(fit, data)
}

# SNLLS-flavoured IRLS-ML: outer Fisher reweight on Sigma(theta), inner step
# via Golub-Pereyra variable projection (beta = Lambda, B optimized; alpha =
# Theta, Psi, nu closed-form). Same control vocabulary as `fit_ml_irls`;
# rejects box bounds, nonlinear constraints, and non-separable models.
fit_ml_irls_snlls <- function(model, data, optimizer = "port-nls",
                              control = NULL, bounds = NULL) {
  b <- bounds_arg(bounds, model, data, "fit_ml_irls_snlls")
  fit <- fit_ml_irls_snlls_impl(partable_arg(model), sample_stats_arg(data),
                                optimizer = optimizer, control = control, bounds = b)
  attach_complete_raw_data(fit, data)
}
sam <- function(model, data,
                method = c("local", "global"),
                mapping = c("ml", "gls", "uls"),
                se = c("twostep", "twostep.robust", "standard", "none"),
                lambda_correction = TRUE,
                alpha_correction = 0L,
                meanstructure = FALSE,
                mm_optimizer = "nlopt-lbfgs",
                struc_optimizer = mm_optimizer,
                mm_control = NULL,
                struc_control = NULL,
                raw_data = NULL,
                missing = c("listwise", "error"),
                ...) {
  method <- match.arg(method)
  mapping <- match.arg(mapping)
  se <- match.arg(se)
  missing <- match.arg(missing)
  dots <- list(...)
  if ("meanstructure" %in% names(dots)) {
    stop("sam(): pass `meanstructure` directly, not through `...`")
  }

  if (inherits(model, "magmaan_model_spec")) {
    if (length(dots)) {
      stop("sam(): model option arguments are only accepted when `model` is a syntax string")
    }
    spec <- model
  } else if (is.character(model) && length(model) == 1L) {
    spec <- do.call(model_spec,
                    c(list(syntax = model, meanstructure = meanstructure), dots))
  } else {
    if (length(dots)) {
      stop("sam(): model option arguments require a syntax string")
    }
    spec <- as_magmaan_model_spec(model)
  }

  if (is.data.frame(data)) {
    data <- df_to_data(data, spec, missing = missing)
  }
  ss <- sample_stats_arg(data)
  raw <- raw_data
  if (is.null(raw)) raw <- complete_raw_data(data)
  if (identical(se, "twostep.robust") && is.null(raw)) {
    stop("sam(): se = 'twostep.robust' requires complete raw data; ",
         "pass a data.frame or `raw_data`")
  }
  raw_for_fit <- if (identical(se, "twostep.robust")) raw else NULL

  fit <- frontier_sam_impl(
    partable_arg(spec), ss,
    raw_data = raw_for_fit,
    method = method,
    mapping = mapping,
    se = se,
    lambda_correction = isTRUE(lambda_correction),
    alpha_correction = as.integer(alpha_correction),
    meanstructure = isTRUE(meanstructure),
    mm_optimizer = mm_optimizer,
    struc_optimizer = struc_optimizer,
    mm_control = mm_control,
    struc_control = struc_control
  )
  if (!is.null(raw)) fit$raw_data <- raw
  fit$model <- spec
  fit$syntax <- spec$syntax
  fit$options <- list(
    estimator = "SAM",
    method = method,
    mapping = mapping,
    se = se,
    lambda_correction = isTRUE(lambda_correction),
    alpha_correction = as.integer(alpha_correction),
    meanstructure = isTRUE(meanstructure),
    missing = missing,
    model_options = spec$options
  )
  fit$ordered <- spec$ordered
  fit$parameterization <- spec$parameterization
  fit$group_var <- spec$group_var %||% fit$group_var %||% ""
  fit$group_labels <- spec$group_labels %||% fit$group_labels %||% character()
  class(fit) <- c("magmaan_sam_fit", "magmaan_fit", "list")
  .retain_deletion(fit, data)
}

fit_fiml <- function(model, data,
                     optimizer = "nlopt-lbfgs-slsqp-fallback",
                     control = NULL, options = NULL) {
  optimizer_missing <- missing(optimizer)
  marker_options <- options %||% control$fitting_options
  if (!is.null(marker_options)) {
    switched <- .marker_fit_spec(as_magmaan_model_spec(model), data, marker_options, function(m, o) {
      ctl <- control
      if (!is.null(ctl$fitting_options)) ctl$fitting_options <- NULL
      if (!length(ctl)) ctl <- NULL
      if (optimizer_missing) fit_fiml(m, data, control = ctl, options = o)
      else fit_fiml(m, data, optimizer = optimizer, control = ctl, options = o)
    }, kind = "raw")
    if (!is.null(switched)) return(switched)
  }
  if (!is.null(options)) {
    control <- .fitting_control(options, control, if (missing(optimizer)) NULL else optimizer)
    optimizer <- NULL
  }
  if (is.data.frame(data)) data <- df_to_fiml_data(data, model)
  fit <- fit_fiml_impl(partable_arg(model), fiml_data_arg(data),
                optimizer = optimizer, control = control)
  if (!is.null(options)) fit$options$route <- list(fitter = "fit_fiml", args = list(
      options = control$fitting_options,
      control = if (!is.null(control$start)) list(start = control$start) else NULL))
  .retain_deletion(fit, data)
}

# Frontier two-stage patternwise normal-theory ML. The saturated FIML moments
# may be supplied once and reused across models fitted to the same raw pattern
# layout. Null/correct-specification inference is attached as `$pntml`.
# Frontier raw-data FIML over PSD primitive LISREL covariance matrices.
# Inference for boundary solutions is intentionally outside this estimator's
# current validation contract.
#' @param psd_factor Covariance factor: triangular (default) or square.
frontier_fit_fiml_psd <- function(
    model, data, optimizer = "nlopt-slsqp", control = NULL,
    start_eigen_floor = 1e-6, feasibility_tol = 1e-6,
    psd_factor = c("triangular", "square")) {
  psd_factor <- match.arg(psd_factor)
  if (is.character(model) && length(model) == 1L) {
    model <- model_spec(model, meanstructure = TRUE)
  } else if (inherits(model, "magmaan_model_spec") &&
             !.model_spec_has_meanstructure(model)) {
    model <- .rebuild_model_spec(
      model, overrides = list(meanstructure = TRUE),
      caller = "frontier_fit_fiml_psd"
    )
  }
  if (is.data.frame(data)) data <- df_to_fiml_data(data, model)
  fit <- frontier_fit_fiml_psd_impl(
    partable_arg(model), fiml_data_arg(data),
    optimizer = optimizer, control = control,
    psd_factor = psd_factor, start_eigen_floor = start_eigen_floor,
    feasibility_tol = feasibility_tol
  )
  .finish_frontier_fit(.retain_deletion(fit, data), model, "FIML", "frontier_fit_fiml_psd", .route_args(environment(), sys.function()))
}

# Frontier casewise FIML plus the multi-information or latent-determinacy
# penalty; see frontier_fit_ml_multiinfo(). N in the penalty scaling is the
# number of cases.
frontier_fit_fiml_multiinfo <- function(
    model, data, eta = 1.25, weight = NULL, optimizer = "port",
    control = NULL, bounds = NULL, target = c("joint", "determinacy")) {
  target <- match.arg(target)
  if (is.character(model) && length(model) == 1L) {
    model <- model_spec(model, meanstructure = TRUE)
  } else if (inherits(model, "magmaan_model_spec") &&
             !.model_spec_has_meanstructure(model)) {
    model <- .rebuild_model_spec(
      model, overrides = list(meanstructure = TRUE),
      caller = "frontier_fit_fiml_multiinfo"
    )
  }
  if (is.data.frame(data)) data <- df_to_fiml_data(data, model)
  b <- bounds_arg(bounds, model, NULL, "frontier_fit_fiml_multiinfo")
  fit <- frontier_fit_fiml_multiinfo_impl(
    partable_arg(model), fiml_data_arg(data), eta = eta, weight = weight,
    optimizer = optimizer, control = control, bounds = b, target = target
  )
  .warn_nonrecursive_multiinfo(fit, "frontier_fit_fiml_multiinfo")
  .finish_frontier_fit(.retain_deletion(fit, data), model, "FIML", "frontier_fit_fiml_multiinfo", .route_args(environment(), sys.function()))
}

fit_ml2s <- function(model, data, optimizer = "nlopt-lbfgs", control = NULL,
                     bounds = NULL, h_step = 1e-4, stage1 = NULL,
                     stage1_regularization = NULL,
                     stage2_weight = "nt", dls_a = 0.5) {
  if (is.data.frame(data)) data <- df_to_fiml_data(data, model)
  fit <- estimate_two_stage_em_impl(partable_arg(model), fiml_data_arg(data),
                                    kind = "ml", h_step = h_step,
                                    optimizer = optimizer, control = control,
                                    bounds = bounds, stage1 = stage1,
                                    stage1_regularization = stage1_regularization,
                                    stage2_weight = stage2_weight, dls_a = dls_a)
  if (inherits(data, "magmaan_fiml_data")) fit$raw_data <- data
  .retain_deletion(fit, data)
}

# Frontier ML2S point estimation with PSD primitive LISREL covariance blocks.
# Stage-1 saturated EM moments and any caller-supplied regularization are
# retained exactly. Boundary-aware inference is intentionally not automatic.
#' @param psd_factor Covariance factor: triangular (default) or square.
frontier_fit_ml2s_psd <- function(
    model, data, optimizer = "nlopt-slsqp", control = NULL,
    h_step = 1e-4, stage1 = NULL, stage1_regularization = NULL,
    stage2_weight = "nt", dls_a = 0.5,
    start_eigen_floor = 1e-6, feasibility_tol = 1e-6,
    psd_factor = c("triangular", "square")) {
  psd_factor <- match.arg(psd_factor)
  if (is.character(model) && length(model) == 1L) {
    model <- model_spec(model, meanstructure = TRUE)
  } else if (inherits(model, "magmaan_model_spec") &&
             !.model_spec_has_meanstructure(model)) {
    model <- .rebuild_model_spec(
      model, overrides = list(meanstructure = TRUE),
      caller = "frontier_fit_ml2s_psd"
    )
  }
  if (is.data.frame(data)) data <- df_to_fiml_data(data, model)
  fit <- estimate_two_stage_em_impl(
    partable_arg(model), fiml_data_arg(data), kind = "ml", h_step = h_step,
    optimizer = optimizer, control = control, stage1 = stage1,
    stage1_regularization = stage1_regularization,
    stage2_weight = stage2_weight, dls_a = dls_a,
    covariance_policy = "psd", psd_factor = psd_factor, start_eigen_floor = start_eigen_floor,
    feasibility_tol = feasibility_tol)
  if (inherits(data, "magmaan_fiml_data")) fit$raw_data <- data
  .finish_frontier_fit(.retain_deletion(fit, data), model, "ML2S", "frontier_fit_ml2s_psd", .route_args(environment(), sys.function()))
}

fit_uls <- function(model, data, optimizer = "nlopt-lbfgs", control = NULL,
                    bounds = NULL) {
  b <- bounds_arg(bounds, model, data, "fit_uls")
  fit <- fit_uls_impl(partable_arg(model), sample_stats_arg(data),
                      optimizer = optimizer, control = control, bounds = b)
  attach_complete_raw_data(fit, data)
}

fit_gls <- function(model, data, optimizer = "port", control = NULL,
                    bounds = NULL) {
  b <- bounds_arg(bounds, model, data, "fit_gls")
  fit <- fit_gls_impl(partable_arg(model), sample_stats_arg(data),
                      optimizer = optimizer, control = control, bounds = b)
  attach_complete_raw_data(fit, data)
}

fit_wls <- function(model, data, W, optimizer = "nlopt-lbfgs", control = NULL,
                    bounds = NULL) {
  b <- bounds_arg(bounds, model, data, "fit_wls")
  fit <- fit_wls_impl(partable_arg(model), sample_stats_arg(data), W = W,
                      optimizer = optimizer, control = control, bounds = b)
  attach_complete_raw_data(fit, data)
}

# fit_twolevel() — two-level (multilevel) normal-theory ML over clustered raw
# data. The thin exported R surface over the direct-core fit_twolevel_impl().
# Mirrors lavaan sem(model, data, cluster = "cluster", group = "g"): `cluster`
# is a column name in `data` (or an id vector aligned to its rows) and `group`
# is a grouping column name (or NULL for single group). Estimation only; the v1
# observed-information SEs come back in `$se` for convenience, but tests and
# other post-fit quantities stay explicit calls.
#
# v1 scope: random-intercept two-level models over a shared observed variable
# set, complete data (listwise), normal-theory ML.
fit_twolevel <- function(model, data, cluster, group = NULL,
                         optimizer = "nlopt-lbfgs", control = NULL,
                         bounds = NULL,
                         missing = c("listwise", "error")) {
  missing <- match.arg(missing)
  group_var <- if (is.null(group)) NULL else as.character(group)[1L]
  if (!is.null(group_var) && !nzchar(group_var)) group_var <- NULL

  if (inherits(model, "magmaan_model_spec")) {
    spec <- model
    spec_gv <- spec$group_var %||% ""
    if (!is.null(group_var) && !identical(spec_gv, group_var)) {
      stop("fit_twolevel(): `group` ('", group_var, "') differs from the model ",
           "spec's grouping ('", spec_gv, "'); rebuild the spec with `group = `")
    }
    if (is.null(group_var) && nzchar(spec_gv)) group_var <- spec_gv
  } else if (is.character(model) && length(model) == 1L) {
    group_labels <- NULL
    if (!is.null(group_var) && is.data.frame(data)) {
      if (!group_var %in% names(data)) {
        stop("fit_twolevel(): grouping column not found: ", group_var)
      }
      group_labels <- unique(as.character(data[[group_var]]))
    }
    spec <- model_spec(model, group = group_var, group_labels = group_labels)
  } else {
    spec <- as_magmaan_model_spec(model)
    if (is.null(group_var)) {
      sg <- spec$group_var %||% ""
      if (nzchar(sg)) group_var <- sg
    }
  }

  parts <- .twolevel_data_arg(data, spec, cluster = cluster, group = group_var,
                              missing = missing, caller = "fit_twolevel")
  b <- .twolevel_bounds_arg(bounds, "fit_twolevel")
  fit <- fit_twolevel_impl(spec$partable, parts$X, parts$cid,
                           group_id = parts$gid,
                           optimizer = optimizer, control = control,
                           bounds = b$bounds,
                           bounds_preset = b$bounds_preset)
  fit$deletion <- parts$deletion
  fit <- finalize_magmaan_fit(fit, spec, "ML", missing, "none", "none")
  fit$options$route <- list(fitter = "fit_twolevel",
                            args = .route_args(environment(), sys.function()))
  fit
}

# Coerce a data.frame + cluster/group selectors into the matrix + id vectors
# fit_twolevel_impl() wants. Observed columns come from the within block of the
# model rep (v1: shared observed set). Listwise-deletes incomplete rows. Group
# ids are 0-based indices into the spec's group labels (lavaan's group order),
# so they line up with the model's per-group level blocks.
.twolevel_data_arg <- function(data, spec, cluster, group = NULL,
                               missing = c("listwise", "error"),
                               caller = "fit_twolevel") {
  missing <- match.arg(missing)
  if (!is.data.frame(data)) {
    stop(caller, "(): `data` must be a data.frame carrying the observed",
         if (!is.null(group)) ", cluster and group" else " and cluster",
         " columns")
  }
  rep <- model_matrix_rep(spec$partable)
  ov_by_block <- rep$ov_names
  if (!is.list(ov_by_block)) ov_by_block <- list(ov_by_block)
  ov <- ov_by_block[[1L]]  # within block; v1 shares the observed set across blocks
  miss_cols <- setdiff(ov, names(data))
  if (length(miss_cols)) {
    stop(caller, "(): data is missing observed variables: ",
         paste(miss_cols, collapse = ", "))
  }

  if (is.character(cluster) && length(cluster) == 1L) {
    if (!cluster %in% names(data)) {
      stop(caller, "(): cluster column not found: ", cluster)
    }
    cl <- data[[cluster]]
  } else {
    cl <- cluster
    if (length(cl) != nrow(data)) {
      stop(caller, "(): cluster id length (", length(cl), ") != nrow(data) (",
           nrow(data), ")")
    }
  }

  gvals <- NULL
  if (!is.null(group) && nzchar(group)) {
    if (!group %in% names(data)) {
      stop(caller, "(): grouping column not found: ", group)
    }
    gvals <- as.character(data[[group]])
  }

  block <- data[, ov, drop = FALSE]
  bad_type <- names(block)[!vapply(block, is.numeric, logical(1))]
  if (length(bad_type)) {
    stop(caller, "(): observed variables must be numeric: ",
         paste(bad_type, collapse = ", "))
  }
  keep <- stats::complete.cases(block) & !is.na(cl)
  if (!is.null(gvals)) keep <- keep & !is.na(gvals)
  if (!all(keep)) {
    if (missing == "error") {
      stop(caller, "(): missing values in the observed/cluster/group columns")
    }
    block <- block[keep, , drop = FALSE]
    cl <- cl[keep]
    if (!is.null(gvals)) gvals <- gvals[keep]
  }
  if (nrow(block) < 2L) {
    stop(caller, "(): fewer than 2 complete rows")
  }

  X <- as.matrix(block)
  storage.mode(X) <- "double"
  cid <- as.integer(factor(cl)) - 1L

  gid <- NULL
  if (!is.null(gvals)) {
    labels <- spec$group_labels
    if (is.null(labels) || !length(labels)) labels <- unique(gvals)
    labels <- as.character(labels)
    extra <- setdiff(unique(gvals), labels)
    if (length(extra)) {
      stop(caller, "(): data contains groups outside the model labels: ",
           paste(extra, collapse = ", "))
    }
    gid <- as.integer(match(gvals, labels) - 1L)
  }

  deletion <- .deletion_record(data, rep(list(ov), max(1L, length(spec$group_labels))),
    group %||% "", spec$group_labels, missing,
    if (is.character(cluster) && length(cluster) == 1L) data[[cluster]] else cluster)
  list(X = X, cid = as.integer(cid), gid = gid, deletion = deletion)
}

# evaluate_at() — no-optimizer companion. Runs the same terminal audit /
# diagnostics suite the fit_* paths run, but at an externally-supplied
# `theta` (e.g. a parameter vector returned by lavaan or by a published
# reference) instead of at an optimizer's terminal iterate. Same objective
# the matching fit_* would minimise, same bounds defaults, same audit
# tolerances. Returns the standard fit-result list — `iterations = 0`,
# `f_evals = g_evals = 1`, `audit` and `diagnostics` populated.
#
# `theta` must be a numeric vector of length `model$partable[free > 0, ]`
# (i.e. matching what `fit_*` would return as `$theta`). `estimator` selects
# the moment objective; `W` is required for `"WLS"`. `bounds = NULL` applies
# `variance_bounds(model)` (lavaan's `pos.var` preset) — pass an explicit
# `list(lower = ..., upper = ...)` to override, or one of the bound preset
# names accepted by `fit_*`. `audit_options` accepts the same fields as the
# C++ `TerminalAuditOptions` struct (e.g.
# `list(stationarity_mode = "absolute", absolute_tol = 1e-3)`).
# For complete-data ML/LS, `retain_newton_artifacts = TRUE` additionally returns
# `newton_audit`: reduced curvature, sampling-metric factor, whitened score
# residual and factor rank/condition. This recomputes owning C++ artifacts
# without altering the stored verdict or its acceptance thresholds.
# Unrestricted complete-data LS also retains the independent observed
# correction, the QR coordinate map and equilibrated curvature, the Jacobian
# condition/reconstruction residual and the Newton step in reduced coordinates.
# ML artifacts are recomputed in the supplied chart with explicit bounds;
# they may differ numerically from the stored unit-normalized ML audit.
# `distance_interval_retained_inputs` bounds arithmetic on retained inputs only.
# Optional `interval_input_errors = list(matrix = ..., vector = ...)` supplies
# Frobenius/Euclidean construction-error bounds: LS uses the column-scaled
# factor/residual; ML uses the equilibrated Hessian/scaled score. The conditional
# interval reports within_budget, above_budget or unresolved; it does not alter
# fit acceptance. Zero construction bounds do not certify SEM input construction.
# `derive_interval_input_errors = TRUE` recomputes outward interval bounds in
# C++ for unboxed ambient covariance-only ULS/ML. It returns explicit status,
# construction bounds, a verified positive-curvature margin and, when available,
# `distance_interval_derived_inputs`. Means and other estimators are unsupported.
# `reported_objective` optionally supplies the backend objective for consistency
# checking at a fitted endpoint; otherwise the supplied point is recomputed.
# `verified_newton = TRUE` selects the construction-aware terminal assessment,
# returning TRUE/FALSE/NA for within/above/unresolved; original acceptance is
# retained in `converged_compatibility` and diagnostics. No optimizer runs here.
evaluate_at <- function(model, data, theta,
                        estimator = c("ULS", "GLS", "WLS", "ML"),
                        W = NULL, bounds = NULL, audit_options = NULL) {
  estimator <- match.arg(estimator)
  b <- bounds_arg(bounds, model, data, "evaluate_at")
  evaluate_at_impl(partable_arg(model), sample_stats_arg(data),
                   theta = as.numeric(theta), estimator = estimator,
                   W = W, bounds = b, audit_options = audit_options)
}

fit_ml_fcsem <- function(model, data, missing = c("listwise", "error"),
                         control = NULL) {
  missing <- match.arg(missing)
  spec <- as_fcsem_model_spec(model)
  if (is.data.frame(data)) data <- df_to_fcsem_data(data, spec, missing = missing)
  fit <- fit_ml_fcsem_impl(spec$syntax, sample_stats_arg(data, allow_fcsem = TRUE),
                           control = control)
  finalize_fcsem_fit(.retain_deletion(fit, data), spec, missing)
}

magmaan_fcsem <- function(model, data, ..., missing = c("listwise", "error"),
                          control = NULL) {
  dots <- list(...)
  if (length(dots)) {
    stop("magmaan_fcsem(): unused arguments: ",
         paste(names(dots), collapse = ", "))
  }
  fit_ml_fcsem(model, data, missing = missing, control = control)
}

fcsem_standard_errors <- function(fit) {
  fcsem_standard_errors_impl(fit)
}

fcsem_fit_measures <- function(fit) {
  fcsem_fit_measures_impl(fit)
}

fcsem_standardized_rows <- function(fit, vcov = NULL) {
  if (is.null(vcov)) vcov <- fcsem_standard_errors(fit)$vcov
  fcsem_standardized_rows_impl(fit, vcov)
}

fit_dwls_ordinal <- function(model, data, optimizer = "nlopt-lbfgs",
                             control = NULL, bounds = NULL, options = NULL) {
  optimizer_missing <- missing(optimizer)
  marker_options <- options %||% control$fitting_options
  if (!is.null(marker_options)) {
    switched <- .marker_fit_spec(as_magmaan_model_spec(model), data, marker_options, function(m, o) {
      ctl <- control
      if (!is.null(ctl$fitting_options)) ctl$fitting_options <- NULL
      if (!length(ctl)) ctl <- NULL
      if (optimizer_missing) fit_dwls_ordinal(m, data, control = ctl, bounds = bounds, options = o)
      else fit_dwls_ordinal(m, data, optimizer = optimizer, control = ctl, bounds = bounds, options = o)
    })
    if (!is.null(switched)) return(switched)
  }
  if (!is.null(options)) {
    control <- .fitting_control(options, control, if (missing(optimizer)) NULL else optimizer)
    optimizer <- NULL
  }
  pt <- augment_ordinal_partable(model, data)
  if (!is.null(options)) {
    # Fix automatic ordinal intercepts before parsing equality coordinates:
    # fit-time removal would invalidate the resolved affine row matrix.
    ge <- attr(pt, "magmaan.group_equal", exact = TRUE)
    release <- !is.null(ge) && 1L %in% as.integer(ge)
    fixed <- pt$op == "~1" & pt$lhs %in% unlist(data$ov_names) & pt$user == 0L &
        (!release | pt$group == 1L)
    pt$free[fixed] <- 0L
    pt$ustart[fixed] <- 0
    ids <- sort(unique(pt$free[pt$free > 0L]))
    free <- pt$free > 0L
    pt$free[free] <- match(pt$free[free], ids)
    # Augmented threshold labels need explicit ordered equality rows for the
    # versioned QR basis, just as model resolution emits for group loadings.
    thresholds <- which(pt$op == "|" & nzchar(pt$label))
    for (label in unique(pt$label[thresholds])) {
      tied <- thresholds[pt$label[thresholds] == label]
      if (length(tied) < 2L) next
      for (row in tied[-1L]) {
        eq <- pt[tied[1L], , drop = FALSE]
        eq$id <- nrow(pt) + 1L
        eq$lhs <- pt$plabel[tied[1L]]
        eq$op <- "=="
        eq$rhs <- pt$plabel[row]
        eq$free <- eq$group <- eq$block <- eq$exo <- 0L
        eq$user <- 2L
        eq$ustart <- NA_real_
        eq$label <- eq$plabel <- ""
        pt <- rbind(pt, eq)
      }
    }
  }
  b <- bounds_arg(bounds, pt, caller = "fit_dwls_ordinal")
  .retain_deletion(fit_dwls_ordinal_impl(pt, data, optimizer = optimizer,
                        control = control, bounds = b), data)
}

fit_wls_ordinal <- function(model, data, optimizer = "nlopt-lbfgs",
                            control = NULL, bounds = NULL) {
  pt <- augment_ordinal_partable(model, data)
  b <- bounds_arg(bounds, pt, caller = "fit_wls_ordinal")
  .retain_deletion(fit_wls_ordinal_impl(pt, data, optimizer = optimizer,
                       control = control, bounds = b), data)
}

fit_uls_ordinal <- function(model, data, optimizer = "nlopt-lbfgs",
                            control = NULL, bounds = NULL) {
  pt <- augment_ordinal_partable(model, data)
  b <- bounds_arg(bounds, pt, caller = "fit_uls_ordinal")
  .retain_deletion(fit_uls_ordinal_impl(pt, data, optimizer = optimizer,
                       control = control, bounds = b), data)
}

# Frontier all-ordinal ULS/DWLS/WLS over PSD primitive LISREL covariance
# matrices. The supplied polychorics and ordinal weights are retained exactly;
# the PSD policy applies only to the fitted model covariance blocks.
#' @param psd_factor Covariance factor: triangular (default) or square.
frontier_fit_ordinal_psd <- function(
    model, data, estimator = c("DWLS", "RDWLS", "WLS", "ULS"),
    optimizer = "nlopt-slsqp", control = NULL, bounds = NULL,
    start_eigen_floor = 1e-6, feasibility_tol = 1e-6,
    psd_factor = c("triangular", "square")) {
  psd_factor <- match.arg(psd_factor)
  estimator <- match.arg(toupper(as.character(estimator)[1L]),
                         c("DWLS", "RDWLS", "WLS", "ULS"))
  pt <- augment_ordinal_partable(model, data)
  b <- bounds_arg(bounds, pt, caller = "frontier_fit_ordinal_psd")
  fit <- frontier_fit_ordinal_psd_impl(
    pt, data, estimator = estimator, optimizer = optimizer,
    control = control, bounds = b,
    psd_factor = psd_factor, start_eigen_floor = start_eigen_floor,
    feasibility_tol = feasibility_tol
  )
  .finish_frontier_fit(.retain_deletion(fit, data), if (inherits(model, "magmaan_model_spec")) model else NULL, estimator, "frontier_fit_ordinal_psd", .route_args(environment(), sys.function()))
}

ordinal_stage2_weight_blocks <- function(data,
                                         stage2_weight = c("dwls", "wls", "uls",
                                                           "nt", "gls", "dls",
                                                           "adf"),
                                         dls_a = 0.5) {
  stage2_weight <- match.arg(tolower(as.character(stage2_weight)[1L]),
                             c("dwls", "wls", "uls", "nt", "gls", "dls", "adf"))
  ordinal_stage2_weight_blocks_impl(data, stage2_weight = stage2_weight,
                                    dls_a = dls_a)
}

fit_ordinal_stage2 <- function(model, data,
                               stage2_weight = c("dwls", "wls", "uls",
                                                 "nt", "gls", "dls", "adf"),
                               dls_a = 0.5,
                               optimizer = "nlopt-lbfgs",
                               control = NULL, bounds = NULL) {
  stage2_weight <- match.arg(tolower(as.character(stage2_weight)[1L]),
                             c("dwls", "wls", "uls", "nt", "gls", "dls", "adf"))
  pt <- augment_ordinal_partable(model, data)
  b <- bounds_arg(bounds, pt, caller = "fit_ordinal_stage2")
  .retain_deletion(fit_ordinal_stage2_impl(pt, data, stage2_weight = stage2_weight,
                          dls_a = dls_a, optimizer = optimizer,
                          control = control, bounds = b), data)
}

fit_dwls_mixed_ordinal <- function(model, data, optimizer = "nlopt-lbfgs",
                                   control = NULL, bounds = NULL, options = NULL) {
  optimizer_missing <- missing(optimizer)
  marker_options <- options %||% control$fitting_options
  if (!is.null(marker_options)) {
    switched <- .marker_fit_spec(as_magmaan_model_spec(model), data, marker_options, function(m, o) {
      ctl <- control
      if (!is.null(ctl$fitting_options)) ctl$fitting_options <- NULL
      if (!length(ctl)) ctl <- NULL
      if (optimizer_missing) fit_dwls_mixed_ordinal(m, data, control = ctl, bounds = bounds, options = o)
      else fit_dwls_mixed_ordinal(m, data, optimizer = optimizer, control = ctl, bounds = bounds, options = o)
    })
    if (!is.null(switched)) return(switched)
  }
  if (!is.null(options)) {
    control <- .fitting_control(options, control, if (missing(optimizer)) NULL else optimizer)
    optimizer <- NULL
  }
  pt <- augment_mixed_ordinal_partable(model, data)
  b <- bounds_arg(bounds, pt, caller = "fit_dwls_mixed_ordinal")
  .retain_deletion(fit_dwls_mixed_ordinal_impl(pt, data, optimizer = optimizer,
                              control = control, bounds = b), data)
}

fit_wls_mixed_ordinal <- function(model, data, optimizer = "nlopt-lbfgs",
                                  control = NULL, bounds = NULL) {
  pt <- augment_mixed_ordinal_partable(model, data)
  b <- bounds_arg(bounds, pt, caller = "fit_wls_mixed_ordinal")
  .retain_deletion(fit_wls_mixed_ordinal_impl(pt, data, optimizer = optimizer,
                             control = control, bounds = b), data)
}

# Frontier mixed continuous/ordinal ULS/DWLS/WLS over PSD primitive LISREL
# covariance matrices. The supplied thresholds, continuous moments,
# polyserial/polychoric associations, and fixed weights are retained exactly.
#' @param psd_factor Covariance factor: triangular (default) or square.
frontier_fit_mixed_ordinal_psd <- function(
    model, data, estimator = c("DWLS", "RDWLS", "WLS", "ULS"),
    optimizer = "nlopt-slsqp", control = NULL, bounds = NULL,
    start_eigen_floor = 1e-6, feasibility_tol = 1e-6,
    psd_factor = c("triangular", "square")) {
  psd_factor <- match.arg(psd_factor)
  estimator <- match.arg(toupper(as.character(estimator)[1L]),
                         c("DWLS", "RDWLS", "WLS", "ULS"))
  pt <- augment_mixed_ordinal_partable(model, data)
  b <- bounds_arg(bounds, pt, caller = "frontier_fit_mixed_ordinal_psd")
  fit <- frontier_fit_mixed_ordinal_psd_impl(
    pt, data, estimator = estimator, optimizer = optimizer,
    control = control, bounds = b,
    psd_factor = psd_factor, start_eigen_floor = start_eigen_floor,
    feasibility_tol = feasibility_tol
  )
  .finish_frontier_fit(.retain_deletion(fit, data), if (inherits(model, "magmaan_model_spec")) model else NULL, estimator, "frontier_fit_mixed_ordinal_psd", .route_args(environment(), sys.function()))
}

# Shared front half of fit_model() and frontier_fit_sphere(): resolve the
# grouping column, build (or validate) the model spec, and force a mean
# structure for FIML/ML2S. Messages are prefixed with `caller`.
# Start values from a parameter table (for example a previous fit's), matched
# to the model's free rows by lhs, op, rhs and group, as lavaan's `start = fit`.
# The values become the rows' start hints, which override the constructed
# start; unmatched free rows keep it.
.start_from_table <- function(spec, table) {
  need <- c("lhs", "op", "rhs")
  value <- if ("start" %in% names(table)) "start" else "est"
  if (!all(c(need, value) %in% names(table))) {
    stop("fit_model(): a start table needs columns lhs, op, rhs and est (or start)",
         call. = FALSE)
  }
  pt <- spec$partable
  key <- function(x) paste(x$lhs, x$op, x$rhs, if (is.null(x$group)) 1L else x$group)
  hit <- match(key(pt), key(table))
  use <- pt$free > 0 & !is.na(hit) & is.finite(table[[value]][hit])
  pt$ustart[use] <- table[[value]][hit[use]]
  spec$partable <- pt
  spec
}

.magmaan_prepare_spec <- function(model, data, estimator, groups, dots,
                                  ordered, parameterization,
                                  caller = "fit_model") {
  caller_prefix <- paste0(caller, "(): ")
  group_var <- if (is.null(groups)) NULL else as.character(groups)[1L]
  group_labels <- NULL
  if (is.data.frame(data) && !is.null(group_var) && nzchar(group_var)) {
    if (!group_var %in% names(data)) {
      stop(caller_prefix, "grouping column not found: ", group_var)
    }
    g <- data[[group_var]]
    if (anyNA(g)) stop(caller_prefix, "grouping column contains missing values")
    # Group order follows lavaan: data-appearance order (unique()), ignoring
    # factor levels, so magmaan and lavaan index groups identically. Explicit
    # ordering is still available via the model spec's `group_labels`.
    group_labels <- unique(as.character(g))
    group_labels <- as.character(group_labels)
  }

  fiml_auto_meanstructure <- estimator %in% c("FIML", "ML2S")
  if (estimator %in% c("FIML", "ML2S")) {
    if ("meanstructure" %in% names(dots) &&
        !identical(dots$meanstructure, "default") && !isTRUE(dots$meanstructure)) {
      stop(caller_prefix, "estimator = '", estimator, "' requires a mean structure; omit ",
           "`meanstructure` or set it to TRUE.", call. = FALSE)
    }
  }
  if (inherits(model, "magmaan_model_spec")) {
    if (length(dots)) {
      stop(caller_prefix, "model option arguments are only accepted when `model` is a syntax string")
    }
    spec <- model
    if (!is.null(ordered)) {
      if (!is.null(spec$syntax)) {
        spec <- .rebuild_model_spec(spec, overrides = list(ordered = as.character(ordered)),
                                    caller = caller)
      } else {
        spec$ordered <- as.character(ordered)
        attr(spec$partable, "magmaan.ordered") <- spec$ordered
      }
    }
  } else if (is.character(model) && length(model) == 1L) {
    model_dots <- dots
    if (fiml_auto_meanstructure) model_dots$meanstructure <- TRUE
    spec <- do.call(
      model_spec,
      c(list(syntax = model,
             group = group_var,
             group_labels = group_labels,
             ordered = ordered,
             parameterization = parameterization),
        model_dots)
    )
  } else {
    if (length(dots) || !is.null(ordered) || !is.null(groups)) {
      stop(caller_prefix, "model options require a syntax string or magmaan_model_spec")
    }
    spec <- as_magmaan_model_spec(model)
  }

  if (!is.null(spec$mplus_source)) {
    .validate_mplus_groups(spec, data)
    if (!is.null(group_var) && !identical(group_var, spec$group_var))
      stop(caller_prefix, "[MG03] Mplus grouping is defined by GROUPING; edit mplus_source instead.", call. = FALSE)
    group_labels <- spec$group_labels
  }
  spec_group_labels <- spec$group_labels %||% character()
  needs_group_rebuild <- !is.null(group_var) && !identical(group_var, "") &&
    !is.null(spec$syntax) &&
    (!identical(spec$group_var, group_var) ||
       (!is.null(group_labels) && !identical(as.character(spec_group_labels), group_labels)))
  if (needs_group_rebuild) {
    spec <- .rebuild_model_spec(
      spec,
      group = group_var,
      group_labels = group_labels %||% spec$group_labels,
      caller = caller)
  }

  if (estimator %in% c("FIML", "ML2S") && !.model_spec_has_meanstructure(spec)) {
    spec <- .rebuild_model_spec(
      spec,
      group = group_var,
      group_labels = group_labels %||% spec$group_labels,
      overrides = list(meanstructure = TRUE),
      caller = caller)
  }
  list(spec = spec, group_var = group_var)
}

fit_model <- function(model, data, estimator = "ML", groups = NULL, ...,
                    cluster = NULL,
                    ordered = NULL, parameterization = "delta",
                    missing = c("listwise", "error", "pairwise"),
                    pd_gamma = c("overlap", "nominal"),
                    se = "none", test = "none",
                    W = NULL, optimizer = NULL, control = NULL,
                    bounds = NULL, stage2_weight = "nt", dls_a = 0.5,
                    stage1_regularization = NULL, psd = FALSE,
                    covariance = NULL, barrier = NULL, weight = NULL,
                    options = NULL, stage1 = NULL) {
  # Every argument the caller supplied, recorded as the fit's route before any
  # normalization, so refits replay arguments added later without changes.
  # Omitted arguments stay omitted: some defaults depend on missing().
  route_args <- .route_args(environment(), sys.function(),
                            supplied = names(as.list(match.call()))[-1L])
  missing <- match.arg(missing)
  pd_gamma <- match.arg(pd_gamma)
  require_none_arg(se, "se", "standard errors")
  require_none_arg(test, "test", "test statistics")
  estimator <- toupper(as.character(estimator)[1L])
  if (inherits(model,"magmaan_mplus_model_spec") && length(model$ordered) &&
      !estimator %in% c("DWLS","WLS","ULS"))
    stop("[CL18] categorical Mplus fit route '",estimator,
      "' is unsupported: Mplus uses full-information link/integration or weighted least squares; magmaan offers all-ordinal DWLS, WLS or ULS instead",call.=FALSE)
  if (identical(estimator, "ADF")) estimator <- "WLS"
  if (!is.null(weight)) {
    if (identical(tolower(weight), "custom") && is.null(W)) stop("custom weight requires W")
    selected <- .fixed_weight_method(weight)
    if (estimator == "ML2S") stage2_weight <- switch(selected, GLS = "nt", WLS = "adf", tolower(selected))
    else if (estimator %in% c("ULS", "GLS", "DWLS", "RDWLS", "WLS", "DLS")) estimator <- selected
    else stop("weight selection requires a moment-quadratic estimator or ML2S")
  }
  if (identical(estimator, "ML2S") && !is.null(W)) stop("ML2S constructs weights from Stage 1; supplied W is unavailable")
  if (estimator %in% c("ULS", "GLS", "DWLS", "RDWLS", "WLS", "DLS")) .fixed_weight_options(estimator, W, dls_a)
  if (!length(estimator) || is.na(estimator)) {
    stop("fit_model(): `estimator` must be a non-missing string")
  }
  if (estimator %in% c("MLM", "MLR")) {
    stop("fit_model(): `estimator` is estimate-only; robust corrections remain explicit post-fit calls")
  }
  allowed <- c("ML", "FIML", "ML2S", "ULS", "GLS", "WLS", "DWLS", "RDWLS", "DLS")
  if (!estimator %in% allowed) {
    stop("fit_model(): unsupported estimator '", estimator, "'")
  }
  if (!identical(estimator, "ML2S") && !is.null(stage1_regularization)) {
    stop("fit_model(): `stage1_regularization` is only available for estimator = 'ML2S'")
  }
  if (!is.null(stage1) && (!identical(estimator, "ML2S") ||
      !inherits(stage1, "magmaan_finpml_stage1"))) {
    stop("fit_model(): stage1 must be a single FINPML fit for estimator = 'ML2S'",
         call. = FALSE)
  }
  if (!is.logical(psd) || length(psd) != 1L || is.na(psd)) {
    stop("fit_model(): `psd` must be TRUE or FALSE")
  }
  covariance_options <- .covariance_options(covariance, psd, !missing(psd), barrier)
  covariance <- covariance_options$covariance
  psd <- covariance_options$psd
  barrier <- covariance_options$barrier
  if (!is.null(barrier) && !bounds_is_none(bounds))
    stop("fit_model(): barrier fitting does not accept additional bounds")
  barrier_optimizer <- optimizer %||% "port"
  if (psd && !bounds_is_none(bounds)) {
    stop("fit_model(): `psd = TRUE` replaces `bounds`; supply only one of them")
  }
  # The PSD fitters are constrained problems; their frontier default optimizer
  # handles the eigenvalue constraints, the ordinary default does not.
  psd_optimizer <- optimizer %||% "nlopt-slsqp"
  if (inherits(model, "magmaan_fcsem_model_spec") ||
      inherits(data, "magmaan_fcsem_data")) {
    stop("fit_model(): native FC-SEM model/data objects require magmaan_fcsem()")
  }

  dots <- list(...)
  prep <- .magmaan_prepare_spec(model, data, estimator, groups, dots,
                                ordered, parameterization, caller = "fit_model")
  spec <- prep$spec
  if (!is.null(spec$mplus_source) && length(spec$ordered)) {
    if (any(spec$partable$exo!=0L)) stop("[CT07] conditional categorical Mplus fit route unsupported: Mplus uses conditional WLSMV moments; magmaan offers all-ordinal DWLS without observed covariates instead",call.=FALSE)
    ov <- model_matrix_rep(spec$partable)$ov_names
    if (!is.list(ov)) ov <- list(ov)
    if (any(vapply(ov,function(x) !setequal(x,spec$ordered),logical(1))))
      stop("[CT01] mixed categorical Mplus fit route unsupported: Mplus uses mixed WLSMV moments; magmaan offers all-ordinal DWLS instead",call.=FALSE)
  }
  group_var <- prep$group_var
  marker_options <- options %||% control$fitting_options
  if (!is.null(marker_options) && ((estimator %in% c("ML", "FIML") && !length(spec$ordered)) ||
      (estimator %in% c("DWLS", "RDWLS") && length(spec$ordered))) &&
      covariance == "unrestricted" && is.null(cluster) && missing != "pairwise") {
    switched <- .marker_fit_spec(spec, data, marker_options, function(m, o) {
      args <- route_args
      args$options <- o
      if (!is.null(args$control$fitting_options)) args$control$fitting_options <- NULL
      do.call(fit_model, c(list(model = m, data = data), args))
    }, kind = if (estimator == "FIML" || missing == "fiml") "raw" else NULL)
    if (!is.null(switched)) {
      switched$options$route <- list(fitter = "fit_model", args = route_args)
      return(switched)
    }
    # fit_ml() also accepts direct calls; avoid repeating this preflight there.
    if (!is.null(options)) options <- .marker_disabled(options)
    else control$fitting_options <- .marker_disabled(control$fitting_options)
  }
  if (is.data.frame(control$start)) {
    spec <- .start_from_table(spec, control$start)
    control$start <- NULL
    if (!length(control)) control <- NULL
  }
  # A start table now lives in the spec as keyed hints; a refit supplies its
  # own spec, so the route keeps the remaining controls only.
  if ("control" %in% names(route_args)) route_args["control"] <- list(control)
  deletion_input <- data
  pairwise_stats <- pairwise_raw <- NULL
  supplied_weight <- !is.null(W)
  done <- function(fit) {
    fit <- .retain_deletion(fit, data)
    if (is.data.frame(deletion_input)) {
      fit$deletion <- .deletion_record(deletion_input,
        model_matrix_rep(spec$partable)$ov_names, spec$group_var, spec$group_labels,
        if (estimator %in% c("FIML", "ML2S")) "fiml" else missing)
    } else if (!is.null(deletion_input$deletion)) fit$deletion <- deletion_input$deletion
    if (estimator == "RDWLS") fit$estimator <- "RDWLS"
    fit <- finalize_magmaan_fit(fit, spec, estimator, missing, se, test)
    if (!isTRUE(fit$ordinal) && estimator %in% c("DWLS", "RDWLS", "WLS", "DLS") && !is.null(W)) fit$W <- W
    if (estimator %in% c("ULS", "GLS", "DWLS", "RDWLS", "WLS", "DLS")) fit$moment_weight <-
      if (supplied_weight) "custom" else switch(estimator, ULS = "uls", GLS = "nt", DWLS = "dwls", RDWLS = "rdwls", WLS = "adf", DLS = "dls")
    if (estimator == "DLS") fit$stage2_dls_a <- dls_a
    fit$options$psd <- psd
    source <- if (inherits(fit$stage1, "magmaan_finpml_stage1")) "finpml" else
      if (identical(estimator, "ML2S")) "saturated_fiml" else if (identical(estimator, "FIML")) "raw_observed" else if (isTRUE(fit$ordinal)) "polychoric" else if (isTRUE(fit$mixed_ordinal)) "mixed_polyserial" else if (identical(missing, "pairwise")) "pairwise_mcar" else "complete_continuous"
    fit <- .finish_covariance_fit(fit, source, covariance, barrier,
        optimizer %||% if (psd) "nlopt-slsqp" else if (!is.null(barrier)) "port" else if (estimator == "GLS" && source == "complete_continuous") "port" else "nlopt-lbfgs")
    if (!is.null(pairwise_stats)) {
      fit$pairwise_stats <- pairwise_stats
      fit$pairwise_raw <- pairwise_raw
    }
    fit$options$covariance <- covariance
    fit$options$barrier <- barrier
    # Every fit_model() fit refits through fit_model() with all of its
    # arguments: constraint, penalty, weights, optimizer and fitting options.
    fit$options$route <- list(fitter = "fit_model", args = route_args)
    fit
  }

  ordinal_requested <- length(spec$ordered) > 0L || inherits(data, "magmaan_ordinal_data") ||
    inherits(data, "magmaan_mixed_ordinal_data")
  pairwise_moments <- is.list(data) && !is.data.frame(data) &&
    !is.null(data$pi_hat) && !is.null(data$n_pair)
  if (!is.null(options) && (!(estimator %in% c("ML", "FIML") && !ordinal_requested ||
      estimator %in% c("DWLS", "RDWLS") && ordinal_requested) || psd ||
      !is.null(barrier) || !is.null(cluster) || missing == "pairwise" || pairwise_moments))
    stop("fitting options currently require ordinary continuous ML or FIML, or ordinal/mixed DWLS")
  if (ordinal_requested) .validate_categorical_covariates(spec$partable, "fit_model")

  if (!is.null(cluster)) {
    if (!identical(estimator, "ML")) {
      stop("fit_model(): two-level (cluster = ) fits are normal-theory ML only in ",
           "v1; set estimator = 'ML'")
    }
    if (ordinal_requested) {
      stop("fit_model(): two-level (cluster = ) does not support ordinal data in v1")
    }
    if (psd || !is.null(barrier)) stop("fit_model(): covariance policies are not available for two-level fits")
    if (!is.data.frame(data)) {
      stop("fit_model(): two-level (cluster = ) requires a data.frame `data`")
    }
    tl_missing <- if (identical(missing, "pairwise")) {
      stop("fit_model(): two-level (cluster = ) supports missing = \"listwise\" or ",
           "\"error\" only")
    } else missing
    return(fit_twolevel(spec, data, cluster = cluster, group = group_var,
                        optimizer = optimizer, control = control,
                        bounds = bounds,
                        missing = tl_missing))
  }

  if (identical(estimator, "FIML")) {
    if (!bounds_is_none(bounds)) {
      stop("fit_model(): `bounds` are not currently supported for estimator = 'FIML'")
    }
    if (is.data.frame(data)) data <- df_to_fiml_data(data, spec, group = group_var)
    fit <- if (!is.null(barrier)) {
      frontier_fit_fiml_multiinfo(spec, data, optimizer = barrier_optimizer, control = control,
                                   target = barrier$target, weight = barrier$weight)
    } else if (psd) {
      frontier_fit_fiml_psd(spec, data, optimizer = psd_optimizer, control = control)
    } else {
      .marker_boundary(function() fit_fiml(spec, data, optimizer = optimizer, control = control, options = options))
    }
    return(done(fit))
  }

  if (identical(estimator, "ML2S")) {
    if (ordinal_requested) {
      stop("fit_model(): estimator = 'ML2S' currently supports continuous raw data only")
    }
    if (is.data.frame(data)) data <- df_to_fiml_data(data, spec, group = group_var)
    if (!is.null(stage1) && (psd || !is.null(barrier))) {
      stop("fit_model(): FINPML requires unrestricted Stage-2 ML", call. = FALSE)
    }
    fit <- if (!is.null(barrier)) {
      estimate_two_stage_em_impl(partable_arg(spec), fiml_data_arg(data), kind = "ml",
        optimizer = barrier_optimizer, control = control, covariance_policy = "barrier",
        barrier = barrier, stage1_regularization = stage1_regularization,
        stage2_weight = stage2_weight, dls_a = dls_a)
    } else if (psd) {
      frontier_fit_ml2s_psd(spec, data, optimizer = psd_optimizer, control = control,
                            stage1_regularization = stage1_regularization,
                            stage2_weight = stage2_weight, dls_a = dls_a)
    } else {
      fit_ml2s(spec, data, optimizer = optimizer, control = control,
               bounds = bounds, stage1 = stage1,
               stage1_regularization = stage1_regularization,
               stage2_weight = stage2_weight, dls_a = dls_a)
    }
    return(done(fit))
  }

  if (estimator == "RDWLS" && (!ordinal_requested || missing == "pairwise" || is.data.frame(data) && anyNA(data)))
    stop("RDWLS requires complete observations; pairwise data are unsupported")
  if (ordinal_requested && estimator %in% c("ML", "GLS", "DLS", "DWLS", "RDWLS", "WLS", "ULS")) {
    if (is.data.frame(data)) {
      ov_by_group <- model_matrix_rep(spec$partable)$ov_names
      if (!is.list(ov_by_group)) ov_by_group <- list(ov_by_group)
      all_ordinal <- all(vapply(ov_by_group, function(ov) setequal(spec$ordered, ov), logical(1)))
      # Only WLS consumes the full weight. Building it means inverting the dense
      # moment-by-moment NACOV, which dominates the whole call at even moderate
      # p (770 ms of a 1400 ms fit at p = 50, N = 1000) and is pure waste for
      # DWLS and ULS, which need the diagonal and the identity respectively.
      want_full_wls <- identical(estimator, "WLS") && is.null(W)
      # NB: DWLS and ULS do not need the dense NACOV either, and this call
      # materializes it unconditionally (490 ms of a 500 ms call at p = 50).
      # Rerouting through prepare_model/prepare_data/prepare_weight(full=FALSE)
      # was tried and rejected; see project/backlog/todo.md for the measurements
      # and the three reasons. The fix belongs in the stats constructor.
      data <- if (all_ordinal) {
        data_ordinal_stats_from_df(data, spec, group = group_var,
                                   missing = missing, pd_gamma = pd_gamma,
                                   full_wls_weight = want_full_wls)
      } else {
        if (missing == "pairwise") {
          stop("fit_model(): missing = \"pairwise\" is currently implemented for all-ordinal data only")
        }
        data_mixed_ordinal_stats_from_df(data, spec, group = group_var, missing = missing,
                                         full_wls_weight = want_full_wls)
      }
    }
    if (estimator == "RDWLS") {
      if (missing == "pairwise" || !is.null(W)) stop("RDWLS requires complete observations and its exact Gamma weight")
      data <- data_exact_gamma_stats_impl(data, inherits(data, "magmaan_mixed_ordinal_data"))
    }
    if (inherits(data, "magmaan_ordinal_data")) {
      if (identical(estimator, "ML")) {
        if (!bounds_is_none(bounds) || !is.null(W)) stop("fit_model(): ordinal association ML does not accept bounds or LS weights")
        return(done(if (!is.null(barrier)) {
          fit_ordinal_barrier_impl(augment_ordinal_partable(spec, data), data, estimator = "ML",
            target = barrier$target, weight = barrier$weight, optimizer = barrier_optimizer, control = control)
        } else if (psd) frontier_fit_ml_psd(spec, data, optimizer = psd_optimizer, control = control)
        else fit_ml(spec, data, optimizer = optimizer %||% "nlopt-lbfgs", control = control)))
      }
      original <- data
      computational <- if (estimator == "RDWLS") "DWLS" else if (estimator %in% c("GLS", "DLS")) "WLS" else estimator
      if (estimator %in% c("GLS", "DLS") || !is.null(W)) {
        data <- ordinal_fixed_weight_stats_impl(data, estimator, W, dls_a)
      }
      fit <- if (!is.null(barrier)) {
        fit_ordinal_barrier_impl(augment_ordinal_partable(spec, data), data,
          estimator = computational, target = barrier$target, weight = barrier$weight,
          optimizer = barrier_optimizer, control = control)
      } else if (psd) frontier_fit_ordinal_psd(spec, data, estimator = computational,
          optimizer = psd_optimizer, control = control)
      else switch(computational,
        DWLS = fit_dwls_ordinal(spec, data, optimizer = optimizer, control = control, bounds = bounds, options = options),
        WLS = fit_wls_ordinal(spec, data, optimizer = optimizer, control = control, bounds = bounds),
        ULS = fit_uls_ordinal(spec, data, optimizer = optimizer, control = control, bounds = bounds))
      fit$ordinal_computational_weight <- computational
      if (estimator %in% c("GLS", "DLS") || !is.null(W)) fit$stage1_ordinal <- original
      return(done(fit))
    }
    if (inherits(data, "magmaan_mixed_ordinal_data")) {
      if (!is.null(options) && !estimator %in% c("DWLS", "RDWLS")) stop("mixed fitting options require DWLS")
      if (estimator %in% c("GLS", "DLS") || !is.null(W)) stop("fit_model(): mixed fixed-weight expansion is deferred")
      if (!is.null(barrier)) stop("fit_model(): mixed/polyserial barrier fitting is deferred")
      if (identical(estimator, "ML")) {
        stop("fit_model(): association ML currently requires all-ordinal data; mixed/polyserial ML is unsupported")
      }
      if (identical(estimator, "ULS")) {
        stop("fit_model(): ULS is not supported for mixed continuous/categorical data; use DWLS or WLS")
      }
      if (psd) {
        return(done(frontier_fit_mixed_ordinal_psd(spec, data, estimator = estimator,
                                                   optimizer = psd_optimizer,
                                                   control = control)))
      }
      fit <- if (estimator %in% c("DWLS", "RDWLS")) {
        fit_dwls_mixed_ordinal(spec, data, optimizer = optimizer,
                               control = control, bounds = bounds, options = options)
      } else {
        fit_wls_mixed_ordinal(spec, data, optimizer = optimizer,
                              control = control, bounds = bounds)
      }
      return(done(fit))
    }
    stop("fit_model(): ordinal estimators require a data.frame, magmaan_ordinal_data, or magmaan_mixed_ordinal_data")
  }


  if (pairwise_moments) missing <- "pairwise"
  if (identical(missing, "pairwise")) {
    if (is.data.frame(data)) {
      pairwise_raw <- df_to_fiml_data(data, spec, group = group_var)
      pairwise_stats <- data_pairwise_sample_stats(pairwise_raw$X)
      for (b in seq_along(pairwise_stats$S)) {
        dimnames(pairwise_stats$S[[b]]) <- list(pairwise_raw$ov_names[[b]], pairwise_raw$ov_names[[b]])
        names(pairwise_stats$mean[[b]]) <- pairwise_raw$ov_names[[b]]
      }
      data <- pairwise_stats
    } else if (!is.null(data$pi_hat) && !is.null(data$n_pair)) pairwise_stats <- data
    else stop("fit_model(): pairwise fitting needs raw data or pairwise moment provenance")
  } else if (is.data.frame(data)) data <- df_to_data(data, spec, group = group_var, missing = missing)
  if (!is.null(W)) {
    W <- .compact_moment_weight(W)
    if ("W" %in% names(route_args)) route_args$W <- W
  }
  computational <- if (estimator %in% c("DWLS", "DLS")) "WLS" else estimator
  if (estimator %in% c("DWLS", "RDWLS", "WLS", "DLS") && is.null(W)) {
    W <- fixed_moment_weight_impl(partable_arg(spec), sample_stats_arg(data), estimator,
      raw_data = complete_raw_data(data), dls_a = dls_a)$W
  }
  if (!is.null(barrier)) return(done(attach_complete_raw_data(fit_moments_barrier_impl(partable_arg(spec),
      sample_stats_arg(data), estimator = computational, W = W, target = barrier$target,
      weight = barrier$weight, optimizer = barrier_optimizer, control = control), data)))
  if (psd) {
    fit <- switch(computational,
                  ML = frontier_fit_ml_psd(spec, data, optimizer = psd_optimizer,
                                           control = control),
                  ULS = frontier_fit_uls_psd(spec, data, optimizer = psd_optimizer,
                                             control = control),
                  GLS = frontier_fit_gls_psd(spec, data, optimizer = psd_optimizer,
                                             control = control),
                  WLS = frontier_fit_wls_psd(spec, data, W = W, optimizer = psd_optimizer,
                                             control = control))
    return(done(fit))
  }
  fit <- switch(computational,
                ML = fit_ml(spec, data, optimizer = optimizer,
                            control = control, bounds = bounds, options = options),
                ULS = fit_uls(spec, data, optimizer = optimizer,
                              control = control, bounds = bounds),
                GLS = fit_gls(spec, data, optimizer = optimizer,
                              control = control, bounds = bounds),
                WLS = fit_wls(spec, data, W = W, optimizer = optimizer,
                              control = control, bounds = bounds))
  done(fit)
}

finalize_fcsem_fit <- function(fit, spec, missing) {
  fit$model <- spec
  fit$syntax <- spec$syntax
  fit$options <- list(
    estimator = "FCSEM-ML",
    missing = missing,
    model_options = spec$options
  )
  fit$ordered <- character()
  fit$parameterization <- "delta"
  fit$group_var <- ""
  fit$group_labels <- character()
  class(fit) <- c("magmaan_fcsem_fit", "magmaan_fit", "list")
  fit
}

.admissibility_block_reason <- function(blocks, symbol) {
  if (!is.list(blocks) || !length(blocks)) return(character())
  bad <- Filter(function(x) is.list(x) && identical(x$psd, FALSE), blocks)
  if (!length(bad)) return(character())
  ids <- vapply(bad, function(x) as.integer(x$block %||% NA_integer_),
                integer(1L))
  rows <- sort(unique(unlist(lapply(
    bad, function(x) as.integer(x$covariance_rows %||% integer())),
    use.names = FALSE)))
  detail <- paste0(symbol, " block", if (length(ids) == 1L) "" else "s",
                   " ", paste(ids, collapse = ", "), " not PSD")
  if (length(rows)) {
    detail <- paste0(detail, " (partable rows ",
                     paste(rows, collapse = ", "), ")")
  }
  detail
}

.warn_fit_admissibility <- function(fit) {
  admissibility <- fit$diagnostics$admissibility
  if (!is.list(admissibility) || !isTRUE(admissibility$checked) ||
      !identical(admissibility$admissible, FALSE)) {
    return(invisible(fit))
  }

  reasons <- character()
  if (!isTRUE(admissibility$implied_sigma_pd)) {
    reasons <- c(reasons, "implied Sigma not positive definite")
  }
  reasons <- c(
    reasons,
    .admissibility_block_reason(admissibility$theta, "Theta"),
    .admissibility_block_reason(admissibility$psi, "Psi")
  )
  if (!length(reasons)) reasons <- "covariance admissibility checks failed"
  warning(
    "magmaan: post-fit solution is not covariance-admissible: ",
    paste(reasons, collapse = "; "),
    ". Convergence status is unchanged; inspect ",
    "fit$diagnostics$admissibility.",
    call. = FALSE
  )
  invisible(fit)
}

finalize_magmaan_fit <- function(fit, spec, estimator, missing, se, test) {
  spec <- fit$marker_spec %||% spec
  attr(fit, "policy_cache") <- new.env(parent = emptyenv())
  fit$model <- spec
  fit$syntax <- spec$syntax
  fit$options <- list(
    estimator = estimator,
    missing = missing,
    se = tolower(as.character(se %||% "none")),
    test = tolower(as.character(test %||% "none")),
    ordered = spec$ordered,
    parameterization = spec$parameterization,
    model_options = spec$options
  )
  fit$ordered <- spec$ordered
  fit$parameterization <- spec$parameterization
  fit$group_var <- spec$group_var %||% fit$group_var %||% ""
  fit$group_labels <- spec$group_labels %||% fit$group_labels %||% character()
  class(fit) <- c("magmaan_fit", "list")
  if (any(fit$partable$op == ":=")) {
    # Estimates of definitions do not depend on inference. Reuse the C++
    # evaluator with zero covariance and retain only its values, never its SEs.
    defined <- compute_defined(spec, fit, matrix(0, length(fit$theta), length(fit$theta)))
    rows <- fit$partable$op == ":="
    fit$partable$est[rows] <- defined$est[match(fit$partable$lhs[rows], defined$lhs)]
  }
  .warn_fit_admissibility(fit)
  message <- fit$diagnostics$numerical_scaling_message
  if (is.character(message) && length(message) == 1L && nzchar(message))
    warning("magmaan: ", message, call. = FALSE)
  fit
}

# A fit's route: the exported fitter that produced it and that call's
# arguments other than the model and the data. Refit-based methods
# (case_rerun(), the likelihood-ratio refits) read it, so a PSD or penalized
# fit is refitted with its own constraint or penalty, never as plain ML.
.route_args <- function(env = parent.frame(), fun = sys.function(sys.parent()),
                        supplied = NULL) {
  keep <- setdiff(names(formals(fun)), c("model", "data", "..."))
  if (!is.null(supplied)) keep <- intersect(keep, supplied)
  mget(keep, envir = env)
}

# Finish a frontier fit as a first-class magmaan_fit carrying its route.
# `model` is the spec the fitter used (or syntax, turned into a spec here);
# `extract` names the element of the fitter's return value that is the fit,
# for fitters that return more than one attempt.
# `warn = FALSE` skips the admissibility warning, for attempts whose
# inadmissibility the caller already handles.
.finish_frontier_fit <- function(fit, model, estimator, fitter, args,
                                 missing = "listwise", extract = NULL, warn = TRUE) {
  spec <- if (is.character(model) && length(model) == 1L) model_spec(model) else model
  if (inherits(spec, "magmaan_model_spec")) {
    fit <- if (warn) {
      finalize_magmaan_fit(fit, spec, estimator, missing, "none", "none")
    } else {
      suppressWarnings(finalize_magmaan_fit(fit, spec, estimator, missing, "none", "none"))
    }
  } else {
    fit$options <- list(estimator = estimator, missing = missing,
                        se = "none", test = "none")
    class(fit) <- c("magmaan_fit", "list")
  }
  fit$options$route <- list(fitter = fitter, args = args, extract = extract)
  fit
}

# A function(model, data) that refits the way `fit` was fitted, from its
# route; NULL when the fit has no route (fits from the lower-level fitters keep
# their callers' estimator-based refit). The model must have the anchor's
# parameters; .refit_args() serves refits that change them.
.route_refit_fun <- function(fit) {
  r <- fit$options$route
  if (is.null(r)) return(NULL)
  f <- get(r$fitter, envir = asNamespace("magmaanlab"))
  args <- if (identical(r$fitter, "fit_model")) .refit_args(fit, model_changed = FALSE) else r$args
  function(model, data) {
    out <- do.call(f, c(list(model, data), args))
    if (is.null(r$extract)) out else out[[r$extract]]
  }
}

print.magmaan_fit <- function(x, ...) {
  cat("magmaan fit (estimate only)\n")
  cat("  estimator: ", x$estimator %||% "unknown", "\n", sep = "")
  convergence <- if (isTRUE(x$converged)) "TRUE" else if (identical(x$converged, FALSE)) {
    "FALSE"
  } else if (!is.null(x$verdict$status)) x$verdict$status else "unchecked"
  cat("  converged: ", convergence, "\n", sep = "")
  admissibility <- x$diagnostics$admissibility
  if (is.list(admissibility) && isTRUE(admissibility$checked)) {
    cat("  covariance-admissible: ",
        if (isTRUE(admissibility$admissible)) "TRUE" else "FALSE",
        "\n", sep = "")
  }
  cat("  free parameters: ", x$npar %||% length(x$theta), "\n", sep = "")
  cat("  observations: ", x$ntotal %||% sum(x$nobs), "\n", sep = "")
  cat("  groups: ", x$ngroups %||% length(x$nobs), "\n", sep = "")
  if (length(x$group_labels)) {
    cat("  group labels: ", paste(x$group_labels, collapse = ", "), "\n", sep = "")
  }
  if (length(x$ordered)) {
    cat("  ordered: ", paste(x$ordered, collapse = ", "), "\n", sep = "")
  }
  cat("  post-fit quantities: use magmaan_core primitives explicitly\n")
  invisible(x)
}

compute_defined <- function(model, fit, vcov) {
  compute_defined_impl(model_syntax_arg(model), fit, vcov)
}

infer_vcov_fit <- function(info, fit) {
  infer_vcov(info, fit)
}

infer_z_test_fit <- function(fit, se) {
  infer_z_test(fit, se)
}

infer_wald_test_fit <- function(fit, R, vcov, q = NULL) {
  infer_wald_test(fit, R, vcov, q)
}

# lavaan's `test = "browne.residual.nt.model"`, correct for mean structures.
# `implied` is accepted and ignored; see the C++ export for why.
infer_rls_chi2_fit <- function(fit, implied) {
  infer_rls_chi2(fit, implied)
}

# The unprojected normal-theory moment quadratic, mean block included when the
# model has one. NOT a lavaan test statistic: it omits the model-space
# projection that makes the RLS helper above chi-square(df).
infer_nt_moment_quadratic_fit <- function(fit, implied) {
  infer_nt_moment_quadratic(fit, implied)
}

infer_build_u_factor_fit <- function(fit, bread, moments = "structured") {
  infer_build_u_factor(fit, bread = bread, moments = moments)
}

infer_robust_se_fit <- function(fit, gamma_hat, bread = "observed",
                                moments = "auto", cov = "empirical") {
  infer_robust_se(fit, gamma_hat, bread = bread, moments = moments, cov = cov)
}

infer_robust_se_raw_fit <- function(fit, X, bread = "observed",
                                    moments = "auto", cov = "empirical") {
  infer_robust_se_raw(fit, X, bread = bread, moments = moments, cov = cov)
}

fit_uls_snlls <- function(model, data, optimizer = "nlopt-lbfgs", control = NULL,
                          bounds = NULL) {
  b <- bounds_arg(bounds, model, data, "fit_uls_snlls")
  fit_uls_snlls_impl(partable_arg(model), sample_stats_arg(data),
                     optimizer = optimizer, control = control,
                     bounds = b)
}

fit_gls_snlls <- function(model, data, optimizer = "nlopt-lbfgs", control = NULL,
                          bounds = NULL) {
  b <- bounds_arg(bounds, model, data, "fit_gls_snlls")
  fit_gls_snlls_impl(partable_arg(model), sample_stats_arg(data),
                     optimizer = optimizer, control = control,
                     bounds = b)
}

fit_wls_snlls <- function(model, data, W, optimizer = "nlopt-lbfgs", control = NULL,
                          bounds = NULL) {
  b <- bounds_arg(bounds, model, data, "fit_wls_snlls")
  fit_wls_snlls_impl(partable_arg(model), sample_stats_arg(data), W = W,
                     optimizer = optimizer, control = control,
                     bounds = b)
}

# Phase 4 retired the `fit_*_ceres` family — callers now pass
# `optimizer = "ceres"` to the unified `fit_uls`/`fit_gls`/`fit_wls` and
# `fit_*_snlls` entries above, with the Ceres-specific control knobs going
# through `control = list(...)`. The C++ `Backend::Ceres` /
# `Backend::CeresBfgs` enum values still exist; the explosion of R-side
# wrappers does not.

partable_arg <- function(model) {
  if (inherits(model, "magmaan_fcsem_model_spec")) {
    stop("ordinary SEM fit helpers do not accept native FC-SEM model specs; ",
         "use fit_ml_fcsem() or magmaan_fcsem()")
  }
  if (inherits(model, "magmaan_model_spec")) {
    if (is_native_fcsem_partable(model$partable)) {
      stop("ordinary SEM fit helpers do not accept native FC-SEM partables; ",
           "use fit_ml_fcsem() or magmaan_fcsem()")
    }
    return(model$partable)
  }
  if (is_native_fcsem_partable(model)) {
    stop("ordinary SEM fit helpers do not accept native FC-SEM partables; ",
         "use fit_ml_fcsem() or magmaan_fcsem()")
  }
  model
}

sample_stats_arg <- function(data, allow_fcsem = FALSE) {
  if (inherits(data, "magmaan_fcsem_data") && !isTRUE(allow_fcsem)) {
    stop("ordinary SEM fit helpers do not accept native FC-SEM data; ",
         "use fit_ml_fcsem() or magmaan_fcsem()")
  }
  if (inherits(data, "magmaan_data")) {
    return(list(S = data$S, mean = data$mean, nobs = data$nobs))
  }
  data
}

complete_raw_data <- function(data) {
  if (!inherits(data, "magmaan_data") || is.null(data$X)) return(NULL)
  nobs <- vapply(data$X, nrow, integer(1))
  out <- list(
    X = data$X,
    ov_names = data$ov_names,
    group_var = data$group_var %||% "",
    group_labels = data$group_labels %||% character(),
    nobs = nobs
  )
  class(out) <- c("magmaan_complete_data", "list")
  out
}

attach_complete_raw_data <- function(fit, data) {
  fit <- .retain_deletion(fit, data)
  raw <- complete_raw_data(data)
  if (!is.null(raw)) fit$raw_data <- raw
  fit
}

fiml_data_arg <- function(data) {
  if (inherits(data, "magmaan_fiml_data")) {
    return(list(X = data$X, mask = data$mask))
  }
  data
}

model_syntax_arg <- function(model) {
  if (inherits(model, "magmaan_model_spec")) {
    if (!is.null(model$syntax)) return(model$syntax)
    stop("compute_defined(): model spec does not carry source syntax")
  }
  if (is.character(model) && length(model) == 1L) return(model)
  stop("compute_defined(): `model` must be a syntax string or magmaan_model_spec")
}

require_none_arg <- function(value, arg, what) {
  if (is.null(value)) value <- "none"
  value <- tolower(as.character(value))
  if (length(value) != 1L || is.na(value) || !identical(value, "none")) {
    stop("fit_model(): `", arg, "` is estimate-only and currently accepts only \"none\"; ",
         what, " remain explicit post-fit calls")
  }
  invisible(NULL)
}

`%||%` <- function(x, y) {
  if (is.null(x)) y else x
}

is_native_fcsem_partable <- function(x) {
  is.data.frame(x) && isTRUE(attr(x, "magmaan.fcsem", exact = TRUE))
}
