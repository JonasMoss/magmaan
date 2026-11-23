test_that("FINPML validates the continuous block pattern", {
  d <- data.frame(u = 1:10, a = sin(1:10), b = cos(1:10))
  stage1 <- finpml_stage1(d, "u", c("a", "b"), C = 0)
  expect_s3_class(stage1, "magmaan_finpml_stage1")
  expect_identical(stage1$n, 10L)
  expect_true(all(is.finite(stage1$gamma)))
  path <- finpml_stage1(d, 1L, c(2L, 3L), path = c(0, 1),
                        knots = "complete_distinct")
  expect_length(path$fits, 2)
  expect_equal(path$fits[[2]]$J, 1, tolerance = 1e-10)
  expect_gt(length(path$trace), 1)
  expect_error(finpml_stage1(d, "u", c("a", "b"), C = 0, lambda = 1),
               "exactly one")
  bad <- d
  bad$u[1] <- NA
  expect_error(finpml_stage1(bad, 1L, 2:3, C = 0), "Unsupported.*always be observed")
  bad <- d
  bad$a[1] <- NA
  expect_error(finpml_stage1(bad, 1L, 2:3, C = 0), "Unsupported.*block-missing")
  bad <- d
  bad$a <- ordered(bad$a)
  expect_error(finpml_stage1(bad, 1L, 2:3, C = 0), "Unsupported.*continuous")
  grouped <- structure(list(X = list(as.matrix(d), as.matrix(d))),
                       class = "magmaan_fiml_data")
  expect_error(finpml_stage1(grouped, 1L, 2:3, C = 0), "Unsupported.*one continuous group")
})

test_that("lab FINPML reproduces the Stage-1 and Stage-2 fixtures", {
  skip_if_not_installed("jsonlite")
  dir <- Sys.getenv("MAGMAAN_FINPML_FIXTURE_DIR", unset =
    test_path("..", "..", "..", "cpp", "tests", "fixtures", "finpml"))
  skip_if_not(dir.exists(dir), "repository FINPML fixtures are outside the source tarball")
  compare <- function(actual, expected, tol) {
    expect_lt(sqrt(sum((actual - expected)^2) / sum(expected^2)), tol)
  }
  for (name in c("normal_n400", "skewed_n500")) {
    fixture <- jsonlite::fromJSON(file.path(dir, paste0(name, ".json")),
                                  simplifyDataFrame = FALSE, simplifyMatrix = FALSE)
    d <- as.data.frame(do.call(rbind, fixture$X))
    names(d) <- paste0("x", 1:4)
    d[!unlist(fixture$observed), 2:4] <- NA_real_
    spec <- function(syntax) model_spec(syntax, model_type = "growth",
      auto_fix_first = FALSE)
    h1 <- spec(fixture$growth_model)
    h0 <- spec(paste(fixture$growth_model, fixture$nested_restriction, sep = "\n"))
    optimizer <- list(ftol = 1e-14, gtol = 1e-10)
    for (ref in fixture$fits[3:6]) {
      stages <- finpml_stage1(d[c(4, 1, 3, 2)], "x1", c("x2", "x3", "x4"),
                              lambda = ref$lambda, hc2 = ref$hc2)
      compare(as.vector(stages$theta), unlist(ref$theta), 1e-7)
      compare(stages$knots, unlist(fixture$knots_standardized_u), 1e-12)
      alt <- fit_model(h1, d, estimator = "ML2S", stage1 = stages, control = optimizer)
      nul <- fit_model(h0, d, estimator = "ML2S", stage1 = stages, control = optimizer)
      expect_true(alt$converged)
      expect_true(nul$converged)
      compare(alt$stage1$mean, unlist(ref$mean), 1e-7)
      compare(alt$stage1$cov, do.call(rbind, ref$cov), 1e-7)
      compare(alt$stage1$gamma, do.call(rbind, ref$Gamma), 1e-5)
      compare(alt$ml2s$chisq, ref$T_rls, 1e-5)
      compare(sort(alt$ml2s$eigvals, decreasing = TRUE), unlist(ref$ugamma_eigenvalues), 1e-5)
      for (field in c("p_sb", "p_peba4", "p_full")) {
        compare(alt$ml2s[[field]], ref[[field]], 1e-5)
      }
      global <- fmg_tests(alt, tests = c("SB", "pEBA4", "All"))
      compare(global$p_value, c(ref$p_sb, ref$p_peba4, ref$p_full), 1e-5)
      nested <- robust_nested_lrt(alt, nul)
      compare(nested$T_diff, ref$Td_nested, 1e-5)
      compare(nested$eigenvalues, ref$lambda_nested, 1e-5)
      compare(nested$p_mixture, ref$p_nested, 1e-5)
      compare(fmg_nested(alt, nul, tests = "All")$p_value, ref$p_nested, 1e-5)
      expect_identical(nestedTest(alt, nul), nested)
      pt <- alt$partable
      by_name <- list(v = pt$est[pt$lhs == "x1" & pt$op == "~~" & pt$rhs == "x1"])
      for (key in c("i~~i", "s~~s", "i~~s")) {
        lr <- strsplit(key, "~~", fixed = TRUE)[[1]]
        by_name[[key]] <- pt$est[pt$lhs == lr[1] & pt$op == "~~" & pt$rhs == lr[2]]
      }
      for (lv in c("i", "s")) by_name[[paste0(lv, "~1")]] <- pt$est[pt$lhs == lv & pt$op == "~1"]
      expect_length(unlist(by_name), 6)
      compare(unlist(by_name), unlist(ref$stage2_coef[names(by_name)]), 1e-5)
    }
    bad <- d
    bad$x1[1] <- bad$x1[1] + 1
    expect_error(fit_model(h1, bad, estimator = "ML2S", stage1 = stages),
                 "same observations and variables")
  }
})
