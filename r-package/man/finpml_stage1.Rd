\name{finpml_stage1}
\alias{finpml_stage1}
\title{Fit a frontier FINPML first stage}
\description{Estimates the joint mean and covariance of continuous observations
with one fully observed variable and one block of variables observed together.
It models the conditional distribution of the block as Gaussian with smooth
natural parameters and uses the empirical marginal for the fully observed variable.}
\usage{
finpml_stage1(data, u, v, C = NULL, lambda = NULL, path = NULL,
             hc2 = FALSE, knots = 6L, eps = 0.1, mu = 0.01)
}
\arguments{
\item{data}{Numeric data frame, matrix, or one-group FIML data object. Missing
entries are permitted in the block \code{v}.}
\item{u}{Name or one-based position of the fully observed variable.}
\item{v}{Names or one-based positions of the block, comprising the remaining columns.}
\item{C}{Nonnegative roughness radius. At zero the estimate is the closed-form
saturated Gaussian estimate for this missingness pattern.}
\item{lambda}{Nonnegative multiplier of half the integrated squared roughness.}
\item{path}{Nonempty vector of roughness radii. Supply exactly one of
\code{C}, \code{lambda}, and \code{path}.}
\item{hc2}{Apply the matrix HC2 adjustment to the conditional score residuals.}
\item{knots}{Number of interior type-7 quantile knots, or
\code{"complete_distinct"} to place interior knots at distinct complete-row values of \code{u}.}
\item{eps}{Precision floor as a fraction in \code{[0, 1)} of the
constant conditional precision at radius zero.}
\item{mu}{Positive log-barrier weight.}
}
\value{A frontier \code{magmaan_finpml_stage1} list containing \code{mean},
\code{cov}, \code{n}, \code{influence}, \code{gamma}, the spline coefficients
and knots, the fitted radius and multiplier, and solver diagnostics.
The influence rows are in \code{[mean; vech(cov)]} order with the covariance
packed by columns of its lower triangle. \code{gamma} is their centered
covariance with divisor \code{n}. With \code{path}, the result has
\code{fits} in caller order, the warm-start \code{trace}, and \code{knots}.}
\details{Pass a single Stage-1 result to \code{fit_model(model, data,
estimator = "ML2S", stage1 = stage1)} for normal-theory ML of the Stage-2
mean and covariance model. Use the same observations in both stages.
The fit's \code{ml2s} component contains expected-bread sandwich standard
errors, the RLS statistic and eigenvalues, and the SB, pEBA4 and full-mixture
p-values. \code{fmg_tests()} uses the RLS statistic. For two nested Stage-2
fits using the same Stage 1, call \code{robust_nested_lrt()} or
\code{nestedTest()} with their method defaults. The difference test uses
the largest \code{df_diff} eigenvalues of the difference of the two residual
projectors times the Stage-1 Gamma.}
\seealso{\code{\link{fit_model}}, \code{\link{fmg_tests}}, \code{\link{robust_nested_lrt}}}
