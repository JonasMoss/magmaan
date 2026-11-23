# FINPML first stage for two-stage estimation

Status: accepted plan, frontier only (2026-11-23). Not part of ordinary
`magmaan()` policy; adoption there needs recorded evidence. Board: TASK-178.

## Purpose

A first stage for two-stage structural equation modeling under missing at
random that keeps maximum likelihood but drops FIML's normal model.
Block-MAR setting: a scalar `U` is always observed and a block `V` of `p`
continuous variables is observed together or not at all. The conditional law
of `V` given `U` is normal in `v` with natural parameters that vary smoothly
in `u`,

    eta(u, v) = b(u)' v - v' Lambda(u) v / 2,

fitted by maximum likelihood on the complete rows subject to the roughness
bound `J = sum_k int b_k''^2 + int ||Lambda'||_F^2 <= C^2` and a precision
floor `Lambda(u) >= eps Lambda_0`. The null space of `J` (b affine, Lambda
constant) is FIML's model, so `C = 0` reproduces saturated FIML exactly. The
`U` marginal is the empirical distribution. Stage 2 fits the structural model
to the moments of the fitted law by normal-theory ML, with Gamma the covariance
of the first-stage influence rows. Statistical background, theory and
simulations live in the author's separate FINPML paper; nothing in magmaan
depends on it.

## Scope of v1

Single group, continuous data, scalar always-observed `U`, block-missing `V`.
Any other pattern is refused with a typed `Error`. Choosing `C` is the
caller's job (a radius, a multiplier, or a radius path).

## Components

### A. Stage-1 core (`estimate::finpml`, frontier)

Plain data in, plain data out, free functions; no virtual dispatch and no
template strategy objects.

1. **Basis and penalty.** Cubic B-splines on standardized `U` (all rows), with
   `k` interior knots at equally spaced quantiles of `U` (default `k = 6`,
   `K = k + 4`). Exact Gram matrices `Omega_2 = int B'' B''^T` and
   `Omega_1 = int B' B'^T` by three-node Gauss-Legendre per knot interval.
   Off-diagonal `Lambda` blocks use weight 2 (Frobenius). `V` is standardized
   by its complete-row mean and sd. Knot placement is an option so that
   "knots at every distinct complete-row `U`" (the exact finite-dimensional
   NPMLE) is a setting, not a new code path.
2. **Gaussian-variant model.** Coefficient layout `b` (p functions) then
   `Lambda` entries in vech order, `d = p + p(p+1)/2` functions, `dK`
   parameters. Per unit: natural parameters, `(m, S)`, the sufficient
   statistic `T(v) = (v, -vech(v v^T)/2` with off-diagonals doubled), and
   `E[T | u]`, `Cov[T | u]` in closed form (Isserlis). Log-likelihood,
   gradient and Hessian. Each unit touches four basis functions, so the
   Hessian is block-banded; assemble it in `O(n d^2 16)`, not `O(n d^2 K^2)`.
3. **Floor.** Log-barrier `mu sum_i log det(Lambda(U_i) - eps Lambda_0)` over
   all rows, `Lambda_0` the constant precision of the `C = 0` fit, defaults
   `eps = 0.1`, `mu = 0.01`. An exact active-set floor is a later variant.
4. **Solvers.**
   - `C = 0`: closed form (complete-row least squares and ML residual
     covariance). Must equal saturated EM.
   - Fixed `lambda`: penalized Newton with feasibility-preserving step
     halving, non-finite objective treated as minus infinity.
   - Fixed `C`: safeguarded secant/Newton on `log lambda` for
     `J(lambda) = C^2`, using `dJ/dlambda = -2 theta' Omega H_lambda^{-1}
     Omega theta`.
   - Path: decreasing `lambda` grid with warm starts, returning the trace
     `(lambda, J, loglik, theta)`; each requested `C` is then refined by the
     fixed-`C` solver.
   - One entry point takes `radius = FixedC{C} | Lambda{lambda} | Path{Cs}`
     and returns one fit per radius plus the path trace.
5. **Moments and influence.** Per-unit raw moments at every row (including
   missing ones), averaged; analytic Jacobian `D` of the averaged raw moments
   in `theta`; influence rows
   `psi_i = h_i - hbar + n D A^{-1} s_i`, `A = H + H_barrier + lambda Omega`
   (complete rows only carry the score term), mapped to central moments by
   the delta method, in magmaan's `[mean; vech(cov)]` order. In natural
   parameters the observed and expected Hessians coincide, so this is the
   exact empirical Jacobian required by `project/scope.md` for two-stage
   first stages. Optional matrix HC2: each complete unit's score residual
   `R_i` is replaced by `C_i^{1/2} (I - G_i)^{-1/2} C_i^{-1/2} R_i`,
   `G_i = C_i^{1/2} M_i C_i^{1/2}`, `M_i[x, y] = b_i' A^{-1}_{xy} b_i`,
   `C_i = Cov(T | U_i)`, eigenvalues of `G_i` capped at 0.9. A scalar
   `(1 - h_i)^{-1/2}` is wrong here: `tr G_i` ranges over `[0, d]`.
   Result: `FinpmlStage1 { mean, cov, n, influence (n x q), lambda, J, C,
   loglik, iterations, floor and barrier diagnostics, options }`.

### B. Stage 2 for any producer

1. Introduce a small `Stage1Moments` view (mean, cov, `n`, and influence rows
   or Gamma) and adapt ML2S Stage-2 inference to consume it. EM's
   `SaturatedMoments` and `FinpmlStage1` both adapt to the view. Gate: ML2S
   output bit-identical before and after, lavaan `robust.two.stage` parity
   unchanged.
2. On the view: SEs (expected bread), the two-stage score statistic
   `T_RLS = n [ tr((S - Sigma)Sigma^{-1})^2 / 2 + (mu_hat - mu)' Sigma^{-1}
   (mu_hat - mu) ]` with the `U Gamma` spectrum and SB, pEBA_k and the full
   mixture, and the nested `T_RLS` difference with the eigenvalues of
   `(U_0 - U_1) Gamma`. Reuse what ML2S already computes; add only what is
   missing.

### C. Validation

1. `C = 0` against saturated EM on block-MAR data: moments to about `1e-8`,
   influence rows against `saturated_em_moment_influence` (same estimator).
2. `C > 0` against frozen fixtures generated by the author's R reference
   implementation with identical knots and options: moments, Gamma (plain and
   HC2) and p-values to about `1e-6`. Fixtures are checked in with a
   derivation note; C++ tests need no R.
3. Fixed-`C` solver and path refinement give the same `theta` at the same
   `C`.
4. ML2S unchanged after B.1.

### D. R surface (magmaanlab only)

`finpml_stage1(data, u =, v =, C = | lambda = | path =, hc2 =, knots =,
eps =, mu =)` returning the Stage-1 object, and
`fit_model(..., estimator = "ML2S", stage1 = <finpml stage 1>)` reusing the
ML2S inference surface. Ordinary `magmaan()` is untouched.

## Targets

Rough, to be measured: `p = 3`, `n = 2000`, a three-radius path plus Gamma in
under 0.1 s (the R reference takes about 3 s); `p = 8`, `n = 300` in under
1 s.

## Execution

One card, TASK-178, implemented by a single lane (gpt-6.2-sol, medium
reasoning) in the order A.1-A.4, A.5, B, D, with validation C throughout.
Reference fixtures from the author's R implementation are copied to
`cpp/tests/fixtures/finpml/`; comparisons use each fixture's exact
multiplier, because the reference's fixed-radius step only interpolates.
