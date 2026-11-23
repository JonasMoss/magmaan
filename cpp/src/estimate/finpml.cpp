#include "magmaan/estimate/frontier/finpml.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <utility>

#include <Eigen/Cholesky>
#include <Eigen/SparseCholesky>

namespace magmaan::estimate::finpml {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;

std::size_t size(Index i) { return static_cast<std::size_t>(i); }
using SparseMatrix = Eigen::SparseMatrix<double>;
using Factor = Eigen::SimplicialLLT<SparseMatrix, Eigen::Lower,
                                    Eigen::NaturalOrdering<int>>;

std::unexpected<FitError> fail(FitError::Kind kind, const char* detail) {
  return std::unexpected(FitError{kind, std::string("FINPML: ") + detail});
}

struct BasisRow {
  Index first = 0;
  Eigen::Vector4d value;
};

// Cox-de Boor recursion with the first two derivatives obtained by
// differentiating its affine factors on the current knot interval.
BasisRow basis_row(const VectorXd& knots, double u, int derivative = 0) {
  const Index last = knots.size() - 5;
  const Index span = std::min(last, static_cast<Index>(
      std::upper_bound(knots.data() + 3, knots.data() + last + 1, u) -
      knots.data() - 1));
  Eigen::Matrix<double, 4, 3> values = Eigen::Matrix<double, 4, 3>::Zero();
  values(3, 0) = 1.0;
  const Index first = span - 3;
  for (Index degree = 1; degree <= 3; ++degree) {
    for (Index j = 3 - degree; j <= 3; ++j) {
      const Index i = first + j;
      const double left = knots(i + degree) - knots(i);
      const double right = knots(i + degree + 1) - knots(i + 1);
      Eigen::RowVector3d next = Eigen::RowVector3d::Zero();
      if (left > 0.0) {
        next = (u - knots(i)) / left * values.row(j);
        next(1) += values(j, 0) / left;
        next(2) += 2.0 * values(j, 1) / left;
      }
      if (right > 0.0 && j < 3) {
        next += (knots(i + degree + 1) - u) / right * values.row(j + 1);
        next(1) -= values(j + 1, 0) / right;
        next(2) -= 2.0 * values(j + 1, 1) / right;
      }
      values.row(j) = next;
    }
  }
  return {first, values.col(derivative)};
}

struct PrecisionEntry {
  Index row;
  Index col;

  double weight() const { return row == col ? 1.0 : 2.0; }
};

struct Problem {
  Options options;
  Index p = 0;
  Index d = 0;
  Index K = 0;
  std::vector<Index> columns;
  VectorXd center;
  VectorXd scale;
  VectorXd u;
  MatrixXd v;
  std::vector<Index> complete;
  std::vector<bool> observed;
  std::vector<PrecisionEntry> entries;
  VectorXd knots;
  std::vector<BasisRow> basis;
  MatrixXd floor;
  MatrixXd null_natural;
  VectorXd initial;
  // Each column is a coefficient. Row k stores its lower diagonal k.
  MatrixXd penalty;
};

void add_band(MatrixXd& band, const BasisRow& row, const MatrixXd& block,
              Index d, Index offset) {
  for (Index j = 0; j < 4; ++j) {
    for (Index i = j; i < 4; ++i) {
      const double scalar = row.value(i) * row.value(j);
      const Index base = (row.first + j) * d + offset;
      for (Index col = 0; col < block.cols(); ++col) {
        const Index first = i == j ? col : 0;
        band.col(base + col).segment((i - j) * d + first - col,
                                      block.rows() - first) +=
            scalar * block.col(col).tail(block.rows() - first);
      }
    }
  }
}

fit_expected<Problem> prepare(const data::RawData& raw, Index u_col,
                              const std::vector<Index>& v_cols,
                              const Options& options) {
  if (raw.X.size() != 1 || raw.group_labels.size() > 1 ||
      std::ranges::any_of(raw.ordinal_level_labels, [](const auto& levels) {
        return !levels.empty();
      })) {
    return fail(FitError::Kind::Unsupported, "requires one continuous group");
  }
  const MatrixXd& X = raw.X.front();
  const Index n = X.rows();
  const Index p = static_cast<Index>(v_cols.size());
  if (n < 2 || p == 0 || X.cols() != p + 1) {
    return fail(FitError::Kind::Unsupported, "u and v must partition the data");
  }
  Problem out;
  out.options = options;
  out.p = p;
  out.columns = {u_col};
  out.columns.insert(out.columns.end(), v_cols.begin(), v_cols.end());
  auto sorted = out.columns;
  std::ranges::sort(sorted);
  for (Index col = 0; col < X.cols(); ++col) {
    if (sorted[size(col)] != col) {
      return fail(FitError::Kind::Unsupported, "u and v must partition the data");
    }
  }
  if (!raw.mask.empty() && (raw.mask.size() != 1 ||
      raw.mask.front().rows() != n || raw.mask.front().cols() != X.cols())) {
    return fail(FitError::Kind::Unsupported, "invalid missingness mask");
  }
  if (options.interior_knots < 0 || !(options.eps >= 0 && options.eps < 1) ||
      !(options.mu > 0) || !std::isfinite(options.mu)) {
    return fail(FitError::Kind::Unsupported, "invalid knot or barrier options");
  }
  out.observed.resize(size(n));
  out.u = X.col(u_col);
  out.v = MatrixXd::Zero(n, p);
  for (Index i = 0; i < n; ++i) {
    const auto observed = [&](Index col) {
      return raw.mask.empty() ? !std::isnan(X(i, col)) :
                                raw.mask.front()(i, col) != 0;
    };
    if (!observed(u_col) || !std::isfinite(X(i, u_col))) {
      return fail(FitError::Kind::Unsupported, "u must always be observed");
    }
    out.observed[size(i)] = observed(v_cols.front());
    for (Index j = 0; j < p; ++j) {
      if (observed(v_cols[size(j)]) != out.observed[size(i)]) {
        return fail(FitError::Kind::Unsupported, "v must be block-missing");
      }
      if (out.observed[size(i)]) out.v(i, j) = X(i, v_cols[size(j)]);
    }
    if (out.observed[size(i)]) out.complete.push_back(i);
  }
  const Index nc = static_cast<Index>(out.complete.size());
  if (nc < p + 2 || !out.v.allFinite()) {
    return fail(FitError::Kind::NonPositiveDefiniteSample,
                "need at least p + 2 finite complete observations");
  }
  out.center.resize(p + 1);
  out.scale.resize(p + 1);
  out.center(0) = out.u.mean();
  out.u.array() -= out.center(0);
  out.scale(0) = std::sqrt(out.u.squaredNorm() / static_cast<double>(n - 1));
  MatrixXd observed_v(nc, p);
  for (Index i = 0; i < nc; ++i) observed_v.row(i) = out.v.row(out.complete[size(i)]);
  out.center.tail(p) = observed_v.colwise().mean().transpose();
  observed_v.rowwise() -= out.center.tail(p).transpose();
  out.scale.tail(p) = (observed_v.colwise().squaredNorm() / static_cast<double>(nc - 1))
      .array().sqrt().transpose();
  if (!out.scale.allFinite() || (out.scale.array() <= 0).any()) {
    return fail(FitError::Kind::NonPositiveDefiniteSample,
                "cannot standardize constant or nonfinite data");
  }
  out.u /= out.scale(0);
  observed_v.array().rowwise() /= out.scale.tail(p).transpose().array();
  VectorXd observed_u(nc);
  for (Index i = 0; i < nc; ++i) {
    out.v.row(out.complete[size(i)]) = observed_v.row(i);
    observed_u(i) = out.u(out.complete[size(i)]);
  }
  const double u_mean = observed_u.mean();
  observed_u.array() -= u_mean;
  if (!(observed_u.squaredNorm() > 0.0)) {
    return fail(FitError::Kind::NonPositiveDefiniteSample,
                "u is constant on the complete rows");
  }
  const VectorXd slope = observed_v.transpose() * observed_u /
                         observed_u.squaredNorm();
  const VectorXd intercept = observed_v.colwise().mean().transpose() -
                             u_mean * slope;
  const MatrixXd residual = observed_v - observed_u * slope.transpose();
  const MatrixXd centered = residual.rowwise() - residual.colwise().mean();
  Eigen::LLT<MatrixXd> llt(centered.transpose() * centered / static_cast<double>(nc));
  if (llt.info() != Eigen::Success) {
    return fail(FitError::Kind::NonPositiveDefiniteSample,
                "complete-row regression residual covariance is singular");
  }
  const MatrixXd precision = llt.solve(MatrixXd::Identity(p, p));
  out.floor = options.eps * precision;

  std::vector<double> all(out.u.data(), out.u.data() + n);
  std::ranges::sort(all);
  std::vector<double> interior;
  if (options.knots == Knots::CompleteDistinct) {
    for (Index i : out.complete) interior.push_back(out.u(i));
    std::ranges::sort(interior);
  } else {
    for (int i = 0; i < options.interior_knots; ++i) {
      const double rank = static_cast<double>(n - 1) * (i + 1.0) / (options.interior_knots + 1.0);
      const Index lo = static_cast<Index>(rank);
      interior.push_back(std::lerp(all[size(lo)], all[size(lo + 1)], rank - static_cast<double>(lo)));
    }
  }
  interior.erase(std::unique(interior.begin(), interior.end()), interior.end());
  auto interior_knots = std::ranges::remove_if(interior, [&](double knot) {
    return knot <= all.front() || knot >= all.back();
  });
  interior.erase(interior_knots.begin(), interior_knots.end());
  out.K = static_cast<Index>(interior.size()) + 4;
  out.knots.resize(out.K + 4);
  out.knots.head(4).setConstant(all.front());
  out.knots.tail(4).setConstant(all.back());
  std::copy(interior.begin(), interior.end(), out.knots.data() + 4);
  for (Index j = 0; j < p; ++j) {
    for (Index i = j; i < p; ++i) out.entries.push_back({i, j});
  }
  out.d = p + static_cast<Index>(out.entries.size());
  out.null_natural = MatrixXd::Zero(out.d, 2);
  out.null_natural.col(0).head(p) = precision * intercept;
  out.null_natural.col(1).head(p) = precision * slope;
  out.initial.resize(out.K * out.d);
  for (Index k = 0; k < static_cast<Index>(out.entries.size()); ++k) {
    const auto [i, j] = out.entries[size(k)];
    out.null_natural(p + k, 0) = precision(i, j);
  }
  for (Index k = 0; k < out.K; ++k) {
    const double greville = out.knots.segment(k + 1, 3).mean();
    out.initial.segment(k * out.d, out.d) =
        out.null_natural.col(0) + greville * out.null_natural.col(1);
  }
  out.basis.reserve(size(n));
  for (double value : out.u) out.basis.push_back(basis_row(out.knots, value));

  out.penalty = MatrixXd::Zero(4 * out.d, out.K * out.d);
  constexpr std::array weights{5.0 / 9, 8.0 / 9, 5.0 / 9};
  const double node = std::sqrt(3.0 / 5);
  const std::array nodes{-node, 0.0, node};
  const MatrixXd unit = MatrixXd::Identity(p, p);
  MatrixXd frobenius = MatrixXd::Zero(out.d - p, out.d - p);
  for (Index j = 0; j < out.d - p; ++j) frobenius(j, j) = out.entries[size(j)].weight();
  for (Index k = 3; k < out.K; ++k) {
    const double a = out.knots(k);
    const double b = out.knots(k + 1);
    for (std::size_t l = 0; l < 3; ++l) {
      const double midpoint = std::midpoint(a, b) + (b - a) / 2 * nodes[l];
      const double weight = weights[l] * (b - a) / 2;
      add_band(out.penalty, basis_row(out.knots, midpoint, 2), weight * unit,
               out.d, 0);
      add_band(out.penalty, basis_row(out.knots, midpoint, 1),
               weight * frobenius, out.d, p);
    }
  }
  return out;
}

struct Conditional {
  VectorXd mean;
  MatrixXd covariance;
  MatrixXd precision;
  double logdet;
};

double logdet(const Eigen::LLT<MatrixXd>& llt) {
  return 2 * llt.matrixLLT().diagonal().array().log().sum();
}

VectorXd natural(const Problem& p, const BasisRow& row, const VectorXd& theta) {
  const Eigen::Map<const MatrixXd> coefficients(
      theta.data() + row.first * p.d, p.d, 4);
  return coefficients * row.value;
}

Conditional conditional(const Problem& p, const VectorXd& eta,
                        MatrixXd precision, const Eigen::LLT<MatrixXd>& llt) {
  MatrixXd S = llt.solve(MatrixXd::Identity(p.p, p.p));
  VectorXd m = S * eta.head(p.p);
  return {std::move(m), std::move(S), std::move(precision), logdet(llt)};
}

VectorXd residual_score(const Problem& p, const Conditional& cond, Index i) {
  VectorXd out(p.d);
  out.head(p.p) = p.v.row(i).transpose() - cond.mean;
  for (Index k = 0; k < p.d - p.p; ++k) {
    const auto& [r, c] = p.entries[size(k)];
    out(p.p + k) = -0.5 * p.entries[size(k)].weight() *
        (p.v(i, r) * p.v(i, c) - cond.mean(r) * cond.mean(c) -
         cond.covariance(r, c));
  }
  return out;
}

MatrixXd sufficient_covariance(const Problem& p, const Conditional& cond) {
  const auto& S = cond.covariance;
  const auto& m = cond.mean;
  MatrixXd C(p.d, p.d);
  C.topLeftCorner(p.p, p.p) = S;
  for (Index k = 0; k < p.d - p.p; ++k) {
    const auto [i, j] = p.entries[size(k)];
    const double factor = -0.5 * p.entries[size(k)].weight();
    C.col(p.p + k).head(p.p) = factor * (m(j) * S.col(i) + m(i) * S.col(j));
    C.row(p.p + k).head(p.p) = C.col(p.p + k).head(p.p).transpose();
    for (Index l = 0; l <= k; ++l) {
      const auto [a, b] = p.entries[size(l)];
      const double cov = S(i, a) * S(j, b) + S(i, b) * S(j, a)
          + m(i) * (m(a) * S(j, b) + m(b) * S(j, a))
          + m(j) * (m(a) * S(i, b) + m(b) * S(i, a));
      C(p.p + k, p.p + l) = C(p.p + l, p.p + k) =
          factor * (-0.5 * p.entries[size(l)].weight()) * cov;
    }
  }
  return C;
}

MatrixXd precision_matrix(const Problem& p, const VectorXd& eta) {
  MatrixXd precision(p.p, p.p);
  for (Index k = 0; k < p.d - p.p; ++k) {
    const auto [i, j] = p.entries[size(k)];
    precision(i, j) = precision(j, i) = eta(p.p + k);
  }
  return precision;
}

VectorXd band_product(const MatrixXd& band, const VectorXd& vector) {
  VectorXd out = band.row(0).transpose().cwiseProduct(vector);
  for (Index k = 1; k < band.rows(); ++k) {
    const Index len = band.cols() - k;
    if (len <= 0) break;
    out.tail(len).array() += band.row(k).head(len).transpose().array() *
                             vector.head(len).array();
    out.head(len).array() += band.row(k).head(len).transpose().array() *
                             vector.tail(len).array();
  }
  return out;
}

struct Evaluation {
  double objective = std::numeric_limits<double>::infinity();
  double loglik = 0.0;
  double barrier = 0.0;
  double J = 0.0;
  VectorXd gradient;
  VectorXd roughness_gradient;
  MatrixXd hessian;
};

Evaluation evaluate(const Problem& p, const VectorXd& theta, double lambda,
                    bool derivatives) {
  Evaluation out;
  // The closed-form coefficients span the exact penalty null space.
  const VectorXd displacement = theta - p.initial;
  out.roughness_gradient = band_product(p.penalty, displacement);
  out.J = displacement.dot(out.roughness_gradient);
  if (derivatives) {
    out.gradient = lambda * out.roughness_gradient;
    out.hessian = lambda * p.penalty;
  }
  const Index q = p.d - p.p;
  const MatrixXd identity = MatrixXd::Identity(p.p, p.p);
  for (Index i = 0; i < p.u.size(); ++i) {
    const auto& row = p.basis[size(i)];
    const VectorXd eta = natural(p, row, theta);
    MatrixXd L = precision_matrix(p, eta);
    Eigen::LLT<MatrixXd> llt_floor(L - p.floor);
    if (llt_floor.info() != Eigen::Success) return out;
    out.barrier += logdet(llt_floor);
    VectorXd score = VectorXd::Zero(p.d);
    if (derivatives) {
      const MatrixXd Q = llt_floor.solve(identity);
      MatrixXd curvature(q, q);
      for (Index k = 0; k < q; ++k) {
        const auto [a, b] = p.entries[size(k)];
        const double weight = p.options.mu * p.entries[size(k)].weight();
        score(p.p + k) = weight * Q(a, b);
        for (Index l = 0; l <= k; ++l) {
          const auto [c, d] = p.entries[size(l)];
          curvature(k, l) = curvature(l, k) = 0.5 * weight *
              p.entries[size(l)].weight() * (Q(a, c) * Q(b, d) + Q(a, d) * Q(b, c));
        }
      }
      add_band(out.hessian, row, curvature, p.d, p.p);
    }
    if (p.observed[size(i)]) {
      Eigen::LLT<MatrixXd> llt(L);
      if (llt.info() != Eigen::Success) return out;
      const auto cond = conditional(p, eta, std::move(L), llt);
      const VectorXd r = p.v.row(i).transpose() - cond.mean;
      out.loglik += 0.5 * (cond.logdet - r.dot(cond.precision * r)
          - static_cast<double>(p.p) * std::log(2.0 * std::numbers::pi));
      if (derivatives) {
        add_band(out.hessian, row, sufficient_covariance(p, cond), p.d, 0);
        score += residual_score(p, cond, i);
      }
    }
    if (derivatives) {
      Eigen::Map<MatrixXd> local(out.gradient.data() + row.first * p.d, p.d, 4);
      local.noalias() -= score * row.value.transpose();
    }
  }
  const double value = -out.loglik - p.options.mu * out.barrier +
                       0.5 * lambda * out.J;
  if (std::isfinite(value)) out.objective = value;
  return out;
}

SparseMatrix sparse_band(const MatrixXd& band) {
  SparseMatrix out(band.cols(), band.cols());
  out.reserve(Eigen::VectorXi::Constant(band.cols(), static_cast<int>(band.rows())));
  for (Index j = 0; j < band.cols(); ++j) {
    const Index end = std::min(band.rows(), band.cols() - j);
    for (Index k = 0; k < end; ++k) out.insert(j + k, j) = band(k, j);
  }
  out.makeCompressed();
  return out;
}

struct Solution {
  VectorXd theta;
  Evaluation eval;
  double lambda;
  int iterations;
};

fit_expected<Solution> penalized(const Problem& p, double lambda,
                                 VectorXd theta) {
  Factor factor;
  for (int iter = 0; iter <= 100; ++iter) {
    auto cur = evaluate(p, theta, lambda, true);
    if (!std::isfinite(cur.objective) || !cur.gradient.allFinite()) {
      return fail(FitError::Kind::NonFiniteObjective, "nonfinite Newton iterate");
    }
    const auto hessian = sparse_band(cur.hessian);
    if (iter == 0) factor.analyzePattern(hessian);
    factor.factorize(hessian);
    if (factor.info() != Eigen::Success) {
      return fail(FitError::Kind::NumericIssue, "penalized Hessian is singular");
    }
    const VectorXd step = factor.solve(-cur.gradient);
    if (step.lpNorm<Eigen::Infinity>() <=
        4e-13 * std::max(1.0, theta.lpNorm<Eigen::Infinity>())) {
      return Solution{std::move(theta), std::move(cur), lambda, iter};
    }
    const double slope = cur.gradient.dot(step);
    bool moved = false;
    for (double alpha = 1.0; alpha >= 1e-12; alpha *= 0.5) {
      VectorXd trial = theta + alpha * step;
      const auto next = evaluate(p, trial, lambda, false);
      // At rounding precision use the Newton decrement as the tie-break.
      const double rounding = 8 * std::numeric_limits<double>::epsilon() *
                              std::max(1.0, std::abs(cur.objective));
      if (next.objective <= cur.objective + 1e-4 * alpha * slope + rounding) {
        theta = std::move(trial);
        moved = true;
        break;
      }
    }
    if (!moved) return fail(FitError::Kind::LineSearchFailed, "Newton line search");
  }
  return fail(FitError::Kind::OptimizerNonConvergence, "penalized Newton limit");
}

PathPoint point(const Problem& p, const Solution& solution) {
  return {solution.lambda, solution.eval.J, solution.eval.loglik,
          Eigen::Map<const MatrixXd>(solution.theta.data(), p.d, p.K).transpose()};
}

FinpmlStage1 result(const Problem& p, const Solution& s, double C) {
  return {point(p, s), C, s.iterations, s.eval.barrier, p.floor, p.options};
}

Solution null_fit(const Problem& p) {
  auto eval = evaluate(p, p.initial, 0, false);
  return {p.initial, std::move(eval), std::numeric_limits<double>::infinity(), 0};
}

fit_expected<Solution> refine(const Problem& p, double target,
                              const Solution& left, const Solution& right) {
  Solution lo = left;
  Solution hi = right;
  Solution current = std::abs(lo.eval.J - target) < std::abs(hi.eval.J - target)
      ? lo : hi;
  for (int iter = 0; iter < 100; ++iter) {
    if (std::abs(current.eval.J - target) <= 2e-12 * target) return current;
    if (current.eval.J > target) lo = current;
    else hi = current;

    const double a = std::log(lo.lambda);
    const double b = std::log(hi.lambda);
    const double width = b - a;
    const Factor factor(sparse_band(current.eval.hessian));
    const auto& rough = current.eval.roughness_gradient;
    const double slope = -2 * current.lambda * rough.dot(factor.solve(rough));
    double x = std::log(current.lambda) + (target - current.eval.J) / slope;
    if (!std::isfinite(x) || x <= a || x >= b) {
      x = a + width * (lo.eval.J - target) / (lo.eval.J - hi.eval.J);
      if (x < a + 0.1 * width || x > b - 0.1 * width) x = std::midpoint(a, b);
    }
    auto solved = penalized(p, std::exp(x), current.theta);
    if (!solved) return std::unexpected(solved.error());
    current = std::move(*solved);
  }
  return fail(FitError::Kind::OptimizerNonConvergence, "fixed-radius refinement limit");
}

fit_expected<void> radius_path(const Problem& p, const std::vector<double>& radii,
                               bool keep_trace, Result& out) {
  std::vector<double> positive;
  for (double c : radii) {
    if (!std::isfinite(c) || c < 0 || !std::isfinite(c * c) ||
        (c > 0 && c * c == 0)) {
      return fail(FitError::Kind::Unsupported, "radius must have a finite square");
    }
    if (c > 0) positive.push_back(c);
  }
  const auto baseline = null_fit(p);
  if (positive.empty()) {
    for (double c : radii) out.fits.push_back(result(p, baseline, c));
    return {};
  }
  const auto [min_radius, max_radius] = std::ranges::minmax(positive);
  const double lower_target = min_radius * min_radius;
  const double upper_target = max_radius * max_radius;
  auto initial = penalized(p, 1.0, baseline.theta);
  if (!initial) return std::unexpected(initial.error());
  while (initial->eval.J > lower_target && initial->lambda < 1e14) {
    initial = penalized(p, initial->lambda * 8, initial->theta);
    if (!initial) return std::unexpected(initial.error());
  }
  if (initial->eval.J > lower_target) {
    return fail(FitError::Kind::OptimizerNonConvergence, "cannot bracket positive radius");
  }
  std::vector<Solution> grid;
  grid.push_back(std::move(*initial));
  while (grid.back().eval.J < upper_target && grid.back().lambda > 0) {
    const auto& prev = grid.back();
    const double next = prev.lambda < 1e-10 ? 0 : prev.lambda / 4;
    auto solved = penalized(p, next, prev.theta);
    if (!solved) return std::unexpected(solved.error());
    grid.push_back(std::move(*solved));
  }
  if (keep_trace) {
    for (const auto& node : grid) out.trace.push_back(point(p, node));
  }
  for (double c : radii) {
    if (c == 0) {
      out.fits.push_back(result(p, baseline, c));
      continue;
    }
    const double target = c * c;
    const auto bound = std::ranges::lower_bound(
        grid, target, {}, [](const Solution& node) { return node.eval.J; });
    if (bound == grid.begin() || bound == grid.end() || bound->eval.J == target) {
      out.fits.push_back(result(p, bound == grid.end() ? grid.back() : *bound, c));
      continue;
    }
    if (bound->lambda == 0) {
      // Zero is a genuine endpoint, but refinement works in log coordinates.
      auto nearby = penalized(p, 1e-16, bound->theta);
      if (!nearby) return std::unexpected(nearby.error());
      if (nearby->eval.J <= target) {
        out.fits.push_back(result(p, *bound, c));
        continue;
      }
      auto solved = refine(p, target, *nearby, *(bound - 1));
      if (!solved) return std::unexpected(solved.error());
      out.fits.push_back(result(p, *solved, c));
      continue;
    }
    auto solved = refine(p, target, *bound, *(bound - 1));
    if (!solved) return std::unexpected(solved.error());
    out.fits.push_back(result(p, *solved, c));
  }
  return {};
}

}  // namespace

fit_expected<Result> fit(const data::RawData& raw, Index u,
                         const std::vector<Index>& v, const Radius& radius,
                         const Options& options) {
  auto p = prepare(raw, u, v, options);
  if (!p) return std::unexpected(p.error());
  Result out;
  out.knots = p->knots;
  if (const auto* lambda = std::get_if<Lambda>(&radius)) {
    if (!std::isfinite(lambda->value) || lambda->value < 0) {
      return fail(FitError::Kind::Unsupported, "lambda must be finite and nonnegative");
    }
    auto solved = penalized(*p, lambda->value, p->initial);
    if (!solved) return std::unexpected(solved.error());
    out.fits.push_back(result(*p, *solved, std::sqrt(solved->eval.J)));
  } else if (const auto* fixed = std::get_if<FixedC>(&radius)) {
    if (auto ok = radius_path(*p, {fixed->value}, false, out); !ok) {
      return std::unexpected(ok.error());
    }
  } else {
    const auto& radii = std::get<Path>(radius).values;
    if (radii.empty()) return fail(FitError::Kind::Unsupported, "empty radius path");
    if (auto ok = radius_path(*p, radii, true, out); !ok) {
      return std::unexpected(ok.error());
    }
  }
  return out;
}

}  // namespace magmaan::estimate::finpml
