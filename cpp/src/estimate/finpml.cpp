#include "magmaan/estimate/frontier/finpml.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <utility>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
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

template <class Derived>
void add_band(MatrixXd& band, const BasisRow& row,
              const Eigen::MatrixBase<Derived>& block,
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

template <int P>
using Precision = Eigen::Matrix<double, P, P>;

template <int P>
using Mean = Eigen::Matrix<double, P, 1>;

template <int P>
constexpr int natural_dim = P == Eigen::Dynamic ? Eigen::Dynamic : P + P * (P + 1) / 2;

template <int P>
using Natural = Eigen::Matrix<double, natural_dim<P>, 1>;

template <int P>
struct Conditional {
  Mean<P> mean;
  Precision<P> covariance;
};

template <class Matrix>
double logdet(const Eigen::LLT<Matrix>& llt) {
  return 2 * llt.matrixLLT().diagonal().array().log().sum();
}

VectorXd natural(const Problem& p, const BasisRow& row, const VectorXd& theta) {
  const Eigen::Map<const MatrixXd> coefficients(
      theta.data() + row.first * p.d, p.d, 4);
  return coefficients * row.value;
}

template <int P, class Eta>
Conditional<P> conditional(const Problem& p, const Eigen::MatrixBase<Eta>& eta,
                            const Eigen::LLT<Precision<P>>& llt) {
  return {llt.solve(eta.head(p.p)),
          llt.solve(Precision<P>::Identity(p.p, p.p))};
}

template <int P>
Natural<P> residual_score(const Problem& p, const Conditional<P>& cond, Index i) {
  Natural<P> out(p.d);
  out.head(p.p) = p.v.row(i).transpose() - cond.mean;
  for (Index k = 0; k < p.d - p.p; ++k) {
    const auto& [r, c] = p.entries[size(k)];
    out(p.p + k) = -0.5 * p.entries[size(k)].weight() *
        (p.v(i, r) * p.v(i, c) - cond.mean(r) * cond.mean(c) -
         cond.covariance(r, c));
  }
  return out;
}

template <int P>
Eigen::Matrix<double, natural_dim<P>, natural_dim<P>>
sufficient_covariance(const Problem& p, const Conditional<P>& cond) {
  const auto& S = cond.covariance;
  const auto& m = cond.mean;
  Eigen::Matrix<double, natural_dim<P>, natural_dim<P>> C(p.d, p.d);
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

template <int P, class Eta>
Precision<P> precision_matrix(const Problem& p, const Eigen::MatrixBase<Eta>& eta) {
  Precision<P> precision(p.p, p.p);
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

template <int P>
Evaluation evaluate_impl(const Problem& p, const VectorXd& theta, double lambda,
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
  constexpr int q_fixed = P == Eigen::Dynamic ? Eigen::Dynamic : natural_dim<P> - P;
  const Precision<P> identity = Precision<P>::Identity(p.p, p.p);
  const Precision<P> floor = p.floor;
  for (Index i = 0; i < p.u.size(); ++i) {
    const auto& row = p.basis[size(i)];
    const Eigen::Map<const Eigen::Matrix<double, natural_dim<P>, 4>> coefficients(
        theta.data() + row.first * p.d, p.d, 4);
    const Natural<P> eta = coefficients * row.value;
    Precision<P> L = precision_matrix<P>(p, eta);
    Eigen::LLT<Precision<P>> llt_floor(L - floor);
    if (llt_floor.info() != Eigen::Success) return out;
    out.barrier += logdet(llt_floor);
    Natural<P> score = Natural<P>::Zero(p.d);
    if (derivatives) {
      const Precision<P> Q = llt_floor.solve(identity);
      Eigen::Matrix<double, q_fixed, q_fixed> curvature(q, q);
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
      const Eigen::LLT<Precision<P>> llt(L);
      if (llt.info() != Eigen::Success) return out;
      const Mean<P> m = llt.solve(eta.head(p.p));
      const Mean<P> r = p.v.row(i).transpose() - m;
      out.loglik += 0.5 * (logdet(llt) - r.dot(L * r)
          - static_cast<double>(p.p) * std::log(2.0 * std::numbers::pi));
      if (derivatives) {
        const Conditional<P> cond{m, llt.solve(identity)};
        add_band(out.hessian, row, sufficient_covariance(p, cond), p.d, 0);
        score += residual_score(p, cond, i);
      }
    }
    if (derivatives) {
      Eigen::Map<Eigen::Matrix<double, natural_dim<P>, 4>> local(out.gradient.data() + row.first * p.d, p.d, 4);
      local.noalias() -= score * row.value.transpose();
    }
  }
  const double value = -out.loglik - p.options.mu * out.barrier +
                       0.5 * lambda * out.J;
  if (std::isfinite(value)) out.objective = value;
  return out;
}

Evaluation evaluate(const Problem& p, const VectorXd& theta, double lambda,
                    bool derivatives) {
  // Stack-allocate the natural parameters and curvature on the three-variable
  // path. Both branches use the same likelihood and band assembly.
  return p.p == 3 ? evaluate_impl<3>(p, theta, lambda, derivatives)
                  : evaluate_impl<Eigen::Dynamic>(p, theta, lambda, derivatives);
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
  auto cur = evaluate(p, theta, lambda, true);
  for (int iter = 0; iter <= 100; ++iter) {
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
      auto next = evaluate(p, trial, lambda, alpha == 1.0);
      // At rounding precision use the Newton decrement as the tie-break.
      const double rounding = 8 * std::numeric_limits<double>::epsilon() *
                              std::max(1.0, std::abs(cur.objective));
      if (next.objective <= cur.objective + 1e-4 * alpha * slope + rounding) {
        theta = std::move(trial);
        cur = alpha == 1.0 ? std::move(next) : evaluate(p, theta, lambda, true);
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

// Takahashi recursion for the entries of A^-1 selected by the Cholesky
// band. Each case needs only the 4-by-4 coefficient blocks in its own span.
MatrixXd selected_inverse(const Factor& factor, Index bandwidth) {
  const SparseMatrix& L = factor.matrixL().nestedExpression();
  MatrixXd inverse = MatrixXd::Zero(bandwidth, L.cols());
  for (Index i = L.cols() - 1; i >= 0; --i) {
    const double diagonal = L.coeff(i, i);
    const Index end = std::min(i + bandwidth, L.cols());
    for (Index j = end - 1; j >= i; --j) {
      double value = j == i ? 1 / diagonal : 0;
      for (SparseMatrix::InnerIterator it(L, i); it; ++it) {
        const Index k = it.row();
        if (k <= i) continue;
        value -= it.value() * inverse(std::abs(j - k), std::min(j, k));
      }
      inverse(j - i, i) = value / diagonal;
    }
  }
  return inverse;
}

MatrixXd local_inverse(const Problem& p, const BasisRow& row,
                       const MatrixXd& inverse) {
  MatrixXd out = MatrixXd::Zero(p.d, p.d);
  for (Index j = 0; j < 4; ++j) {
    for (Index i = 0; i < 4; ++i) {
      const double weight = row.value(i) * row.value(j);
      for (Index y = 0; y < p.d; ++y) {
        for (Index x = 0; x < p.d; ++x) {
          const Index a = (row.first + i) * p.d + x;
          const Index b = (row.first + j) * p.d + y;
          out(x, y) += weight * inverse(std::abs(a - b), std::min(a, b));
        }
      }
    }
  }
  return out;
}

fit_expected<VectorXd> adjust_hc2(const MatrixXd& C, const MatrixXd& M,
                                 const VectorXd& score) {
  // A Cholesky square root differs from the symmetric square root by an
  // orthogonal factor, under which the spectral transform is equivariant.
  const Eigen::LLT<MatrixXd> root(C);
  if (root.info() != Eigen::Success) {
    return fail(FitError::Kind::NumericIssue, "HC2 sufficient covariance is singular");
  }
  const MatrixXd L = root.matrixL();
  const Eigen::SelfAdjointEigenSolver<MatrixXd> eig(L.transpose() * M * L);
  if (eig.info() != Eigen::Success) {
    return fail(FitError::Kind::NumericIssue, "HC2 leverage eigensolve failed");
  }
  const VectorXd multiplier =
      (1.0 - eig.eigenvalues().array().min(0.9)).rsqrt();
  return VectorXd(L * (eig.eigenvectors() * (multiplier.array() *
      (eig.eigenvectors().transpose() * root.matrixL().solve(score)).array()).matrix()));
}

struct MomentEntry {
  Index row;
  Index col;
  Index precision;
};

fit_expected<FinpmlStage1> result(const Problem& p, const Solution& s, double C) {
  FinpmlStage1 out;
  static_cast<PathPoint&>(out) = point(p, s);
  out.C = C;
  out.iterations = s.iterations;
  out.barrier_logdet = s.eval.barrier;
  out.floor = p.floor;
  out.options = p.options;
  out.n = p.u.size();
  const bool zero = std::isinf(s.lambda);
  const Index r = p.p + 1;
  const Index q = r + r * (r + 1) / 2;
  const Index params = zero ? p.d + p.p : s.theta.size();

  // Translate raw-column-order moment rows into internal U/ordered-V positions.
  std::vector<Index> internal(size(r));
  for (Index j = 0; j < r; ++j) internal[size(p.columns[size(j)])] = j;
  std::vector<MomentEntry> entries;
  for (Index j = 0; j < r; ++j) {
    for (Index i = j; i < r; ++i) {
      const auto a = internal[size(i)];
      const auto b = internal[size(j)];
      Index precision = -1;
      if (a > 0 && b > 0) {
        const Index row = std::max(a, b) - 1;
        const Index col = std::min(a, b) - 1;
        precision = col * p.p - col * (col + 1) / 2 + row;
      }
      entries.push_back({a, b, precision});
    }
  }

  MatrixXd jacobian = MatrixXd::Zero(q, params);
  MatrixXd null_hessian = MatrixXd::Zero(params, zero ? params : 0);
  MatrixXd raw(out.n, q);
  MatrixXd scores = MatrixXd::Zero(out.n, p.d);
  std::vector<MatrixXd> case_cov;
  if (p.options.hc2) case_cov.resize(size(out.n));
  const MatrixXd I = MatrixXd::Identity(p.d, p.d);
  for (Index i = 0; i < out.n; ++i) {
    const auto& row = p.basis[size(i)];
    const VectorXd eta = zero
        ? VectorXd(p.null_natural.col(0) + p.u(i) * p.null_natural.col(1))
        : natural(p, row, s.theta);
    MatrixXd L = precision_matrix<Eigen::Dynamic>(p, eta);
    const Eigen::LLT<MatrixXd> llt(L);
    if (llt.info() != Eigen::Success) {
      return fail(FitError::Kind::NonPositiveDefiniteSigma, "invalid fitted precision");
    }
    const auto cond = conditional(p, eta, llt);
    const MatrixXd covariance = sufficient_covariance(p, cond);
    VectorXd mean(r);
    mean(0) = p.u(i);
    mean.tail(p.p) = cond.mean;
    MatrixXd d = MatrixXd::Zero(q, p.d);
    for (Index j = 0; j < r; ++j) {
      const Index a = internal[size(j)];
      raw(i, j) = mean(a);
      if (a > 0) d.row(j) = covariance.row(a - 1);
    }
    for (Index j = 0; j < q - r; ++j) {
      const auto [a, b, k] = entries[size(j)];
      raw(i, r + j) = mean(a) * mean(b);
      if (k >= 0) {
        raw(i, r + j) += cond.covariance(a - 1, b - 1);
        d.row(r + j) = (-2.0 / p.entries[size(k)].weight()) * covariance.row(p.p + k);
      } else if (a != b) {
        d.row(r + j) = p.u(i) * covariance.row(std::max(a, b) - 1);
      }
    }
    if (zero) {
      jacobian.leftCols(p.d) += d;
      jacobian.rightCols(p.p) += p.u(i) * d.leftCols(p.p);
      if (p.observed[size(i)]) {
        MatrixXd Z(p.d, params);
        Z.leftCols(p.d) = I;
        Z.rightCols(p.p) = p.u(i) * I.leftCols(p.p);
        null_hessian.noalias() += Z.transpose() * covariance * Z;
      }
    } else {
      for (Index j = 0; j < 4; ++j) {
        jacobian.middleCols((row.first + j) * p.d, p.d) += row.value(j) * d;
      }
    }
    if (p.observed[size(i)]) {
      scores.row(i) = residual_score(p, cond, i).transpose();
      if (p.options.hc2) case_cov[size(i)] = covariance;
    }
  }
  const VectorXd mean = raw.colwise().mean();
  out.influence = raw.rowwise() - mean.transpose();

  MatrixXd transport;
  MatrixXd inverse;
  if (zero) {
    const Eigen::LLT<MatrixXd> factor(null_hessian);
    if (factor.info() != Eigen::Success) {
      return fail(FitError::Kind::NumericIssue, "null moment Hessian is singular");
    }
    transport = factor.solve(jacobian.transpose()).transpose();
    if (p.options.hc2) inverse = factor.solve(MatrixXd::Identity(params, params));
  } else {
    const Factor factor(sparse_band(s.eval.hessian));
    if (factor.info() != Eigen::Success) {
      return fail(FitError::Kind::NumericIssue, "moment Hessian is singular");
    }
    transport = factor.solve(jacobian.transpose()).transpose();
    if (p.options.hc2) inverse = selected_inverse(factor, s.eval.hessian.rows());
  }

  for (Index i : p.complete) {
    VectorXd score = scores.row(i);
    const auto& row = p.basis[size(i)];
    if (p.options.hc2) {
      MatrixXd M;
      if (zero) {
        MatrixXd Z(p.d, params);
        Z.leftCols(p.d) = I;
        Z.rightCols(p.p) = p.u(i) * I.leftCols(p.p);
        M = Z * inverse * Z.transpose();
      } else {
        M = local_inverse(p, row, inverse);
      }
      auto adjusted = adjust_hc2(case_cov[size(i)], M, score);
      if (!adjusted) return std::unexpected(adjusted.error());
      score = std::move(*adjusted);
    }
    if (zero) {
      out.influence.row(i).noalias() +=
          (transport.leftCols(p.d) * score + p.u(i) *
           transport.rightCols(p.p) * score.head(p.p)).transpose();
    } else {
      for (Index k = 0; k < 4; ++k) {
        out.influence.row(i).noalias() += row.value(k) *
            score.transpose() * transport.middleCols((row.first + k) * p.d, p.d).transpose();
      }
    }
  }

  out.mean.resize(r);
  out.cov.resize(r, r);
  Index k = 0;
  for (Index j = 0; j < r; ++j) {
    const Index b = internal[size(j)];
    out.mean(j) = p.center(b) + p.scale(b) * mean(j);
    for (Index i = j; i < r; ++i, ++k) {
      const Index a = internal[size(i)];
      const double units = p.scale(a) * p.scale(b);
      out.cov(i, j) = out.cov(j, i) = units * (mean(r + k) - mean(i) * mean(j));
      out.influence.col(r + k) -=
          mean(i) * out.influence.col(j) + mean(j) * out.influence.col(i);
      out.influence.col(r + k) *= units;
    }
  }
  for (Index j = 0; j < r; ++j) out.influence.col(j) *= p.scale(internal[size(j)]);
  const MatrixXd centered = out.influence.rowwise() - out.influence.colwise().mean();
  out.gamma = centered.transpose() * centered / static_cast<double>(out.n);
  if (!out.gamma.allFinite() || !out.cov.allFinite() || !out.mean.allFinite()) {
    return fail(FitError::Kind::NumericIssue, "nonfinite moments or influence");
  }
  return out;
}

fit_expected<void> append_result(const Problem& p, const Solution& solution,
                                 double c, Result& out) {
  auto fit = result(p, solution, c);
  if (!fit) return std::unexpected(fit.error());
  out.fits.push_back(std::move(*fit));
  return {};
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
    // Keep a margin below the 1e-10 roughness accuracy contract without
    // chasing changes smaller than the accuracy of the inner Newton solve.
    if (std::abs(current.eval.J - target) <= 2e-11 * target) return current;
    if (current.eval.J > target) lo = current;
    else hi = current;

    const double a = std::log(lo.lambda);
    const double b = std::log(hi.lambda);
    const double width = b - a;
    const Factor factor(sparse_band(current.eval.hessian));
    const auto& rough = current.eval.roughness_gradient;
    const double slope = -2 * current.lambda * rough.dot(factor.solve(rough));
    const double log_lambda = std::log(current.lambda);
    double x = log_lambda + (target - current.eval.J) / slope;
    if (!std::isfinite(x) || x <= a || x >= b) {
      x = a + width * (lo.eval.J - target) / (lo.eval.J - hi.eval.J);
      if (x < a + 0.1 * width || x > b - 0.1 * width) x = std::midpoint(a, b);
    }
    const double lambda = std::exp(x);
    if (lambda <= lo.lambda || lambda >= hi.lambda) break;
    auto solved = penalized(p, lambda, current.theta);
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
    for (double c : radii) {
      if (auto added = append_result(p, baseline, c, out); !added) return added;
    }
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
      if (auto added = append_result(p, baseline, c, out); !added) return added;
      continue;
    }
    const double target = c * c;
    const auto bound = std::ranges::lower_bound(
        grid, target, {}, [](const Solution& node) { return node.eval.J; });
    if (bound == grid.begin() || bound == grid.end() || bound->eval.J == target) {
      if (auto added = append_result(p, bound == grid.end() ? grid.back() : *bound, c, out);
          !added) return added;
      continue;
    }
    if (bound->lambda == 0) {
      // Zero is a genuine endpoint, but refinement works in log coordinates.
      auto nearby = penalized(p, 1e-16, bound->theta);
      if (!nearby) return std::unexpected(nearby.error());
      if (nearby->eval.J <= target) {
        if (auto added = append_result(p, *bound, c, out); !added) return added;
        continue;
      }
      auto solved = refine(p, target, *nearby, *(bound - 1));
      if (!solved) return std::unexpected(solved.error());
      if (auto added = append_result(p, *solved, c, out); !added) return added;
      continue;
    }
    auto solved = refine(p, target, *bound, *(bound - 1));
    if (!solved) return std::unexpected(solved.error());
    if (auto added = append_result(p, *solved, c, out); !added) return added;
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
    if (auto added = append_result(*p, *solved, std::sqrt(solved->eval.J), out);
        !added) return std::unexpected(added.error());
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
