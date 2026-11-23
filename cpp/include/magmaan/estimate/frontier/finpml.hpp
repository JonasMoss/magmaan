#pragma once

#include <cstdint>
#include <variant>
#include <vector>

#include <Eigen/Core>

#include "magmaan/data/raw_data.hpp"
#include "magmaan/expected.hpp"

namespace magmaan::estimate::finpml {

struct FixedC { double value; };
struct Lambda { double value; };
struct Path { std::vector<double> values; };
using Radius = std::variant<FixedC, Lambda, Path>;

enum class Knots : std::uint8_t { Quantiles, CompleteDistinct };

struct Options {
  bool hc2 = false;
  Knots knots = Knots::Quantiles;
  int interior_knots = 6;
  double eps = 0.1;
  double mu = 0.01;
};

struct PathPoint {
  double lambda = 0.0;
  double J = 0.0;
  double loglik = 0.0;
  // Rows are basis coefficients. Columns are b followed by vech(precision).
  Eigen::MatrixXd theta;
};

struct FinpmlStage1 : PathPoint {
  double C = 0.0;
  int iterations = 0;
  double barrier_logdet = 0.0;
  Eigen::MatrixXd floor;
  Options options;
  Eigen::VectorXd mean;
  Eigen::MatrixXd cov;
  std::int64_t n = 0;
  // Casewise rows on the sqrt(n) scale, in [mean; vech(cov)] order.
  Eigen::MatrixXd influence;
  // Centered N-divisor covariance of the influence rows.
  Eigen::MatrixXd gamma;
};

struct Result {
  std::vector<FinpmlStage1> fits;
  std::vector<PathPoint> trace;
  Eigen::VectorXd knots;
};

// Zero-based indices. u and v must partition the data columns. Coefficients
// and knots use standardized coordinates. Output moments use raw column order.
fit_expected<Result> fit(const data::RawData& raw, Eigen::Index u,
                         const std::vector<Eigen::Index>& v,
                         const Radius& radius, const Options& options = {});

}  // namespace magmaan::estimate::finpml
