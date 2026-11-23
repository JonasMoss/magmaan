#pragma once

#include <cstdint>
#include <span>

#include <Eigen/Core>

#include "magmaan/data/sample_stats.hpp"
#include "magmaan/expected.hpp"

namespace magmaan::estimate {

namespace fiml { struct SaturatedMoments; }
namespace finpml { struct FinpmlStage1; }

// Borrowed Stage-1 moments in block-stacked [mean; vech(cov)] order.
// EM carries estimator covariance (1/n units). FINPML carries Gamma directly.
struct Stage1Moments {
  std::span<const Eigen::VectorXd> mean;
  std::span<const Eigen::MatrixXd> cov;
  std::span<const std::int64_t> n;
  const Eigen::MatrixXd* acov = nullptr;
  const Eigen::MatrixXd* gamma = nullptr;

  data::SampleStats sample_stats() const;
  post_expected<Eigen::MatrixXd> gamma_for_ml2s(bool se_weighted) const;
};

Stage1Moments stage1_moments(const fiml::SaturatedMoments& sm);
Stage1Moments stage1_moments(const finpml::FinpmlStage1& fit);

}  // namespace magmaan::estimate
