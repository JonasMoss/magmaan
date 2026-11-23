#include "magmaan/estimate/stage1_moments.hpp"

#include "magmaan/estimate/fiml.hpp"
#include "magmaan/estimate/frontier/finpml.hpp"

namespace magmaan::estimate {

Stage1Moments stage1_moments(const fiml::SaturatedMoments& sm) {
  return {sm.mean, sm.cov, sm.n_obs, &sm.acov, nullptr};
}

Stage1Moments stage1_moments(const finpml::FinpmlStage1& fit) {
  return {{&fit.mean, 1}, {&fit.cov, 1}, {&fit.n, 1}, nullptr, &fit.gamma};
}

data::SampleStats Stage1Moments::sample_stats() const {
  data::SampleStats out;
  out.S.assign(cov.begin(), cov.end());
  out.mean.assign(mean.begin(), mean.end());
  out.n_obs.assign(n.begin(), n.end());
  return out;
}

post_expected<Eigen::MatrixXd>
Stage1Moments::gamma_for_ml2s(bool se_weighted) const {
  const auto fail = [](std::string detail) {
    return std::unexpected(PostError{
        PostError::Kind::NumericIssue, "two_stage_em_ml_inference: " + detail});
  };
  if (mean.size() != cov.size() || n.size() != cov.size()) {
    return fail("Stage-1 moment block count mismatch");
  }
  double N = 0.0;
  Eigen::Index Q = 0;
  for (std::size_t b = 0; b < cov.size(); ++b) {
    const Eigen::Index p = cov[b].rows();
    if (cov[b].cols() != p || mean[b].size() != p) {
      return fail("malformed Stage-1 moments in block " + std::to_string(b));
    }
    if (n[b] <= 0) return fail("non-positive block sample size");
    Q += p + p * (p + 1) / 2;
    N += static_cast<double>(n[b]);
  }
  if (!(N > 0.0)) return fail("total sample size must be positive");

  const auto* source = acov ? acov : gamma;
  if (!source || source->rows() != Q || source->cols() != Q) {
    return fail("Stage-1 ACOV or Gamma shape mismatch");
  }
  Eigen::MatrixXd out = Eigen::MatrixXd::Zero(Q, Q);
  Eigen::Index off = 0;
  for (std::size_t b = 0; b < cov.size(); ++b) {
    const Eigen::Index p = cov[b].rows();
    const Eigen::Index q = p + p * (p + 1) / 2;
    const double nb = static_cast<double>(n[b]);
    const double scale = acov ? (se_weighted ? nb * nb / N : nb)
                              : (se_weighted ? nb / N : 1.0);
    out.block(off, off, q, q) = scale * source->block(off, off, q, q);
    off += q;
  }
  return Eigen::MatrixXd(0.5 * (out + out.transpose()).eval());
}

}  // namespace magmaan::estimate
