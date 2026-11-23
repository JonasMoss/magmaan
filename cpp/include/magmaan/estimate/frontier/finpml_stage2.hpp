#pragma once

#include <limits>

#include "magmaan/estimate/fiml.hpp"
#include "magmaan/estimate/stage1_moments.hpp"

namespace magmaan::estimate::finpml {

struct Stage2Inference {
  // chisq is the reweighted normal-theory moment quadratic T_RLS.
  fiml::TwoStageEMMLInference ml2s;
  double p_sb = std::numeric_limits<double>::quiet_NaN();
  double p_peba4 = std::numeric_limits<double>::quiet_NaN();
  double p_full = std::numeric_limits<double>::quiet_NaN();
};

struct NestedStage2Inference {
  double statistic;
  int df;
  Eigen::VectorXd eigvals;
  double p_full;
};

// Expected bread and the model-implied normal-theory weight. Supply the
// Stage-2 normal-theory ML estimate fitted to the supplied Stage-1 moments.
post_expected<Stage2Inference>
stage2_inference(spec::LatentStructure pt, const model::MatrixRep& rep,
                 const Estimates& est, const Stage1Moments& stage1);

// Satorra-Bentler (2001) difference of residual-weight projectors, retaining
// the largest df0 - df1 eigenvalues. H0 and H1 must be nested ML fits to the
// same Stage-1 moments, with H0 the restricted model.
post_expected<NestedStage2Inference>
nested_stage2_inference(spec::LatentStructure pt0, const model::MatrixRep& rep0,
                        const Estimates& est0, spec::LatentStructure pt1,
                        const model::MatrixRep& rep1, const Estimates& est1,
                        const Stage1Moments& stage1);

}  // namespace magmaan::estimate::finpml
