#include "fiml_internal.hpp"

#include "magmaan/estimate/frontier/finpml_stage2.hpp"
#include "magmaan/robust/frontier/fmg.hpp"
#include "magmaan/robust/restriction.hpp"

namespace magmaan::estimate::fiml {
namespace internal {

// Non-NT Stage-2 weighted two-stage inference. The DWLS / ADF / DLS weight is
// not the normal-theory weight that build_u_factor bakes in, so the robust
// sandwich runs through the explicit-weight moment-quadratic path. `est` must
// minimize ½ rᵀ W r for the SAME weight (the caller fits Stage 2 with
// `two_stage_stage2_weight_blocks(sm, kind, dls)`); the meat is the per-block
// Γ_FIML in the n-scaled test-statistic convention.
post_expected<TwoStageEMMLInference>
two_stage_em_weighted_inference_from_sm(spec::LatentStructure pt,
                                        const model::MatrixRep& rep,
                                        const Estimates& est,
                                        const SaturatedMoments& sm,
                                        TwoStageWeight kind,
                                        TwoStageDlsOptions dls,
                                        TwoStageBread bread) {
  SampleStats samp = sample_stats_from_saturated(sm);

  auto weight_or = two_stage_stage2_weight_structured(sm, kind, dls);
  if (!weight_or.has_value()) return std::unexpected(weight_or.error());

  auto gamma_full_or = two_stage_gamma_from_acov(sm, /*se_weighted=*/false);
  if (!gamma_full_or.has_value()) return std::unexpected(gamma_full_or.error());
  std::vector<Eigen::MatrixXd> gamma;
  gamma.reserve(sm.cov.size());
  Eigen::Index goff = 0;
  for (std::size_t b = 0; b < sm.cov.size(); ++b) {
    const Eigen::Index q = sm.cov[b].rows() + vech_len(sm.cov[b].rows());
    gamma.push_back(gamma_full_or->block(goff, goff, q, q));
    goff += q;
  }

  auto rr_or = robust_continuous_ls(std::move(pt), rep, samp, est,
                                    *weight_or, gamma, robust_bread(bread));
  if (!rr_or.has_value()) return std::unexpected(rr_or.error());

  TwoStageEMMLInference out;
  out.vcov = std::move(rr_or->vcov);
  out.se = std::move(rr_or->se);
  out.eigvals = std::move(rr_or->eigvals);
  out.df = rr_or->df;
  out.chisq = rr_or->chisq_standard;
  out.scaling_factor = rr_or->satorra_bentler.scale_c;
  out.chisq_scaled = rr_or->satorra_bentler.chi2_scaled;
  out.trace_ugamma = (out.eigvals.size() > 0) ? out.eigvals.sum() : 0.0;
  out.ntotal = 0;
  for (auto n : samp.n_obs) out.ntotal += n;
  return out;
}

post_expected<TwoStageEMMLInference>
two_stage_complete_data_weighted_ij_from_sm(spec::LatentStructure pt,
                                            const model::MatrixRep& rep,
                                            const RawData& raw,
                                            const Estimates& est,
                                            const SaturatedMoments& sm,
                                            TwoStageWeight kind,
                                            TwoStageDlsOptions dls,
                                            TwoStageBread bread) {
  if (bread != TwoStageBread::Observed || !raw_has_no_missing_mask(raw) ||
      kind == TwoStageWeight::Nt || kind == TwoStageWeight::Uls) {
    return two_stage_em_weighted_inference_from_sm(
        std::move(pt), rep, est, sm, kind, dls, bread);
  }

  auto base_or = two_stage_em_weighted_inference_from_sm(
      pt, rep, est, sm, kind, dls, bread);
  if (!base_or.has_value()) return std::unexpected(base_or.error());

  SampleStats samp = sample_stats_from_saturated(sm);
  post_expected<WeightedRobustResult> ij_or =
      std::unexpected(make_post_err(PostError::Kind::NumericIssue,
          "two_stage_em_ml_inference: unsupported Stage-2 weight"));
  switch (kind) {
    case TwoStageWeight::Dwls:
      ij_or = estimate::robust_continuous_ls_dwls_ij(
          std::move(pt), rep, samp, est, raw);
      break;
    case TwoStageWeight::Adf:
      ij_or = estimate::robust_continuous_ls_wls_ij(
          std::move(pt), rep, samp, est, raw);
      break;
    case TwoStageWeight::Dls: {
      estimate::frontier::DlsWeightOptions opts;
      opts.a = dls.a;
      ij_or = estimate::robust_continuous_ls_dls_ij(
          std::move(pt), rep, samp, est, raw, opts);
      break;
    }
    case TwoStageWeight::Uls:
    case TwoStageWeight::Nt:
      break;
  }
  if (!ij_or.has_value()) return std::unexpected(ij_or.error());

  TwoStageEMMLInference out = std::move(*base_or);
  out.vcov = std::move(ij_or->vcov);
  out.se = std::move(ij_or->se);
  return out;
}



// Per-case ML2S infinitesimal-jackknife blocks plus K and the observed bread,
// shared by the missing-data SE sandwich and the casewise-influence accessor so
// both decompose the SAME complete-sandwich meat. Each block's moment_influence
// is the Stage-1 saturated-moment per-case influence (`saturated_em_moment_influence`,
// which reduces to centered mean/covariance rows under complete data); the
// weight_correction is the data-dependent-weight `IF(Ŵ)` term
// (`ml2s_weight_correction_block`, zero for the NT weight, which lavaan
// robust.two.stage treats as fixed). Always the observed bread.
post_expected<Ml2sIjAssembly>
build_ml2s_ij_blocks(spec::LatentStructure pt,
                     const model::MatrixRep& rep,
                     const RawData& raw,
                     const Estimates& est,
                     const FIMLPack& pack,
                     const FIMLH1& h1,
                     const SaturatedMoments& sm,
                     TwoStageWeight kind,
                     TwoStageDlsOptions dls, bool estimated_weight) {
  SampleStats samp = sample_stats_from_saturated(sm);
  if (auto e = resolve_fixed_x_from_sample(pt, rep, samp); !e.has_value()) {
    return std::unexpected(fit_to_post(e.error(),
        "two_stage_em_ml_inference: fixed.x resolution"));
  }
  auto con_or = build_eq_constraints(pt);
  if (!con_or.has_value()) return std::unexpected(con_or.error());
  Eigen::MatrixXd K = con_or->K();
  if (K.rows() != pt.n_free()) {
    return std::unexpected(make_post_err(PostError::Kind::NumericIssue,
        "two_stage_em_ml_inference: constraint reparameterization has "
        "incompatible shape"));
  }
  if (est.theta.size() != pt.n_free()) {
    return std::unexpected(make_post_err(PostError::Kind::NumericIssue,
        "two_stage_em_ml_inference: fitted theta length does not match "
        "partable"));
  }

  auto ev_or = model::ModelEvaluator::build(pt, rep);
  if (!ev_or.has_value()) {
    return std::unexpected(make_post_err(PostError::Kind::NumericIssue,
        "two_stage_em_ml_inference: ModelEvaluator::build failed: " +
            ev_or.error().detail));
  }
  auto eval_or = ev_or->evaluate(est.theta, true, true);
  if (!eval_or.has_value()) {
    return std::unexpected(make_post_err(PostError::Kind::NumericIssue,
        "two_stage_em_ml_inference: ModelEvaluator::evaluate failed: " +
            eval_or.error().detail));
  }
  if (auto v = ml2s_validate_moment_shapes(samp, eval_or->moments);
      !v.has_value()) {
    return std::unexpected(v.error());
  }
  const Ml2sMomentLayout layout =
      ml2s_make_layout(samp, eval_or->moments);

  auto weight_or = two_stage_stage2_weight_structured(sm, kind, dls);
  if (!weight_or.has_value()) return std::unexpected(weight_or.error());
  auto influence_or = saturated_em_moment_influence(raw, pack, h1, sm);
  if (!influence_or.has_value()) return std::unexpected(influence_or.error());

  std::vector<WeightedMomentIJBlock> ij_blocks;
  ij_blocks.reserve(samp.S.size());
  Eigen::Index row_off = 0;
  Eigen::Index col_off = 0;
  for (std::size_t b = 0; b < samp.S.size(); ++b) {
    const Eigen::Index p = samp.S[b].rows();
    const Eigen::Index qb = p + vech_len(p);
    const Eigen::Index n = raw.X[b].rows();
    if (layout.block_rows[b] != qb) {
      return std::unexpected(make_post_err(PostError::Kind::NumericIssue,
          "two_stage_em_ml_inference: ML2S estimated-weight IJ requires "
          "mean and covariance moment rows"));
    }
    if (row_off + n > influence_or->rows() ||
        col_off + qb > influence_or->cols()) {
      return std::unexpected(make_post_err(PostError::Kind::NumericIssue,
          "two_stage_em_ml_inference: saturated influence shape mismatch"));
    }

    auto Jb = ml2s_moment_jacobian_block(
        layout, eval_or->moments, eval_or->J_sigma, eval_or->J_mu, b);
    if (!Jb.has_value()) return std::unexpected(Jb.error());
    auto Wb = ml2s_weight_block(*weight_or, layout, b);
    if (!Wb.has_value()) return std::unexpected(Wb.error());
    const Eigen::VectorXd residual =
        ml2s_block_residual(samp, eval_or->moments, layout, b);
    Eigen::MatrixXd moment_rows =
        static_cast<double>(n) *
        influence_or->block(row_off, col_off, n, qb);
    post_expected<Eigen::MatrixXd> correction_or = Eigen::MatrixXd{};
    if (estimated_weight) correction_or = ml2s_weight_correction_block(
        raw, pack.cache, samp, residual, moment_rows, *Wb, layout, b, kind,
        dls);
    if (!correction_or.has_value()) return std::unexpected(correction_or.error());

    ij_blocks.push_back(WeightedMomentIJBlock{
        .jacobian = std::move(*Jb),
        .weight = std::move(*Wb),
        .moment_influence = std::move(moment_rows),
        .weight_correction = std::move(*correction_or),
        .n_obs = samp.n_obs[b]});
    row_off += n;
    col_off += qb;
  }

  auto ob_or = ml2s_observed_bread(pt, rep, samp, est, *weight_or, K);
  if (!ob_or.has_value()) return std::unexpected(ob_or.error());
  return Ml2sIjAssembly{std::move(ij_blocks), std::move(K), std::move(*ob_or)};
}

post_expected<TwoStageEMMLInference>
two_stage_missing_data_weighted_ij_from_sm(spec::LatentStructure pt,
                                           const model::MatrixRep& rep,
                                           const RawData& raw,
                                           const Estimates& est,
                                           const FIMLPack& pack,
                                           const FIMLH1& h1,
                                           const SaturatedMoments& sm,
                                           TwoStageWeight kind,
                                           TwoStageDlsOptions dls,
                                           TwoStageBread bread) {
  if (bread != TwoStageBread::Observed || raw_has_no_missing_mask(raw) ||
      kind == TwoStageWeight::Nt || kind == TwoStageWeight::Uls) {
    return two_stage_em_weighted_inference_from_sm(
        std::move(pt), rep, est, sm, kind, dls, bread);
  }

  auto base_or = two_stage_em_weighted_inference_from_sm(
      pt, rep, est, sm, kind, dls, bread);
  if (!base_or.has_value()) return std::unexpected(base_or.error());

  auto asm_or = build_ml2s_ij_blocks(std::move(pt), rep, raw, est, pack, h1, sm,
                                     kind, dls);
  if (!asm_or.has_value()) return std::unexpected(asm_or.error());
  auto ij_or = robust_weighted_moment_ij(
      asm_or->blocks, asm_or->K, 2.0 * est.fmin, asm_or->observed_bread);
  if (!ij_or.has_value()) return std::unexpected(ij_or.error());

  TwoStageEMMLInference out = std::move(*base_or);
  out.vcov = std::move(ij_or->vcov);
  out.se = std::move(ij_or->se);
  return out;
}

// Common normal-theory sandwich and projection. The EM compatibility route
// uses the saturated metric, while the FINPML RLS statistic uses the
// model-implied metric.
post_expected<TwoStageEMMLInference>
two_stage_nt_inference(spec::LatentStructure pt, const model::MatrixRep& rep,
                       const Estimates& est, const Stage1Moments& stage1,
                       TwoStageBread bread, robust::WeightMoments moments) {
  SampleStats samp = stage1.sample_stats();

  auto df_or = inference::df_stat(pt, samp, est.theta);
  if (!df_or.has_value()) return std::unexpected(df_or.error());

  auto gamma_se_or = stage1.gamma_for_ml2s(/*se_weighted=*/true);
  if (!gamma_se_or.has_value()) return std::unexpected(gamma_se_or.error());
  const robust::InferenceSpec inference_spec{
      robust_bread(bread), moments, robust::ScoreCovariance::Empirical};
  auto se_or = robust::robust_se(pt, rep, samp, est, *gamma_se_or, inference_spec);
  if (!se_or.has_value()) return std::unexpected(se_or.error());

  TwoStageEMMLInference out;
  out.vcov = std::move(se_or->vcov);
  out.se = std::move(se_or->se);
  out.df = *df_or;
  if (moments == robust::WeightMoments::Structured) {
    auto stat = inference::frontier::nt_moment_quadratic(pt, rep, samp, est.theta);
    if (!stat) return std::unexpected(stat.error());
    out.chisq = stat->statistic;
  } else {
    out.chisq = inference::chi2_stat(samp, est);
  }
  out.ntotal = 0;
  for (auto n : samp.n_obs) out.ntotal += n;

  if (out.df <= 0) return out;

  auto gamma_test_or = stage1.gamma_for_ml2s(/*se_weighted=*/false);
  if (!gamma_test_or.has_value()) return std::unexpected(gamma_test_or.error());
  auto uf_or = robust::build_u_factor(
      std::move(pt), rep, samp, est, inference_spec);
  if (!uf_or.has_value()) return std::unexpected(uf_or.error());
  if (static_cast<int>(uf_or->df) != out.df) {
    return std::unexpected(make_post_err(PostError::Kind::NumericIssue,
        "two_stage_em_ml_inference: U-factor df (" +
            std::to_string(uf_or->df) + ") != df_stat (" +
            std::to_string(out.df) + ")"));
  }
  auto M_or = robust::reduced_gamma_sample_from_gamma(*uf_or, *gamma_test_or);
  if (!M_or.has_value()) return std::unexpected(M_or.error());
  auto ev_or = robust::ugamma_eigenvalues(*M_or);
  if (!ev_or.has_value()) return std::unexpected(ev_or.error());

  out.eigvals = std::move(*ev_or);
  out.trace_ugamma = out.eigvals.sum();
  out.scaling_factor = out.trace_ugamma / static_cast<double>(out.df);
  out.chisq_scaled = (out.scaling_factor > 0.0)
      ? out.chisq / out.scaling_factor
      : std::numeric_limits<double>::quiet_NaN();
  return out;
}

post_expected<TwoStageEMMLInference>
two_stage_em_ml_inference_from_sm(spec::LatentStructure pt,
                                  const model::MatrixRep& rep,
                                  const Estimates& est,
                                  const SaturatedMoments& sm,
                                  TwoStageWeight kind,
                                  TwoStageDlsOptions dls,
                                  TwoStageBread bread) {
  if (kind != TwoStageWeight::Nt) {
    return two_stage_em_weighted_inference_from_sm(std::move(pt), rep, est, sm,
                                                   kind, dls, bread);
  }
  // lavaan robust.two.stage hard-forces the unstructured saturated metric.
  return two_stage_nt_inference(std::move(pt), rep, est, stage1_moments(sm),
                               bread, robust::WeightMoments::Unstructured);
}

post_expected<TwoStageEMMLInference>
two_stage_em_ml_inference_impl(spec::LatentStructure pt,
                               const model::MatrixRep& rep,
                               const RawData& raw,
                               const Estimates& est,
                               const FIMLPack& pack,
                               const FIMLH1& h1,
                               TwoStageWeight kind,
                               TwoStageDlsOptions dls,
                               TwoStageBread bread) {
  auto sm_or = saturated_em_moments(raw, pack, h1);
  if (!sm_or.has_value()) return std::unexpected(sm_or.error());
  if (kind != TwoStageWeight::Nt && bread == TwoStageBread::Observed) {
    if (raw_has_no_missing_mask(raw)) {
      return two_stage_complete_data_weighted_ij_from_sm(
          std::move(pt), rep, raw, est, *sm_or, kind, dls, bread);
    }
    return two_stage_missing_data_weighted_ij_from_sm(
        std::move(pt), rep, raw, est, pack, h1, *sm_or, kind, dls, bread);
  }
  return two_stage_em_ml_inference_from_sm(std::move(pt), rep, est, *sm_or,
                                           kind, dls, bread);
}

}  // namespace

post_expected<TwoStageEMMLInference>
two_stage_em_ml_inference(spec::LatentStructure pt,
                          const model::MatrixRep& rep,
                          const Estimates& est,
                          const SaturatedMoments& sm,
                          TwoStageWeight kind,
                          TwoStageDlsOptions dls,
                          TwoStageBread bread) {
  return two_stage_em_ml_inference_from_sm(std::move(pt), rep, est, sm,
                                           kind, dls, bread);
}

post_expected<CasewiseInfluenceIJ>
two_stage_casewise_influence_ij(spec::LatentStructure pt,
                                const model::MatrixRep& rep,
                                const RawData& raw,
                                const Estimates& est,
                                const FIMLPack& pack,
                                const FIMLH1& h1,
                                TwoStageWeight kind,
                                TwoStageDlsOptions dls) {
  auto sm_or = saturated_em_moments(raw, pack, h1);
  if (!sm_or.has_value()) return std::unexpected(sm_or.error());

  // Mirror the SE dispatch: a non-NT Stage-2 weight on complete data routes
  // through the continuous-LS casewise accessor (the same route the SE takes to
  // `continuous_ls_*_ij`, so the per-case rows reproduce that vcov). Everything
  // else — non-NT missing data, and the NT weight (correction zero) — goes
  // through the shared IJ-block assembly with the observed bread.
  if (kind != TwoStageWeight::Nt && kind != TwoStageWeight::Uls &&
      raw_has_no_missing_mask(raw)) {
    SampleStats samp = sample_stats_from_saturated(*sm_or);
    ContinuousLsIJWeightMode mode = ContinuousLsIJWeightMode::SampleEmpiricalWls;
    if (kind == TwoStageWeight::Dwls)
      mode = ContinuousLsIJWeightMode::SampleEmpiricalDwls;
    else if (kind == TwoStageWeight::Dls)
      mode = ContinuousLsIJWeightMode::SampleDls;
    estimate::frontier::DlsWeightOptions opts;
    opts.a = dls.a;
    return continuous_ls_casewise_influence_ij(
        std::move(pt), rep, samp, est, gmm::Weight{}, raw, mode, opts);
  }

  auto asm_or = build_ml2s_ij_blocks(std::move(pt), rep, raw, est, pack, h1,
                                     *sm_or, kind, dls);
  if (!asm_or.has_value()) return std::unexpected(asm_or.error());
  return casewise_influence_from_ij_blocks(asm_or->blocks, asm_or->K,
                                           asm_or->observed_bread);
}

post_expected<WeightedMomentRBMParts>
two_stage_rbm_parts(spec::LatentStructure pt,
                    const model::MatrixRep& rep,
                    const RawData& raw,
                    const Estimates& est,
                    const FIMLPack& pack,
                    const FIMLH1& h1,
                    TwoStageWeight kind,
                    TwoStageDlsOptions dls, bool estimated_weight) {
  auto sm_or = saturated_em_moments(raw, pack, h1);
  if (!sm_or.has_value()) return std::unexpected(sm_or.error());
  auto asm_or = build_ml2s_ij_blocks(std::move(pt), rep, raw, est, pack, h1,
                                     *sm_or, kind, dls, estimated_weight);
  if (!asm_or.has_value()) return std::unexpected(asm_or.error());
  return weighted_moment_rbm_parts(asm_or->blocks, asm_or->K,
                                   asm_or->observed_bread);
}

post_expected<WeightedMomentRBMParts>
two_stage_rbm_parts(spec::LatentStructure pt,
                    const model::MatrixRep& rep,
                    const RawData& raw,
                    const Estimates& est,
                    const FIMLPack& pack,
                    const FIMLH1& h1,
                    const SaturatedMoments& sm,
                    TwoStageWeight kind,
                    TwoStageDlsOptions dls, bool estimated_weight) {
  auto asm_or = build_ml2s_ij_blocks(std::move(pt), rep, raw, est, pack, h1,
                                     sm, kind, dls, estimated_weight);
  if (!asm_or.has_value()) return std::unexpected(asm_or.error());
  return weighted_moment_rbm_parts(asm_or->blocks, asm_or->K,
                                   asm_or->observed_bread);
}


}  // namespace magmaan::estimate::fiml

namespace magmaan::estimate::finpml {
namespace {
constexpr robust::InferenceSpec rls_spec{
    robust::Information::Expected, robust::WeightMoments::Structured,
    robust::ScoreCovariance::Empirical};

std::unexpected<PostError> unsupported_stage2(const char* what) {
  return std::unexpected(PostError{PostError::Kind::UnsupportedInference, what});
}

bool supported_stage2(const Stage1Moments& stage1,
                      const spec::LatentStructure& pt) {
  return stage1.n.size() == 1 && std::ranges::find(pt.op, parse::Op::Intercept) != pt.op.end();
}
}  // namespace

post_expected<Stage2Inference>
stage2_inference(spec::LatentStructure pt, const model::MatrixRep& rep,
                 const Estimates& est, const Stage1Moments& stage1) {
  if (!supported_stage2(stage1, pt)) {
    return unsupported_stage2("FINPML Stage 2 requires one group and a mean structure");
  }
  auto ml2s = fiml::internal::two_stage_nt_inference(
      std::move(pt), rep, est, stage1, fiml::TwoStageBread::Expected, rls_spec.moments);
  if (!ml2s) return std::unexpected(ml2s.error());
  Stage2Inference out{std::move(*ml2s)};
  if (out.ml2s.df > 0) {
    const auto fmg = [&](robust::frontier::FmgMethod method) {
      return robust::frontier::fmg_test(out.ml2s.chisq, out.ml2s.df,
                                       out.ml2s.eigvals, {method, 4.0}).p_value;
    };
    out.p_sb = fmg(robust::frontier::FmgMethod::SatorraBentler);
    out.p_peba4 = fmg(robust::frontier::FmgMethod::Peba);
    out.p_full = fmg(robust::frontier::FmgMethod::All);
  }
  return out;
}

post_expected<NestedStage2Inference>
nested_stage2_inference(spec::LatentStructure pt0, const model::MatrixRep& rep0,
                        const Estimates& est0, spec::LatentStructure pt1,
                        const model::MatrixRep& rep1, const Estimates& est1,
                        const Stage1Moments& stage1) {
  if (!supported_stage2(stage1, pt0) || !supported_stage2(stage1, pt1)) {
    return unsupported_stage2("FINPML Stage 2 requires one group and a mean structure");
  }
  auto gamma = stage1.gamma_for_ml2s(false);
  if (!gamma) return std::unexpected(gamma.error());
  const auto samp = stage1.sample_stats();
  if (auto resolved = resolve_fixed_x_from_sample(pt0, rep0, samp);
      !resolved) return std::unexpected(fiml::internal::fit_to_post(resolved.error(), "FINPML"));
  if (auto resolved = resolve_fixed_x_from_sample(pt1, rep1, samp);
      !resolved) return std::unexpected(fiml::internal::fit_to_post(resolved.error(), "FINPML"));
  const auto con0 = build_eq_constraints(pt0);
  if (!con0) return std::unexpected(con0.error());
  const auto con1 = build_eq_constraints(pt1);
  if (!con1) return std::unexpected(con1.error());
  auto embedded = robust::embed_nested_null(
      pt1, rep1, pt0, rep0, est0.theta, *con1, *con0);
  if (!embedded) return std::unexpected(embedded.error());

  const auto t0 = inference::frontier::nt_moment_quadratic(pt0, rep0, samp, est0.theta);
  if (!t0) return std::unexpected(t0.error());
  const auto t1 = inference::frontier::nt_moment_quadratic(pt1, rep1, samp, est1.theta);
  if (!t1) return std::unexpected(t1.error());
  const auto u0 = robust::build_u_factor(std::move(pt0), rep0, samp, est0, rls_spec);
  if (!u0) return std::unexpected(u0.error());
  const auto u1 = robust::build_u_factor(std::move(pt1), rep1, samp, est1, rls_spec);
  if (!u1) return std::unexpected(u1.error());
  const int df = static_cast<int>(u0->df - u1->df);
  if (df <= 0 || df != embedded->restriction.A.rows()) {
    return unsupported_stage2("FINPML nested Stage 2 requires a positive, full-rank restriction");
  }
  auto spectrum = robust::compute_diff_spectrum_2001(
      u0->B * u0->B.transpose(), u1->B * u1->B.transpose(), *gamma, df);
  if (!spectrum) return std::unexpected(spectrum.error());
  const double statistic = t0->statistic - t1->statistic;
  const auto full = robust::frontier::fmg_test(
      statistic, df, spectrum->eigenvalues, {robust::frontier::FmgMethod::All});
  return NestedStage2Inference{statistic, df, std::move(spectrum->eigenvalues), full.p_value};
}

}  // namespace magmaan::estimate::finpml
