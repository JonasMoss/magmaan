#include "glue_internal.h"

#include "magmaan/estimate/frontier/finpml.hpp"
#include "magmaan/estimate/frontier/finpml_stage2.hpp"

using namespace magmaanr;
using namespace magmaanr::fitglue;

namespace {
namespace fp = magmaan::estimate::finpml;

Rcpp::List path_point(const fp::PathPoint& p) {
  return Rcpp::List::create(
      Rcpp::_["theta"] = Rcpp::wrap(p.theta),
      Rcpp::_["lambda"] = p.lambda,
      Rcpp::_["J"] = p.J,
      Rcpp::_["loglik"] = p.loglik);
}

fp::FinpmlStage1 moments_from_r(const Rcpp::List& st) {
  fp::FinpmlStage1 out;
  out.mean = Rcpp::as<Eigen::VectorXd>(st["mean"]);
  out.cov = Rcpp::as<Eigen::MatrixXd>(st["cov"]);
  out.n = Rcpp::as<int>(st["n"]);
  out.gamma = Rcpp::as<Eigen::MatrixXd>(st["gamma"]);
  return out;
}
}  // namespace

// [[Rcpp::export]]
Rcpp::List finpml_stage1_impl(const Eigen::MatrixXd& X, int u,
                             std::vector<int> v, std::string mode,
                             std::vector<double> radius, bool hc2,
                             int interior_knots, bool complete_distinct,
                             double eps, double mu) {
  magmaan::data::RawData raw;
  raw.X.push_back(X);
  const std::vector<Eigen::Index> v_cols(v.begin(), v.end());
  const fp::Options options{
      .hc2 = hc2,
      .knots = complete_distinct ? fp::Knots::CompleteDistinct : fp::Knots::Quantiles,
      .interior_knots = interior_knots,
      .eps = eps,
      .mu = mu};
  fp::Radius setting;
  if (mode == "path") setting = fp::Path{std::move(radius)};
  else if (radius.size() == 1 && mode == "C") setting = fp::FixedC{radius.front()};
  else if (radius.size() == 1 && mode == "lambda") setting = fp::Lambda{radius.front()};
  else Rcpp::stop("FINPML radius selection is invalid");
  const auto result = fp::fit(raw, u, v_cols, setting, options);
  if (!result) stop_fit(result.error());
  Rcpp::List fits(result->fits.size());
  for (std::size_t j = 0; j < result->fits.size(); ++j) {
    const auto& f = result->fits[j];
    Rcpp::List fit = path_point(f);
    fit["C"] = f.C;
    fit["n"] = static_cast<int>(f.n);
    fit["mean"] = Rcpp::wrap(f.mean);
    fit["cov"] = Rcpp::wrap(f.cov);
    fit["influence"] = Rcpp::wrap(f.influence);
    fit["gamma"] = Rcpp::wrap(f.gamma);
    fit["iterations"] = f.iterations;
    fit["floor"] = Rcpp::wrap(f.floor);
    fit["barrier_logdet"] = f.barrier_logdet;
    fits[j] = fit;
  }
  Rcpp::List trace(result->trace.size());
  for (std::size_t j = 0; j < result->trace.size(); ++j) {
    trace[j] = path_point(result->trace[j]);
  }
  return Rcpp::List::create(Rcpp::_["fits"] = fits, Rcpp::_["trace"] = trace,
      Rcpp::_["knots"] = Rcpp::wrap(result->knots));
}

// [[Rcpp::export]]
Rcpp::List finpml_stage2_inference_impl(Rcpp::List fit, Rcpp::List stage1) {
  const Ctx ctx = ctx_from_fit(fit);
  const auto moments = moments_from_r(stage1);
  auto result = fp::stage2_inference(ctx.pt, ctx.rep, est_from_fit(fit),
                                     magmaan::estimate::stage1_moments(moments));
  if (!result) stop_post(result.error());
  const auto& m = result->ml2s;
  return Rcpp::List::create(
      Rcpp::_["vcov"] = Rcpp::wrap(m.vcov),
      Rcpp::_["se"] = Rcpp::wrap(m.se),
      Rcpp::_["eigvals"] = Rcpp::wrap(m.eigvals),
      Rcpp::_["chisq"] = m.chisq,
      Rcpp::_["chisq_scaled"] = m.chisq_scaled,
      Rcpp::_["scaling_factor"] = m.scaling_factor,
      Rcpp::_["trace_ugamma"] = m.trace_ugamma,
      Rcpp::_["df"] = m.df,
      Rcpp::_["ntotal"] = static_cast<double>(m.ntotal),
      Rcpp::_["chisq.scaled"] = m.chisq_scaled,
      Rcpp::_["chisq.scaling.factor"] = m.scaling_factor,
      Rcpp::_["p_sb"] = result->p_sb,
      Rcpp::_["p_peba4"] = result->p_peba4,
      Rcpp::_["p_full"] = result->p_full);
}

// [[Rcpp::export]]
Rcpp::List finpml_nested_inference_impl(Rcpp::List fit1, Rcpp::List fit0,
                                       Rcpp::List stage1) {
  const Ctx ctx0 = ctx_from_fit(fit0);
  const Ctx ctx1 = ctx_from_fit(fit1);
  const auto moments = moments_from_r(stage1);
  auto result = fp::nested_stage2_inference(
      ctx0.pt, ctx0.rep, est_from_fit(fit0), ctx1.pt, ctx1.rep,
      est_from_fit(fit1), magmaan::estimate::stage1_moments(moments));
  if (!result) stop_post(result.error());
  return Rcpp::List::create(
      Rcpp::_["T_diff"] = result->statistic,
      Rcpp::_["df_diff"] = result->df,
      Rcpp::_["eigenvalues"] = Rcpp::wrap(result->eigvals),
      Rcpp::_["p_mixture"] = result->p_full,
      Rcpp::_["p_value"] = result->p_full,
      Rcpp::_["gamma"] = "empirical",
      Rcpp::_["method"] = "finpml_rls",
      Rcpp::_["computation"] = "projector_difference");
}
