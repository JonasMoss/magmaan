#include <doctest/doctest.h>

#include <cmath>
#include <fstream>
#include <limits>
#include <string>

#include "../oracle.hpp"
#include "../test_fit.hpp"
#include "magmaan/estimate/frontier/finpml_stage2.hpp"
#include "magmaan/spec/build.hpp"
#include "magmaan/estimate/frontier/finpml.hpp"
#include "magmaan/estimate/fiml.hpp"

namespace {
namespace fp = magmaan::estimate::finpml;
using Json = nlohmann::json;
using Eigen::Index;
using Eigen::MatrixXd;

Json fixture(const std::string& name) {
  std::ifstream file(magmaan::test::fixtures_dir() + "/finpml/" + name + ".json");
  REQUIRE(file.good());
  return Json::parse(file, nullptr, false);
}

MatrixXd matrix(const Json& json) {
  const auto n = json.size();
  const auto p = json.front().size();
  MatrixXd out(static_cast<Index>(n), static_cast<Index>(p));
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < p; ++j) {
      out(static_cast<Index>(i), static_cast<Index>(j)) = json[i][j].get<double>();
    }
  }
  return out;
}

magmaan::data::RawData data(const Json& json) {
  MatrixXd X = matrix(json["X"]);
  using Mask = Eigen::Array<std::uint8_t, Eigen::Dynamic, Eigen::Dynamic>;
  Eigen::Matrix<std::uint8_t, Eigen::Dynamic, Eigen::Dynamic> mask =
      Mask::Ones(X.rows(), X.cols());
  const auto obs = json["observed"].get<std::vector<bool>>();
  for (Index i = 0; i < X.rows(); ++i) {
    if (!obs[static_cast<std::size_t>(i)]) {
      mask.row(i).tail(3).setZero();
      X.row(i).tail(3).setConstant(std::numeric_limits<double>::quiet_NaN());
    }
  }
  magmaan::data::RawData out;
  out.X.push_back(std::move(X));
  out.mask.push_back(std::move(mask));
  return out;
}

}  // namespace

TEST_CASE("FINPML matches fixture knots and coefficients at exact lambda") {
  for (const std::string name : {"normal_n400", "skewed_n500"}) {
    CAPTURE(name);
    const auto ref = fixture(name);
    const auto raw = data(ref);
    for (std::size_t j : {0U, 2U, 4U}) {
      const auto& run = ref["fits"][j];
      CAPTURE(j);
      const fp::Radius radius = j == 0 ? fp::Radius{fp::FixedC{0.0}} :
          fp::Radius{fp::Lambda{run["lambda"].get<double>()}};
      const auto fitted = fp::fit(raw, 0, {1, 2, 3}, radius);
      REQUIRE_MESSAGE(fitted.has_value(), (fitted ? "" : fitted.error().detail));
      const auto knots = ref["knots_standardized_u"].get<std::vector<double>>();
      const auto coefficients = run["theta"].get<std::vector<double>>();
      const auto& fit = fitted->fits.front();
      const Eigen::Map<const Eigen::VectorXd> expected_knots(
          knots.data(), static_cast<Index>(knots.size()));
      const Eigen::Map<const MatrixXd> expected_theta(
          coefficients.data(), fit.theta.rows(), fit.theta.cols());
      CHECK((fitted->knots - expected_knots).norm() < 1e-12);
      CHECK((fit.theta - expected_theta).norm() / expected_theta.norm() < 1e-7);
      CHECK(fit.J == doctest::Approx(run["J"].get<double>()).epsilon(1e-10));
    }
  }
}

TEST_CASE("FINPML path refinement agrees with fixed-radius fits") {
  const auto raw = data(fixture("skewed_n500"));
  const std::vector<double> radii{0.0, 1.0, 2.0, 3.0};
  const auto path = fp::fit(raw, 0, {1, 2, 3}, fp::Path{radii});
  REQUIRE_MESSAGE(path.has_value(), (path ? "" : path.error().detail));
  REQUIRE(path->fits.size() == radii.size());
  REQUIRE(path->trace.size() > 1);
  for (std::size_t j = 1; j < path->trace.size(); ++j) {
    CHECK(path->trace[j].lambda < path->trace[j - 1].lambda);
    CHECK(path->trace[j].J > path->trace[j - 1].J);
  }
  for (std::size_t j = 0; j < radii.size(); ++j) {
    const auto c = radii[j];
    CAPTURE(c);
    const auto fixed = fp::fit(raw, 0, {1, 2, 3}, fp::FixedC{c});
    REQUIRE_MESSAGE(fixed.has_value(), (fixed ? "" : fixed.error().detail));
    CHECK((path->fits[j].theta - fixed->fits.front().theta).norm() < 1e-8);
    if (c > 0) CHECK(std::abs(path->fits[j].J / (c * c) - 1) < 1e-10);
  }
}

TEST_CASE("FINPML rejects unsupported observations with a typed error") {
  const auto raw = data(fixture("normal_n400"));
  const auto unsupported = [](const auto& observations) {
    const auto result = fp::fit(observations, 0, {1, 2, 3}, fp::FixedC{0.0});
    REQUIRE_FALSE(result.has_value());
    CHECK(result.error().kind == magmaan::FitError::Kind::Unsupported);
  };
  auto grouped = raw;
  grouped.X.push_back(raw.X.front());
  unsupported(grouped);
  auto categorical = raw;
  categorical.ordinal_level_labels = {{"low", "high"}, {}, {}, {}};
  unsupported(categorical);
  auto missing_u = raw;
  missing_u.mask.front()(0, 0) = 0;
  unsupported(missing_u);
  auto partial = raw;
  partial.mask.front()(0, 1) = 0;
  unsupported(partial);
}


TEST_CASE("FINPML moments and matrix HC2 Gamma match fixtures") {
  for (const std::string name : {"normal_n400", "skewed_n500"}) {
    CAPTURE(name);
    const auto ref = fixture(name);
    const auto raw = data(ref);
    for (std::size_t j = 0; j < ref["fits"].size(); ++j) {
      const auto& run = ref["fits"][j];
      CAPTURE(j);
      const fp::Radius radius = j < 2 ? fp::Radius{fp::FixedC{0.0}} :
          fp::Radius{fp::Lambda{run["lambda"].get<double>()}};
      const auto fitted = fp::fit(raw, 0, {1, 2, 3}, radius,
                                  {.hc2 = run["hc2"].get<bool>()});
      REQUIRE_MESSAGE(fitted, (fitted ? "" : fitted.error().detail));
      const auto& fit = fitted->fits.front();
      const auto means = run["mean"].get<std::vector<double>>();
      const Eigen::Map<const Eigen::VectorXd> expected_mean(
          means.data(), static_cast<Index>(means.size()));
      const MatrixXd expected_cov = matrix(run["cov"]);
      const MatrixXd expected_gamma = matrix(run["Gamma"]);
      CHECK((fit.mean - expected_mean).norm() / expected_mean.norm() < 1e-7);
      CHECK((fit.cov - expected_cov).norm() / expected_cov.norm() < 1e-7);
      if (j >= 2) {
        CHECK((fit.gamma - expected_gamma).norm() / expected_gamma.norm() < 1e-5);
      }
    }
  }
}

TEST_CASE("FINPML C zero matches converged saturated EM moments and influence") {
  namespace fiml = magmaan::estimate::fiml;
  for (const std::string name : {"normal_n400", "skewed_n500"}) {
    CAPTURE(name);
    const auto raw = data(fixture(name));
    const auto fitted = fp::fit(raw, 0, {1, 2, 3}, fp::FixedC{0.0});
    REQUIRE_MESSAGE(fitted, (fitted ? "" : fitted.error().detail));
    const auto& fit = fitted->fits.front();
    const auto pack = fiml::fiml_pack(raw);
    REQUIRE(pack);
    fiml::FIMLH1Options options;
    options.parameter_tol = 1e-12;
    const auto h1 = fiml::fiml_h1_moments(raw, *pack, options);
    REQUIRE(h1);
    const auto em = fiml::saturated_em_moments(raw, *pack, *h1);
    REQUIRE(em);
    const auto rows = fiml::saturated_em_moment_influence(raw, *pack, *h1, *em);
    REQUIRE(rows);
    CHECK((fit.mean - em->mean.front()).cwiseAbs().maxCoeff() < 1e-8);
    CHECK((fit.cov - em->cov.front()).cwiseAbs().maxCoeff() < 1e-8);
    CHECK((fit.influence - static_cast<double>(fit.n) * *rows)
              .cwiseAbs().maxCoeff() < 1e-6);
  }
}

TEST_CASE("FINPML Stage 2 RLS and nested references match fixtures") {
  namespace mm = magmaan;
  mm::spec::BuildOptions options;
  options.meanstructure = true;
  options.int_lv_free = true;
  options.int_ov_free = false;
  options.auto_fix_first = false;
  for (const std::string name : {"normal_n400", "skewed_n500"}) {
    CAPTURE(name);
    const auto ref = fixture(name);
    const auto raw = data(ref);
    const auto model = ref["growth_model"].get<std::string>();
    const auto syntax1 = mm::parse::Parser::parse(model);
    const auto syntax0 = mm::parse::Parser::parse(
        model + "\n" + ref["nested_restriction"].get<std::string>());
    REQUIRE(syntax1);
    REQUIRE(syntax0);
    const auto pt1 = mm::spec::build(*syntax1, options);
    const auto pt0 = mm::spec::build(*syntax0, options);
    REQUIRE(pt1);
    REQUIRE(pt0);
    const auto rep1 = mm::model::build_matrix_rep(*pt1);
    const auto rep0 = mm::model::build_matrix_rep(*pt0);
    REQUIRE(rep1);
    REQUIRE(rep0);
    for (std::size_t j = 2; j < ref["fits"].size(); ++j) {
      const auto& run = ref["fits"][j];
      CAPTURE(j);
      const auto fitted = fp::fit(raw, 0, {1, 2, 3},
          fp::Lambda{run["lambda"].get<double>()}, {.hc2 = run["hc2"].get<bool>()});
      REQUIRE_MESSAGE(fitted, (fitted ? "" : fitted.error().detail));
      const auto stage1 = mm::estimate::stage1_moments(fitted->fits.front());
      const auto samp = stage1.sample_stats();
      mm::optim::OptimOptions optimizer;
      optimizer.ftol = 1e-14;
      optimizer.gtol = 1e-10;
      const auto fit1 = mm::test::fit(*pt1, *rep1, samp, {},
          mm::estimate::Backend::NloptLbfgs, optimizer);
      const auto fit0 = mm::test::fit(*pt0, *rep0, samp, {},
          mm::estimate::Backend::NloptLbfgs, optimizer);
      REQUIRE_MESSAGE(fit1, (fit1 ? "" : fit1.error().detail));
      REQUIRE_MESSAGE(fit0, (fit0 ? "" : fit0.error().detail));
      const auto result = fp::stage2_inference(*pt1, *rep1, *fit1, stage1);
      REQUIRE_MESSAGE(result, (result ? "" : result.error().detail));
      const auto nested = fp::nested_stage2_inference(
          *pt0, *rep0, *fit0, *pt1, *rep1, *fit1, stage1);
      REQUIRE_MESSAGE(nested, (nested ? "" : nested.error().detail));
      const auto compare = [&](double computed, const char* field) {
        const auto expected = run[field].get<double>();
        CHECK_MESSAGE(std::abs(computed / expected - 1) < 1e-5,
                      field, " computed=", computed, " fixture=", expected);
      };
      compare(result->ml2s.chisq, "T_rls");
      compare(result->p_sb, "p_sb");
      compare(result->p_peba4, "p_peba4");
      compare(result->p_full, "p_full");
      REQUIRE(result->ml2s.df == 8);
      const auto spectrum = run["ugamma_eigenvalues"].get<std::vector<double>>();
      for (Index k = 0; k < result->ml2s.eigvals.size(); ++k) {
        const auto expected = spectrum[static_cast<std::size_t>(k)];
        const auto computed = result->ml2s.eigvals(result->ml2s.eigvals.size() - k - 1);
        CHECK(std::abs(computed / expected - 1) < 1e-5);
      }
      REQUIRE(nested->df == 1);
      compare(nested->statistic, "Td_nested");
      compare(nested->eigvals(0), "lambda_nested");
      compare(nested->p_full, "p_nested");
      CHECK(result->ml2s.se.allFinite());
    }
  }
}
