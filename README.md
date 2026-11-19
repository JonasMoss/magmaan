# magmaan <img src="project/assets/logo/logo_compact.png" align="right" height="85" />

`magmaan` is the subterranean cousin of `lavaan`: a C++23 core for linear SEM,
checked component by component against `lavaan`, exposed to two different
audiences over the same statistics.

* **Ordinary users** (R package [`magmaan`](r-magmaan/)) write one call. It
  estimates the model and computes inference under a single policy that
  magmaan chooses and justifies — few options, no compatibility switches
  (no MLR, no WLSMV, no information/SE/test conventions to pick between).
* **Methods developers** (R package [`magmaanlab`](r-package/), or the C++
  core directly) get the full composable surface: every estimator path, every
  information and Gamma convention, lavaan-compatibility routes, and the
  frontier methods the research depends on.

Neither package is a second SEM implementation; both sit over the same
`cpp/` core. See
[project/design/r-interface-vision.md](project/design/r-interface-vision.md)
for the design.

* **Status:** 0.2.4 paired release, paired across `magmaan` and
  `magmaanlab`. Development is unfinished: remaining bugs need fixing, and
  coverage of the main estimators and inferential procedures needs completing
  and validating. The prerelease provides a versioned snapshot for supported
  simulations; it carries no API-stability promise. See the
  [ordinary-package coverage](r-magmaan/README.md) and
  [remaining work](project/backlog/todo.md#release-plan).

* **Language:** C++23 core, built with `-fno-exceptions -fno-rtti`. Failures are values (`std::expected`), not exceptions.

* **Scope:** Linear SEM and inference for population approximation parameters;
  see the [statistical scope](project/scope.md) for sampling assumptions and
  banked extensions, from the lavaan-parity core to frontier methods.

* **Philosophy:** `lavaan` is the oracle for the parity core, failures are values, APIs stay explicit and composable, no virtual functions on the hot path.

`magmaan` is heavily tested against `lavaan`, and the two libraries agree on a
large corpus of models. See the
[lavaan audit parity report](experiments/showcases/01-lavaan-parity/report.md) for the
current experiment summary. The
[experiments index](experiments/README.md) maps every parity audit, literature
replication, and benchmark.


## Installation

Install both R packages from r-universe:

```r
install.packages(c("magmaanlab", "magmaan"),
  repos = c("https://jonasmoss.r-universe.dev", "https://cloud.r-project.org"))
```

Installing from source needs R >= 4.3 and a C++23 compiler.
See [GitHub releases](https://github.com/JonasMoss/magmaan/releases) for release
notes and source archives.


## Speed

Estimate-only fits are commonly one to two orders of magnitude faster than
`lavaan` on the same model: magmaan skips R's dispatch/model-building
overhead and runs a lean C++ core. Whole-pipeline workloads (raw-data
statistic construction, robust reporting, ordinal polychoric fits) see
smaller but still real speedups.

Numbers live in one place, not two: see the
[magmaan vs lavaan speed benchmark report](experiments/showcases/02-lavaan-speed-bench/report.md)
for current measurements, methodology, and caveats. It's regenerated from
`experiments/showcases/02-lavaan-speed-bench/run_experiment.R`, not copied
into this README, so it can't go stale here — check its own timestamp (and
rerun it) after a change to estimator/optimizer defaults.


## Build

Needs CMake ≥ 3.28 and a C++23 compiler. The bundled presets assume `clang++`,
`ccache`, and `mold` are on `PATH`.

```sh
cmake --preset fast
cmake --build --preset fast
ctest --preset fast

cmake --preset opt
cmake --build --preset opt
ctest --preset opt
```

`fast` is the everyday Debug loop; `opt` is the local Release/native-CPU
build; `dev` adds AddressSanitizer + UBSan; `ceres`/`ipopt` add optional
optimizer backends. `just` wraps the usual loops: `just build` / `just test`
(the `fast` loop), `just opt`, `just test-opt`, `just r-dev` (fast R-bindings
dev loop, linking the prebuilt C++ core), `just r-install` (portable,
self-contained R build, as a release install would do), `just r-check`
(R build + example smoke tests + `magmaan` package tests), and `just check`
(everything: layering, tracked-file, vendor-drift, C++ and R checks). Bare
`just` lists every recipe.

For R development, use `just r-dev` after compiled changes and then
`just r-magmaan-test`. If only `r-magmaan/R/` changed, `just r-magmaan-test`
is sufficient; it reuses the installed compiled dependency. If only
`r-package/R/` changed, `just r-dev` reinstalls the bindings without compiling.
The development mirror preserves objects, header dependencies and its
configuration stamp, uses the core's compiler (Clang in the local presets),
ccache when available, and compiles glue with `-O1 -g0` while retaining the
optimized core. For glue debugging, use
`MAGMAAN_R_CXXFLAGS='-O0 -g' just r-dev`. Use `just r-install` to validate
the portable release build with R's configured compiler; CI also checks GCC.
For C++ checks during R work, `just test-opt` reuses the same `opt` core as
`just r-dev`, so there is no need to build the `fast` tree as well.


## License

magmaan is released under the [MIT License](LICENSE).

Vendored third-party sources under `cpp/third_party/` (PORT, BSD-3-Clause;
QUADPACK, public domain) keep their own terms, recorded in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and each subdirectory's
`LICENSE-*`/`README.md`.

A handful of test fixtures
embed well-known public SEM teaching datasets (Holzinger-Swineford,
PoliticalDemocracy, bfi, ...) reproduced from their original distributions;
their provenance and terms are documented in
[`cpp/tests/fixtures/DATASETS.md`](cpp/tests/fixtures/DATASETS.md). Real-data corpora
curated from copyrighted textbooks are a private, optional dependency and are
**not** part of this repository (see [`project/reference/textbook-corpus.md`](project/reference/textbook-corpus.md)).

## Navigate

- [cpp/](cpp/): C++ source, headers, tests, fixtures, dependencies, and CMake.
- [r-package/](r-package/): `magmaanlab`, the compiled methods-developer R
  package (Rcpp bindings over the C++ core); build helpers are in `tools/`.
- [r-magmaan/](r-magmaan/): `magmaan`, the pure-R ordinary-user package
  (imports `magmaanlab`, no compiled code).
- [project/](project/): architecture, backlog, grammar, design, and validation.
- [experiments/](experiments/): showcases, replications, research, and engineering investigations.
- [benchmarks/](benchmarks/): shared benchmark harness.
- [external/](external/): optional source collections and reference material.
- `papers/` and `private/`: independent local repositories, excluded from magmaan.

Run `just configure` once to set up the `fast`/`dev`/`opt` build trees, then
`just build`, `just test`, `just check`, etc. from here, the repo root. CMake
presets live in `cpp/`; direct `cmake`/`ctest` preset commands should run from
that directory.
