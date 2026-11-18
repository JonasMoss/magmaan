"""Modal fan-out for the experiment-44 policy lane, one container per cell.

Reruns the 2026-10-29 supplement design (five models, normal/ig2, 30% MCAR/MAR,
n = 200/500/1000, 1000 reps) to add the generalized (sandwich) score test to
every geometry arm. Seeds depend on the full-grid cell id, so a single-cell
invocation reproduces its slice of the single-process run. Cell ids also
depend on the --n list, so every container runs all three sample sizes.

The image installs packages from a staged source tree (EXP44_STAGE, default
/tmp/exp44-robust-stage): `git archive` of the run commit for r-package,
r-magmaan, experiments/_support and this study, with the current
run_policy.R copied over it.

    modal run app.py --run-id smoke --reps 2 --only one_factor_6
    modal run --detach app.py --run-id robust-2026-11-18
    modal volume get exp44-policy-robust robust-2026-11-18 ./robust
"""

import os
from pathlib import Path
import modal

LANE = "experiments/research/banked/44-fiml-global-tests/lanes/policy"
MODELS = ["one_factor_6", "two_factor_fmg_10", "three_factor_15",
          "bifactor_12", "linear_growth_5"]
DISTRIBUTIONS = ["normal", "ig2"]
MISSINGNESS = ["mcar_30", "mar_30"]
NS = [200, 500, 1000]
CPU = 4

if modal.is_local():
    STAGE = Path(os.environ.get("EXP44_STAGE", "/tmp/exp44-robust-stage"))
    for sub in ("r-package", "r-magmaan", "experiments"):
        if not (STAGE / sub).is_dir():
            raise RuntimeError(f"missing staged source tree: {STAGE / sub}")

image = (
    modal.Image.from_registry("rocker/r-ver:4.6.1", add_python="3.11")
    .run_commands(
        "Rscript -e 'install.packages(c(\"Rcpp\",\"RcppEigen\",\"nloptr\"))'")
    .add_local_dir(str(STAGE / "r-package") if modal.is_local() else "/x",
                   "/build/magmaanlab", copy=True,
                   ignore=["**/*.o", "**/*.so", "**/*.a"])
    .run_commands("MAKEFLAGS=-j8 R CMD INSTALL /build/magmaanlab")
    .add_local_dir(str(STAGE / "r-magmaan") if modal.is_local() else "/x",
                   "/build/magmaan", copy=True)
    .run_commands("R CMD INSTALL /build/magmaan")
    .add_local_dir(str(STAGE / "experiments") if modal.is_local() else "/x",
                   "/exp/experiments", copy=True)
)

app = modal.App("exp44-policy-robust")
vol = modal.Volume.from_name("exp44-policy-robust", create_if_missing=True)


@app.function(image=image, volumes={"/vol": vol}, timeout=2 * 60 * 60,
              cpu=CPU, memory=4096, retries=2)
def run_cell(model: str, dist: str, miss: str, run_id: str,
             reps: int, commit: str) -> str:
    import subprocess
    name = f"{model}_{dist}_{miss}"
    out = f"/vol/{run_id}/cells/{name}"
    # The runner resumes from finished chunks and refuses a changed config,
    # so a preempted container can simply rerun the same command.
    cmd = ["Rscript", f"/exp/{LANE}/run_policy.R", "--models", model,
           "--distributions", dist, "--missingness", miss,
           "--n", ",".join(map(str, NS)),
           "--reps", str(reps), "--workers", str(CPU), "--results-dir", out]
    print("RUN", " ".join(cmd), flush=True)
    env = dict(os.environ, MAGMAAN_RUN_COMMIT=commit,
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run(cmd, check=True, env=env)
    vol.commit()
    return name


@app.local_entrypoint()
def main(run_id: str = "robust", reps: int = 1000, only: str = "",
         commit: str = "427c9570+robust-columns"):
    models = [m for m in MODELS if not only or m in only.split(",")]
    args = [(m, d, s, run_id, reps, commit)
            for m in models for d in DISTRIBUTIONS for s in MISSINGNESS]
    results = list(run_cell.starmap(args, return_exceptions=True))
    failed = [a[:3] for a, r in zip(args, results) if isinstance(r, Exception)]
    print(f"cells ok {len(args) - len(failed)}/{len(args)}")
    for f in failed:
        print("FAILED", f)
