#%%###########################################################################
###                     DATA SETUP - (Find True Parameters)                ###
##############################################################################

# pip install chime
# pip install lightgbm
# pip install torch

### Audio feedback signals Monte Carlo loop is done
#import chime
#chime.theme('pokemon')
#chime.theme('material')
#chime.theme('random')

from pathlib import Path
import math
import pickle
import json
import random
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import statsmodels.api as sm
from scipy.stats import norm, t as student_t
from scipy.optimize import minimize
from patsy import dmatrix

# Imputation libraries from the original ML Python code
from statsmodels.imputation.mice import MICEData
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler

import torch
import torch.nn as nn
import torch.optim as optim

# ================== R=1000 PRODUCTION EXECUTION (ADDED) ==================
# All statistical estimation, imputation, DGP and reporting functions below
# are unchanged from the SHA-256-verified December 2 integrated source.
import argparse
import hashlib
import importlib.metadata
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone

_PROD_SIMULATION = 2
_PROD_MAX_CASE = 6
_PROD_BASELINE_SHA256 = "13f0472b4a18d534f7ffa0392f922676e9423db725b754468a7fce466b97c66c"


def _prod_now():
    return datetime.now(timezone.utc).isoformat()


def _prod_atomic_write(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _prod_json(path, value):
    _prod_atomic_write(path, json.dumps(value, indent=2, allow_nan=False,
                                        default=str).encode("utf-8"))


def _prod_versions():
    names = ["numpy", "pandas", "scipy", "statsmodels", "scikit-learn",
             "lightgbm", "torch", "patsy", "matplotlib"]
    result = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not-found"
    return result


def _prod_cli():
    parser = argparse.ArgumentParser(
        description=f"Production Monte Carlo Simulation {_PROD_SIMULATION}: R=1000 by default. "
                    "Without --case, sequentially runs EVERY case with per-case checkpoints.")
    parser.add_argument("--case", type=int, default=None,
                        help=f"Single case [1..{_PROD_MAX_CASE}]. Omit for ALL cases.")
    parser.add_argument("--study-n", type=int, choices=[50, 100, 150], default=100,
                        help="Observations per study (default: 100).")
    parser.add_argument("--replications", type=int, default=1000,
                        help="Default 1000. Other values for smoke tests only.")
    parser.add_argument("--out-root", type=Path,
                        default=Path.cwd() / "ML_R1000_RESULTS",
                        help="Output root; creates Simulation#/n#/Case# directories.")
    parser.add_argument("--torch-threads", type=int, default=1,
                        help="Torch intra-op CPU threads (default: 1; not training epochs).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print planned work without running simulations.")
    args = parser.parse_args()
    if args.replications < 1 or args.torch_threads < 1:
        parser.error("--replications and --torch-threads must be positive integers")
    if args.case is not None and not (1 <= args.case <= _PROD_MAX_CASE):
        parser.error(f"--case must be between 1 and {_PROD_MAX_CASE}")
    args.out_root = args.out_root.expanduser().resolve()

    if args.case is None:
        print(f"Simulation {_PROD_SIMULATION}: all {_PROD_MAX_CASE} cases, "
              f"R={args.replications} for each, study n={args.study_n}.", flush=True)
        if args.dry_run:
            for c in range(1, _PROD_MAX_CASE + 1):
                print(args.out_root / f"Simulation{_PROD_SIMULATION}" /
                      f"n{args.study_n}" / f"Case{c}")
            raise SystemExit(0)
        for c in range(1, _PROD_MAX_CASE + 1):
            command = [sys.executable, "-u", str(Path(__file__).resolve()),
                       "--case", str(c), "--study-n", str(args.study_n),
                       "--replications", str(args.replications),
                       "--out-root", str(args.out_root),
                       "--torch-threads", str(args.torch_threads)]
            print(f"RUN CASE {c}/{_PROD_MAX_CASE}", flush=True)
            subprocess.run(command, check=True)
        print(f"ALL {_PROD_MAX_CASE} CASES COMPLETED", flush=True)
        raise SystemExit(0)

    if args.dry_run:
        print(f"DRY RUN | Simulation {_PROD_SIMULATION} | Case {args.case} | "
              f"study n={args.study_n} | replications={args.replications} | "
              f"torch threads={args.torch_threads}")
        print("Output directory:", args.out_root /
              f"Simulation{_PROD_SIMULATION}" / f"n{args.study_n}" /
              f"Case{args.case}")
        raise SystemExit(0)
    return args


_PROD_ARGS = _prod_cli()
torch.set_num_threads(_PROD_ARGS.torch_threads)
_PROD_OUT = (_PROD_ARGS.out_root / f"Simulation{_PROD_SIMULATION}" /
             f"n{_PROD_ARGS.study_n}" / f"Case{_PROD_ARGS.case}")
_PROD_OUT.mkdir(parents=True, exist_ok=True)
_PROD_CKPT = _PROD_OUT / "checkpoint_latest.pkl"
_PROD_PROGRESS = _PROD_OUT / "progress.json"
_PROD_MANIFEST = _PROD_OUT / "production_manifest.json"
_PROD_SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_PROD_START_TIME = time.monotonic()


def _prod_experiment_identity():
    gpu_names = ([torch.cuda.get_device_name(i)
                  for i in range(torch.cuda.device_count())]
                 if torch.cuda.is_available() else [])
    return {
        "simulation": _PROD_SIMULATION,
        "case": _PROD_ARGS.case,
        "study_n": _PROD_ARGS.study_n,
        "replications": _PROD_ARGS.replications,
        "source_sha256": _PROD_SCRIPT_SHA,
        "source_base_sha256": _PROD_BASELINE_SHA256,
        "torch_threads": _PROD_ARGS.torch_threads,
        "device_type": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu_names": gpu_names,
        "python": platform.python_version(),
        "package_versions": _prod_versions(),
    }


def _prod_prepare(mc, generator):
    identity = _prod_experiment_identity()
    if _PROD_MANIFEST.exists():
        previous = json.loads(_PROD_MANIFEST.read_text(encoding="utf-8"))
        for field, expected in identity.items():
            if previous.get(field) != expected:
                raise RuntimeError(
                    f"Existing output uses different {field}: {previous.get(field)!r} "
                    f"vs {expected!r}. Do NOT mix runs; choose a new --out-root or "
                    f"restore the original environment.")
        if previous.get("status") == "complete":
            expected_tables = [
                _PROD_OUT / f"Table_MC_results_(Case{_PROD_ARGS.case}).csv",
                _PROD_OUT / f"Table_MC_replicates_(Case{_PROD_ARGS.case}).csv",
            ]
            if all(p.exists() and p.stat().st_size for p in expected_tables):
                print("ALREADY COMPLETE. Skipping this case:", _PROD_OUT, flush=True)
                raise SystemExit(0)
    else:
        identity.update({"created_utc": _prod_now(), "status": "in_progress",
                         "methods": [key for key, _ in METHODS],
                         "models": list(MODELS),
                         "covariance_matrix": SIGMA.tolist(),
                         "true_betas": [float(b1True), float(b2True), float(b3True)],
                         "mi_imputations": M_IMPUTATIONS,
                         "miwae": {"latent_dim": 10, "train_K": 20,
                                   "impute_K": 1000, "epochs": 200,
                                   "lr": 0.001},
                         "diffusion_epochs": 500,
                         "mi_inference": "Rubin old finite-imputation degrees of freedom"})
        _prod_json(_PROD_MANIFEST, identity)

    if not _PROD_CKPT.exists():
        print(f"NEW RUN: simulation {_PROD_SIMULATION}, case {_PROD_ARGS.case}, "
              f"n={_PROD_ARGS.study_n}, R={_PROD_ARGS.replications}", flush=True)
        return 0

    with _PROD_CKPT.open("rb") as handle:
        checkpoint = pickle.load(handle)  # Only load your own trusted checkpoints.
    for field, expected in identity.items():
        if checkpoint.get("identity", {}).get(field) != expected:
            raise RuntimeError(f"Checkpoint {field} mismatch; refusing to resume.")
    mc.clear()
    mc.update(checkpoint["MC"])
    np.random.set_state(checkpoint["numpy_global"])
    generator.bit_generator.state = checkpoint["numpy_generator"]
    random.setstate(checkpoint["python_random"])
    torch.set_rng_state(checkpoint["torch_cpu"])
    if torch.cuda.is_available():
        cuda_states = checkpoint.get("torch_cuda_all")
        if cuda_states is None or len(cuda_states) != torch.cuda.device_count():
            raise RuntimeError("GPU RNG checkpoint missing or GPU count changed")
        torch.cuda.set_rng_state_all(cuda_states)
    completed = int(checkpoint["completed"])
    if not (0 <= completed <= _PROD_ARGS.replications):
        raise RuntimeError("Invalid completed-replication count in checkpoint")
    print(f"RESUMING at replication {completed+1} of "
          f"{_PROD_ARGS.replications} (completed {completed})", flush=True)
    return completed


def _prod_save(completed_index, mc, generator):
    complete = completed_index + 1
    identity = _prod_experiment_identity()
    state = {
        "identity": identity,
        "completed": complete,
        "MC": mc,
        "numpy_global": np.random.get_state(),
        "numpy_generator": generator.bit_generator.state,
        "python_random": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda_all": (torch.cuda.get_rng_state_all()
                           if torch.cuda.is_available() else None),
    }
    _prod_atomic_write(_PROD_CKPT,
                       pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL))
    nmodels = len(MODELS)
    valid = int(sum(bool(mc[m][model]["fit_valid"][j])
                    for m in mc for model in MODELS for j in range(complete)))
    failed = int(sum(bool(mc[m][model]["failed"][j])
                     for m in mc for model in MODELS for j in range(complete)))
    progress = {
        "simulation": _PROD_SIMULATION, "case": _PROD_ARGS.case,
        "study_n": _PROD_ARGS.study_n,
        "completed_replications": complete,
        "target_replications": _PROD_ARGS.replications,
        "expected_method_model_fits": complete * len(METHODS) * nmodels,
        "valid_model_fits": valid, "failed_model_fits": failed,
        "unresolved_fit_records": complete * len(METHODS) * nmodels - valid - failed,
        "elapsed_this_session_seconds": round(time.monotonic()-_PROD_START_TIME, 2),
        "checkpoint_utc": _prod_now(),
    }
    _prod_json(_PROD_PROGRESS, progress)
    print("CHECKPOINT", f"{complete}/{_PROD_ARGS.replications}",
          "valid_fits", valid, "failures", failed, flush=True)


def _prod_finalize(records, summary):
    nmodels = len(MODELS)
    nmethods = len(METHODS)
    expected_records = _PROD_ARGS.replications * nmodels * nmethods * 3
    if len(records) != expected_records:
        raise RuntimeError(f"Expected {expected_records} replicate coefficient rows, "
                           f"got {len(records)}")
    if len(summary) != nmodels * nmethods * 3:
        raise RuntimeError("Incorrect number of summary coefficient rows")
    if records["Replication"].nunique() != _PROD_ARGS.replications:
        raise RuntimeError("Output has incomplete replication IDs")
    if not records.groupby(["MethodCode", "Model", "Beta"]).size().eq(
            _PROD_ARGS.replications).all():
        raise RuntimeError("One or more method/model/beta result series is incomplete")
    if not (records["FitValid"] | records["Failed"]).all():
        raise RuntimeError("Unclassified method/model fit records detected")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != _PROD_SCRIPT_SHA:
        raise RuntimeError("The running source file changed during execution")
    manifest = json.loads(_PROD_MANIFEST.read_text(encoding="utf-8"))
    manifest["status"] = "complete"
    manifest["completed_utc"] = _prod_now()
    manifest["total_replication_coefficient_rows"] = len(records)
    manifest["valid_model_fits"] = int(records.loc[
        records.Beta == "Beta 1", "FitValid"].sum())
    manifest["failed_model_fits"] = int(records.loc[
        records.Beta == "Beta 1", "Failed"].sum())
    _prod_json(_PROD_MANIFEST, manifest)
    print(f"COMPLETE: Simulation {_PROD_SIMULATION} Case {_PROD_ARGS.case}: "
          f"R={_PROD_ARGS.replications}, "
          f"{manifest['valid_model_fits']} valid model fits, "
          f"{manifest['failed_model_fits']} failed fits", flush=True)
# ================= END R=1000 EXECUTION SCAFFOLDING ========================



def fit_fixed_gaussian(formula, data):
    """Gaussian fixed-effects model with ML-scaled covariance."""
    fit = smf.ols(formula, data=data).fit()
    resid = np.asarray(fit.resid, dtype=float)
    sigma2_ml = np.mean(resid ** 2)

    # Match the likelihood-based Gaussian setup used previously:
    # Var(beta_hat) = sigma^2_ML (X'X)^(-1), where sigma^2_ML = RSS / n.
    cov_ml = np.asarray(fit.normalized_cov_params) * sigma2_ml
    se_ml = pd.Series(
        np.sqrt(np.diag(cov_ml)),
        index=fit.params.index,
        dtype=float,
    )

    return {
        "fit": fit,
        "resid": resid,
        "y": np.asarray(fit.model.endog, dtype=float),
        "coef": fit.params,
        "se": se_ml,
        "resid_var": sigma2_ml,
    }


def fit_random_intercept_gaussian(formula, data, group_col):
    """Gaussian random-intercept model fit by ML (REML=False)."""
    
    model = smf.mixedlm(
        formula,
        data=data,
        groups=data[group_col],
        re_formula="1",
    )

    fit = model.fit(
        reml=False,
        method="lbfgs",
        disp=False
    )

    # Outcome used by the fitted model
    y_model = np.asarray(fit.model.endog, dtype=float)

    # Fixed-effect coefficient estimates
    coef = fit.fe_params

    # Fixed-effect standard errors
    se = fit.bse_fe

    # Gaussian residual/error variance
    resid_var = float(fit.scale)

    # ----------------------------------------------------------
    # Conditional residuals
    #
    # Normally, fit.resid = y - fitted values, where fitted values
    # include both the fixed effects and predicted random effects.
    #
    # If the random-intercept variance is estimated at zero,
    # statsmodels cannot invert cov_re to predict the random effects.
    # In that boundary case, the random effects are zero, so the
    # appropriate limiting residual is y - X*beta.
    # ----------------------------------------------------------

    try:

        resid = np.asarray(fit.resid, dtype=float)

    except ValueError as e:

        if "singular covariance structure" in str(e):

            fixed_fitted = (
                np.asarray(fit.model.exog, dtype=float)
                @ np.asarray(fit.fe_params, dtype=float)
            )

            resid = y_model - fixed_fitted

        else:
            raise

    return {
        "fit": fit,
        "resid": resid,
        "y": y_model,
        "coef": coef,
        "se": se,
        "resid_var": resid_var,
    }

class MethodFailure(Exception):
    """A missing-data method failed numerically: recorded, never repaired."""


# Analysis models: right-hand side and random-intercept group (None = OLS).
# No year column in this design, so there is no FEt model.
MODEL_SPECS = {
    "RE": ("x1 + x2 + x3", "paper"),
    "FE": ("x1 + x2 + x3 + C(paper)", None),
}


def fit_analysis_model(model_name, data):
    """Fit one analysis model to a complete dataset."""
    rhs, group_col = MODEL_SPECS[model_name]
    if group_col is None:
        return fit_fixed_gaussian(f"y ~ {rhs}", data)
    return fit_random_intercept_gaussian(f"y ~ {rhs}", data, group_col)


def pool_rubin(outputs):
    """Rubin's variance and old finite-M degrees of freedom (not Barnard-Rubin)."""
    M = len(outputs)
    if M < 2:
        raise MethodFailure("At least two completed datasets are needed for Rubin pooling")
    coefs = pd.DataFrame([o["coef"] for o in outputs])
    within = pd.DataFrame([o["se"] ** 2 for o in outputs]).mean()
    between = coefs.var(ddof=1)
    total = within + (1 + 1 / M) * between
    if not np.isfinite(total.to_numpy()).all() or (total <= 0).any():
        raise MethodFailure("Rubin total variance is not finite and positive")
    # Rubin's conventional old degrees of freedom, (M-1)*(1+1/r)^2,
    # r = (1+1/M)*B/Ubar. Zero between-imputation variance gives df=infinity.
    degrees = pd.Series(np.inf, index=coefs.columns, dtype=float)
    positive_B = between > 0
    if positive_B.any():
        degrees[positive_B] = (M - 1) * (
            1 + within[positive_B] / ((1 + 1 / M) * between[positive_B])
        ) ** 2
    return {
        "fit": None,
        "resid": np.concatenate([o["resid"] for o in outputs]),
        "y": np.concatenate([o["y"] for o in outputs]),
        "coef": coefs.mean(),
        "se": np.sqrt(total),
        "df": degrees,
        "resid_var": np.mean([o["resid_var"] for o in outputs]),
    }


def fit_fiml_gaussian(rhs, data, group_col=None):
    """Gaussian FIML with x1 missing at random.

    Joint model: y | x, g is the analysis model (with a random intercept for
    group_col if given) and x1 | x2, x3 ~ N(W gamma, tau^2). Rows with x1
    missing contribute y | x2, x3, g with x1 integrated out: mean X beta with
    x1 -> W gamma, variance sigma^2 + beta_x1^2 tau^2. Fit by trust-region
    Newton; SEs from the inverse observed-data information.
    """
    x1 = data["x1"].to_numpy(dtype=float)
    miss = np.isnan(x1)
    obs = ~miss
    y = data["y"].to_numpy(dtype=float)

    # x1 is set to 0 where missing; those rows get beta_x1 * W gamma instead.
    design = dmatrix(
        rhs, data.assign(x1=np.where(miss, 0.0, x1)), return_type="dataframe"
    )
    X = design.to_numpy()
    names = design.columns
    ix1 = names.get_loc("x1")
    W = np.column_stack([
        np.ones(len(data)),
        data["x2"].to_numpy(dtype=float),
        data["x3"].to_numpy(dtype=float),
    ])
    p, q = X.shape[1], W.shape[1]

    # Start values: regression imputation of x1, then OLS.
    gamma0 = np.linalg.lstsq(W[obs], x1[obs], rcond=None)[0]
    tau2_0 = np.mean((x1[obs] - W[obs] @ gamma0) ** 2)
    X0 = X.copy()
    X0[miss, ix1] = W[miss] @ gamma0
    beta0 = np.linalg.lstsq(X0, y, rcond=None)[0]
    resid0 = y - X0 @ beta0

    if group_col is None:
        theta0 = np.concatenate([
            beta0, gamma0, [np.log(np.mean(resid0 ** 2)), np.log(tau2_0)]
        ])
    else:
        group_idx, group_labels = pd.factorize(data[group_col])
        n_groups = len(group_labels)
        group_mean = np.bincount(group_idx, resid0) / np.bincount(group_idx)
        within0 = resid0 - group_mean[group_idx]
        theta0 = np.concatenate([
            beta0, gamma0,
            [np.log(np.mean(within0 ** 2)), np.log(tau2_0),
             np.log(max(np.var(group_mean), 1e-3))],
        ])
        g_t = torch.as_tensor(group_idx)

    as_t = lambda a: torch.as_tensor(a, dtype=torch.float64)
    X_t, W_t, y_t = as_t(X), as_t(W), as_t(y)
    miss_t = as_t(miss.astype(float))
    obs_idx = torch.as_tensor(np.flatnonzero(obs))
    x1_obs_t = as_t(x1[obs])
    log2pi = math.log(2 * math.pi)

    def negloglik(theta):
        beta = theta[:p]
        gamma = theta[p:p + q]
        sigma2 = torch.exp(theta[p + q])
        tau2 = torch.exp(theta[p + q + 1])
        b1 = beta[ix1]

        x1_mean = W_t @ gamma
        mu = X_t @ beta + miss_t * b1 * x1_mean
        d = sigma2 + miss_t * b1 ** 2 * tau2
        e = y_t - mu

        u = x1_obs_t - x1_mean[obs_idx]
        nll = 0.5 * torch.sum(log2pi + torch.log(tau2) + u ** 2 / tau2)
        nll = nll + 0.5 * torch.sum(log2pi + torch.log(d) + e ** 2 / d)

        if group_col is not None:
            # Random intercept: Sigma_g = D_g + psi 11', via Sherman-Morrison.
            psi = torch.exp(theta[p + q + 2])
            zeros = torch.zeros(n_groups, dtype=torch.float64)
            a = zeros.index_add(0, g_t, 1 / d)
            b = zeros.index_add(0, g_t, e / d)
            nll = nll + 0.5 * torch.sum(
                torch.log1p(psi * a) - psi * b ** 2 / (1 + psi * a)
            )
        return nll

    def fun(theta):
        theta_t = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
        value = negloglik(theta_t)
        grad, = torch.autograd.grad(value, theta_t)
        return value.item(), grad.numpy()

    def hess(theta):
        theta_t = torch.tensor(theta, dtype=torch.float64)
        return torch.autograd.functional.hessian(negloglik, theta_t).numpy()

    res = minimize(fun, theta0, jac=True, hess=hess, method="trust-exact")
    if not np.isfinite(res.x).all():
        raise MethodFailure(f"FIML produced non-finite parameters: {res.message}")

    try:
        cov = np.linalg.inv(hess(res.x))
    except np.linalg.LinAlgError:
        raise MethodFailure("FIML information matrix is singular")
    var_beta = np.diag(cov)[:p]
    if not (np.isfinite(var_beta).all() and (var_beta > 0).all()):
        raise MethodFailure("FIML information matrix is not positive definite")

    # Converged when the Newton decrement g' H^-1 g (twice the remaining
    # attainable log-likelihood gain) is negligible. trust-exact's own gtol
    # can stall at floating-point precision on a log-likelihood of ~1e4.
    grad = fun(res.x)[1]
    decrement = grad @ cov @ grad
    if not (np.isfinite(decrement) and 0 <= decrement < 1e-8):
        raise MethodFailure(
            f"FIML did not converge (Newton decrement {decrement:.2e}): {res.message}"
        )

    beta = res.x[:p]
    gamma = res.x[p:p + q]
    sigma2 = np.exp(res.x[p + q])
    tau2 = np.exp(res.x[p + q + 1])

    # Residuals over rows with observed x1; conditional on the predicted
    # random intercepts for RE, as in fit_random_intercept_gaussian.
    resid = y - X @ beta
    if group_col is not None:
        psi = np.exp(res.x[p + q + 2])
        d = sigma2 + miss * beta[ix1] ** 2 * tau2
        e = y - (X @ beta + miss * beta[ix1] * (W @ gamma))
        a = np.bincount(group_idx, 1 / d)
        b = np.bincount(group_idx, e / d)
        resid = resid - (psi * b / (1 + psi * a))[group_idx]

    return {
        "fit": res,
        "resid": resid[obs],
        "y": y[obs],
        "coef": pd.Series(beta, index=names),
        "se": pd.Series(np.sqrt(var_beta), index=names),
        "resid_var": sigma2,
    }


def fit_fiml_model(model_name, data):
    """Fit one analysis model by FIML to data with x1 missing."""
    rhs, group_col = MODEL_SPECS[model_name]
    return fit_fiml_gaussian(rhs, data, group_col)


### Start by setting up variance covariance matrix (presumed the same for all studies)

# matrix syntax: (TL, BL, TR, BR)
S00 = np.array([[1, 0.5], [0.5, 1]])                    # top left
# Corrected from validated R column-wise covariance setup.
S01 = np.array([[0.25, 0.20], [0.00, 0.10]])                 # top right
S10 = S01.T                                              # bottom left
S11 = np.array([[1, 0.1], [0.1, 1]])                    # bottom right

SIGMA = np.block([[S00, S01], [S10, S11]])               # VarCov matrix

# Elements used to calculate the true parameters
varY = S00[0, 0]
covY = SIGMA[1:len(SIGMA[0, :]), 0:1]
covX = SIGMA[1:len(SIGMA[0, :]), 1:len(SIGMA[0, :])]
  # the length() extracts the length of one row
trueBetas = np.linalg.solve(covX, covY)

### The true parameters
sig2True = varY - covY.T @ trueBetas                     # Omega
b1True = trueBetas[0, 0]
b2True = trueBetas[1, 0]
b3True = trueBetas[2, 0]

R2True = 1 - sig2True/varY  #Not used due to issues with how R2 is measured for fixed vs random vs mixed effects

##############################################################################
###                       DATA SETUP - (Generate the data)                 ###
##############################################################################

#HOW THE DATA IS GENERATED
  #-Each (country) has 1 study ran per year for 5 years
  #-Heterogeneity in countries is captured by the different mean value for each country
  #-Heterogeneity in time is captured by the trend in y=y+0.5*i

# Note: tidyverse functionality will be handled by pandas

# Means
mu_x1 = 1
mu_x2 = 0.5
mu_x3 = 1.5

#####################################
### SPECIFY SIMULATION PARAMETERS ###
#####################################

# Monte Carlo iterations
#N = 1000
#N = 10
#
N = _PROD_ARGS.replications

# Sample size per study
#n = 50
#
n = _PROD_ARGS.study_n
#n = 150

numStudies = 75
case = _PROD_ARGS.case  # Original case selection; no DGP changes

# Odd-numbered cases: smaller study effects.
# Even-numbered cases: larger study effects.
if case in [1, 3, 5]:
    study_effect = "small"
elif case in [2, 4, 6]:
    study_effect = "large"

# MCAR missingness percentage by case pair.
if case in [1, 2]:
    missingness = 5
elif case in [3, 4]:
    missingness = 15
elif case in [5, 6]:
    missingness = 30
    

# Large-N-adjusted alpha, kept consistent with previous work
#if numYears == 5 and numCountries == 15:
if n == 50:
    alphaLevel = 0.00005
elif n == 100:
    alphaLevel = 0.000005
elif n == 150:
    alphaLevel = 0.000001



#%%###########################################################################
###                         SET UP (for MONTE CARLO)                       ###
##############################################################################

# Reproducibility across the DGP, missingness draws, and ML methods.
np.random.seed(42)
random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

rng = np.random.default_rng(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size_default = 128
eps = 1e-8

# Method names retained from the original ML code.
METHODS = [
    ("CCA", "cca"),
    ("MI", "mi"),
    ("LH", "lh"),
    ("RF", "rf"),
    ("LGBM", "lgb"),
    ("MLP", "mlp"),
    ("VAE", "vae"),
    ("GAIN", "gae"),
    ("DIF", "dif"),
]
METHOD_LABELS = {
    "CCA": "CCA",
    "MI": "Multiple Imputation (Rubin)",
    "LH": "Likelihood (FIML)",
    "RF": "Random Forest",
    "LGBM": "LGBM",
    "MLP": "MLP",
    "VAE": "MIWAE (single imputation)",
    "GAIN": "GAE",
    "DIF": "Diffusion",
}

# The ML paper's original model set is retained. The extra JMP models are not
# added here because this paper compares missing-data methods under these two
# specifications.
MODELS = ["RE", "FE"]
MODEL_LABELS = {
    "RE": "Study Random Effects",
    "FE": "Study Fixed Effects",
}


def _empty_model_store():
    """Replication-level results, missing values, and explicit failure provenance."""
    out = {}
    for beta_num in range(4):
        for prefix in ("beta", "SE_beta", "DF_beta", "CIlo_beta", "CIhi_beta"):
            out[f"{prefix}{beta_num}"] = np.full(N, np.nan)
    out["failed"] = np.zeros(N, dtype=bool)
    out["fit_attempted"] = np.zeros(N, dtype=bool)
    out["fit_valid"] = np.zeros(N, dtype=bool)
    out["fit_converged"] = np.zeros(N, dtype=bool)
    out["failure_reason"] = np.full(N, "", dtype=object)
    for key in ("rep_resid_var", "rep_resid_mse", "rep_resid_rmse",
                "rep_resid_mae", "rep_resid_mpe", "rep_resid_mape"):
        out[key] = np.full(N, np.nan)
    for x_num in range(1, 4):
        for prefix in ("rep_sqerr_x", "rep_abserr_x", "rep_pcterr_x", "rep_abspcterr_x"):
            out[f"{prefix}{x_num}"] = np.full(N, np.nan)
    return out


MC = {
    method_key: {
        model_name: _empty_model_store()
        for model_name in MODELS
    }
    for method_key, _ in METHODS
}


def store_model_results(store, model_output, k):
    """Store a statistically valid result, with MI-specific finite-M t intervals."""
    resid = np.asarray(model_output["resid"], dtype=float)
    y_model = np.asarray(model_output["y"], dtype=float)
    coef = model_output["coef"]
    se = model_output["se"]
    fit = model_output["fit"]
    converged = bool(getattr(fit, "converged", True))
    store["fit_converged"][k] = converged
    if not converged:
        raise MethodFailure("analysis model did not converge")

    coef_names = ["Intercept", "x1", "x2", "x3"]
    true_vals = [np.nan, b1True, b2True, b3True]
    estimates = np.array([float(coef[name]) for name in coef_names])
    std_errors = np.array([float(se[name]) for name in coef_names])
    df_info = model_output.get("df")
    degrees = np.array([float(df_info[name]) for name in coef_names]) if df_info is not None else np.full(4, np.inf)

    if not (np.isfinite(estimates).all() and np.isfinite(std_errors).all()
            and (std_errors > 0).all()
            and ((np.isinf(degrees) | (np.isfinite(degrees) & (degrees > 0))).all())
            and np.isfinite(resid).all() and np.isfinite(y_model).all()
            and np.isfinite(float(model_output["resid_var"]))):
        raise MethodFailure("non-finite coefficient, SE, residual, or invalid degrees of freedom")

    # Retain the original residual definitions and interpretation.
    store["rep_resid_mse"][k] = np.mean(resid ** 2)
    store["rep_resid_rmse"][k] = np.sqrt(np.mean(resid ** 2))
    store["rep_resid_mae"][k] = np.mean(np.abs(resid))
    store["rep_resid_mpe"][k] = np.mean(resid / y_model)
    store["rep_resid_mape"][k] = np.mean(np.abs(resid / y_model))
    store["rep_resid_var"][k] = model_output["resid_var"]

    for beta_num, (estimate, err, df) in enumerate(zip(estimates, std_errors, degrees)):
        store[f"beta{beta_num}"][k] = estimate
        store[f"SE_beta{beta_num}"][k] = err
        store[f"DF_beta{beta_num}"][k] = df
        critical = student_t.ppf(0.975, df) if np.isfinite(df) else norm.ppf(0.975)
        store[f"CIlo_beta{beta_num}"][k] = estimate - critical * err
        store[f"CIhi_beta{beta_num}"][k] = estimate + critical * err
        if beta_num > 0:
            truth = true_vals[beta_num]
            store[f"rep_sqerr_x{beta_num}"][k] = (estimate - truth) ** 2
            store[f"rep_abserr_x{beta_num}"][k] = abs(estimate - truth)
            store[f"rep_pcterr_x{beta_num}"][k] = (estimate - truth) / truth
            store[f"rep_abspcterr_x{beta_num}"][k] = abs(store[f"rep_pcterr_x{beta_num}"][k])
    store["fit_valid"][k] = True



### SET UP - IMPUTATION ###

# Columns every imputer sees. IDs never enter an imputer as numbers: group
# structure enters through paper means of the fully observed variables,
# which exist even for papers whose x1 is entirely missing.
IMP_COLS = ["y", "x1", "x2", "x3", "ybar", "x2bar", "x3bar"]

# Rubin-pooled MI. With x1 the only incomplete variable, each MICE cycle is
# an independent draw, so the burn-in is only a safeguard.
M_IMPUTATIONS = 20
MI_BURNIN = 5


def build_imputation_frame(X, y):
    """Outcome, covariates, paper means, and the untouched ID columns."""
    base = pd.DataFrame({
        "y": np.asarray(y, dtype=float),
        "x1": X["x.1"].to_numpy(dtype=float),
        "x2": X["x.2"].to_numpy(dtype=float),
        "x3": X["x.3"].to_numpy(dtype=float),
        "paper": X["paper"].to_numpy(),
    })

    by_paper = base.groupby("paper")
    base["ybar"] = by_paper["y"].transform("mean")
    base["x2bar"] = by_paper["x2"].transform("mean")
    base["x3bar"] = by_paper["x3"].transform("mean")

    return base


def complete_from_imputed(base, imputed):
    """Restore observed entries from the original data and reattach the IDs.

    Masking by multiplication is not enough (0 * NaN is NaN), so observed
    entries are copied back explicitly. Non-finite imputations are failures.
    """
    original = base[IMP_COLS].to_numpy(dtype=float)
    observed_mask = ~np.isnan(original)

    completed = np.asarray(imputed, dtype=float).copy()
    completed[observed_mask] = original[observed_mask]

    if not np.isfinite(completed).all():
        raise MethodFailure("non-finite imputed values")

    out = base.copy()
    out[IMP_COLS] = completed
    return out


# ----------------------------------------------------------------
# MI (MICE: OLS with parameter draws + predictive mean matching)
# ----------------------------------------------------------------
def impute_mi(base):
    """Return M completed datasets for Rubin pooling."""
    imp = MICEData(base[IMP_COLS].copy())
    for _ in range(MI_BURNIN):
        imp.update_all()

    completed = []
    for _ in range(M_IMPUTATIONS):
        imp.update_all()
        completed.append(
            complete_from_imputed(base, imp.data[IMP_COLS].to_numpy())
        )

    return completed


# ----------------------------------------------------------------
# RF / LGBM
# ----------------------------------------------------------------
def impute_iterative(base, estimator):
    imputer = IterativeImputer(estimator=estimator, max_iter=10, random_state=0)
    return complete_from_imputed(base, imputer.fit_transform(base[IMP_COLS]))


# ----------------------------------------------------------------
# MLP Imputer
# ----------------------------------------------------------------
def impute_mlp(base):
    target_col = "x1"
    feature_cols = [c for c in IMP_COLS if c != target_col]
    data = base[IMP_COLS]

    train_mask = data[target_col].notna().to_numpy()

    X_train = data.loc[train_mask, feature_cols].to_numpy()
    y_train = data.loc[train_mask, target_col].to_numpy().reshape(-1, 1)
    X_missing = data.loc[~train_mask, feature_cols].to_numpy()

    x_scaler = StandardScaler()
    X_train = x_scaler.fit_transform(X_train)

    if len(X_missing) > 0:
        X_missing = x_scaler.transform(X_missing)

    y_scaler = StandardScaler()
    y_train = y_scaler.fit_transform(y_train)

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)

    class MLPImputer(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 16),
                nn.ReLU(),
                nn.Linear(16, 1)
            )
        def forward(self, x):
            return self.net(x)

    model = MLPImputer(input_dim=X_train.shape[1])

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    ###n_epochs = 200
    n_epochs = 100
    batch_size = 128

    for epoch in range(n_epochs):
        idx = torch.randperm(X_train.size(0))
        for i in range(0, X_train.size(0), batch_size):
            batch_idx = idx[i:i+batch_size]
            xb, yb = X_train[batch_idx], y_train[batch_idx]

            loss = criterion(model(xb), yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()

    imputed = data.to_numpy(dtype=float).copy()

    if len(X_missing) > 0:
        X_missing_t = torch.tensor(X_missing, dtype=torch.float32)

        with torch.no_grad():
            preds_scaled = model(X_missing_t).numpy()

        preds = y_scaler.inverse_transform(preds_scaled)
        imputed[~train_mask, IMP_COLS.index(target_col)] = preds.ravel()

    return complete_from_imputed(base, imputed)


# ----------------------------------------------------------------
# VAE / MIWAE Imputer
# ----------------------------------------------------------------
def impute_vae(base):
    """MIWAE: the importance-weighted bound is computed on observed entries only."""
    data = base[IMP_COLS].to_numpy(dtype=float)
    observed = ~np.isnan(data)

    # StandardScaler ignores NaN when fitting. Missing entries get a placeholder
    # of 0 as encoder input; they never enter the likelihood.
    scaler = StandardScaler().fit(data)
    data_scaled = np.where(observed, scaler.transform(data), 0.0)

    X_tensor = torch.tensor(data_scaled, dtype=torch.float32, device=device)
    observed_t = torch.tensor(observed, device=device)

    n_rows, input_dim = X_tensor.shape
    latent_dim = 10
    n_importance = 20           # K in the training bound
    n_importance_impute = 1000  # importance samples for the imputation estimate
    n_epochs = 200
    lr = 1e-3
    batch_size = min(batch_size_default, n_rows)

    hidden_dim = 128

    encoder = nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, 2 * latent_dim)
    ).to(device)

    # Student-t decoder (location, scale, degrees of freedom), as in the paper.
    decoder = nn.Sequential(
        nn.Linear(latent_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, 3 * input_dim)
    ).to(device)

    prior = torch.distributions.Normal(
        torch.zeros(latent_dim, device=device), torch.ones(latent_dim, device=device)
    )

    def log_weights(x, m, K):
        """Importance log-weights log p(x_obs|z) + log p(z) - log q(z|x), shape (K, n),
        and the decoder means E[x|z], shape (K, n, input_dim)."""
        enc = encoder(x)
        q = torch.distributions.Normal(
            enc[:, :latent_dim], nn.functional.softplus(enc[:, latent_dim:]) + 1e-4
        )
        z = q.rsample((K,))

        dec = decoder(z)
        p_x = torch.distributions.StudentT(
            df=nn.functional.softplus(dec[..., 2 * input_dim:]) + 3,
            loc=dec[..., :input_dim],
            scale=nn.functional.softplus(dec[..., input_dim:2 * input_dim]) + 1e-3
        )
        log_px = torch.where(m, p_x.log_prob(x), torch.zeros((), device=device)).sum(-1)

        log_w = log_px + prior.log_prob(z).sum(-1) - q.log_prob(z).sum(-1)
        return log_w, p_x.loc

    optimizer = optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=lr)

    for epoch in range(n_epochs):
        idx = torch.randperm(n_rows, device=device)
        for i in range(0, n_rows, batch_size):
            batch_idx = idx[i:i+batch_size]

            log_w, _ = log_weights(X_tensor[batch_idx], observed_t[batch_idx], n_importance)
            bound = torch.logsumexp(log_w, dim=0) - math.log(n_importance)
            loss = -torch.mean(bound)
            if not torch.isfinite(loss):
                raise MethodFailure("MIWAE training loss is non-finite")

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # Single imputation: E[x_mis | x_obs] by self-normalised importance sampling.
    encoder.eval()
    decoder.eval()
    X_imputed = X_tensor.clone()
    with torch.no_grad():
        for i in range(0, n_rows, batch_size):
            x = X_tensor[i:i+batch_size]
            m = observed_t[i:i+batch_size]
            log_w, means = log_weights(x, m, n_importance_impute)
            weights = torch.softmax(log_w, dim=0).unsqueeze(-1)
            x_hat = torch.sum(weights * means, dim=0)
            X_imputed[i:i+batch_size] = torch.where(m, x, x_hat)

    if not torch.isfinite(X_imputed).all():
        raise MethodFailure("MIWAE produced non-finite imputations")

    imputed = scaler.inverse_transform(X_imputed.cpu().numpy())
    return complete_from_imputed(base, imputed)


# ----------------------------
# GAIN Imputer
# ----------------------------
def impute_gain(base):
    data = base[IMP_COLS].to_numpy(dtype=np.float32)

    missing_mask = np.isnan(data)
    mask = (~missing_mask).astype(np.float32)

    # Fill missing values with column means for initialization
    col_means = np.nanmean(data, axis=0)
    data_filled = np.where(missing_mask, col_means, data)

    # Scale to [0,1] for GAN
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data_filled)

    X_tensor = torch.tensor(data_scaled, dtype=torch.float32, device=device)
    M_tensor = torch.tensor(mask, dtype=torch.float32, device=device)
    observed_t = M_tensor.bool()

    n_rows, input_dim = X_tensor.shape

    hint_rate = 0.9
    alpha = 100
    n_epochs = 200
    lr = 1e-3
    batch_size = min(batch_size_default, n_rows)
    eps = 1e-8  # for numerical stability

    hidden_dim = 128

    class Generator(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, input_dim),
                nn.Sigmoid()
            )
        def forward(self, x, m):
            return self.net(torch.cat([x, m], dim=1))

    class Discriminator(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, input_dim),
                nn.Sigmoid()
            )
        def forward(self, x, h):
            return self.net(torch.cat([x, h], dim=1))

    G = Generator(input_dim).to(device)
    D = Discriminator(input_dim).to(device)

    G_optimizer = optim.Adam(G.parameters(), lr=lr)
    D_optimizer = optim.Adam(D.parameters(), lr=lr)

    # Training loop
    for epoch in range(n_epochs):
        idx = torch.randperm(n_rows)
        for i in range(0, n_rows, batch_size):
            batch_idx = idx[i:i+batch_size]
            X_batch = X_tensor[batch_idx]
            M_batch = M_tensor[batch_idx]

            # The adversarial loss is averaged over missing entries, so a
            # batch without any has nothing to train on.
            n_missing = torch.sum(1 - M_batch)
            if n_missing.item() == 0:
                continue

            Z = torch.rand_like(X_batch)
            X_hat = torch.where(M_batch.bool(), X_batch, Z)

            G_sample = G(X_hat, M_batch)
            X_tilde = torch.where(M_batch.bool(), X_batch, G_sample)

            B = torch.bernoulli(torch.full(M_batch.shape, hint_rate, device=device))
            H = B * M_batch + 0.5 * (1 - B)

            # Train Discriminator
            D_prob = D(X_tilde.detach(), H)
            D_loss = -torch.mean(
                M_batch * torch.log(D_prob + eps) +
                (1 - M_batch) * torch.log(1 - D_prob + eps)
            )
            if not torch.isfinite(D_loss):
                raise MethodFailure("GAIN discriminator loss is non-finite")
            D_optimizer.zero_grad()
            D_loss.backward()
            D_optimizer.step()

            # Train Generator
            D_prob = D(X_tilde, H)
            G_loss_adv = -torch.sum((1 - M_batch) * torch.log(D_prob + eps)) / n_missing
            G_loss_mse = torch.mean((M_batch * X_batch - M_batch * G_sample)**2) / torch.mean(M_batch)
            G_loss = G_loss_adv + alpha * G_loss_mse
            if not torch.isfinite(G_loss):
                raise MethodFailure("GAIN generator loss is non-finite")

            G_optimizer.zero_grad()
            G_loss.backward()
            G_optimizer.step()

    # Imputation
    G.eval()
    with torch.no_grad():
        Z = torch.rand_like(X_tensor)
        X_hat = torch.where(observed_t, X_tensor, Z)
        G_sample = G(X_hat, M_tensor)
        X_imputed = torch.where(observed_t, X_tensor, G_sample)

    if not torch.isfinite(X_imputed).all():
        raise MethodFailure("GAIN produced non-finite imputations")

    # Back to numpy and original scale
    imputed = scaler.inverse_transform(X_imputed.cpu().numpy())
    return complete_from_imputed(base, imputed)


# ----------------------------
# Diffusion Imputer (DDPM-style)
# ----------------------------
def impute_diffusion(base):
    """Impute x1, training on observed x1 values that are temporarily hidden."""
    data = base[IMP_COLS].to_numpy(dtype=float)
    miss_col = IMP_COLS.index("x1")

    # x1 masks: originally observed and originally missing. The third mask,
    # observed values hidden as training targets, is drawn per batch below.
    observed_x1 = ~np.isnan(data[:, miss_col])
    missing_x1 = ~observed_x1

    # StandardScaler ignores NaN when fitting. Missing x1 gets a placeholder
    # that is always masked out and never used as a target.
    scaler_dif = StandardScaler().fit(data)
    data_scaled = scaler_dif.transform(data)
    data_scaled[missing_x1, miss_col] = 0.0

    X_tensor = torch.tensor(data_scaled, dtype=torch.float32, device=device)
    observed_t = torch.tensor(observed_x1, device=device)
    missing_t = ~observed_t

    n_rows, dim = X_tensor.shape
    T = 100
    beta_start = 1e-4
    beta_end = 0.02

    lr = 1e-3
    n_epochs = 500
    batch_size = min(batch_size_default, n_rows)
    hide_rate = 0.5  # share of observed x1 hidden per batch as training targets

    betas = torch.linspace(beta_start, beta_end, T, device=device)
    alphas = 1. - betas
    alpha_bars = torch.cumprod(alphas, dim=0)


    class TimeEmbedding(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.lin = nn.Linear(1, dim)
        def forward(self, t):
            return torch.relu(self.lin(t.unsqueeze(-1)))

    hidden_dim = 128

    class DiffusionModel(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.time_embed = TimeEmbedding(16)
            self.net = nn.Sequential(
                nn.Linear(dim + dim + 16, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, dim)
            )
        def forward(self, x, t, m):
            t_embed = self.time_embed(t)
            return self.net(torch.cat([x, m, t_embed], dim=1))


    model = DiffusionModel(dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(n_epochs):
        idx = torch.randperm(n_rows, device=device)
        for i in range(0, n_rows, batch_size):
            batch_idx = idx[i:i+batch_size]
            x0 = X_tensor[batch_idx]
            observed = observed_t[batch_idx]

            hidden = observed & (torch.rand(len(batch_idx), device=device) < hide_rate)
            n_eligible = hidden.sum()
            if n_eligible.item() == 0:
                continue
            visible = observed & ~hidden

            # Only visible x1 counts as conditioning information; hidden and
            # originally missing x1 are both masked, but only hidden x1 is scored.
            m = torch.ones_like(x0)
            m[:, miss_col] = visible.float()

            t = torch.randint(0, T, (len(batch_idx),), device=device)
            alpha_bar = alpha_bars[t]
            noise = torch.randn(len(batch_idx), device=device)

            xt = x0.clone()
            noised = torch.sqrt(alpha_bar) * x0[:, miss_col] + torch.sqrt(1 - alpha_bar) * noise
            xt[:, miss_col] = torch.where(visible, x0[:, miss_col], noised)

            noise_pred = model(xt, t.float()/T, m)[:, miss_col]
            loss = torch.sum(hidden.float() * (noise - noise_pred)**2) / n_eligible
            if not torch.isfinite(loss):
                raise MethodFailure("diffusion training loss is non-finite")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()

    M_sample = torch.ones_like(X_tensor)
    M_sample[:, miss_col] = observed_t.float()

    with torch.no_grad():
        x = X_tensor.clone()
        x[missing_t, miss_col] = torch.randn(int(missing_t.sum()), device=device)
        for t in reversed(range(T)):
            t_tensor = torch.full((n_rows,), t, device=device)
            noise_pred = model(x, t_tensor.float()/T, M_sample)[:, miss_col]
            x1 = (1 / torch.sqrt(alphas[t])) * (
                x[:, miss_col] - (betas[t] / torch.sqrt(1 - alpha_bars[t])) * noise_pred
            )
            if t > 0:
                x1 = x1 + torch.sqrt(betas[t]) * torch.randn_like(x1)
            x[:, miss_col] = torch.where(missing_t, x1, X_tensor[:, miss_col])

    if not torch.isfinite(x).all():
        raise MethodFailure("diffusion sampling produced non-finite values")

    imputed = scaler_dif.inverse_transform(x.cpu().numpy())
    return complete_from_imputed(base, imputed)


def run_all_imputers(X, y, verbose=False):
    """Return (imputations, failures).

    imputations maps method -> analysis data: the complete cases (CCA), a
    list of M completed frames (MI), the incomplete frame (LH, fit by FIML),
    or one completed frame (all other methods). failures maps method ->
    reason, for methods that failed numerically.
    """
    base = build_imputation_frame(X, y)

    imputations = {
        "CCA": base.dropna(subset=["x1"]).reset_index(drop=True),
        "LH": base,
    }
    failures = {}

    imputers = {
        "MI": impute_mi,
        "RF": lambda b: impute_iterative(
            b, RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1)
        ),
        "LGBM": lambda b: impute_iterative(
            b, LGBMRegressor(n_estimators=200, learning_rate=0.05, random_state=0, n_jobs=-1)
        ),
        "MLP": impute_mlp,
        "VAE": impute_vae,
        "GAIN": impute_gain,
        "DIF": impute_diffusion,
    }

    for method_key, imputer in imputers.items():
        start = time.time()
        try:
            imputations[method_key] = imputer(base)
        except Exception as err:
            failures[method_key] = f"{type(err).__name__}: {err}"
        if verbose:
            print(f"Done {method_key} in {time.time()-start:.2f}s")

    return imputations, failures



#%%###########################################################################
###                                 MONTE CARLO                            ###
##############################################################################

# Keep final-replication data available for export, matching the old ML script.
last_imputations = None
last_X_missing = None
last_y = None
    
_PROD_START_REPLICATION = _prod_prepare(MC, rng)

for k in range(_PROD_START_REPLICATION, N):
    ### To show which iteration you're on
    print("--------------------------------------------------------------")
    print(f"Iteration {k+1} / {N}")
    print("--------------------------------------------------------------")
    
    #################
    ### SETUP     ###
    #################

    # Generate the data using the corrected JMP DGP.
    frames = []
    y_parts = []

    for study_index in range(numStudies):
        if study_effect == "small":
            mu_y = -2 + 0.0541 * study_index
        else:
            mu_y = -10 + 0.2705 * study_index

        mu_0 = np.array([mu_y, mu_x1, mu_x2, mu_x3], dtype=float)

        z_data = rng.multivariate_normal(mean=mu_0, cov=SIGMA, size=n)
        y2 = z_data[:, 0]
        x = z_data[:, 1:4]

        X2 = pd.DataFrame({
            "constant": 1,
            "x.1": x[:, 0],
            "x.2": x[:, 1],
            "x.3": x[:, 2],
            "paper": study_index + 1,
        })

        frames.append(X2)
        y_parts.append(y2)

    X = pd.concat(frames, ignore_index=True)
    y = np.concatenate(y_parts)
    

    #################################
    ### MISSING DATA CONSTRUCTION ###
    #################################  
         
    # MCAR in x.1, imposed separately within each study so that 5, 15, and 30
    # denote percentages rather than fixed row counts.
    missing_rows = []

    for study_index in range(numStudies):
        start_row = study_index * n
        study_rows = list(range(start_row, start_row + n))
        n_missing = int(round(n * missingness / 100))
        missing_rows.extend(random.sample(study_rows, n_missing))

    X.loc[missing_rows, "x.1"] = np.nan    
    
    

    ##################
    ### IMPUTATION ###
    ##################
    
    imputations, imputation_failures = run_all_imputers(X, y, verbose=True)

    for method_key, reason in imputation_failures.items():
        print(f"{method_key} imputation failed: {reason}")

    ##################
    ### RUN MODELS ###
    ##################

    for method_key, _ in METHODS:
        for model_name in MODELS:
            store = MC[method_key][model_name]
            if method_key in imputation_failures:
                store["failed"][k] = True
                store["failure_reason"][k] = f"imputation: {imputation_failures[method_key]}"
                continue

            store["fit_attempted"][k] = True
            try:
                if method_key == "LH":
                    model_output = fit_fiml_model(model_name, imputations["LH"])
                elif method_key == "MI":
                    model_output = pool_rubin([
                        fit_analysis_model(model_name, completed)
                        for completed in imputations["MI"]
                    ])
                else:
                    model_output = fit_analysis_model(model_name, imputations[method_key])
                store_model_results(store, model_output, k)
            except Exception as err:
                store["failed"][k] = True
                store["failure_reason"][k] = f"{type(err).__name__}: {err}"
                print(f"{method_key} / {model_name} failed: {store['failure_reason'][k]}")
                continue

    last_imputations = imputations
    last_X_missing = X.copy()
    last_y = y.copy()

    _prod_save(k, MC, rng)  # ADDED: complete replication checkpoint

#chime.success()
#chime.info()

#chime.warning()
#chime.error()



#%%###########################################################################
###                         MONTE CARLO SUMMARY                            ###
##############################################################################

true_betas = {1: b1True, 2: b2True, 3: b3True}
summary_rows = []
replicate_rows = []

for method_key, _ in METHODS:
    for model_name in MODELS:
        store = MC[method_key][model_name]
        for beta_num, beta_true in true_betas.items():
            beta_est = store[f"beta{beta_num}"]
            beta_se = store[f"SE_beta{beta_num}"]
            df_est = store[f"DF_beta{beta_num}"]
            sqerr = store[f"rep_sqerr_x{beta_num}"]
            CIlo = store[f"CIlo_beta{beta_num}"]
            CIhi = store[f"CIhi_beta{beta_num}"]
            valid_est = store["fit_valid"] & np.isfinite(beta_est)
            valid_se = valid_est & np.isfinite(beta_se) & (beta_se > 0)
            valid_ci = valid_se & np.isfinite(CIlo) & np.isfinite(CIhi)
            valid_sqerr = valid_est & np.isfinite(sqerr)
            n_valid = int(valid_est.sum())
            n_ci = int(valid_ci.sum())
            bias = (beta_est[valid_est].mean() - beta_true) if n_valid else np.nan
            emp_sd = (beta_est[valid_est].std(ddof=1)) if n_valid > 1 else np.nan
            mse = sqerr[valid_sqerr].mean() if valid_sqerr.any() else np.nan
            coverage = (np.mean((CIlo[valid_ci] <= beta_true) & (CIhi[valid_ci] >= beta_true))
                        if n_ci else np.nan)
            row = {
                "Case": case,
                "Study_n": n,
                "Method": METHOD_LABELS[method_key],
                "MethodCode": method_key,
                "Model": model_name,
                "Beta": f"Beta {beta_num}",
                "TrueValue": beta_true,
                "N_Total": N,
                "N_Attempted": int(store["fit_attempted"].sum()),
                "N_ValidFits": n_valid,
                "N_ValidCI": n_ci,
                "Failures": int(store["failed"].sum()),
                "FailureRate": float(store["failed"].mean()),
                "Bias": bias,
                "Bias_MCSE": (emp_sd / np.sqrt(n_valid)) if n_valid > 1 else np.nan,
                "EmpSD": emp_sd,
                "MeanSE": beta_se[valid_se].mean() if valid_se.any() else np.nan,
                "MSE": mse,
                "RMSE": np.sqrt(mse) if np.isfinite(mse) else np.nan,
                "CI_Coverage": coverage,
                "Coverage_MCSE": np.sqrt(coverage * (1 - coverage) / n_ci) if n_ci else np.nan,
                "CI_Width": (CIhi[valid_ci] - CIlo[valid_ci]).mean() if n_ci else np.nan,
            }
            # Simulation 2 uses study-level heterogeneity and no year/country variables.
            row.update({"NumberStudies": numStudies, "Total_n": numStudies * n,
                        "StudyEffect": study_effect, "MissingPercent": missingness})
            summary_rows.append(row)

            for k in range(N):
                replicate_rows.append({
                    "Case": case, "Replication": k + 1, "MethodCode": method_key,
                    "Model": model_name, "Beta": f"Beta {beta_num}",
                    "TrueValue": beta_true,
                    "Estimate": beta_est[k], "ModelSE": beta_se[k],
                    "DegreesFreedom": df_est[k],
                    "CILower": CIlo[k], "CIUpper": CIhi[k],
                    "FitAttempted": bool(store["fit_attempted"][k]),
                    "FitConverged": bool(store["fit_converged"][k]),
                    "FitValid": bool(store["fit_valid"][k]),
                    "Failed": bool(store["failed"][k]),
                    "FailureReason": store["failure_reason"][k],
                })

MC_results = pd.DataFrame(summary_rows)
MC_replicates = pd.DataFrame(replicate_rows)
method_order = [METHOD_LABELS[key] for key, _ in METHODS]
model_order = MODELS
beta_order = ["Beta 1", "Beta 2", "Beta 3"]
MC_results["Method"] = pd.Categorical(MC_results["Method"], categories=method_order, ordered=True)
MC_results["Model"] = pd.Categorical(MC_results["Model"], categories=model_order, ordered=True)
MC_results["Beta"] = pd.Categorical(MC_results["Beta"], categories=beta_order, ordered=True)
print(MC_results.to_string(index=False))


#%%###########################################################################
###                             RESULTS - MONTE CARLO                      ###
##############################################################################

directory = _PROD_OUT  # ADDED: collision-safe per-case output directory
directory.mkdir(parents=True, exist_ok=True)

MC_results.to_csv(directory / f"Table_MC_results_(Case{case}).csv", index=False)
MC_replicates.to_csv(directory / f"Table_MC_replicates_(Case{case}).csv", index=False)
metadata = {
    "Simulation": "Simulation2", "Case": case, "MonteCarloReplications": N,
    "Study_n": n, "TrueBetas": true_betas, "seed": 42,
    "Methods": [key for key, _ in METHODS], "Models": MODELS,
    "MI_imputations": M_IMPUTATIONS,
    "MIWAE": {"latent_dim": 10, "n_importance_train": 20,
               "n_importance_impute": 1000, "epochs": 200, "learning_rate": 0.001},
    "MI_CI": "Rubin old finite-imputation df (no Barnard-Rubin complete-data correction)",
}
with open(directory / f"Run_Metadata_(Case{case}).json", "w", encoding="utf8") as f:
    json.dump(metadata, f, indent=2)




def _facet_method_metric(metric, model_name, title, xlabel, filename, reference=None):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)

    for ax, beta_label in zip(axes, beta_order):
        temp = MC_results[
            (MC_results["Model"] == model_name) &
            (MC_results["Beta"] == beta_label)
        ].copy()
        temp["Method"] = temp["Method"].astype(str)
        temp = temp.set_index("Method").loc[method_order].reset_index()

        y_pos = np.arange(len(temp))
        ax.scatter(temp[metric], y_pos, s=40)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(temp["Method"])
        ax.invert_yaxis()
        ax.set_title(beta_label, fontweight="bold")
        ax.set_xlabel(xlabel)

        if reference is not None:
            ax.axvline(reference, linestyle="--", linewidth=0.8)

    fig.suptitle(f"{title}: {MODEL_LABELS[model_name]}", fontweight="bold")
    fig.text(0.5, 0.92, f"Case {case}", ha="center")
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(directory / filename, bbox_inches="tight")
    plt.close(fig)


def _se_calibration_figure(model_name):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    for ax, beta_label in zip(axes, beta_order):
        temp = MC_results[
            (MC_results["Model"] == model_name) &
            (MC_results["Beta"] == beta_label)
        ].copy()
        temp["Method"] = temp["Method"].astype(str)
        temp = temp.set_index("Method").loc[method_order].reset_index()

        vals = np.concatenate([
            temp["EmpSD"].to_numpy(dtype=float),
            temp["MeanSE"].to_numpy(dtype=float),
        ])
        finite_vals = vals[np.isfinite(vals)]
        lim_max = finite_vals.max() if finite_vals.size else 1.0
        lim_min = min(0.0, finite_vals.min()) if finite_vals.size else 0.0
        ax.plot([lim_min, lim_max], [lim_min, lim_max], linestyle="--", linewidth=0.7)

        for _, row in temp.iterrows():
            ax.scatter(row["EmpSD"], row["MeanSE"], s=45, label=row["Method"])

        ax.set_title(beta_label, fontweight="bold")
        ax.set_xlabel("Empirical Standard Deviation")
        if ax is axes[0]:
            ax.set_ylabel("Mean Model-Based Standard Error")

    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, title="Method", loc="center right")
    fig.suptitle(
        f"Model-Based Standard Errors versus Empirical Monte Carlo SD: {MODEL_LABELS[model_name]}",
        fontweight="bold",
    )
    fig.text(0.5, 0.92, f"Case {case}", ha="center")
    fig.tight_layout(rect=[0, 0, 0.84, 0.88])
    fig.savefig(
        directory / f"Figure_SE_Calibration_{model_name}_(Case{case}).pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


for model_name in MODELS:
    _facet_method_metric(
        "Bias", model_name,
        "Monte Carlo Bias by Imputation Method",
        "Bias",
        f"Figure_Bias_{model_name}_(Case{case}).pdf",
        reference=0,
    )
    _facet_method_metric(
        "RMSE", model_name,
        "Monte Carlo RMSE by Imputation Method",
        "RMSE",
        f"Figure_RMSE_{model_name}_(Case{case}).pdf",
    )
    _facet_method_metric(
        "CI_Coverage", model_name,
        "95% Confidence Interval Coverage by Imputation Method",
        "Coverage Probability",
        f"Figure_CI_Coverage_{model_name}_(Case{case}).pdf",
        reference=0.95,
    )
    _se_calibration_figure(model_name)
    _facet_method_metric(
        "CI_Width", model_name,
        "Average 95% Confidence Interval Width by Imputation Method",
        "Average 95% CI Width",
        f"Figure_CI_Width_{model_name}_(Case{case}).pdf",
    )



#%%###########################################################################
###                           EXPORT - Save ALL Data                       ###
##############################################################################

"""
# Final-replication imputed datasets, retained from the original ML workflow.
method_filename = {
    "CCA": "cca_X.csv",
    "MI": "mi_X.csv",
    "LH": "lh_X.csv",
    "RF": "rf_X.csv",
    "LGBM": "lgb_X.csv",
    "MLP": "mlp_X.csv",
    "VAE": "vae_X.csv",
    "GAIN": "gae_X.csv",
    "DIF": "dif_X.csv",
}

for method_key, filename in method_filename.items():
    last_imputations[method_key].to_csv(directory / filename, index=False)

# Save the original missing-data version from the final replication too.
final_missing = last_X_missing.copy()
final_missing["y"] = last_y
final_missing.to_csv(directory / f"missing_X_(Case{case}).csv", index=False)

objects_to_save = {
    "MC": MC,
    "MC_results": MC_results,
    "case": case,
    "N": N,
    "n": n,
    "numCountries": numCountries,
    "numYears": numYears,
    "timeHet": timeHet,
    "spreadMuY": spreadMuY,
    "alphaLevel": alphaLevel,
    "b1True": b1True,
    "b2True": b2True,
    "b3True": b3True,
    "sig2True": sig2True,
    "R2True": R2True,
}

with open(directory / f"DATA-MC_ALL_DATA_(Case{case}).pkl", "wb") as f:
    pickle.dump(objects_to_save, f, protocol=pickle.HIGHEST_PROTOCOL)
"""    
    

#%%########################################################
###                         POWER                       ###
###########################################################

#################
### STRUCTURE ###
#################

# 1. POWER FUNCTIONS
#   1A. Calculate empirical power
#   1B. Plot empirical power
#   1C. Save power figure
#
# 2. POWER SETUP
#   2A. Define discrepancy range
#   2B. Define alpha levels
#   2C. Define output directory
#
# 3. RUN adjusted alpha
# 4. RUN traditional alpha = 0.05


def empirical_power_curve(beta_est, se_est, df_est, valid_fit, true_beta, discrepancy_grid, alpha_level):
    """Reject only among valid fits, using Rubin finite-M t tests for MI."""
    est = np.asarray(beta_est, dtype=float)
    se = np.asarray(se_est, dtype=float)
    df = np.asarray(df_est, dtype=float)
    valid = (np.asarray(valid_fit, dtype=bool) & np.isfinite(est) & np.isfinite(se) & (se > 0)
             & ((np.isinf(df) | ((df > 0) & np.isfinite(df)))))
    vals = []
    n_valid = int(valid.sum())
    for d in discrepancy_grid:
        if n_valid == 0:
            vals.append(np.nan)
            continue
        z = np.abs((est[valid] - (true_beta + d)) / se[valid])
        degrees = df[valid]
        pv = np.empty(len(z), dtype=float)
        tmask = np.isfinite(degrees)
        pv[tmask] = 2 * student_t.sf(z[tmask], degrees[tmask])
        pv[~tmask] = 2 * norm.sf(z[~tmask])
        vals.append(np.mean(pv < alpha_level))
    return pd.DataFrame({"discrepancy": discrepancy_grid, "power": vals, "n_valid": n_valid})


def plot_empirical_power_panel(
    ax,
    beta_est,
    se_est,
    df_est,
    valid_fit,
    true_beta,
    discrepancy_grid,
    alpha_level,
    main_title,
    y_title,
):
    curve_df = empirical_power_curve(
        beta_est,
        se_est,
        df_est,
        valid_fit,
        true_beta,
        discrepancy_grid,
        alpha_level,
    )

    ax.plot(
        curve_df["discrepancy"],
        curve_df["power"],
        linewidth=2,
        color="#36648B",  # steelblue4
    )
    ax.axhline(alpha_level, linestyle=":", color="#666666")
    ax.axvline(0, linestyle=":", color="#666666")

    ax.set_xlabel("Discrepancy from True Coefficient")
    ax.set_ylabel(f"Rejection Probability for {y_title}")
    ax.set_title(main_title, pad=22)
    ax.set_ylim(0, 1)
    ax.set_xlim(discrepancy_grid.min(), discrepancy_grid.max())

    ax.text(
        0.5,
        1.01,
        rf"$\alpha$ = {alpha_level:.0e}",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7,
    )


def save_empirical_power_figure(
    model_name,
    beta_num,
    true_beta,
    alpha_level,
    scenario_label,
    out_dir,
    file_stub,
    discrepancy_grid,
):
    # Nine imputation methods = 3 x 3 panels, matching the ML paper structure.
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    axes = axes.ravel()

    for ax, (method_key, _) in zip(axes, METHODS):
        store = MC[method_key][model_name]
        plot_empirical_power_panel(
            ax=ax,
            beta_est=store[f"beta{beta_num}"],
            se_est=store[f"SE_beta{beta_num}"],
            df_est=store[f"DF_beta{beta_num}"],
            valid_fit=store["fit_valid"],
            true_beta=true_beta,
            discrepancy_grid=discrepancy_grid,
            alpha_level=alpha_level,
            main_title=METHOD_LABELS[method_key],
            y_title=f"Beta {beta_num}",
        )

    fig.suptitle(
        f"Empirical Power Curves: Beta {beta_num} - {MODEL_LABELS[model_name]} ({scenario_label})",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / f"{file_stub}.pdf", bbox_inches="tight")
    plt.close(fig)


### POWER SETUP ###
discrepancy_grid = np.arange(-1, 1.0001, 0.02)
adjusted_alpha = alphaLevel
fixed_alpha = 0.05

power_dir = directory / "Power Curves"
power_dir.mkdir(parents=True, exist_ok=True)

for model_name in MODELS:
    for beta_num, true_beta in true_betas.items():

        # Traditional alpha = 0.05
        save_empirical_power_figure(
            model_name=model_name,
            beta_num=beta_num,
            true_beta=true_beta,
            alpha_level=fixed_alpha,
            scenario_label="Fixed Alpha = 0.05",
            out_dir=power_dir,
            file_stub=f"Power_{model_name}_Beta{beta_num}_FixedAlpha005_(Case{case})",
            discrepancy_grid=discrepancy_grid,
        )

        # Large-N-adjusted alpha
        save_empirical_power_figure(
            model_name=model_name,
            beta_num=beta_num,
            true_beta=true_beta,
            alpha_level=adjusted_alpha,
            scenario_label="Adjusted Alpha",
            out_dir=power_dir,
            file_stub=f"Power_{model_name}_Beta{beta_num}_AdjustedAlpha_(Case{case})",
            discrepancy_grid=discrepancy_grid,
        )

# Audio to signal power & exports completed
#chime.success()


# ADDED: only mark production run complete after every original output succeeds.
_prod_finalize(MC_replicates, MC_results)
