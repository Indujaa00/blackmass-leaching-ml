"""
bayesian_model.py
=================
Bayesian models for the inventory-correction factors K_i and extraction fractions e_ij.

MODEL (log-scale, i = metal, j = experiment, p(j) = pair of experiment j, H_j = 1 if heated)
-------------------------------------------------------------------------------------------
    L_ij   = measured leached mass  [MEASURED/CALCULATED]  = C_ij[mg/L] * V[L] * dilution
    M_i    = reference inventory    [REFERENCE]            = w_i * m
    K_i    = effective inventory correction  (>0)          [MODEL-ESTIMATED]
    e_ij   = extraction fraction in (0,1)                  [MODEL-ESTIMATED]

    log L_ij ~ Normal( log K_i + log M_i + log e_ij ,  sigma_i )          (relative error, LogNormal likelihood)
    logit e_ij = alpha_i + beta_i * H_j + gamma_{i,p(j)}                   (gamma: pair effect shared by n / h runs)

    Scenario A : K_i = 1
    Scenario B : K_i = K                         log K  ~ N(0, s_B)
    Scenario C : K_i independent                 log K_i ~ N(0, s_C)
    Scenario D : hierarchical                    log K_i = mu_K + tau_K * z_i,  mu_K ~ N(0, s_mu), tau_K ~ HalfN(s_tau)

IDENTIFIABILITY  (read this before interpreting any K)
------------------------------------------------------
The likelihood depends on K_i and e_ij ONLY through the product K_i * e_ij.  Rescaling K_i -> c K_i and
e_ij -> e_ij / c leaves the likelihood unchanged as long as e_ij/c stays in (0,1) and the logistic family can
represent it (alpha_i, gamma_ip are free).  The data therefore give only
        K_i  >=  max_j (L_ij / M_i)                       (a lower bound, from e_ij <= 1)
and nothing else.  Everything above that bound is determined by the PRIOR (and by independent evidence,
if supplied through `independent_evidence`).  Posterior K are therefore ASSUMPTION-DEPENDENT.
Moreover K absorbs every multiplicative error common to a metal (composition mismatch, batch mass,
volume, dilution, calibration/matrix); the hierarchical split log K_i = mu_K + delta_i separates a
COMMON part (mass/volume/dilution) from a METAL-SPECIFIC part (composition heterogeneity, calibration)
only through the prior.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, List
import numpy as np
import pandas as pd

SCENARIOS = {
    "A": "No correction (K = 1)",
    "B": "One common K for all metals",
    "C": "Seven independent K_i",
    "D": "Hierarchical K_i (partial pooling)",
}

@dataclass
class Priors:
    sd_K_common: float = 0.35      # B: log K ~ N(0, .)   (0.35 ≈ ±40 % 1-sigma mismatch; ASSUMPTION)
    sd_K_indep: float = 0.35       # C
    sd_muK: float = 0.35           # D: common part
    sd_tauK: float = 0.25          # D: metal-to-metal spread (HalfNormal scale)
    sd_alpha: float = 1.6          # alpha_i ~ N(0, sd_alpha); sd≈1.6 ⇒ ~uniform prior on baseline extraction e; metals NOT pooled
    sd_beta: float = 1.5           # beta_i  ~ N(0, sd_beta)
    pool_extraction: bool = False  # True: alpha_i, beta_i partially pooled across metals (sensitivity option ONLY:
                                   # it imports the assumption 'all metals extract alike' and drags K_i with it)
    sd_mu_alpha: float = 1.5       # (used only if pool_extraction)
    sd_sd_alpha: float = 1.0       # HalfNormal scale of between-metal sd of alpha (pooled option)
    sd_gamma: float = 1.0          # HalfNormal scale: pair-effect sd on the logit scale
    sd_sigma: float = 0.10         # HalfNormal scale: relative measurement/residual error (ICP ≈ 5–10 %; ASSUMPTION)
    sd_digest: float = 0.10        # relative error of independent digest evidence (if supplied)
    closure_fmax: Optional[float] = None   # optional: sum_i K_i w_i <= fmax (metals cannot exceed this mass fraction)

@dataclass
class ModelData:
    metals: List[str]
    cases: List[str]
    L: np.ndarray            # (7,12) leached mass, mg
    M: np.ndarray            # (7,)  reference inventory, mg
    heated: np.ndarray       # (12,) 0/1
    pair: np.ndarray         # (12,) 0..5
    w_ref: np.ndarray        # (7,)  reference weight fractions

    @staticmethod
    def build(reference: pd.Series, leachate: pd.DataFrame, assum) -> "ModelData":
        from calculations import inventory_mg, leached_mg
        cases = list(leachate.columns)
        M = inventory_mg(reference, assum).reindex(leachate.index).values
        L = leached_mg(leachate, assum).values
        heated = np.array([int(c.endswith("A")) for c in cases])
        pair = np.array([int(c.rstrip("A")) - 1 for c in cases])
        return ModelData(list(leachate.index), cases, L, M, heated, pair, (reference / 1e6).reindex(leachate.index).values)

@dataclass
class FitResult:
    scenario: str
    priors: Priors
    data: ModelData
    idata: object
    model: object
    elapsed_s: float
    settings: dict = field(default_factory=dict)

# --------------------------------------------------------------------------- build
def build_model(data: ModelData, scenario: str, priors: Priors = Priors(), independent_evidence: Optional[pd.DataFrame] = None):
    import pymc as pm
    import pytensor.tensor as pt
    nM, nJ = data.L.shape
    coords = {"metal": data.metals, "case": data.cases, "pair": [f"pair{p+1}" for p in range(6)]}
    H = data.heated.astype("float64"); pidx = data.pair
    logM = np.log(data.M)
    with pm.Model(coords=coords) as m:
        # ---------------- correction factors
        if scenario == "A":
            logK = pt.zeros(nM)
        elif scenario == "B":
            lk = pm.Normal("logK_common", 0.0, priors.sd_K_common)
            logK = lk * pt.ones(nM)
        elif scenario == "C":
            logK = pm.Normal("logK_i", 0.0, priors.sd_K_indep, dims="metal")
        elif scenario == "D":
            muK = pm.Normal("mu_K", 0.0, priors.sd_muK)
            tauK = pm.HalfNormal("tau_K", priors.sd_tauK)
            zK = pm.Normal("z_K", 0.0, 1.0, dims="metal")
            logK = muK + tauK * zK
        else:
            raise ValueError(scenario)
        K = pm.Deterministic("K", pt.exp(logK), dims="metal")
        # ---------------- extraction
        if priors.pool_extraction:
            mu_a = pm.Normal("mu_alpha", 0.0, priors.sd_mu_alpha)
            sd_a = pm.HalfNormal("sd_alpha", priors.sd_sd_alpha)
            za = pm.Normal("z_alpha", 0.0, 1.0, dims="metal")
            alpha = pm.Deterministic("alpha", mu_a + sd_a * za, dims="metal")
            mu_b = pm.Normal("mu_beta", 0.0, priors.sd_beta)
            sd_b = pm.HalfNormal("sd_beta", priors.sd_beta)
            zb = pm.Normal("z_beta", 0.0, 1.0, dims="metal")
            beta = pm.Deterministic("beta", mu_b + sd_b * zb, dims="metal")
        else:
            alpha = pm.Normal("alpha", 0.0, priors.sd_alpha, dims="metal")
            beta = pm.Normal("beta", 0.0, priors.sd_beta, dims="metal")
        sd_g = pm.HalfNormal("sd_gamma", priors.sd_gamma, dims="metal")
        zg = pm.Normal("z_gamma", 0.0, 1.0, dims=("metal", "pair"))
        gamma = sd_g[:, None] * zg
        eta = alpha[:, None] + beta[:, None] * H[None, :] + gamma[:, pidx]
        e = pm.Deterministic("e", pm.math.sigmoid(eta), dims=("metal", "case"))
        log_e = -pt.softplus(-eta)                       # numerically stable log(sigmoid)
        sigma = pm.HalfNormal("sigma", priors.sd_sigma, dims="metal")
        mu_log = logK[:, None] + logM[:, None] + log_e
        pm.LogNormal("L_obs", mu=mu_log, sigma=sigma[:, None], observed=data.L, dims=("metal", "case"))
        # ---------------- optional mass-closure constraint on the composition
        if priors.closure_fmax is not None and scenario != "A":
            tot = pt.sum(pt.exp(logK) * data.w_ref)
            pm.Potential("closure", -((pt.maximum(tot - priors.closure_fmax, 0.0)) / 0.01) ** 2)
        # ---------------- optional independent composition evidence (replicate digests of the experimental aliquot)
        if independent_evidence is not None and len(independent_evidence) and scenario != "A":
            ie = independent_evidence
            idx = np.array([data.metals.index(x) for x in ie["metal"]])
            w_obs = ie["weight_fraction"].values.astype(float)
            pm.Normal("digest_obs", mu=logK[idx] + np.log(data.w_ref[idx]), sigma=priors.sd_digest, observed=np.log(w_obs))
    return m

def fit_model(data: ModelData, scenario: str, priors: Priors = Priors(), draws: int = 1000, tune: int = 1000,
              chains: int = 4, cores: int = 1, seed: int = 20260101, target_accept: float = 0.95,
              independent_evidence: Optional[pd.DataFrame] = None, progressbar: bool = False) -> FitResult:
    import time, pymc as pm
    t0 = time.time()
    m = build_model(data, scenario, priors, independent_evidence)
    with m:
        idata = pm.sample(draws=draws, tune=tune, chains=chains, cores=cores, random_seed=seed,
                          target_accept=target_accept, progressbar=progressbar)
        try:
            idata = pm.compute_log_likelihood(idata, model=m, progressbar=False, extend_inferencedata=True) or idata
        except Exception:
            pass
    return FitResult(scenario, priors, data, idata, m, time.time() - t0,
                     {"draws": draws, "tune": tune, "chains": chains, "target_accept": target_accept, "seed": seed})

# --------------------------------------------------------------------------- accessors
def posterior_array(idata, name: str) -> np.ndarray:
    """Return posterior samples as (chain, draw, ...) numpy array (ArviZ 0.x / 1.x agnostic)."""
    node = idata["posterior"]
    try:
        da = node[name]
    except Exception:
        da = node.dataset[name]
    return np.asarray(da.values)

def flat(idata, name: str) -> np.ndarray:
    a = posterior_array(idata, name)
    return a.reshape((-1,) + a.shape[2:])

def K_draws(fit: FitResult) -> np.ndarray:
    """(n_draws, 7) joint posterior draws of K."""
    return flat(fit.idata, "K")

def K_summary(fit: FitResult) -> pd.DataFrame:
    Kd = K_draws(fit); lo, hi = np.percentile(Kd, [2.5, 97.5], axis=0)
    Kmin = (fit.data.L / fit.data.M[:, None]).max(axis=1)
    return pd.DataFrame({
        "K_mean": Kd.mean(0), "K_median": np.median(Kd, 0), "K_sd": Kd.std(0, ddof=1),
        "K_CI95_low": lo, "K_CI95_high": hi, "P(K>1)": (Kd > 1).mean(0), "P(K<1)": (Kd < 1).mean(0),
        "K_min_physical_bound": Kmin,
    }, index=fit.data.metals).round(4)

# --------------------------------------------------------------------------- diagnostics
def diagnostics(fit: FitResult, var_names=None) -> dict:
    import arviz as az
    var_names = var_names or ["K", "alpha", "beta", "sigma"]
    summ = az.summary(fit.idata, var_names=var_names)
    summ = pd.DataFrame(summ)
    div = int(np.asarray(fit.idata["sample_stats"]["diverging"].values).sum())
    cols = {c.lower(): c for c in summ.columns}
    rhat = summ[cols["r_hat"]] if "r_hat" in cols else None
    ess_b = summ[cols["ess_bulk"]] if "ess_bulk" in cols else None
    ess_t = summ[cols["ess_tail"]] if "ess_tail" in cols else None
    return {"summary": summ, "n_divergences": div,
            "max_rhat": float(np.nanmax(rhat)) if rhat is not None else np.nan,
            "min_ess_bulk": float(np.nanmin(ess_b)) if ess_b is not None else np.nan,
            "min_ess_tail": float(np.nanmin(ess_t)) if ess_t is not None else np.nan,
            "n_draws_total": int(np.prod(np.asarray(fit.idata["posterior"]["K"].values).shape[:2]))}

def prior_predictive(data: ModelData, scenario: str, priors: Priors = Priors(), n: int = 500, seed: int = 1):
    """Prior predictive draws of apparent LE (%) = 100 L/M  and of e, K."""
    import pymc as pm
    m = build_model(data, scenario, priors)
    with m:
        pp = pm.sample_prior_predictive(draws=n, random_seed=seed)
    node = pp["prior_predictive"]
    L = np.asarray(node["L_obs"].values).reshape((-1,) + data.L.shape)
    pr = pp["prior"]
    return {"LE_pct": 100 * L / data.M[None, :, None],
            "e": np.asarray(pr["e"].values).reshape((-1,) + data.L.shape),
            "K": np.asarray(pr["K"].values).reshape((-1, len(data.metals)))}

def posterior_predictive(fit: FitResult, n: int = 400, seed: int = 2):
    import pymc as pm
    idata = fit.idata
    # thin to n draws
    tot = posterior_array(idata, "K").shape[:2]
    with fit.model:
        ppc = pm.sample_posterior_predictive(idata, random_seed=seed, progressbar=False, extend_inferencedata=False)
    node = ppc["posterior_predictive"]
    L = np.asarray(node["L_obs"].values).reshape((-1,) + fit.data.L.shape)
    rng = np.random.default_rng(seed)
    if len(L) > n: L = L[rng.choice(len(L), n, replace=False)]
    le_rep = 100 * L / fit.data.M[None, :, None]
    le_obs = 100 * fit.data.L / fit.data.M[:, None]
    # Bayesian p-values on two checks: maximum LE per metal and mean squared log deviation from posterior mean
    p_max = (le_rep.max(axis=2) >= le_obs.max(axis=1)[None, :]).mean(0)
    p_min = (le_rep.min(axis=2) <= le_obs.min(axis=1)[None, :]).mean(0)
    cover = ((le_obs[None] >= np.percentile(le_rep, 2.5, axis=0)[None]) & (le_obs[None] <= np.percentile(le_rep, 97.5, axis=0)[None])).mean()
    return {"le_rep": le_rep, "le_obs": le_obs, "p_max": p_max, "p_min": p_min, "coverage95": float(cover)}

def compare_models(fits: Dict[str, FitResult]) -> pd.DataFrame:
    """PSIS-LOO and WAIC (ArviZ).  With 84 observations and a ridge-type non-identifiability, differences are
    usually small relative to their SE: treat as 'is K=1 rejected?' rather than 'which K structure is right?'."""
    import arviz as az
    rows = []
    for k, f in fits.items():
        try:
            loo = az.loo(f.idata, var_name="L_obs")
            elpd = float(getattr(loo, "elpd", getattr(loo, "elpd_loo", np.nan)))
            se = float(getattr(loo, "se", np.nan))
            p = float(getattr(loo, "p", getattr(loo, "p_loo", np.nan)))
            kh = getattr(loo, "pareto_k", None)
            bad = int((np.asarray(kh) > 0.7).sum()) if kh is not None else np.nan
        except Exception as ex:
            elpd = se = p = bad = np.nan
        rows.append({"scenario": k, "description": SCENARIOS[k], "elpd_loo": elpd, "se": se, "p_loo": p, "n_pareto_k>0.7": bad})
    df = pd.DataFrame(rows).set_index("scenario")
    if df["elpd_loo"].notna().any():
        best = df["elpd_loo"].max(); df["delta_elpd_vs_best"] = df["elpd_loo"] - best
    return df.round(3)


# =========================================================================== IDENTIFIABILITY
def k_lower_bounds(data: ModelData) -> pd.Series:
    """Prior-free, model-free result: if every extraction fraction e_ij <= 1 then K_i >= max_j L_ij / M_i."""
    return pd.Series((data.L / data.M[:, None]).max(axis=1), index=data.metals, name="K_min")

def required_noise_for_K1(data: ModelData) -> pd.DataFrame:
    """If K = 1 were true, the largest apparent LE must be produced by measurement error alone.
    Returns the relative error (and the equivalent z-score for an assumed 10 % ICP error) needed."""
    mx = (data.L / data.M[:, None]).max(axis=1)
    over = np.log(np.maximum(mx, 1.0))
    return pd.DataFrame({"max_apparent_LE_pct": 100 * mx, "needed_rel_error_pct": 100 * (mx - 1).clip(min=0),
                         "z_if_sd_10pct": over / 0.10}, index=data.metals).round(2)

def profile_likelihood_K(data: ModelData, metal: str, sigma_rel: float = 0.10, sd_gamma: float = 1.0,
                         grid: Optional[np.ndarray] = None) -> pd.DataFrame:
    """
    Profile (penalised) log-likelihood for K_i with alpha_i, beta_i, gamma_ip free (sigma fixed).
        -2 log L(K) = min_{alpha,beta,gamma} sum_j [ (log L_ij - log K - log M_i - log e_ij)/sigma ]^2 + sum_p (gamma_p/sd_gamma)^2
    Expected shape: a steep wall for K below max_j LE_ij (e would exceed 1) and an exactly FLAT plateau above it
    (alpha absorbs log K).  A flat profile = K is not identifiable from the leaching data.
    """
    from scipy.optimize import minimize
    i = data.metals.index(metal)
    y = np.log(data.L[i]); logM = np.log(data.M[i]); H = data.heated.astype(float); p = data.pair
    kmin = float((data.L[i] / data.M[i]).max())
    if grid is None:
        grid = np.exp(np.linspace(np.log(0.5 * kmin), np.log(6.0 * max(kmin, 1.0)), 45))
    out = []
    for K in grid:
        def f(th):
            a, b, g = th[0], th[1], th[2:]
            eta = a + b * H + g[p]
            loge = -np.logaddexp(0, -eta)
            r = (y - np.log(K) - logM - loge) / sigma_rel
            return float(np.sum(r * r) + np.sum((g / sd_gamma) ** 2))
        e0 = np.clip(data.L[i] / data.M[i] / K, 1e-3, 0.995)
        best = None
        for start in (np.log(e0 / (1 - e0)).mean(), 0.0, 3.0):
            res = minimize(f, np.r_[start, 0.0, np.zeros(6)], method="BFGS")
            if best is None or res.fun < best.fun: best = res
        out.append({"K": K, "neg2loglik": best.fun, "alpha_hat": best.x[0], "beta_hat": best.x[1]})
    df = pd.DataFrame(out); df["delta_neg2loglik"] = df["neg2loglik"] - df["neg2loglik"].min()
    df["K_min_bound"] = kmin
    return df

def _prior_sd_logK(scenario: str, priors: Priors, n: int = 200000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if scenario == "B": return np.full(7, priors.sd_K_common)
    if scenario == "C": return np.full(7, priors.sd_K_indep)
    if scenario == "D":
        lk = rng.normal(0, priors.sd_muK, n)[:, None] + np.abs(rng.normal(0, priors.sd_tauK, n))[:, None] * rng.normal(size=(n, 7))
        return lk.std(axis=0)
    return np.zeros(7)

def _trunc_prior_sd(scenario: str, priors: Priors, kmin: np.ndarray, n: int = 400000, seed: int = 0) -> np.ndarray:
    """sd of log K_i under the PRIOR truncated at 0.95*K_min,i: what 'prior + the e<=1 bound alone' would give."""
    rng = np.random.default_rng(seed)
    if scenario == "B":
        lk = np.repeat(rng.normal(0, priors.sd_K_common, n)[:, None], 7, 1)
    elif scenario == "C":
        lk = rng.normal(0, priors.sd_K_indep, (n, 7))
    elif scenario == "D":
        lk = rng.normal(0, priors.sd_muK, n)[:, None] + np.abs(rng.normal(0, priors.sd_tauK, n))[:, None] * rng.normal(size=(n, 7))
    else:
        return np.zeros(7)
    out = np.empty(7)
    for i in range(7):
        keep = lk[:, i] >= np.log(0.95 * kmin[i]); out[i] = lk[keep, i].std() if keep.sum() > 50 else np.nan
    return out

def identifiability_report(fit: FitResult) -> pd.DataFrame:
    """Prior->posterior contraction of log K_i and dependence on extraction parameter alpha_i.
    contraction ~ 0  : data told us nothing beyond the prior (NOT identified);   ~ 1 : data dominate."""
    lk = np.log(K_draws(fit)); al = flat(fit.idata, "alpha")
    sd_prior = _prior_sd_logK(fit.scenario, fit.priors)
    sd_post = lk.std(axis=0, ddof=1)
    contraction = 1 - (sd_post ** 2) / np.maximum(sd_prior ** 2, 1e-12)
    corr = np.array([np.corrcoef(lk[:, i], al[:, i])[0, 1] for i in range(lk.shape[1])])
    kmin = k_lower_bounds(fit.data).values
    z = np.abs(lk.mean(0)) / np.maximum(sd_prior, 1e-12)      # prior mean of log K is 0 in every scenario
    Kd = np.exp(lk)
    below = (Kd < kmin[None, :] * 0.95).mean(0)               # posterior mass clearly below the physical bound
    sd_tr = _trunc_prior_sd(fit.scenario, fit.priors, kmin)
    extra = 1 - (sd_post ** 2) / np.maximum(sd_tr ** 2, 1e-12)      # information beyond 'prior truncated at the bound'
    return pd.DataFrame({"prior_sd_logK": sd_prior, "posterior_sd_logK": sd_post, "contraction": contraction,
                         "sd_logK_prior_truncated_at_bound": sd_tr, "info_beyond_bound": extra,
                         "corr(logK, alpha)": corr, "posterior_shift_in_prior_sd": z,
                         "K_min_bound": kmin, "P(K<0.95*K_min)": below}, index=fit.data.metals).round(3)

def prior_sensitivity(data: ModelData, scenario: str = "D", base: Priors = Priors(), draws: int = 300, tune: int = 500,
                      chains: int = 2, cores: int = 1, seed: int = 7, configs: Optional[Dict[str, dict]] = None,
                      progress=None) -> pd.DataFrame:
    """Refit under alternative priors; report posterior MEDIAN K per metal.  If the medians move with the prior,
    the factors are assumption-dependent (expected for every metal whose K_min bound is not binding)."""
    from dataclasses import replace
    configs = configs or {
        "baseline": {},
        "K prior tight (0.15)": {"sd_K_common": .15, "sd_K_indep": .15, "sd_muK": .15, "sd_tauK": .10},
        "K prior wide (0.7)": {"sd_K_common": .7, "sd_K_indep": .7, "sd_muK": .7, "sd_tauK": .5},
        "K prior very wide (1.2)": {"sd_K_common": 1.2, "sd_K_indep": 1.2, "sd_muK": 1.2, "sd_tauK": .8},
        "extraction prior alpha sd 1.0": {"sd_alpha": 1.0},
        "extraction prior alpha sd 2.5": {"sd_alpha": 2.5},
        "extraction pooled across metals": {"pool_extraction": True},
        "meas. error prior 0.05": {"sd_sigma": .05},
        "meas. error prior 0.25": {"sd_sigma": .25},
    }
    rows = []
    for n, (name, ch) in enumerate(configs.items()):
        if progress: progress(n / len(configs), f"Prior sensitivity: {name}")
        f = fit_model(data, scenario, replace(base, **ch), draws=draws, tune=tune, chains=chains, cores=cores, seed=seed)
        row = {"configuration": name}; Kd = K_draws(f)
        for m, v in zip(data.metals, np.median(Kd, 0)): row[m] = v
        dg = diagnostics(f); row["max_rhat"] = dg["max_rhat"]; row["divergences"] = dg["n_divergences"]
        rows.append(row)
    if progress: progress(1.0, "done")
    return pd.DataFrame(rows).set_index("configuration").round(3)
