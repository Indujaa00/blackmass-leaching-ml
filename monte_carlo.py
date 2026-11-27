"""
monte_carlo.py
==============
Propagate uncertainty in K_i (joint posterior draws or an assumption-only prior scenario) and in the analytical
measurement into corrected leaching efficiencies for all 84 metal×case combinations.

    LE_corr_ij(sim) = 100 * [ L_ij * exp(eps_ij) ] / ( K_i(sim) * M_i ),     eps_ij ~ N(0, sd_meas_i)
    * the SAME K_i(sim) is used for all 12 cases of a simulation (one black mass);
    * K draws are whole rows of the joint posterior (their correlation is preserved);
    * efficiencies are NEVER clipped at 100 %.

CAUTION (circularity): when K comes from a posterior that was estimated with the constraint e_ij <= 1, corrected
efficiencies are expected to lie mostly below 100 % *by construction*.  That is not independent validation.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd
from bayesian_model import ModelData, Priors

@dataclass
class MCResult:
    source: str
    n_sim: int
    le_corr: np.ndarray          # (n_sim, 7, 12) % (float32)
    K_used: np.ndarray           # (n_sim, 7)
    summary: pd.DataFrame        # long: metal, case, heated, pair, LE_original, median, lo, hi, P(>100)
    metal_summary: pd.DataFrame
    data: ModelData

def sample_K_prior(scenario: str, priors: Priors, n: int, rng) -> np.ndarray:
    """Assumption-only scenario: K drawn from the PRIOR (not conditioned on any data)."""
    if scenario == "A": return np.ones((n, 7))
    if scenario == "B": return np.repeat(np.exp(rng.normal(0, priors.sd_K_common, n))[:, None], 7, 1)
    if scenario == "C": return np.exp(rng.normal(0, priors.sd_K_indep, (n, 7)))
    mu = rng.normal(0, priors.sd_muK, n)[:, None]; tau = np.abs(rng.normal(0, priors.sd_tauK, n))[:, None]
    return np.exp(mu + tau * rng.normal(size=(n, 7)))

def run_monte_carlo(data: ModelData, K_post: Optional[np.ndarray] = None, n_sim: int = 10000, sd_meas=0.05,
                    seed: int = 12345, source: str = "K = 1 (no correction)", K_scenario_draws: Optional[np.ndarray] = None,
                    sd_volume: float = 0.0) -> MCResult:
    rng = np.random.default_rng(seed)
    if K_scenario_draws is not None:   K = K_scenario_draws[:n_sim] if len(K_scenario_draws) >= n_sim else K_scenario_draws[rng.integers(0, len(K_scenario_draws), n_sim)]
    elif K_post is not None:           K = K_post[rng.integers(0, len(K_post), n_sim)]
    else:                              K = np.ones((n_sim, 7))
    sd = np.broadcast_to(np.asarray(sd_meas, float), (7,))
    eps = rng.normal(0.0, 1.0, (n_sim, 7, 12)) * sd[None, :, None]
    if sd_volume > 0: eps = eps + rng.normal(0, sd_volume, (n_sim, 1, 1))
    le = 100.0 * (data.L[None] * np.exp(eps)) / (K[:, :, None] * data.M[None, :, None])
    le = le.astype(np.float32)
    lo, med, hi = np.percentile(le, [2.5, 50, 97.5], axis=0)
    p100 = (le > 100).mean(axis=0)
    orig = 100 * data.L / data.M[:, None]
    rows = []
    for i, m in enumerate(data.metals):
        for j, c in enumerate(data.cases):
            rows.append({"metal": m, "case": c, "heated": bool(data.heated[j]), "pair": int(data.pair[j]) + 1,
                         "LE_original_%": orig[i, j], "LE_corrected_median_%": med[i, j],
                         "LE_corrected_CI95_low_%": lo[i, j], "LE_corrected_CI95_high_%": hi[i, j],
                         "P(LE_corrected>100%)": p100[i, j], "K_median_used": float(np.median(K[:, i]))})
    summ = pd.DataFrame(rows)
    ms = summ.groupby("metal", sort=False).agg(
        LE_original_mean=("LE_original_%", "mean"), LE_corr_median_mean=("LE_corrected_median_%", "mean"),
        max_P_above_100=("P(LE_corrected>100%)", "max"), mean_P_above_100=("P(LE_corrected>100%)", "mean"),
        n_cases_P_above_100_gt_5pct=("P(LE_corrected>100%)", lambda x: int((x > 0.05).sum())))
    return MCResult(source, n_sim, le, K, summ, ms.round(4), data)
