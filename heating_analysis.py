"""
heating_analysis.py
===================
Heated (nA) versus non-heated (n) comparison, pair by pair and metal by metal.

KEY IDENTITY.  Both members of a pair share the same black mass, hence the same K_i (and, if mass and volume are the
same, the same M_i).  Therefore
        LE_h / LE_n  =  L_h / L_n        — independent of K_i, M_i and of the unknown absolute composition —
so the RELATIVE heating effect is analysed without any correction factor.  The ABSOLUTE effect
        Delta LE = (L_h - L_n) / (K_i M_i) * 100
scales as 1/K_i and is therefore assumption-dependent.
Assumptions that this identity needs and that the workbook does not document: same batch mass, same DES volume and
same dilution within a pair.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from bayesian_model import ModelData, flat

def _pair_arrays(data: ModelData):
    n_idx = [data.cases.index(str(p)) for p in range(1, 7)]
    h_idx = [data.cases.index(f"{p}A") for p in range(1, 7)]
    return n_idx, h_idx

def paired_table(data: ModelData, K: np.ndarray | float = 1.0) -> pd.DataFrame:
    """Point estimates for 6 pairs × 7 metals (K applies to ΔLE only; relative change is K-free)."""
    n_idx, h_idx = _pair_arrays(data); K = np.broadcast_to(np.asarray(K, float), (7,))
    rows = []
    for i, m in enumerate(data.metals):
        for p in range(6):
            Ln, Lh = data.L[i, n_idx[p]], data.L[i, h_idx[p]]
            le_n, le_h = 100 * Ln / (K[i] * data.M[i]), 100 * Lh / (K[i] * data.M[i])
            rows.append({"metal": m, "pair": p + 1, "LE_nonheated_%": le_n, "LE_heated_%": le_h,
                         "delta_LE_pp": le_h - le_n, "relative_change_%": (le_h - le_n) / le_n * 100,
                         "log_ratio": np.log(Lh / Ln)})
    return pd.DataFrame(rows)

def paired_uncertainty(data: ModelData, K_post: np.ndarray | None = None, n_sim: int = 10000, sd_meas: float = 0.05,
                       seed: int = 99) -> pd.DataFrame:
    """MC intervals per metal×pair.  relative change: measurement error only (K cancels).
    ΔLE: measurement error + K draws (K_post) or K=1."""
    rng = np.random.default_rng(seed)
    n_idx, h_idx = _pair_arrays(data)
    K = K_post[rng.integers(0, len(K_post), n_sim)] if K_post is not None else np.ones((n_sim, 7))
    rows = []
    for i, m in enumerate(data.metals):
        for p in range(6):
            Ln = data.L[i, n_idx[p]] * np.exp(rng.normal(0, sd_meas, n_sim))
            Lh = data.L[i, h_idx[p]] * np.exp(rng.normal(0, sd_meas, n_sim))
            rel = (Lh / Ln - 1) * 100
            d = 100 * (Lh - Ln) / (K[:, i] * data.M[i])
            d1 = 100 * (Lh - Ln) / data.M[i]
            q = lambda x: np.percentile(x, [2.5, 50, 97.5])
            rl, rm, rh = q(rel); dl, dm, dh = q(d); d1l, d1m, d1h = q(d1)
            rows.append({"metal": m, "pair": p + 1, "rel_change_median_%": rm, "rel_change_lo_%": rl, "rel_change_hi_%": rh,
                         "P(heating_lowers_leachate)": float((rel < 0).mean()),
                         "dLE_K1_median_pp": d1m, "dLE_K1_lo_pp": d1l, "dLE_K1_hi_pp": d1h,
                         "dLE_corr_median_pp": dm, "dLE_corr_lo_pp": dl, "dLE_corr_hi_pp": dh})
    return pd.DataFrame(rows)

def _dl_random_effects(y: np.ndarray, v: float):
    """DerSimonian–Laird random-effects pooled log-ratio; within-pair variance v known (= 2 sd_meas²)."""
    k = len(y); w = np.full(k, 1 / v); mu_fe = y.mean()
    Q = float(np.sum(w * (y - mu_fe) ** 2)); C = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Q - (k - 1)) / C)
    wr = np.full(k, 1 / (v + tau2)); mu = float(np.sum(wr * y) / np.sum(wr)); se = float(np.sqrt(1 / np.sum(wr)))
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    # Hartung–Knapp style interval (t, k-1 df) is more honest for k=5..6
    q_hk = float(np.sum(wr * (y - mu) ** 2) / (k - 1)); se_hk = float(np.sqrt(max(q_hk, 1e-12) / np.sum(wr)))
    t = stats.t.ppf(0.975, k - 1)
    pred_sd = np.sqrt(tau2 + se_hk ** 2)
    return {"pooled_log_ratio": mu, "ci_lo": mu - t * se_hk, "ci_hi": mu + t * se_hk, "tau": float(np.sqrt(tau2)), "I2": I2,
            "pred_lo": mu - t * pred_sd, "pred_hi": mu + t * pred_sd}

def metal_summary(data: ModelData, sd_meas: float = 0.05, exclude_pairs: tuple = ()) -> pd.DataFrame:
    """Across-pair summary of the K-FREE log-ratio  log(L_h/L_n)."""
    pt = paired_table(data); rows = []
    for m in data.metals:
        sub = pt[(pt.metal == m) & (~pt.pair.isin(exclude_pairs))]
        y = sub["log_ratio"].values; k = len(y)
        n_dec, n_inc = int((y < 0).sum()), int((y > 0).sum())
        p_sign = float(stats.binomtest(max(n_dec, n_inc), k, 0.5).pvalue)
        try: p_w = float(stats.wilcoxon(y, method="exact").pvalue)
        except Exception: p_w = np.nan
        t = stats.ttest_1samp(y, 0.0); tcrit = stats.t.ppf(0.975, k - 1)
        mean, sd = y.mean(), y.std(ddof=1)
        re = _dl_random_effects(y, 2 * sd_meas ** 2)
        gm = np.exp(mean) - 1
        rows.append({"metal": m, "n_pairs": k, "pairs_lower": n_dec, "pairs_higher": n_inc,
                     "geo_mean_rel_change_%": 100 * gm,
                     "CI95_low_%": 100 * (np.exp(mean - tcrit * sd / np.sqrt(k)) - 1),
                     "CI95_high_%": 100 * (np.exp(mean + tcrit * sd / np.sqrt(k)) - 1),
                     "RE_pooled_rel_change_%": 100 * (np.exp(re["pooled_log_ratio"]) - 1),
                     "RE_CI95_low_%": 100 * (np.exp(re["ci_lo"]) - 1), "RE_CI95_high_%": 100 * (np.exp(re["ci_hi"]) - 1),
                     "heterogeneity_tau(log)": re["tau"], "I2": re["I2"],
                     "p_sign_exact": p_sign, "p_wilcoxon_exact": p_w, "p_ttest_log": float(t.pvalue)})
    df = pd.DataFrame(rows)
    # Holm correction across the 7 metals on the exact sign test (the minimum achievable p with k=6 is 0.031)
    order = np.argsort(df["p_sign_exact"].values); m = len(df); adj = np.empty(m); run = 0.0
    for r, idx in enumerate(order):
        run = max(run, (m - r) * df["p_sign_exact"].values[idx]); adj[idx] = min(1.0, run)
    df["p_sign_Holm"] = adj
    def verdict(r):
        if r["pairs_lower"] == r["n_pairs"] and r["CI95_high_%"] < 0: return "Heating REDUCES leachate (consistent, all pairs)"
        if r["pairs_higher"] == r["n_pairs"] and r["CI95_low_%"] > 0: return "Heating INCREASES leachate (consistent, all pairs)"
        if r["CI95_high_%"] < 0: return "Reduced on average (not in every pair)"
        if r["CI95_low_%"] > 0: return "Increased on average (not in every pair)"
        return "No reliable effect / inconsistent between pairs"
    df["verdict"] = df.apply(verdict, axis=1)
    return df.round(4)

def leave_one_pair_out(data: ModelData, sd_meas: float = 0.05) -> pd.DataFrame:
    """Robustness: geometric-mean relative change when each pair is dropped in turn."""
    rows = []
    for p in range(1, 7):
        s = metal_summary(data, sd_meas, exclude_pairs=(p,))
        for r in s.itertuples():
            rows.append({"dropped_pair": p, "metal": r.metal, "geo_mean_rel_change_%": r._5})
    return pd.DataFrame(rows).pivot(index="metal", columns="dropped_pair", values="geo_mean_rel_change_%").reindex(data.metals)

def K_robustness(data: ModelData, metal: str, K_grid=(0.5, 0.75, 1.0, 1.5, 2.0, 3.0)) -> pd.DataFrame:
    """Demonstrates: relative change is invariant to K; absolute ΔLE is not."""
    i = data.metals.index(metal); rows = []
    for K in K_grid:
        pt = paired_table(data, K); sub = pt[pt.metal == metal]
        rows.append({"K": K, "mean_relative_change_%_over_pairs": sub["relative_change_%"].mean(),
                     "median_relative_change_%": sub["relative_change_%"].median(),
                     "mean_dLE_pp": sub["delta_LE_pp"].mean()})
    return pd.DataFrame(rows)

def latent_extraction_effect(fit) -> pd.DataFrame:
    """Model-based heating effect on the LATENT extraction fraction e (assumption-dependent through K): posterior of
    e_h - e_n (percentage points) averaged over the 6 pairs, from the fitted hierarchical model."""
    e = flat(fit.idata, "e")                               # (draws, 7, 12)
    cases = fit.data.cases
    n_idx = [cases.index(str(p)) for p in range(1, 7)]; h_idx = [cases.index(f"{p}A") for p in range(1, 7)]
    d = 100 * (e[:, :, h_idx] - e[:, :, n_idx]).mean(axis=2)
    lo, med, hi = np.percentile(d, [2.5, 50, 97.5], axis=0)
    return pd.DataFrame({"mean_delta_e_median_pp": med, "CI95_low_pp": lo, "CI95_high_pp": hi,
                         "P(heating lowers e)": (d < 0).mean(0)}, index=fit.data.metals).round(3)
