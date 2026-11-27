"""
calculations.py
===============
Deterministic calculations (no statistics, no model).

Every function states which quantities are
  [MEASURED]   read directly from the workbook (ICP leachate concentrations),
  [REFERENCE]  the large-sample ICP black-mass composition (workbook, unit label disputed),
  [CALCULATED] arithmetic on the above,
  [ASSUMED]    batch mass (1 g), DES volume (100 mL, user-confirmed), dilution (none further).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from data_loader import METALS, case_meta

# ---------------------------------------------------------------- assumptions
@dataclass(frozen=True)
class Assumptions:
    batch_mass_g: float = 1.0        # [ASSUMED] literal '*1' in every workbook formula; no record found
    des_volume_mL: float = 100.0     # [CONFIRMED by user]
    extra_dilution: float = 1.0      # [ASSUMED] 1 = leachate values are used exactly as tabulated (no second dilution)
    ref_is_mg_per_kg: bool = True    # [ASSUMED] the 'mg/L' reference values are really mg metal / kg black mass,
                                     #           which is what B/10^6 = weight fraction requires.

# ---------------------------------------------------------------- baseline (workbook methodology)
def baseline_le(reference: pd.Series, leachate: pd.DataFrame, a: Assumptions = Assumptions()) -> pd.DataFrame:
    """
    Workbook methodology, reproduced:
        C = B/1e6              weight fraction
        E = C * m              g metal in batch               (m = 1 g)
        G = E / V_mL           g/mL if everything dissolved   (V = 100 mL)
        H = G * 1e6            mg/L  (1 g/mL = 1e6 mg/L)
        LE = F*100/H           %
    With m=1, V=100, extra_dilution=1 this is identical to the workbook.
    """
    C = reference / 1e6
    E = C * a.batch_mass_g
    G = E / a.des_volume_mL
    H = G * 1e6
    return leachate.mul(a.extra_dilution).mul(100).div(H, axis=0)

def inventory_mg(reference: pd.Series, a: Assumptions = Assumptions()) -> pd.Series:
    """[CALCULATED] reference metal inventory in the batch, mg  = (B/1e6) * m[g] * 1000."""
    return reference / 1e6 * a.batch_mass_g * 1000.0

def leached_mg(leachate: pd.DataFrame, a: Assumptions = Assumptions()) -> pd.DataFrame:
    """[CALCULATED] measured leached mass, mg = C[mg/L] * V[L] * dilution."""
    return leachate * (a.des_volume_mL / 1000.0) * a.extra_dilution

def le_from_masses(leached: pd.DataFrame, inventory: pd.Series, K: pd.Series | float = 1.0) -> pd.DataFrame:
    """Corrected LE (%) = leached / (inventory * K) * 100.  K is applied per metal, identical for all 12 cases."""
    K = pd.Series(K, index=inventory.index) if np.isscalar(K) else K
    return leached.div(inventory * K, axis=0) * 100.0

def verify_against_excel(le_py: pd.DataFrame, le_excel: pd.DataFrame, tol: float = 1e-9) -> dict:
    diff = (le_py - le_excel).abs()
    return {"max_abs_diff_percent_points": float(diff.max().max()),
            "n_cells": int(diff.size), "passes": bool(diff.max().max() <= tol)}

# ---------------------------------------------------------------- exploratory data analysis
def efficiency_table(le: pd.DataFrame) -> pd.DataFrame:
    return le.round(2)

def above_100_table(le: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in le.index:
        for c in le.columns:
            v = le.loc[m, c]
            if v > 100:
                meta = case_meta(c)
                rows.append({"metal": m, "case": c, "heated": meta["heated"], "pair": meta["pair"],
                             "LE_%": round(v, 2), "excess_over_100_pp": round(v - 100, 2)})
    return pd.DataFrame(rows, columns=["metal", "case", "heated", "pair", "LE_%", "excess_over_100_pp"])

def per_metal_stats(le: pd.DataFrame) -> pd.DataFrame:
    heated = [c for c in le.columns if c.endswith("A")]
    non = [c for c in le.columns if not c.endswith("A")]
    out = pd.DataFrame({
        "min": le.min(axis=1), "max": le.max(axis=1), "median": le.median(axis=1),
        "range": le.max(axis=1) - le.min(axis=1),
        "mean_non_heated": le[non].mean(axis=1), "mean_heated": le[heated].mean(axis=1),
        "median_non_heated": le[non].median(axis=1), "median_heated": le[heated].median(axis=1),
        "n_above_100_nonheated": (le[non] > 100).sum(axis=1), "n_above_100_heated": (le[heated] > 100).sum(axis=1),
    })
    out["n_above_100_total"] = out["n_above_100_nonheated"] + out["n_above_100_heated"]
    def pattern(r):
        n, h = r["n_above_100_nonheated"], r["n_above_100_heated"]
        if n == 0 and h == 0: return "never > 100 %"
        if n > 0 and h > 0: return "both heated and non-heated"
        return "non-heated only" if n > 0 else "heated only"
    out["where_above_100"] = out.apply(pattern, axis=1)
    out["K_min_physical_bound"] = le.max(axis=1) / 100.0   # K_i >= max_j LE_ij/100 if every extraction fraction e_ij <= 1
    return out.round(3)

def pair_table_raw(le: pd.DataFrame) -> pd.DataFrame:
    """Long table of the six pairs, original (uncorrected) efficiencies."""
    rows = []
    for p in range(1, 7):
        n, h = str(p), f"{p}A"
        for m in le.index:
            rows.append({"pair": p, "metal": m, "LE_nonheated": le.loc[m, n], "LE_heated": le.loc[m, h],
                         "delta_LE_pp": le.loc[m, h] - le.loc[m, n],
                         "rel_change_%": (le.loc[m, h] - le.loc[m, n]) / le.loc[m, n] * 100})
    return pd.DataFrame(rows)

def composition_sanity(reference: pd.Series) -> dict:
    """Plausibility of the 'mg/L' reference values read as mg/kg solid."""
    w = reference / 1e6
    return {"sum_weight_fraction": float(w.sum()), "sum_wt_percent": float(w.sum() * 100),
            "as_mg_per_L_digest_would_need_g_per_L": float(reference.sum() / 1000.0)}
