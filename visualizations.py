"""visualizations.py – Plotly figures used by the app (all return plotly Figure objects)."""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from bayesian_model import posterior_array

HEAT, NON = "#d1495b", "#2e86ab"

def fig_le_heatmap(le: pd.DataFrame, title="Original leaching efficiency (%)"):
    z = le.values
    fig = go.Figure(go.Heatmap(z=z, x=list(le.columns), y=list(le.index), colorscale="RdYlBu_r", zmid=100,
                               text=np.round(z, 1), texttemplate="%{text}", colorbar=dict(title="LE %")))
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            if z[i, j] > 100:
                fig.add_shape(type="rect", x0=j - .5, x1=j + .5, y0=i - .5, y1=i + .5, line=dict(color="black", width=2))
    fig.update_layout(title=title + " – black boxes: > 100 %", yaxis_autorange="reversed", height=420)
    return fig

def fig_le_bars(le: pd.DataFrame, metal: str):
    ps = list(range(1, 7))
    fig = go.Figure()
    fig.add_bar(x=[f"pair {p}" for p in ps], y=[le.loc[metal, str(p)] for p in ps], name="non-heated", marker_color=NON)
    fig.add_bar(x=[f"pair {p}" for p in ps], y=[le.loc[metal, f"{p}A"] for p in ps], name="heated", marker_color=HEAT)
    fig.add_hline(y=100, line_dash="dash", annotation_text="100 %")
    fig.update_layout(barmode="group", title=f"{metal}: heated vs non-heated", yaxis_title="LE (%)", height=380)
    return fig

def fig_slopes(le: pd.DataFrame, metal: str):
    fig = go.Figure()
    for p in range(1, 7):
        fig.add_scatter(x=["non-heated", "heated"], y=[le.loc[metal, str(p)], le.loc[metal, f"{p}A"]], mode="lines+markers", name=f"pair {p}")
    fig.update_layout(title=f"{metal}: paired change", yaxis_title="LE (%)", height=380)
    return fig

def fig_K_posterior(Kd: np.ndarray, metals, kmin=None):
    fig = go.Figure()
    for i, m in enumerate(metals):
        fig.add_trace(go.Violin(y=Kd[:, i], name=m, box_visible=True, meanline_visible=True, points=False))
    if kmin is not None:
        fig.add_trace(go.Scatter(x=list(metals), y=list(kmin), mode="markers", name="K_min (e ≤ 1 bound)",
                                 marker=dict(symbol="line-ew", size=28, line=dict(width=3, color="black"))))
    fig.add_hline(y=1, line_dash="dot", annotation_text="K = 1")
    fig.update_layout(title="Posterior of correction factors K_i (assumption-dependent above K_min)", yaxis_title="K", height=430)
    return fig

def fig_trace(idata, var: str, labels=None, max_series=7):
    a = posterior_array(idata, var)
    if a.ndim == 2: a = a[:, :, None]
    k = min(a.shape[2], max_series)
    fig = make_subplots(rows=k, cols=1, shared_xaxes=True, subplot_titles=[f"{var}[{labels[i] if labels else i}]" for i in range(k)])
    for i in range(k):
        for c in range(a.shape[0]):
            fig.add_scatter(y=a[c, :, i], mode="lines", line=dict(width=.7), name=f"chain {c}", showlegend=(i == 0), row=i + 1, col=1)
    fig.update_layout(height=170 * k + 60, title=f"Trace plots: {var}")
    return fig

def fig_ppc(pp: dict, metals):
    fig = go.Figure()
    for i, m in enumerate(metals):
        r = pp["le_rep"][:, i, :]
        fig.add_trace(go.Box(y=r.ravel(), name=m, marker_color="lightgray", boxpoints=False))
        fig.add_trace(go.Scatter(x=[m] * pp["le_obs"].shape[1], y=pp["le_obs"][i], mode="markers", marker=dict(color="black", size=6),
                                 name="observed" if i == 0 else None, showlegend=(i == 0)))
    fig.add_hline(y=100, line_dash="dash")
    fig.update_layout(title="Posterior predictive check: replicated vs observed apparent LE (%)", height=420)
    return fig

def fig_prior_pred(ppd: dict, le_obs: np.ndarray, metals):
    fig = go.Figure()
    for i, m in enumerate(metals):
        fig.add_trace(go.Box(y=np.clip(ppd["LE_pct"][:, i, :].ravel(), 0, 600), name=m, marker_color="lightsteelblue", boxpoints=False))
        fig.add_trace(go.Scatter(x=[m] * le_obs.shape[1], y=le_obs[i], mode="markers", marker=dict(color="black", size=6), showlegend=False))
    fig.update_layout(title="Prior predictive check (apparent LE %, clipped at 600 for display)", height=400)
    return fig

def fig_profile(df: pd.DataFrame, metal: str):
    fig = go.Figure(go.Scatter(x=df["K"], y=df["delta_neg2loglik"], mode="lines+markers"))
    fig.add_vline(x=float(df["K_min_bound"].iloc[0]), line_dash="dash", annotation_text="K_min = max LE/100")
    fig.add_hline(y=3.84, line_dash="dot", annotation_text="χ²₁ 95 %")
    fig.update_layout(title=f"Profile likelihood of K for {metal}: wall below the bound, flat plateau above", xaxis_title="K", xaxis_type="log",
                      yaxis_title="Δ(−2 log L)", yaxis_range=[0, min(40, float(df["delta_neg2loglik"].max()))], height=400)
    return fig

def fig_mc_dist(mc, metal: str, cases=None):
    i = mc.data.metals.index(metal); cases = cases or mc.data.cases
    fig = go.Figure()
    for c in cases:
        j = mc.data.cases.index(c)
        fig.add_trace(go.Violin(y=mc.le_corr[:, i, j], name=c, points=False, box_visible=True,
                                line_color=HEAT if c.endswith("A") else NON, opacity=.8))
    fig.add_hline(y=100, line_dash="dash", annotation_text="100 %")
    fig.update_layout(title=f"{metal}: Monte-Carlo corrected LE ({mc.n_sim:,} simulations; source: {mc.source})", yaxis_title="LE (%)", height=430)
    return fig

def fig_corr_vs_orig(summary: pd.DataFrame, metal: str):
    s = summary[summary.metal == metal]
    fig = go.Figure()
    fig.add_scatter(x=s.case, y=s["LE_original_%"], mode="markers", name="original", marker=dict(color="black", size=9, symbol="x"))
    fig.add_scatter(x=s.case, y=s["LE_corrected_median_%"], mode="markers", name="corrected (median)", marker=dict(color=HEAT, size=9),
                    error_y=dict(type="data", symmetric=False, array=s["LE_corrected_CI95_high_%"] - s["LE_corrected_median_%"],
                                 arrayminus=s["LE_corrected_median_%"] - s["LE_corrected_CI95_low_%"]))
    fig.add_hline(y=100, line_dash="dash")
    fig.update_layout(title=f"{metal}: original vs corrected (95 % uncertainty interval)", yaxis_title="LE (%)", height=400)
    return fig

def fig_heating_forest(ms: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ms["geo_mean_rel_change_%"], y=ms["metal"], mode="markers", marker=dict(size=10, color=HEAT),
                             error_x=dict(type="data", symmetric=False, array=ms["CI95_high_%"] - ms["geo_mean_rel_change_%"],
                                          arrayminus=ms["geo_mean_rel_change_%"] - ms["CI95_low_%"]), name="geo-mean (95 % CI)"))
    fig.add_vline(x=0, line_dash="dash")
    fig.update_layout(title="Relative heating effect on leachate (K-free): (heated − non-heated)/non-heated, %", xaxis_title="%", height=380,
                      yaxis_autorange="reversed")
    return fig

def fig_pair_effects(pt: pd.DataFrame):
    fig = px.line(pt, x="pair", y="relative_change_%", color="metal", markers=True)
    fig.add_hline(y=0, line_dash="dash")
    fig.update_layout(title="Relative change per pair (K-free)", height=400)
    return fig
