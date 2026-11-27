"""
app.py – Streamlit application
Run:  streamlit run app.py
The workbook is only READ. Nothing is ever written back to it.
"""
from __future__ import annotations
import hashlib, os, tempfile
from dataclasses import replace
import numpy as np
import pandas as pd
import streamlit as st

import calculations as calc
import data_validation as dv
import bayesian_model as bm
import monte_carlo as mcm
import heating_analysis as ha
import visualizations as viz
import export as ex
from data_loader import load_workbook_data, METALS

st.set_page_config(page_title="Black-mass correction & leaching ML", layout="wide", page_icon="🔋")
DEFAULT_PATH = os.environ.get("BLACKMASS_XLSX", "Leaching_Efficiency_calculation_12_Cases.xlsx")

# ----------------------------------------------------------------------------- data loading
@st.cache_resource(show_spinner="Reading workbook (read-only; the Base sheet is huge, only its first rows are read)…")
def _load(path: str, stamp: str):
    return load_workbook_data(path)

def get_data():
    up = st.sidebar.file_uploader("Workbook (.xlsx) – optional", type=["xlsx"])
    path = DEFAULT_PATH
    if up is not None:
        b = up.getvalue(); h = hashlib.md5(b).hexdigest()[:10]
        path = os.path.join(tempfile.gettempdir(), f"upload_{h}.xlsx")
        if not os.path.exists(path):
            with open(path, "wb") as f: f.write(b)            # a COPY; the user's file is untouched
    path = st.sidebar.text_input("…or path to workbook", path)
    if not os.path.exists(path):
        st.error(f"Workbook not found: {path}. Upload it in the sidebar or set BLACKMASS_XLSX."); st.stop()
    return _load(path, str(os.path.getmtime(path)))

D = None
st.sidebar.title("🔋 Black-mass ML")
D = get_data()
page = st.sidebar.radio("Section", ["Dashboard", "Data Audit", "Data Explorer", "ML Model", "Correction Analysis",
                                    "Monte Carlo", "Heating Analysis", "Export"])
st.sidebar.markdown("---")
st.sidebar.subheader("Experimental assumptions")
batch_g = st.sidebar.number_input("Batch mass (g)  ⚠ not documented", 0.01, 100.0, 1.0, 0.01)
des_ml = st.sidebar.number_input("DES volume (mL)  ✔ confirmed", 1.0, 1000.0, 100.0, 1.0)
dil = st.sidebar.number_input("Extra dilution factor (1 = values already final)", 0.01, 10000.0, 1.0, 0.01)
A = calc.Assumptions(batch_g, des_ml, dil)
LE0 = calc.baseline_le(D.reference, D.leachate, A)
MD = bm.ModelData.build(D.reference, D.leachate, A)
S = st.session_state
S.setdefault("fits", {}); S.setdefault("mc", None); S.setdefault("extra", {})

def warn_ident():
    st.warning("**Identifiability limit.** The 12 leaching measurements constrain K_i only through K_i ≥ max_j LE_ij/100. "
               "Above that bound K_i is set by priors/assumptions (and K also absorbs batch-mass, volume, dilution and calibration errors). "
               "Posterior K values are **model estimates, not measurements**.", icon="⚠️")

def current_fit():
    fits = S["fits"]
    if not fits: return None
    key = st.sidebar.selectbox("Fitted scenario in use", list(fits), index=list(fits).index("D") if "D" in fits else 0)
    return fits[key]

# ============================================================================= Dashboard
if page == "Dashboard":
    st.title("Black-mass composition correction & leaching analysis")
    n100 = int((LE0 > 100).sum().sum())
    c = st.columns(5)
    c[0].metric("Experiments", len(D.leachate.columns)); c[1].metric("Metals", len(METALS))
    c[2].metric("Heated", int(D.cases.heated.sum())); c[3].metric("Non-heated", int((~D.cases.heated).sum()))
    c[4].metric("Apparent LE > 100 %", f"{n100} / 84")
    warn_ident()
    st.plotly_chart(viz.fig_le_heatmap(LE0), width="stretch")
    f = dv.run_checks(D)
    crit = [x for x in f if x.severity == "critical"]
    st.subheader("Top audit issues")
    for x in crit: st.error(f"**{x.title}** – {x.detail[:300]}…")
    st.caption("Open 'Data Audit' for all findings. Workflow: Audit → Explorer → ML Model (fit) → Correction → Monte Carlo → Heating → Export.")

# ============================================================================= Data audit
elif page == "Data Audit":
    st.title("Data audit")
    F = dv.run_checks(D); fr = dv.findings_frame(F)
    icon = {"critical": "🛑", "warning": "⚠️", "info": "ℹ️", "ok": "✅"}
    for x in F:
        with st.expander(f"{icon[x.severity]} [{x.code}] {x.title}", expanded=x.severity == "critical"):
            st.write(x.detail)
            if x.evidence: st.caption(x.evidence)
    st.subheader("Layout detected per sheet"); st.dataframe(D.layout, width="stretch")
    st.subheader("Formula patterns (normalised)"); st.dataframe(D.formula_patterns, width="stretch")
    st.subheader("Excel vs Python"); st.json(calc.verify_against_excel(LE0 if (batch_g, des_ml, dil) == (1.0, 100.0, 1.0) else calc.baseline_le(D.reference, D.leachate), D.le_excel))
    st.subheader("Base sheet – genuine region (rows 1–120 read)"); st.dataframe(D.base_rows.astype(str), width="stretch", height=300)

# ============================================================================= Data explorer
elif page == "Data Explorer":
    st.title("Data explorer")
    t1, t2, t3, t4 = st.tabs(["Raw inputs", "Original efficiencies", "Exceedances", "Heated vs non-heated"])
    with t1:
        st.markdown("**Reference black-mass ICP** (workbook label: mg/L; treated as mg/kg)")
        st.dataframe(pd.DataFrame({"ICP_ref": D.reference, "weight_%": D.reference / 1e4, "inventory_mg_in_batch": calc.inventory_mg(D.reference, A)}).round(3))
        st.markdown("**Leachate ICP (mg/L)**"); st.dataframe(D.leachate)
        sel_m = st.selectbox("Metal", METALS); sel_c = st.selectbox("Case", list(D.leachate.columns))
        st.metric(f"{sel_m} in case {sel_c}: leachate / original LE", f"{D.leachate.loc[sel_m, sel_c]:.2f} mg/L", f"{LE0.loc[sel_m, sel_c]:.1f} %")
    with t2:
        st.plotly_chart(viz.fig_le_heatmap(LE0), width="stretch")
        st.dataframe(calc.efficiency_table(LE0))
        st.dataframe(calc.per_metal_stats(LE0))
    with t3:
        a100 = calc.above_100_table(LE0); st.dataframe(a100, width="stretch")
        st.write("Where do exceedances occur?"); st.dataframe(calc.per_metal_stats(LE0)[["where_above_100", "n_above_100_nonheated", "n_above_100_heated", "K_min_physical_bound"]])
    with t4:
        m = st.selectbox("Metal for pair plot", METALS, key="pm")
        c1, c2 = st.columns(2); c1.plotly_chart(viz.fig_le_bars(LE0, m), width="stretch"); c2.plotly_chart(viz.fig_slopes(LE0, m), width="stretch")
        st.dataframe(calc.pair_table_raw(LE0).query("metal == @m").round(2))

# ============================================================================= ML model
elif page == "ML Model":
    st.title("Bayesian hierarchical model")
    warn_ident()
    with st.expander("Model equations", expanded=False):
        st.latex(r"\log L_{ij}\sim\mathcal N(\log K_i+\log M_i+\log e_{ij},\ \sigma_i),\quad \mathrm{logit}\,e_{ij}=\alpha_i+\beta_i H_j+\gamma_{i,p(j)}")
        st.latex(r"\text{D: }\log K_i=\mu_K+\tau_K z_i;\quad \text{likelihood depends on }K_ie_{ij}\ \Rightarrow\ K_i\ge\max_j L_{ij}/M_i\text{ only}")
    c = st.columns(4)
    scen = c[0].selectbox("Scenario", list(bm.SCENARIOS), index=3, format_func=lambda k: f"{k}: {bm.SCENARIOS[k]}")
    draws = c[1].number_input("Draws/chain", 100, 5000, 1000, 100); tune = c[2].number_input("Tuning", 100, 5000, 1000, 100)
    chains = c[3].number_input("Chains", 2, 8, 4); cores = st.number_input("CPU cores", 1, 16, min(4, os.cpu_count() or 1))
    st.subheader("Prior assumptions (editable)")
    p = bm.Priors(); c = st.columns(4)
    sdK = c[0].slider("sd of log K (B/C/μ_K)", .05, 1.5, p.sd_muK, .05, help="0.35 ≈ ±40 % 1σ mismatch. ASSUMPTION.")
    tau = c[1].slider("τ_K scale (D)", .02, 1.0, p.sd_tauK, .02)
    sda = c[2].slider("sd of extraction logit α", .5, 3.0, p.sd_alpha, .1, help="≈1.6 ⇒ uniform prior on baseline extraction")
    sds = c[3].slider("measurement-error scale σ", .02, .5, p.sd_sigma, .01)
    c = st.columns(3)
    pool = c[0].checkbox("Pool extraction across metals (sensitivity only)", False)
    useclos = c[1].checkbox("Mass-closure constraint Σ K_i w_i ≤ f_max", False)
    fmax = c[2].number_input("f_max", 0.37, 1.0, 0.7, .01, disabled=not useclos)
    pri = replace(p, sd_K_common=sdK, sd_K_indep=sdK, sd_muK=sdK, sd_tauK=tau, sd_alpha=sda, sd_sigma=sds, pool_extraction=pool,
                  closure_fmax=fmax if useclos else None)
    up = st.file_uploader("Optional independent composition evidence (CSV: metal, weight_fraction — replicate digests of the experimental aliquot)", type=["csv"])
    ie = pd.read_csv(up) if up else None
    if ie is not None: st.dataframe(ie)
    b1, b2 = st.columns(2)
    if b1.button("▶ Fit selected scenario", type="primary"):
        with st.spinner("Sampling (NUTS)…"):
            S["fits"][scen] = bm.fit_model(MD, scen, pri, int(draws), int(tune), int(chains), int(cores), independent_evidence=ie)
    if b2.button("▶▶ Fit all four scenarios (A–D) and compare"):
        prog = st.progress(0.0)
        for n, k in enumerate("ABCD"):
            prog.progress(n / 4, f"Fitting {k}…"); S["fits"][k] = bm.fit_model(MD, k, pri, int(draws), int(tune), int(chains), int(cores), independent_evidence=ie)
        prog.progress(1.0)
    fit = current_fit()
    if fit is None:
        st.info("No model fitted yet. Press a fit button (≈1–5 min depending on cores)."); 
    else:
        t = st.tabs(["Correction factors", "Diagnostics", "Predictive checks", "Identifiability", "Scenario comparison", "Prior sensitivity"])
        with t[0]:
            Ks = bm.K_summary(fit); st.dataframe(Ks, width="stretch")
            st.plotly_chart(viz.fig_K_posterior(bm.K_draws(fit), MD.metals, bm.k_lower_bounds(MD).values), width="stretch")
            st.caption(f"Scenario {fit.scenario}: {bm.SCENARIOS[fit.scenario]}. Sampling time {fit.elapsed_s:.0f} s.")
        with t[1]:
            dg = bm.diagnostics(fit); c = st.columns(3)
            c[0].metric("max R-hat", f"{dg['max_rhat']:.3f}"); c[1].metric("min ESS bulk", f"{dg['min_ess_bulk']:.0f}"); c[2].metric("divergences", dg["n_divergences"])
            if dg["max_rhat"] > 1.01 or dg["n_divergences"] > 0: st.warning("Convergence not ideal: increase draws/tuning or chains; interpret with caution.")
            st.dataframe(dg["summary"], width="stretch")
            v = st.selectbox("Trace variable", ["K", "alpha", "beta", "sigma"]); st.plotly_chart(viz.fig_trace(fit.idata, v, MD.metals), width="stretch")
        with t[2]:
            c1, c2 = st.columns(2)
            if c1.button("Posterior predictive check"):
                S["ppc"] = bm.posterior_predictive(fit)
            if c2.button("Prior predictive check"):
                S["ppd"] = bm.prior_predictive(MD, fit.scenario, fit.priors)
            if "ppc" in S:
                pp = S["ppc"]; st.plotly_chart(viz.fig_ppc(pp, MD.metals), width="stretch")
                st.dataframe(pd.DataFrame({"P(max LE_rep ≥ observed)": pp["p_max"], "P(min LE_rep ≤ observed)": pp["p_min"]}, index=MD.metals).round(3))
                st.caption("p near 0 or 1 = the model cannot reproduce the data (expected for scenario A where K = 1 caps LE near 100 %). "
                           f"95 % predictive coverage of observations: {pp['coverage95']:.2f}")
            if "ppd" in S: st.plotly_chart(viz.fig_prior_pred(S["ppd"], 100 * MD.L / MD.M[:, None], MD.metals), width="stretch")
        with t[3]:
            st.markdown("**1. Prior-free bound** K_i ≥ max_j LE_ij/100"); st.dataframe(pd.concat([bm.k_lower_bounds(MD), bm.required_noise_for_K1(MD)], axis=1).T)
            st.markdown("**2. Prior→posterior contraction** (`info_beyond_bound` ≈ 0 ⇒ data added nothing beyond the bound)")
            if fit.scenario != "A": st.dataframe(bm.identifiability_report(fit), width="stretch")
            st.markdown("**3. Profile likelihood** (flat plateau = not identifiable)")
            mm = st.selectbox("Metal", METALS, index=3)
            st.plotly_chart(viz.fig_profile(bm.profile_likelihood_K(MD, mm, fit.priors.sd_sigma), mm), width="stretch")
        with t[4]:
            fits = S["fits"]
            if len(fits) > 1:
                st.dataframe(bm.compare_models(fits), width="stretch")
                st.markdown("""**Reading this table.** A (K=1) is rejected if its predictive fit is clearly worse. Differences among B, C, D reflect prior structure
more than data (K is identified only by the e ≤ 1 bound). Many Pareto-k > 0.7 values mean PSIS-LOO is unreliable here. **Defensible choice:** D (hierarchical) on scientific
grounds – it separates a common part μ_K (batch mass, volume, dilution) from metal-specific parts – but its K values must be reported as assumption-dependent scenarios.""")
            else: st.info("Fit at least two scenarios (button 'Fit all four').")
        with t[5]:
            st.write("Refits scenario under alternative priors (≈ 9 fits, slow on few cores). Medians that move with the prior = not identified.")
            if st.button("Run prior-sensitivity sweep"):
                bar = st.progress(0.0)
                S["sens"] = bm.prior_sensitivity(MD, fit.scenario if fit.scenario != "A" else "D", pri, progress=lambda f, m: bar.progress(min(f, 1.0), m))
            if "sens" in S: st.dataframe(S["sens"], width="stretch")

# ============================================================================= Correction analysis
elif page == "Correction Analysis":
    st.title("Correction analysis")
    warn_ident(); fit = current_fit()
    if fit is None: st.info("Fit a model first (ML Model) – showing only the uncorrected quantities."); st.dataframe(calc.inventory_mg(D.reference, A).rename("reference inventory (mg)")); st.stop()
    Ks = bm.K_summary(fit); inv = calc.inventory_mg(D.reference, A)
    tab = pd.DataFrame({"reference inventory (mg)": inv, "K median": Ks.K_median, "K 95 % CI low": Ks.K_CI95_low, "K 95 % CI high": Ks.K_CI95_high,
                        "corrected inventory (mg)": inv * Ks.K_median, "corrected inv. low": inv * Ks.K_CI95_low, "corrected inv. high": inv * Ks.K_CI95_high})
    st.dataframe(tab.round(3), width="stretch")
    mc = mcm.run_monte_carlo(MD, K_post=bm.K_draws(fit), n_sim=10000, source=f"posterior of scenario {fit.scenario}")
    m = st.selectbox("Metal", METALS, key="cm")
    st.plotly_chart(viz.fig_corr_vs_orig(mc.summary, m), width="stretch")
    st.dataframe(mc.summary.query("metal == @m").set_index("case").round(3).drop(columns=["metal"]), width="stretch")
    st.caption("Corrected values below 100 % are partly built in: K was estimated under e ≤ 1. Not independent validation.")

# ============================================================================= Monte Carlo
elif page == "Monte Carlo":
    st.title("Monte-Carlo simulation"); warn_ident()
    c = st.columns(4)
    n = c[0].number_input("Simulations (≥ 10 000)", 10000, 200000, 10000, 5000); sdm = c[1].slider("Analytical rel. error (ICP) σ", 0.0, .3, .05, .01)
    sdv = c[2].slider("Rel. error of DES volume", 0.0, .1, 0.0, .005); seed = c[3].number_input("Seed", 0, 10**6, 12345)
    options = ["K = 1 (no correction), measurement uncertainty only"]
    fit = None
    if S["fits"]:
        fit = current_fit(); options.append(f"Posterior of fitted scenario {fit.scenario}")
    options += ["Assumption-only scenario B (prior, unconditioned)", "Assumption-only scenario C (prior)", "Assumption-only scenario D (prior)"]
    src = st.selectbox("Source of K", options)
    pri = bm.Priors()
    if "prior)" in src or "unconditioned" in src:
        pri = replace(pri, sd_K_common=st.slider("prior sd log K", .05, 1.5, .35, .05), sd_K_indep=st.session_state.get("x", .35))
    if st.button("▶ Run simulation", type="primary"):
        rng = np.random.default_rng(int(seed))
        if src.startswith("K = 1"): mc = mcm.run_monte_carlo(MD, None, int(n), sdm, int(seed), "K = 1 (no correction)", sd_volume=sdv)
        elif src.startswith("Posterior"): mc = mcm.run_monte_carlo(MD, bm.K_draws(fit), int(n), sdm, int(seed), f"posterior of scenario {fit.scenario}", sd_volume=sdv)
        else:
            sc = src.split("scenario ")[1][0]
            pri = replace(pri, sd_K_indep=pri.sd_K_common, sd_muK=pri.sd_K_common)
            mc = mcm.run_monte_carlo(MD, None, int(n), sdm, int(seed), f"assumption-only prior, scenario {sc} (no data conditioning)",
                                     K_scenario_draws=mcm.sample_K_prior(sc, pri, int(n), rng), sd_volume=sdv)
        S["mc"] = mc
    mc = S["mc"]
    if mc is not None:
        st.success(f"{mc.n_sim:,} simulations – K source: {mc.source}")
        st.dataframe(mc.metal_summary, width="stretch")
        m = st.selectbox("Metal", METALS, key="mcm")
        st.plotly_chart(viz.fig_mc_dist(mc, m), width="stretch"); st.plotly_chart(viz.fig_corr_vs_orig(mc.summary, m), width="stretch")
        st.dataframe(mc.summary.query("metal == @m").round(3), width="stretch")
        over = mc.summary[mc.summary["P(LE_corrected>100%)"] > 0.5]
        if len(over): st.warning("Cases where the corrected LE still exceeds 100 % more often than not (not clipped): other causes (dilution, mass, volume, matrix) must be investigated."); st.dataframe(over)

# ============================================================================= Heating
elif page == "Heating Analysis":
    st.title("Heated vs non-heated"); 
    st.info("Relative change = (L_h − L_n)/L_n is **independent of K** (same black mass in both runs; assumes equal mass/volume/dilution within a pair – not documented). "
            "Absolute ΔLE scales as 1/K and is assumption-dependent.")
    sdm = st.slider("Analytical rel. error σ (assumed)", 0.01, .3, .05, .01)
    excl = st.multiselect("Exclude pairs (e.g. anomalous pair 1)", [1, 2, 3, 4, 5, 6])
    ms = ha.metal_summary(MD, sdm, tuple(excl))
    st.plotly_chart(viz.fig_heating_forest(ms), width="stretch")
    st.dataframe(ms.set_index("metal"), width="stretch")
    st.caption("Exact sign test with 6 pairs cannot go below p = 0.031; after Holm correction over 7 metals none can reach 0.05. Judge by consistency and intervals.")
    st.subheader("Paired experiments")
    pt = ha.paired_table(MD); st.plotly_chart(viz.fig_pair_effects(pt), width="stretch")
    fit = S["fits"].get("D") or (next(iter(S["fits"].values())) if S["fits"] else None)
    Kp = bm.K_draws(fit) if fit else None
    pu = ha.paired_uncertainty(MD, Kp, 10000, sdm)
    m = st.selectbox("Metal", METALS, key="hm"); st.dataframe(pu.query("metal == @m").set_index("pair").round(2), width="stretch")
    st.subheader("Robustness to K"); st.dataframe(ha.K_robustness(MD, m).round(2), width="stretch")
    st.subheader("Leave-one-pair-out geometric-mean change (%)"); st.dataframe(ha.leave_one_pair_out(MD, sdm).round(1), width="stretch")
    if fit: st.subheader("Model-based latent extraction change (assumption-dependent)"); st.dataframe(ha.latent_extraction_effect(fit))

# ============================================================================= Export
elif page == "Export":
    st.title("Export"); st.caption("New files only – the original workbook is never modified.")
    fit = current_fit() if S["fits"] else None
    if fit is None: st.info("Fit a model first for K-dependent exports. Unfitted exports use K = 1.")
    Kd = bm.K_draws(fit) if fit else None
    Ksum = bm.K_summary(fit) if fit else pd.DataFrame({"K_median": 1.0, "K_CI95_low": 1.0, "K_CI95_high": 1.0}, index=METALS)
    mc = S["mc"] if (S["mc"] is not None) else mcm.run_monte_carlo(MD, Kd, 10000, 0.05, source=f"posterior of {fit.scenario}" if fit else "K = 1")
    heat = ha.metal_summary(MD, 0.05); findings = dv.run_checks(D); ff = dv.findings_frame(findings)
    c = st.columns(3)
    c[0].download_button("Corrected efficiencies (CSV)", ex.csv_bytes(mc.summary, False), "corrected_efficiencies.csv")
    c[1].download_button("Correction factors (CSV)", ex.csv_bytes(Ksum), "correction_factors.csv")
    if Kd is not None: c[2].download_button("Posterior draws of K (CSV)", ex.csv_bytes(ex.posterior_draws_frame(Kd, METALS), False), "posterior_K_draws.csv")
    c = st.columns(3)
    c[0].download_button("Monte-Carlo summary (CSV)", ex.csv_bytes(mc.metal_summary), "monte_carlo_summary.csv")
    c[1].download_button("Heating analysis (CSV)", ex.csv_bytes(heat, False), "heating_analysis.csv")
    c[2].download_button("Corrected Excel workbook", ex.corrected_workbook(MD, D.reference, A, Ksum, mc, heat, ff, os.path.basename(D.source_path)),
                         "corrected_workbook.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if st.button("Build PDF report"):
        pri = fit.priors if fit else bm.Priors()
        payload = dict(source=os.path.basename(D.source_path), findings=findings, le=LE0, stats=calc.per_metal_stats(LE0),
                       verify=calc.verify_against_excel(calc.baseline_le(D.reference, D.leachate), D.le_excel),
                       Ksum=Ksum if fit else None, ident=bm.identifiability_report(fit) if fit and fit.scenario != "A" else None,
                       compare=bm.compare_models(S["fits"]) if len(S["fits"]) > 1 else None, mc=mc, heat=heat,
                       priors_text=str(pri), conclusions=ex.auto_conclusions(calc.per_metal_stats(LE0), heat, Ksum))
        S["pdf"] = ex.pdf_report(payload)
    if "pdf" in S: st.download_button("Download PDF report", S["pdf"], "scientific_report.pdf", mime="application/pdf")
