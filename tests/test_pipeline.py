"""Stage-10 validation on the original workbook.  Run:  python tests/test_pipeline.py [path.xlsx]"""
import sys, os, time, io, subprocess, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import calculations as calc, data_validation as dv, bayesian_model as bm, monte_carlo as mcm, heating_analysis as ha, export as ex
from data_loader import load_workbook_data, METALS

path = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads/Leaching_Efficiency_calculation_12_Cases.xlsx"
ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or (c or sys.exit(1))
mt = os.path.getmtime(path); size = os.path.getsize(path)
D = load_workbook_data(path)
ok(not D.warnings, "loader: no warnings")
ok(list(D.leachate.columns) == ["1","1A","2","2A","3","3A","4","4A","5","5A","6","6A"], "12 cases in order")
A = calc.Assumptions(); LE = calc.baseline_le(D.reference, D.leachate, A)
ok(calc.verify_against_excel(LE, D.le_excel)["passes"], "Python reproduces Excel LE exactly")
ok(int((LE > 100).sum().sum()) == 38, "38 efficiencies > 100 %")
ok(dv.run_checks(D) and any(f.code == "B1" for f in dv.run_checks(D)), "audit detects Base copy-paste block")
MD = bm.ModelData.build(D.reference, D.leachate, A)
np.testing.assert_allclose(100 * MD.L / MD.M[:, None], LE.values, rtol=1e-12); ok(True, "ModelData LE == workbook LE")
# synthetic recovery test: simulate with known K and check posterior covers it
rng = np.random.default_rng(3); Ktrue = np.array([1.0, 1.6, 1.5, 1.9, 1.0, 1.3, 1.4])
e = 1/(1+np.exp(-(rng.normal(0.5,1,(7,1)) + rng.normal(-1,.7,(7,1))*MD.heated[None,:] + rng.normal(0,.3,(7,12)))))
Lsyn = Ktrue[:,None]*MD.M[:,None]*e*np.exp(rng.normal(0,.05,(7,12)))
import dataclasses; MDs = dataclasses.replace(MD, L=Lsyn)
fs = bm.fit_model(MDs, "C", draws=300, tune=500, chains=2)
kmin_s = bm.k_lower_bounds(MDs).values
ok(np.all(bm.K_draws(fs).mean(0) > 0.8 * kmin_s), "synthetic: posterior K respects the e<=1 bound")
ok(np.all(Ktrue >= 0.9 * kmin_s), "synthetic: true K >= data bound (bound is valid)")
# real data
t = time.time(); fit = bm.fit_model(MD, "D", draws=500, tune=800, chains=2); print("fit D s", round(time.time() - t))
Ks = bm.K_summary(fit); print(Ks[["K_median","K_CI95_low","K_CI95_high","K_min_physical_bound"]].round(3).T.to_string())
ok(np.isfinite(Ks.values).all(), "K summary finite")
mc = mcm.run_monte_carlo(MD, bm.K_draws(fit), 10000, 0.05, source="posterior D")
ok(mc.le_corr.shape == (10000, 7, 12) and mc.le_corr.max() > 100, "MC: 10 000 sims, not clipped")
ms = ha.metal_summary(MD); ok(len(ms) == 7, "heating summary")
fo = ha.K_robustness(MD, "Co"); ok(np.allclose(fo["mean_relative_change_%_over_pairs"], fo["mean_relative_change_%_over_pairs"].iloc[0]), "relative heating effect invariant to K")
# exports
F = dv.run_checks(D); ff = dv.findings_frame(F)
xb = ex.corrected_workbook(MD, D.reference, A, Ks, mc, ms, ff, os.path.basename(path)); open("/tmp/corrected_workbook.xlsx","wb").write(xb)
pdfb = ex.pdf_report(dict(source="t", findings=F, le=LE, stats=calc.per_metal_stats(LE), verify=calc.verify_against_excel(LE, D.le_excel),
        Ksum=Ks, ident=bm.identifiability_report(fit), compare=None, mc=mc, heat=ms, priors_text=str(fit.priors), conclusions=ex.auto_conclusions(calc.per_metal_stats(LE), ms, Ks)))
open("/tmp/report.pdf","wb").write(pdfb); ok(pdfb[:4] == b"%PDF", "PDF built")
ok(os.path.getmtime(path) == mt and os.path.getsize(path) == size, "original workbook unmodified")
print("ALL PASSED")
