import sys, os, pickle, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import calculations as calc, bayesian_model as bm
from data_loader import load_workbook_data
D = load_workbook_data("/mnt/user-data/uploads/Leaching_Efficiency_calculation_12_Cases.xlsx")
MD = bm.ModelData.build(D.reference, D.leachate, calc.Assumptions())
out = {}
for sc in "ABCD":
    f = bm.fit_model(MD, sc, draws=800, tune=800, chains=4, cores=1)
    dg = bm.diagnostics(f)
    out[sc] = dict(K=bm.K_summary(f), diag={k: v for k, v in dg.items() if k != "summary"}, ident=bm.identifiability_report(f) if sc != "A" else None,
                   ppc=None)
    pp = bm.posterior_predictive(f); out[sc]["ppc"] = dict(p_max=pp["p_max"], cov=pp["coverage95"])
    out[sc]["fit"] = f
    print(sc, out[sc]["diag"], flush=True)
    pickle.dump({k: {kk: vv for kk, vv in v.items() if kk != "fit"} for k, v in out.items()}, open("/tmp/final_summ.pkl", "wb"))
cmp = bm.compare_models({k: v["fit"] for k, v in out.items()}); print(cmp, flush=True)
pickle.dump({"cmp": cmp, **{k: {kk: vv for kk, vv in v.items() if kk != "fit"} for k, v in out.items()}}, open("/tmp/final_summ.pkl", "wb"))
sens = bm.prior_sensitivity(MD, "D", bm.Priors(), draws=400, tune=600, chains=2)
print(sens.to_string(), flush=True)
pickle.dump({"cmp": cmp, "sens": sens, **{k: {kk: vv for kk, vv in v.items() if kk != "fit"} for k, v in out.items()}}, open("/tmp/final_summ.pkl", "wb"))
print("DONE", flush=True)
