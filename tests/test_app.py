import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from streamlit.testing.v1 import AppTest
os.environ["BLACKMASS_XLSX"] = "/mnt/user-data/uploads/Leaching_Efficiency_calculation_12_Cases.xlsx"
at = AppTest.from_file(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py"), default_timeout=600)
at.run(); assert not at.exception, at.exception
for page in ["Data Audit","Data Explorer","ML Model","Correction Analysis","Monte Carlo","Heating Analysis","Export"]:
    at.sidebar.radio[0].set_value(page); at.run()
    print(page, "exceptions:", [e.value for e in at.exception])
    assert not at.exception
# fit scenario D with small settings through the UI, then revisit pages that need a fit
at.sidebar.radio[0].set_value("ML Model"); at.run()
ni = {n.label: n for n in at.number_input}
ni["Draws/chain"].set_value(200); ni["Tuning"].set_value(300); ni["Chains"].set_value(2); ni["CPU cores"].set_value(1)
[b for b in at.button if b.label.startswith("▶ Fit selected")][0].click(); at.run()
assert not at.exception, at.exception; print("fit via UI ok; tabs:", len(at.tabs))
for page in ["Correction Analysis","Monte Carlo","Heating Analysis","Export"]:
    at.sidebar.radio[0].set_value(page); at.run(); print(page,"after fit exceptions:",[e.value for e in at.exception]); assert not at.exception
print("APP TEST PASSED")
