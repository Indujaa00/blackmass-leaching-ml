# Black-mass composition correction & leaching-efficiency ML

Bayesian hierarchical analysis of 12 leaching experiments (cases 1–6 non-heated, 1A–6A heated; Li, Ni, Mn, Co, Al, Fe, Cu).

## Run
```bash
pip install -r requirements.txt
export BLACKMASS_XLSX="/path/to/Leaching Efficiency calculation 12 Cases.xlsx"   # or upload in the sidebar
streamlit run app.py
python tests/test_pipeline.py "/path/to/workbook.xlsx"      # headless end-to-end validation
python tests/test_app.py                                    # drives every Streamlit page
```
The workbook is opened **read-only**; every export is a **new** file. Only the first 120 rows of the `Base` sheet are read
(it contains ~131 000 copies of one block down to Excel's last row; see audit finding B1).

## Modules
| file | role |
|---|---|
| `data_loader.py` | heading-based column detection (handles the shifted `1A` layout), Base-sheet inspection |
| `data_validation.py` | audit findings (severity-ranked), never alters data |
| `calculations.py` | workbook methodology reproduced exactly; EDA tables; physical bound K_min |
| `bayesian_model.py` | PyMC scenarios A–D, diagnostics, predictive checks, LOO, **identifiability** (bound, profile likelihood, contraction, prior sweep) |
| `monte_carlo.py` | ≥10 000 simulations, joint K draws + measurement error, no clipping |
| `heating_analysis.py` | paired K-free analysis, random-effects pooling, leave-one-pair-out |
| `visualizations.py`, `export.py`, `app.py` | Plotly figures; Excel/CSV/PDF; Streamlit UI |

## Scientific model
`log L_ij ~ N(log K_i + log M_i + log e_ij, σ_i)`, `logit e_ij = α_i + β_i H_j + γ_{i,p(j)}`; scenarios A (K=1), B (common K), C (independent), D (`log K_i = μ_K + τ_K z_i`).

## Read this before interpreting K
* The likelihood depends on `K_i·e_ij` only. The leaching data give **K_i ≥ max_j LE_ij/100** (assuming e ≤ 1) and nothing more.
* Above the bound K is set by priors. K also absorbs batch mass, volume, dilution and calibration errors; the workbook documents none of them.
* Therefore posterior K are **assumption-dependent scenarios, not measurements**. They become measurable only with independent evidence:
  replicate digests of the *experimental aliquot* (upload CSV `metal,weight_fraction` on the ML page), residue analysis (mass balance),
  or a total-dissolution control. Record batch mass and dilution factors.
* Corrected LE < 100 % is partly built in (K estimated under e ≤ 1): not independent validation.
* Heating analysis uses `L_h/L_n`, independent of K (needs equal mass/volume/dilution within a pair – undocumented).

## Assumptions made (all editable in the app)
batch mass 1 g (undocumented), DES 100 mL (confirmed), no extra dilution, reference values are mg/kg, ICP relative error prior σ≈0.10,
prior sd of log K = 0.35. No literature values are used.
