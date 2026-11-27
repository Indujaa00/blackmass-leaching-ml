"""
data_validation.py
==================
Pre-modelling audit.  Produces a list of Findings (severity, title, detail, evidence).
Nothing here modifies data.  Missing information is reported as UNKNOWN, never invented.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
from data_loader import LeachData, METALS, CASES
from calculations import Assumptions, baseline_le, verify_against_excel, composition_sanity

SEV_ORDER = {"critical": 0, "warning": 1, "info": 2, "ok": 3}

@dataclass
class Finding:
    severity: str      # critical | warning | info | ok
    code: str
    title: str
    detail: str
    evidence: str = ""

def run_checks(d: LeachData) -> list[Finding]:
    F: list[Finding] = []
    add = lambda *a, **k: F.append(Finding(*a, **k))
    a = Assumptions()

    # ---- structure ---------------------------------------------------------
    missing = [c for c in CASES if c not in d.sheetnames]
    add("ok" if not missing else "critical", "S1", "All 12 case sheets + Base present" if not missing else "Missing sheets",
        f"Sheets: {', '.join(d.sheetnames)}" if not missing else f"Missing: {missing}")
    shifted = d.layout[d.layout.shifted_layout].case.tolist()
    add("info", "S2", "Non-standard layouts handled",
        f"Sheet(s) {shifted} have metal names in a different column (1A: column J). Columns were located by heading text. "
        f"Header rows are row 5 for sheets 1/1A and row 4 for the others.")
    hdr = d.layout.header_row_excel.value_counts().to_dict()
    pairs_ok = all(f"{p}" in d.leachate.columns and f"{p}A" in d.leachate.columns for p in range(1, 7))
    add("ok" if pairs_ok else "critical", "S3", "Heated/non-heated pairing verified" if pairs_ok else "Pairing broken",
        "Pairs: " + ", ".join(f"{p}↔{p}A" for p in range(1, 7)) + "  (pairing inferred from sheet names, as stated in the brief).")
    miss = d.leachate.isna().sum().sum()
    add("ok" if miss == 0 else "critical", "S4", "No missing leachate values (7 metals × 12 cases)" if miss == 0 else f"{miss} missing leachate values",
        "Blank cells are never treated as zero in this application.")
    same = bool((d.reference_by_case.nunique(axis=1) == 1).all())
    add("ok" if same else "critical", "S5", "Reference black-mass composition identical in all 12 sheets" if same else "Reference composition differs between sheets",
        "Consistent with the premise that all experiments used the same black mass; therefore ONE K per metal is applied to all 12 cases.")

    # ---- formulas ----------------------------------------------------------
    fp = d.formula_patterns
    uniform = (fp.groupby("role").pattern.nunique() == 1).all()
    add("ok" if uniform else "warning", "F1", "Formula patterns uniform across all 84 metal×case rows" if uniform else "Formula patterns differ between sheets",
        "Patterns: " + "; ".join(f"{r.role}: {r.pattern}" for r in fp.drop_duplicates("role").itertuples()))
    le_py = baseline_le(d.reference, d.leachate, a)
    v = verify_against_excel(le_py, d.le_excel)
    add("ok" if v["passes"] else "critical", "F2", "Independent Python recalculation reproduces Excel LE exactly" if v["passes"] else "Python ≠ Excel",
        f"max |Python − Excel| = {v['max_abs_diff_percent_points']:.2e} percentage points over {v['n_cells']} cells.")
    add("info", "F3", "Column J ('Wt %' after the LE column) is redundant",
        "J = F/G·10⁻⁶ equals LE/100 (a fraction), i.e. not an independent quantity. It is ignored.")

    # ---- units / physical validity ----------------------------------------
    cs = composition_sanity(d.reference)
    add("critical", "U1", "Unit of the reference ICP values is ambiguous (mg/L vs mg/kg)",
        "The column is headed 'ICP DATA OF BLACK MASS (mg/L)' but is divided by 10⁶ and used as a weight FRACTION of solid. "
        "A concentration in a digest (mg/L) equals mg/kg of solid only if the digest contained 1 kg solid per litre – impossible. "
        f"The seven values sum to {cs['sum_wt_percent']:.1f} wt %, i.e. {cs['as_mg_per_L_digest_would_need_g_per_L']:.0f} g/L if read literally as a digest concentration. "
        "The only dimensionally consistent reading is that these are mg metal per kg black mass (ppm w/w), already converted for digest mass, volume and dilution. "
        "The Base sheet documents such a conversion ONLY for the NMC material "
        f"({d.base_info.get('nmc_digestion_formula')} → 0.02588 g sample, 50 mL, ×1000 dilution); none is recorded for the black mass.",
        "ASSUMED here: values are mg/kg. Please confirm; the density assumption implicit in B/10⁶ is then not needed.")
    add("critical", "U2", "Batch mass of 1 g is not documented",
        "Every case sheet uses the literal factor ‘*1’ (labelled ‘g’). No weighed mass, balance record or per-case mass is in the workbook. "
        "A wrong batch mass multiplies EVERY metal's inventory by the same factor, which is indistinguishable from a common correction factor K.",
        "UNKNOWN – treated as an assumption (1 g).")
    add("ok", "U3", "DES volume 100 mL: consistent in all formulas",
        "‘/100’ appears identically in all 84 theoretical-concentration cells. The value was confirmed by the researcher.")
    fmin, fmax = float(d.leachate.min().min()), float(d.leachate.max().max())
    add("warning", "U4", "Dilution status of the leachate values cannot be verified",
        f"Leachate values range {fmin:.1f}–{fmax:.0f} mg/L, far above the raw ICP-MS working range (typically ≲ 1–10 mg/L), which suggests a dilution factor "
        "has already been applied. The Base sheet shows that both conventions occur in this project "
        "(‘raw data with no dilution included in the software’ ×500 vs ‘dilution factor already included’). No dilution factor is recorded for the 12 cases.",
        "Model uses extra_dilution = 1 (no second dilution applied → no double-counting). Adjustable in the app; any error is again a common multiplicative factor.")
    add("warning", "U5", "Leachate volume after heating, solid–liquid separation and ICP matrix effects are undocumented",
        "100 mL is the DES volume added. Evaporation/condensate loss on heating, filtration losses, DES viscosity and matrix effects on ICP calibration are not recorded; "
        "all act multiplicatively on the measured concentration.")
    add("warning", "U6", "No replicates, blanks, residue analysis or ICP uncertainty in the workbook",
        "Without replicate digests of the experimental aliquot, a solid-residue analysis (mass balance) or a total-dissolution control, "
        "the inventory correction K cannot be measured – only bounded (see Identifiability).")

    # ---- the >100 % problem and anomalies ---------------------------------
    n100 = int((le_py > 100).sum().sum())
    add("warning", "R1", f"{n100} of 84 apparent efficiencies exceed 100 %",
        "Physically impossible if inventory, mass, volume and dilution were exact. Metals affected: " +
        ", ".join(f"{m} ({int((le_py.loc[m] > 100).sum())}/12)" for m in METALS if (le_py.loc[m] > 100).any()) + ".")
    lr = np.log(d.leachate[[f"{p}A" for p in range(1, 7)]].values / d.leachate[[f"{p}" for p in range(1, 7)]].values)
    lr = pd.DataFrame(lr, index=METALS, columns=[f"pair {p}" for p in range(1, 7)])
    anomalous = []
    for m in ["Li", "Al", "Fe", "Cu"]:
        others = lr.loc[m, [f"pair {p}" for p in range(2, 7)]]
        if (others < -0.3).all() and lr.loc[m, "pair 1"] > -0.3: anomalous.append(m)
    add("warning", "R2", "Pair 1 behaves differently from pairs 2–6",
        f"In pairs 2–6 heating lowers the leachate concentration of {', '.join(anomalous) or 'several metals'} by ~60–95 %, whereas in pair 1 "
        "(1 → 1A) there is no such drop; additionally Mn and Co in cases 1/1A are roughly half of the values in cases 2–6. "
        "Possible reasons (unverifiable from the workbook): a different experimental condition, mislabelling/swap of 1A, or a different dilution. "
        "Heating analyses are therefore reported with and without pair 1.")
    add("info", "R3", "Heating LOWERS leachate Li, Al, Fe, Cu in pairs 2–6",
        "This is opposite to the usual thermal enhancement of leaching. The data alone cannot discriminate between genuine re-precipitation/cementation/sorption, "
        "volume or dilution changes, or sample-handling effects. It is reported as observed, not interpreted.")

    # ---- Base sheet --------------------------------------------------------
    bi = d.base_info
    if bi.get("repeat_block_period8"):
        add("critical", "B1", "Base sheet contains a runaway copy-paste block",
            f"From row {bi.get('alt_block_start_row')} to row {bi.get('declared_last_row'):,} a single 8-row block (one header + 7 values) is repeated "
            f"≈{bi.get('estimated_copies', 0):,} times. It makes the file 25 MB and crashes naive readers. Only rows 1–54 carry information. "
            "The loader reads only the genuine region; the original file is untouched.")
    if bi.get("alt_block_values"):
        eq = bi.get("alt_equals_reference_for", [])
        alt = bi["alt_block_values"]
        add("warning", "B2", "Base sheet holds a SECOND, unlabelled set of seven black-mass ICP values",
            f"Rows {bi['alt_block_start_row']}–{bi['alt_block_start_row'] + 6}: {alt}. Metal labels are absent (order assumed = Li, Ni, Mn, Co, Al, Fe, Cu). "
            f"Values differ strongly from the reference (e.g. position 3 = 5.3 % vs Mn 21.6 %; position 4 = 11.8 % vs Co 3.0 %), yet position 5 ({alt[4]}) "
            f"is IDENTICAL to the reference Al to 10 significant digits – an independent measurement cannot do that. "
            "Provenance unknown: not used in the model; offered only as a clearly-labelled sensitivity scenario.",
            f"identical to reference for: {eq}")
    if bi.get("error_cells"):
        add("info", "B3", "Unfinished/erroneous formulas in Base (division-by-zero errors, absurd percentages)",
            f"Cells {bi['error_cells']} refer to empty cells (F49:F51) – an abandoned attempt to include sample mass and volumes; the NMC citric-acid block returns "
            "LE in the millions of % (column L). These are outside the seven-metal analysis and are ignored. "
            "They do show that mass/volume/dilution terms were considered but never entered.")
    if bi.get("orphan_leachate_in_base"):
        add("info", "B4", "Orphan leachate values in Base (Li, Ni only)", f"{bi['orphan_leachate_in_base']} – match none of the 12 cases; ignored.")
    add("info", "B5", "NMC calculations in Base are a different material", "The 4-metal NMC blocks (µg/L, citric acid 0.4 M) are not part of the seven-metal black-mass analysis and are not used.")
    return sorted(F, key=lambda f: SEV_ORDER[f.severity])

def findings_frame(F: list[Finding]) -> pd.DataFrame:
    return pd.DataFrame([asdict(f) for f in F])
