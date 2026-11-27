"""
data_loader.py
==============
Read the leaching workbook WITHOUT modifying it and return a clean, structured dataset.

Design rules (from the project brief)
-------------------------------------
* The original workbook is opened read-only and is never written to.
* Columns are located from their HEADINGS, not from fixed cell addresses
  (sheet '1A' has a shifted layout: metal names in column J, data in A..I).
* The 'Base' sheet is filled to Excel's row limit (1,048,566 rows) with one
  7-value block copied ~131,000 times.  We never stream it all: we read only
  the first rows and detect the repetition cheaply.
* Blank cells are kept as NaN, never silently turned into 0.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from openpyxl import load_workbook

METALS: List[str] = ["Li", "Ni", "Mn", "Co", "Al", "Fe", "Cu"]
CASES: List[str] = ["1", "1A", "2", "2A", "3", "3A", "4", "4A", "5", "5A", "6", "6A"]
BASE_SCAN_ROWS = 120           # rows of 'Base' we actually read
HEADER_KEY = "ICP DATA OF BLACK MASS"

# heading prefix -> semantic role (mirrors the brief's column list A..J)
ROLE_PREFIXES = {
    "icp_bm": "ICP DATA OF BLACK MASS",
    "wt_frac": "TOTAL CONCENTRATION",
    "batch_frac": "Wt fraction in our batch",
    "leachate": "Amount of metals in leachate",
    "theo_G": "If everything leached",
    "theo_ppm": "Converting to ppm",
    "le_excel": "L.E using leachate",
}


def case_meta(case: str) -> dict:
    heated = case.endswith("A")
    pair = int(case.rstrip("A"))
    return {"case": case, "heated": heated, "heating": int(heated), "pair": pair,
            "partner": f"{pair}" if heated else f"{pair}A"}


def _norm_formula(f: Optional[str]) -> Optional[str]:
    """Replace every cell reference by REF so that formula *patterns* can be compared."""
    if not isinstance(f, str) or not f.startswith("="):
        return None
    return re.sub(r"\$?[A-Z]{1,3}\$?\d+", "REF", f)


@dataclass
class LeachData:
    source_path: str
    sheetnames: List[str]
    reference: pd.Series                 # ICP value of black mass per metal (as in workbook, labelled mg/L)
    leachate: pd.DataFrame               # metals x cases, mg/L as in workbook
    le_excel: pd.DataFrame               # cached Excel LE (%) metals x cases
    layout: pd.DataFrame                 # per-sheet layout detection result
    formula_patterns: pd.DataFrame       # role x sheet-count of normalised formula text
    reference_by_case: pd.DataFrame      # metals x cases (to prove identical)
    cases: pd.DataFrame                  # case metadata
    base_rows: pd.DataFrame              # raw dump of genuine Base region (formulas + cached values)
    base_info: Dict[str, object] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def _rows(ws, max_row, max_col=14):
    return [list(r) for r in ws.iter_rows(min_row=1, max_row=max_row, max_col=max_col, values_only=True)]


def load_workbook_data(path: str | Path) -> LeachData:
    path = str(path)
    wf = load_workbook(path, read_only=True, data_only=False)   # formulas
    wv = load_workbook(path, read_only=True, data_only=True)    # cached values
    sheetnames = list(wf.sheetnames)
    warnings: List[str] = []

    layout_rows, pat_rows = [], []
    ref_by_case, leach, le_x = {}, {}, {}
    for case in CASES:
        if case not in sheetnames:
            warnings.append(f"Sheet '{case}' is missing from the workbook.")
            continue
        F, V = _rows(wf[case], 20), _rows(wv[case], 20)
        # 1) header row = row containing 'ICP DATA OF BLACK MASS'
        hdr = None
        for r, row in enumerate(F):
            for c, v in enumerate(row):
                if isinstance(v, str) and v.strip().startswith(HEADER_KEY):
                    hdr = r
        if hdr is None:
            warnings.append(f"Sheet '{case}': header row not found."); continue
        # 2) roles from headings in that row
        roles = {}
        for c, v in enumerate(F[hdr]):
            if isinstance(v, str):
                for role, pref in ROLE_PREFIXES.items():
                    if v.strip().startswith(pref):
                        roles[role] = c
        # 3) metal-name column = the column containing 'Li' just below the header
        mcol = next((c for c, v in enumerate(F[hdr + 1]) if v == "Li"), None)
        if mcol is None:
            warnings.append(f"Sheet '{case}': metal-name column not found."); continue
        misplaced = mcol != 0
        rr = {}
        for k in range(1, 8):
            name = F[hdr + k][mcol]
            rr[name] = hdr + k
        if sorted(rr) != sorted(METALS):
            warnings.append(f"Sheet '{case}': metals found {sorted(rr)} != expected.")
        ref_by_case[case] = pd.Series({m: V[rr[m]][roles["icp_bm"]] for m in METALS if m in rr})
        leach[case] = pd.Series({m: V[rr[m]][roles["leachate"]] for m in METALS if m in rr})
        le_x[case] = pd.Series({m: V[rr[m]][roles["le_excel"]] for m in METALS if m in rr})
        layout_rows.append({"case": case, "header_row_excel": hdr + 1, "metal_col_excel": chr(65 + mcol),
                            "shifted_layout": misplaced,
                            **{f"col_{k}": chr(65 + v) for k, v in roles.items()}})
        for role in ["wt_frac", "batch_frac", "theo_G", "theo_ppm", "le_excel"]:
            for m in METALS:
                f = F[rr[m]][roles[role]]
                pat_rows.append({"case": case, "role": role, "metal": m,
                                 "pattern": _norm_formula(f) or "HARD-CODED VALUE",
                                 "formula": f if isinstance(f, str) else None})

    leachate = pd.DataFrame(leach).reindex(index=METALS, columns=[c for c in CASES if c in leach])
    le_excel = pd.DataFrame(le_x).reindex(index=METALS, columns=leachate.columns)
    ref_df = pd.DataFrame(ref_by_case).reindex(index=METALS, columns=leachate.columns)
    reference = ref_df.iloc[:, 0].astype(float)
    pats = pd.DataFrame(pat_rows)
    formula_patterns = (pats.groupby(["role", "pattern"]).agg(n_cells=("case", "size"),
                                                              n_sheets=("case", "nunique")).reset_index())

    # ---------------- Base sheet (genuine region only) -----------------
    wsF, wsV = wf["Base"], wv["Base"]
    F, V = _rows(wsF, BASE_SCAN_ROWS), _rows(wsV, BASE_SCAN_ROWS)
    dump = []
    for r in range(len(F)):
        for c in range(len(F[r])):
            if F[r][c] is not None:
                dump.append({"cell": f"{chr(65 + c)}{r + 1}", "content": F[r][c],
                             "cached_value": V[r][c] if isinstance(F[r][c], str) and str(F[r][c]).startswith("=") else None})
    base_rows = pd.DataFrame(dump)
    try:
        declared_last_row = wsF.max_row
    except Exception:
        declared_last_row = None

    base_info = _inspect_base(F, V, declared_last_row, reference)
    return LeachData(source_path=path, sheetnames=sheetnames, reference=reference, leachate=leachate,
                     le_excel=le_excel, layout=pd.DataFrame(layout_rows), formula_patterns=formula_patterns,
                     reference_by_case=ref_df, cases=pd.DataFrame([case_meta(c) for c in leachate.columns]),
                     base_rows=base_rows, base_info=base_info, warnings=warnings)


def _inspect_base(F, V, declared_last_row, reference: pd.Series) -> dict:
    """Characterise the Base sheet: NMC blocks, orphan data, duplicate/alternate reference block."""
    info: dict = {"declared_last_row": declared_last_row}
    col = lambda r, c: F[r][c] if r < len(F) and c < len(F[r]) else None
    # NMC blocks (different material; NOT part of the seven-metal analysis)
    info["nmc_header_rows"] = [r + 1 for r in range(len(F)) if isinstance(col(r, 1), str) and "NMC" in col(r, 1)]
    nmc = {}
    for r in range(3, 8):
        if col(r, 0) in ("Li", "Ni", "Mn", "Co"):
            nmc[col(r, 0)] = {"icp_ug_L": col(r, 1), "wt_frac_formula": col(r, 3)}
    info["nmc_block"] = nmc
    if nmc:
        f = nmc.get("Li", {}).get("wt_frac_formula")
        info["nmc_digestion_formula"] = f      # shows the documented digestion arithmetic for NMC only
    # orphan leachate values on rows 18..24 of Base (black-mass block, only Li & Ni filled)
    orphan = {}
    for r in range(17, 24):
        m, v = col(r, 0), col(r, 5)
        if m in METALS and isinstance(v, (int, float)):
            orphan[m] = v
    info["orphan_leachate_in_base"] = orphan
    # error cells cached in the Base black-mass block
    errs = [f"{chr(65 + c)}{r + 1}" for r in range(len(V)) for c in range(len(V[r]))
            if isinstance(V[r][c], str) and V[r][c].startswith("#")]
    info["error_cells"] = errs
    # first un-headed numeric block after the main tables -> alternate 7-value 'reference'
    alt_start, alt_vals = None, []
    for r in range(40, len(F)):
        v = col(r, 1)
        if isinstance(v, (int, float)):
            if alt_start is None: alt_start = r + 1
            alt_vals.append(float(v))
            if len(alt_vals) == 7: break
        elif alt_vals:
            break
    info["alt_block_start_row"] = alt_start
    info["alt_block_values"] = alt_vals
    if len(alt_vals) == 7:
        info["alt_equals_reference_for"] = [m for m, a in zip(METALS, alt_vals) if np.isclose(a, reference[m], rtol=0, atol=1e-9)]
    # periodicity (period 8 rows) beyond the first block => fill-down artefact
    sig = []
    for r in range(47, len(F)):
        v = col(r, 1)
        sig.append(None if v is None else (round(v, 6) if isinstance(v, (int, float)) else "H"))
    period8 = len(sig) > 24 and all(sig[i] == sig[i + 8] for i in range(8, len(sig) - 8) if sig[i] is not None or sig[i + 8] is not None)
    info["repeat_block_period8"] = bool(period8)
    if declared_last_row and alt_start:
        info["estimated_copies"] = int((declared_last_row - alt_start + 1) // 8)
    return info
