"""
export.py – downloadable products.  The ORIGINAL workbook is never opened for writing; a NEW workbook is created.
"""
from __future__ import annotations
import io, datetime as dt
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
from bayesian_model import ModelData

ARIAL = "Arial"
BLUE = Font(name=ARIAL, color="0000FF")      # hard-coded inputs
BOLD = Font(name=ARIAL, bold=True)
BLACK = Font(name=ARIAL)

def csv_bytes(df: pd.DataFrame, index=True) -> bytes:
    return df.to_csv(index=index).encode("utf-8")

def corrected_efficiency_long(mc) -> pd.DataFrame:
    return mc.summary.copy()

def posterior_draws_frame(Kd: np.ndarray, metals, n=None) -> pd.DataFrame:
    df = pd.DataFrame(Kd, columns=[f"K_{m}" for m in metals]); return df.iloc[:n] if n else df

def corrected_workbook(data: ModelData, reference: pd.Series, assum, Ksum: pd.DataFrame, mc, heating: pd.DataFrame,
                       findings: pd.DataFrame, source_name: str) -> bytes:
    """New workbook. 'Original_LE' and 'Corrected_LE_medianK' are LIVE FORMULAS from the Inputs sheet."""
    wb = Workbook(); ws = wb.active; ws.title = "README"
    lines = [
        ("Corrected leaching-efficiency workbook (generated – original workbook untouched)", True),
        (f"Source workbook: {source_name}   |   generated {dt.datetime.now():%Y-%m-%d %H:%M}", False),
        ("", False),
        ("Legend: blue = values copied from the original workbook or user assumptions; black = formulas; 'MODEL' sheets = model estimates.", False),
        ("MEASURED: leachate ICP (Inputs). REFERENCE: black-mass ICP (unit label disputed, treated as mg/kg). CALCULATED: Original_LE (workbook methodology).", False),
        ("MODEL-ESTIMATED / ASSUMPTION-DEPENDENT: K_MODEL, Corrected_LE_medianK, MC_summary, Heating.  These are NOT experimentally validated.", False),
        ("K cannot be identified from leaching data alone: only K_i >= max_j LE_ij/100 is data-driven.", False),
        ("Key assumptions are in cells on 'Inputs' (batch mass, DES volume, dilution).", False),
    ]
    for r, (t, b) in enumerate(lines, 1):
        ws.cell(r, 1, t).font = BOLD if b else BLACK
    ws.column_dimensions["A"].width = 140

    wi = wb.create_sheet("Inputs")
    wi["A1"], wi["B1"] = "Assumption", "Value"; wi["A1"].font = wi["B1"].font = BOLD
    for r, (k, v) in enumerate([("Batch mass (g) [ASSUMED]", assum.batch_mass_g), ("DES volume (mL) [CONFIRMED]", assum.des_volume_mL),
                                ("Extra dilution factor [ASSUMED 1]", assum.extra_dilution)], 2):
        wi.cell(r, 1, k).font = BLACK; c = wi.cell(r, 2, v); c.font = BLUE
    hdr = 7
    wi.cell(hdr, 1, "Metal").font = BOLD; wi.cell(hdr, 2, "Reference ICP (as in workbook; read as mg/kg)").font = BOLD
    wi.cell(hdr, 3, "Reference inventory (mg) = B/1e6*m*1000").font = BOLD
    for j, c in enumerate(data.cases): wi.cell(hdr, 4 + j, f"Leachate {c} (mg/L)").font = BOLD
    for i, m in enumerate(data.metals):
        r = hdr + 1 + i
        wi.cell(r, 1, m).font = BLACK
        wi.cell(r, 2, float(reference[m])).font = BLUE
        wi.cell(r, 3, f"=B{r}/10^6*$B$2*1000").font = BLACK
        for j, c in enumerate(data.cases):
            v = wi.cell(r, 4 + j, float(data.L[i, j] / (assum.des_volume_mL / 1000) / assum.extra_dilution)); v.font = BLUE
    wi.column_dimensions["A"].width = 34
    for col in range(2, 4 + 12 + 1): wi.column_dimensions[get_column_letter(col)].width = 18

    wo = wb.create_sheet("Original_LE")
    wo["A1"] = "Original LE (%) = leachate[mg/L]*V[L]*dilution / inventory[mg] *100  (identical to workbook methodology)"; wo["A1"].font = BOLD
    wo.cell(3, 1, "Metal").font = BOLD
    for j, c in enumerate(data.cases): wo.cell(3, 2 + j, c).font = BOLD
    for i, m in enumerate(data.metals):
        r = 4 + i; wo.cell(r, 1, m).font = BLACK
        for j in range(12):
            col = get_column_letter(4 + j)
            cell = wo.cell(r, 2 + j, f"=Inputs!{col}{hdr + 1 + i}*($B$3_PLACEHOLDER)")
    # replace placeholder with correct absolute refs to Inputs
    for i in range(7):
        for j in range(12):
            col = get_column_letter(4 + j)
            c = wo.cell(4 + i, 2 + j)
            c.value = f"=Inputs!{col}{hdr + 1 + i}*(Inputs!$B$3/1000)*Inputs!$B$4/Inputs!$C{hdr + 1 + i}*100"
            c.number_format = "0.00"; c.font = BLACK

    wk = wb.create_sheet("K_MODEL")
    wk.cell(1, 1, "MODEL-ESTIMATED correction factors (assumption-dependent; see README)").font = BOLD
    cols = ["Metal"] + list(Ksum.columns)
    for j, c in enumerate(cols): wk.cell(3, 1 + j, c).font = BOLD
    for i, (m, row) in enumerate(Ksum.iterrows()):
        wk.cell(4 + i, 1, m).font = BLACK
        for j, v in enumerate(row.values): wk.cell(4 + i, 2 + j, float(v)).number_format = "0.000"
    medcol = get_column_letter(1 + list(Ksum.columns).index("K_median") + 1)

    wc = wb.create_sheet("Corrected_LE_medianK")
    wc["A1"] = "MODEL: Corrected LE (%) = Original_LE / K_median  (point estimate; uncertainty intervals are in MC_summary)"; wc["A1"].font = BOLD
    wc.cell(3, 1, "Metal").font = BOLD
    for j, c in enumerate(data.cases): wc.cell(3, 2 + j, c).font = BOLD
    for i, m in enumerate(data.metals):
        wc.cell(4 + i, 1, m)
        for j in range(12):
            col = get_column_letter(2 + j)
            c = wc.cell(4 + i, 2 + j, f"=Original_LE!{col}{4 + i}/K_MODEL!${medcol}${4 + i}"); c.number_format = "0.00"

    for name, df in [("MC_summary", mc.summary), ("Heating", heating), ("Audit_findings", findings)]:
        w = wb.create_sheet(name)
        for j, c in enumerate(df.columns): w.cell(1, 1 + j, str(c)).font = BOLD
        for i, row in enumerate(df.itertuples(index=False), 2):
            for j, v in enumerate(row):
                if isinstance(v, (np.floating, float)): v = float(v)
                elif isinstance(v, (np.integer,)): v = int(v)
                elif isinstance(v, (np.bool_,)): v = bool(v)
                cc = w.cell(i, 1 + j, v)
                if isinstance(v, str) and v.startswith('='): cc.data_type = 's'
        for j in range(len(df.columns)): w.column_dimensions[get_column_letter(1 + j)].width = 22
    for w in wb.worksheets:
        for row in w.iter_rows():
            for c in row:
                if c.font is None or c.font.name != ARIAL:
                    c.font = Font(name=ARIAL, bold=c.font.bold if c.font else False, color=c.font.color if c.font else None)
    bio = io.BytesIO(); wb.save(bio); return bio.getvalue()

# ------------------------------------------------------------------------------------------------ PDF
def pdf_report(payload: dict) -> bytes:
    """Scientific report (reportlab + matplotlib).  payload keys: findings, le, stats, Ksum, ident, mc, heat, compare, notes."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

    ss = getSampleStyleSheet(); body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9, leading=12)
    small = ParagraphStyle("s", parent=body, fontSize=7.5, leading=9)
    bio = io.BytesIO(); doc = SimpleDocTemplate(bio, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    S = []
    H = lambda t, l=1: S.append(Paragraph(t, ss[f"Heading{l}"]))
    P = lambda t: S.append(Paragraph(t, body))
    def T(df, fs=7, maxcols=11, fmt="{:.2f}"):
        df = df.copy()
        data = [[""] + [str(c)[:16] for c in df.columns[:maxcols]]]
        for idx, r in df.iterrows():
            data.append([str(idx)[:14]] + [fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)[:18] for v in r.values[:maxcols]])
        t = Table(data, repeatRows=1)
        t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), fs), ("GRID", (0, 0), (-1, -1), .25, colors.grey),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]))
        S.append(t); S.append(Spacer(1, 6))
    def fig_to_img(fig, w=16):
        b = io.BytesIO(); fig.savefig(b, format="png", dpi=150, bbox_inches="tight"); plt.close(fig); b.seek(0)
        im = Image(b); r = im.imageHeight / im.imageWidth; im.drawWidth = w * cm; im.drawHeight = w * cm * r; return im

    S.append(Paragraph("Black-mass composition mismatch and corrected leaching efficiency", ss["Title"]))
    P(f"Generated {dt.datetime.now():%Y-%m-%d %H:%M}. Source workbook: {payload.get('source','')}. "
      "<b>Status of results:</b> measured and directly calculated values are distinguished from MODEL-ESTIMATED values, which depend on stated assumptions and are not experimentally validated.")
    H("1. Experimental data"); P("Twelve leaching experiments (cases 1–6 non-heated, 1A–6A heated) of one black mass; seven metals (Li, Ni, Mn, Co, Al, Fe, Cu); 100 mL DES (confirmed). Reference composition: large-sample ICP value per metal, identical in all sheets.")
    H("2. Existing methodology"); P("C = B/10⁶; E = C·1 g; G = E/100 mL; H = G·10⁶ (mg/L); LE = F·100/H. Reproduced independently in Python; maximum difference to Excel = "
                                   f"{payload['verify']['max_abs_diff_percent_points']:.1e} percentage points (84 cells).")
    H("3. Identified inconsistencies")
    for f in payload["findings"][:14]:
        S.append(Paragraph(f"<b>[{f.severity.upper()}] {f.title}</b> – {f.detail}", small)); S.append(Spacer(1, 3))
    H("4. Original efficiencies (%)"); T(payload["le"], maxcols=12, fmt="{:.1f}")
    T(payload["stats"][["min", "max", "median", "range", "mean_non_heated", "mean_heated", "n_above_100_total", "K_min_physical_bound"]], maxcols=8)
    fig, ax = plt.subplots(figsize=(9, 3.2)); le = payload["le"]
    for k, c in enumerate(le.columns): ax.scatter(le.index, le[c], s=14, c="#d1495b" if c.endswith("A") else "#2e86ab")
    ax.axhline(100, ls="--", c="k"); ax.set_ylabel("LE (%)"); ax.set_title("Original LE: red = heated, blue = non-heated"); S.append(fig_to_img(fig))
    H("5. Mathematical formulation of the model")
    P("log L<sub>ij</sub> ~ Normal(log K<sub>i</sub> + log M<sub>i</sub> + log e<sub>ij</sub>, σ<sub>i</sub>); logit e<sub>ij</sub> = α<sub>i</sub> + β<sub>i</sub>H<sub>j</sub> + γ<sub>i,p(j)</sub>. "
      "Scenarios: A K=1; B common K; C independent K<sub>i</sub>; D log K<sub>i</sub> = μ<sub>K</sub> + τ<sub>K</sub>z<sub>i</sub>. "
      "<b>Identifiability:</b> the likelihood depends on K<sub>i</sub>e<sub>ij</sub> only; the data bound K<sub>i</sub> ≥ max<sub>j</sub> L<sub>ij</sub>/M<sub>i</sub> and nothing more.")
    H("6. Prior assumptions"); P(payload.get("priors_text", ""))
    H("7. Estimated correction factors (MODEL-ESTIMATED, assumption-dependent)")
    if payload.get("Ksum") is not None: T(payload["Ksum"], maxcols=8, fmt="{:.3f}")
    if payload.get("ident") is not None: T(payload["ident"], maxcols=9, fmt="{:.3f}")
    if payload.get("compare") is not None: P("<b>Model comparison (PSIS-LOO)</b> – differences are prior-dependent; Pareto-k warnings are common with 84 observations."); T(payload["compare"], maxcols=6, fmt="{:.2f}")
    H("8. Corrected efficiencies and uncertainty")
    if payload.get("mc") is not None:
        mc = payload["mc"]; P(f"{mc.n_sim:,} Monte-Carlo simulations; source of K: {mc.source}. No clipping at 100 %. Because K was estimated with the constraint e ≤ 1, corrected values below 100 % are partly built-in and not independent validation.")
        T(mc.metal_summary, maxcols=6, fmt="{:.3f}")
        s = mc.summary; fig, ax = plt.subplots(figsize=(9, 3.2))
        ax.scatter(s["LE_original_%"], s["LE_corrected_median_%"], s=12); ax.plot([0, 180], [0, 180], "k:"); ax.axhline(100, c="r", ls="--")
        ax.set_xlabel("original LE (%)"); ax.set_ylabel("corrected median LE (%)"); S.append(fig_to_img(fig, 11))
    H("9. Heated versus non-heated (relative effect is K-free)")
    if payload.get("heat") is not None:
        T(payload["heat"].set_index("metal")[["pairs_lower", "pairs_higher", "geo_mean_rel_change_%", "CI95_low_%", "CI95_high_%", "p_sign_exact", "verdict"]], maxcols=7, fmt="{:.2f}")
    H("10. Limitations")
    P("K absorbs every multiplicative error (composition, batch mass, volume, dilution, calibration/matrix). Not documented in the workbook: batch mass, dilution, digestion protocol of the black mass, replicate analyses, residue analysis. "
      "n = 6 pairs limits statistical power (smallest exact sign-test p = 0.031 before multiplicity). Pair 1 is anomalous. No literature is cited because none is supplied.")
    H("11. Conclusions")
    for t in payload.get("conclusions", []): P("• " + t)
    doc.build(S); return bio.getvalue()


def auto_conclusions(stats: pd.DataFrame, heat: pd.DataFrame, Ksum: pd.DataFrame | None = None) -> list[str]:
    """Conclusions generated strictly from computed numbers (no free-text claims beyond what the data show)."""
    out = []
    over = stats[stats.n_above_100_total > 0]
    out.append("Apparent efficiencies above 100 % occur for " + ", ".join(f"{m} ({int(r.n_above_100_total)}/12)" for m, r in over.iterrows()) +
               "; never for " + ", ".join(stats.index[stats.n_above_100_total == 0]) + ".")
    out.append("If all extraction fractions are ≤ 1, the leaching data imply K_i ≥ " + ", ".join(f"{m} {v:.2f}" for m, v in stats["K_min_physical_bound"].items()) +
               ". This bound is the only data-driven information on K; values above it are assumption-dependent.")
    out.append("A common factor (batch mass, volume, dilution) cannot be distinguished from metal-specific composition mismatch with the available data.")
    for r in heat.itertuples():
        out.append(f"{r.metal}: relative change with heating {r._5:+.0f} % (95 % CI {r._6:+.0f} to {r._7:+.0f} %), lower in {r.pairs_lower}/{r.n_pairs} pairs – {r.verdict}.")
    out.append("Heating conclusions are independent of K; they assume equal mass, volume and dilution within each pair and are weakened by the anomalous behaviour of pair 1.")
    return out
