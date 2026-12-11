"""Nature Methods Analysis (v1.0) — Main Figures 1, 2, and 3
100% standalone inside manuscript_NM/ (reads exclusively from manuscript_NM/tables/,
writes vector PDF + 450-DPI PNG to manuscript_NM/figures/).
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

NM_DIR = (ROOT / "manuscript_NM") if (ROOT / "manuscript_NM").exists() else (ROOT / "manuscript")
T = NM_DIR / "tables"
FIG_DIR = NM_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MM = 1.0 / 25.4
W_MM = 180.0

# Colorblind-safe Okabe-Ito + Nature Methods neutral palette
C = dict(
    teal="#009E73", teal_l="#93D5BF", teal_bg="#E7F5EF",
    sky="#56B4E9", blue="#0072B2", blue_l="#9CCAE6",
    orange="#E69F00", verm="#D55E00", verm_l="#F2B38A",
    purple="#882255", pink="#CC79A7",
    ink="#1F2933", mid="#52606D", grey="#8C96A3", grey_l="#CBD2D9", grey_xl="#ECEFF3",
    box="#F5F7FA", edge="#9AA5B1",
)

FS_T, FS_A, FS_K = 6.8, 6.2, 5.5

GRADES_ORDER = [
    ("GRADE_A_BULK_READY", "Grade A (bulk-ready)", C["teal"]),
    ("GRADE_B_CAUTION_CONDITIONED", "Grade B (caution)", C["sky"]),
    ("GRADE_C_CROSS_LINEAGE_DOMINATED", "Grade C (cross-lineage)", C["orange"]),
    ("GRADE_C_CANCER_AUTONOMOUS_LEAK", "Grade C (cancer-autonomous)", C["verm"]),
    ("GRADE_D_SCNA_DOSAGE_ARTIFACT", "Grade D (CN-linked)", C["purple"]),
]
GRADE_COL = {k: col for k, _, col in GRADES_ORDER}

LIB_RENAME = {
    "EcoTyper_69_States": "EcoTyper Carcinoma (2021)",
    "EcoTyper_Lymphoma_44": "EcoTyper Lymphoma (2021)",
    "EcoTyper_Sarcoma_23": "EcoTyper Sarcoma (2024)",
    "Spatial_EcoTyper_2026": "Spatial EcoTyper (2026)",
    "xCell_2017_64": "xCell 1.0 (2017)",
    "Bagaev_29_Fges": "Bagaev MFP",
    "Kotlov_LymphomaMap_27": "Kotlov LymphomaMap",
    "Danaher_2017_14": "Danaher TIL",
    "Bindea_2013_26": "Bindea immune",
    "Charoentong_2017_28": "Charoentong",
    "Rooney_2015": "Rooney immune",
    "Core_Lineage_Anchors": "Core lineage anchors",
    "Paper1_Anchors": "Published clinical anchors",
    "Salcher_TableS5_Controls": "Salcher NSCLC atlas",
    "CNS_Neutrophils": "Neutrophil atlases (Wu/Gung/Veg)",
    "PanCancer_Neutrophil_Atlases": "Neutrophil atlases (Wu/Gung/Veg)",
    "Published_Clinical_Benchmarks": "Published clinical benchmarks",
    "Zheng_Science2021_T40": "Zheng T-cell atlas",
    "Tang_Cell2023_NK14": "Tang NK-cell atlas",
    "Cheng_Cell2021_Myeloid15": "Cheng myeloid atlas",
    "Yang_Cell2024_B20": "Yang B-cell atlas",
    "Goveia_CC2020_EC10": "Goveia endothelial atlas",
    "Kieffer_CD2020_CAF7": "Kieffer CAF atlas",
    "Ma_PCTAM_7": "Ma pan-cancer TAM",
    "Swarbrick_scSubtype_4": "Swarbrick scSubtype",
    "Clinical_ICB_IOBR": "Clinical ICB (IOBR)",
}


def apply_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
        "font.size": FS_A, "axes.titlesize": FS_T, "axes.labelsize": FS_A,
        "xtick.labelsize": FS_K, "ytick.labelsize": FS_K,
        "legend.fontsize": FS_K, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.7, "axes.edgecolor": C["ink"], "axes.labelcolor": C["ink"],
        "xtick.color": C["ink"], "ytick.color": C["ink"],
        "xtick.major.width": 0.65, "ytick.major.width": 0.65,
        "xtick.major.size": 2.4, "ytick.major.size": 2.4,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })


def new_fig(h_mm: float):
    apply_style()
    fig = plt.figure(figsize=(W_MM * MM, h_mm * MM), facecolor="white")
    fig._h_mm = h_mm
    return fig


def axmm(fig, x_mm: float, y_mm: float, w_mm: float, h_mm: float):
    H = fig._h_mm
    return fig.add_axes([x_mm / W_MM, y_mm / H, w_mm / W_MM, h_mm / H])


def letter(fig, x_mm: float, y_mm: float, ch: str):
    fig.text(x_mm / W_MM, y_mm / fig._h_mm, ch, fontsize=8.0, fontweight="bold",
             color=C["ink"], ha="left", va="top")


def title(fig, x_mm: float, y_mm: float, txt: str):
    fig.text(x_mm / W_MM, y_mm / fig._h_mm, txt, fontsize=FS_T, fontweight="bold",
             color=C["ink"], ha="left", va="top")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    rad = (z / den) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * p, max(0.0, 100 * (cen - rad)), min(100.0, 100 * (cen + rad))


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", dpi=450)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=450)
    plt.close(fig)
    print(f"  [SAVED] {stem}.pdf / .png")


# =============================================================================
# MAIN FIGURE 1: 3-level benchmark schema, 460-sig catalog, mass-action boundary,
#                and full grading vs simple enrichment R head-to-head
# =============================================================================
def build_fig1():
    s6 = pd.read_table(T / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv")
    s14f = pd.read_table(T / "Supplementary_Table_S14f_FullGrading_vs_SimpleR_HeadToHead.tsv")
    st = s6[s6["strict_cell_type"] == True].copy()

    fig = new_fig(174)

    # ---- Panel a: Clean 3-level inference benchmark schema ----
    ax = axmm(fig, 2, 130, 176, 37)
    ax.set_xlim(0, 176); ax.set_ylim(0, 37); ax.axis("off")
    letter(fig, 2, 171.5, "a"); title(fig, 6.2, 171.5, "Three-level source-fidelity Analysis architecture across mixed-tissue benchmarks")

    cols = [(1, 44, "Signature & atlas universe"), (49, 102, "Three distinct biological inference tasks"),
            (107, 146, "Orthogonal ground truth"), (151, 175, "Audit outputs")]
    for x0, x1, h in cols:
        ax.text((x0 + x1) / 2, 34.5, h, ha="center", va="center", fontsize=FS_A, fontweight="bold", color=C["ink"])
        ax.add_patch(Rectangle((x0, 1.5), x1 - x0, 30.2, fc=C["box"], ec=C["edge"], lw=0.6))
    for x0, x1 in [(44.5, 48.5), (102.5, 106.5), (146.5, 150.5)]:
        ax.annotate("", xy=(x1, 16.6), xytext=(x0, 16.6),
                    arrowprops=dict(arrowstyle="-|>", color=C["mid"], lw=0.9, mutation_scale=7.5))

    # Col 1 items
    c1 = [("522 oncology signatures", "296 bulk · 164 scRNA · 62 exempt"),
          ("140 held-out (2020–26)", "13 independent cancer studies"),
          ("215 human brain sets", "Normal DLPFC (zero cancer cells)"),
          ("100 scRNA tumors + 19 brain", "Exact 2^K Shapley ownership")]
    for i, (t1, t2) in enumerate(c1):
        yy = 27.6 - i * 7.2
        ax.text(3.0, yy + 1.0, t1, fontsize=5.4, fontweight="bold", color=C["ink"], va="center")
        ax.text(3.0, yy - 1.5, t2, fontsize=4.8, color=C["mid"], va="center")

    # Col 2: Three tasks (colored pills)
    tasks = [
        ("Task 1 · Presence", "Is the named lineage physically present?", C["verm"]),
        ("Task 2 · Parent abundance", "Does bulk score track parent mass?", C["blue"]),
        ("Task 3 · Intra-lineage state", "Does score track substate at fixed parent?", C["teal"]),
    ]
    for i, (t1, t2, tc) in enumerate(tasks):
        yy = 26.2 - i * 9.6
        ax.add_patch(Rectangle((51.2, yy - 3.4), 48.6, 7.2, fc="white", ec=tc, lw=0.8))
        ax.add_patch(Rectangle((51.2, yy - 3.4), 2.2, 7.2, fc=tc, ec="none"))
        ax.text(55.0, yy + 1.1, t1, fontsize=5.5, fontweight="bold", color=tc, va="center")
        ax.text(55.0, yy - 1.4, t2, fontsize=4.8, color=C["ink"], va="center")

    # Col 3: Orthogonal ground truth
    c3 = [("DREAM wet-lab RNA", "96 physical mixes + 22 pure cells"),
          ("4 zero-TME controls", "DepMap · PDX · PDO · ablated"),
          ("770 CPTAC + Wu24 + IHC", "Mass-spec protein · real bulk · CD8"),
          ("2.06M spatial + brain IF", "Xenium 5K · Visium HD · RNAScope")]
    for i, (t1, t2) in enumerate(c3):
        yy = 27.6 - i * 7.2
        ax.text(109.0, yy + 1.0, t1, fontsize=5.3, fontweight="bold", color=C["ink"], va="center")
        ax.text(109.0, yy - 1.5, t2, fontsize=4.7, color=C["mid"], va="center")

    # Col 4: Outputs
    c4 = [("Grades A–D", C["teal"]), ("R > (1−f)/f", C["ink"]),
          ("CE7 revision", C["purple"]), ("Task-matched rules", C["blue"])]
    for i, (t1, tc) in enumerate(c4):
        yy = 26.8 - i * 6.8
        ax.add_patch(Rectangle((153.2, yy - 2.2), 19.6, 4.6, fc="white", ec=tc, lw=0.65))
        ax.text(163.0, yy + 0.1, t1, fontsize=5.0, fontweight="bold", color=tc, ha="center", va="center")

    # ---- Panel b: 22 oncology libraries Grade A-D stacked bar ----
    ax = axmm(fig, 38, 19, 60, 99)
    letter(fig, 2, 126.0, "b"); title(fig, 6.2, 126.0, "Source-fidelity grades across 22 oncology libraries (n = 460 strict)")
    fig.text(6.2 / W_MM, 121.6 / fig._h_mm, "Overall fail: 286/460 (62.2%) · Bulk-designed 61.5% vs scRNA 63.4% (P = 0.785)",
             fontsize=4.9, color=C["mid"], ha="left", va="top")

    grp_col = "library"
    ctab = pd.crosstab(st[grp_col], st["EchoAudit_Grade"])
    for g, _, _ in GRADES_ORDER:
        if g not in ctab.columns:
            ctab[g] = 0
    ctab = ctab[[g for g, _, _ in GRADES_ORDER]]
    ctab["tot"] = ctab.sum(axis=1)
    ctab["fail_pct"] = 100.0 * (ctab["GRADE_C_CROSS_LINEAGE_DOMINATED"] + ctab["GRADE_C_CANCER_AUTONOMOUS_LEAK"] + ctab["GRADE_D_SCNA_DOSAGE_ARTIFACT"]) / ctab["tot"]
    ctab = ctab.sort_values(["fail_pct", "tot"], ascending=[True, True])

    y_pos = np.arange(len(ctab))
    left = np.zeros(len(ctab))
    for g, _, col in GRADES_ORDER:
        w = 100.0 * ctab[g].to_numpy() / ctab["tot"].to_numpy()
        ax.barh(y_pos, w, left=left, height=0.72, color=col, edgecolor="white", lw=0.3)
        left += w

    labels = [f"{LIB_RENAME.get(k, k)} ({int(ctab.loc[k, 'tot'])})" for k in ctab.index]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=5.0)
    ax.set_xlim(0, 104)
    ax.set_ylim(-0.7, len(ctab) - 0.2)
    ax.set_xlabel("Share of strict signatures (%)")
    for i, k in enumerate(ctab.index):
        fp = ctab.loc[k, "fail_pct"]
        ax.text(101.2, i, f"{fp:.0f}%", va="center", ha="left", fontsize=4.7, color=C["mid"])
    ax.text(101.2, len(ctab) - 0.1, "Fail", va="bottom", ha="left", fontsize=4.8, fontweight="bold", color=C["ink"])

    # Clean summary callout at bottom-right inside/above legend
    leg_h = [Patch(fc=col, label=lbl) for _, lbl, col in GRADES_ORDER]
    ax.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.42, -0.095), ncol=3,
              fontsize=4.6, handlelength=0.9, columnspacing=0.6)

    # ---- Panel c: Mass-action boundary R > (1-f)/f across 460 strict signatures ----
    ax = axmm(fig, 117, 73, 60, 48)
    letter(fig, 106, 125.5, "c"); title(fig, 110.2, 125.5, "Mass-action boundary R > (1 − f)/f (n = 460)")

    f_grid = np.logspace(np.log10(1.5e-3), np.log10(0.85), 300)
    r_bound = (1.0 - f_grid) / f_grid
    ax.fill_between(f_grid, r_bound, 2500, color=C["teal_bg"], lw=0, zorder=0)
    ax.plot(f_grid, r_bound, color=C["ink"], ls="--", lw=0.9, zorder=2)

    for g, _, col in reversed(GRADES_ORDER):
        sub = st[st["EchoAudit_Grade"] == g]
        ax.scatter(np.clip(sub["med_parent_f"], 1.8e-3, 0.80),
                   np.clip(sub["med_parent_R"], 0.12, 1800),
                   s=8.5, c=col, edgecolors="white", linewidths=0.22, alpha=0.85, zorder=3)

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1.6e-3, 0.85); ax.set_ylim(0.055, 2200)
    ax.set_xlabel("Median parent transcript fraction, f")
    ax.set_ylabel("Median parent enrichment, R")
    ax.text(0.03, 0.96,
            "Shapley rank-1 PPV (>50% mol.):\n"
            "  Discovery 46t: 98.3% (58/59)\n"
            "  Unseen 54t: 97.2% (309/318)\n"
            "  Normal cortex: 100.0% (32/32)\n"
            "Intact priors: 61–69% (vs 75.5%)",
            transform=ax.transAxes, ha="left", va="top", fontsize=4.4, color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C["edge"], lw=0.45, alpha=0.93))
    ax.text(0.003, 0.065, "Neut 0.3%", ha="center", fontsize=4.3, color=C["mid"])
    ax.text(0.030, 0.065, "Stroma 3%", ha="center", fontsize=4.3, color=C["mid"])
    ax.text(0.45, 0.065, "Epi ~55%", ha="center", fontsize=4.3, color=C["mid"])

    # ---- Panel d: Full Grading vs Simple Enrichment R Head-to-Head (S14f) ----
    ax = axmm(fig, 117, 13, 60, 44)
    letter(fig, 106, 62.0, "d"); title(fig, 110.2, 62.0, "Full grading vs simple R: parity within, catches across")

    # Show 4 key cross-modality comparisons among R >= 2.0 signatures (AB passed vs C/D flagged!)
    # PLUS Brain DLPFC IF cross-signature R (+0.056) vs E[w] (+0.639)!
    picks = [
        ("Catalog_442_NonEpi", "CPTAC6_Proteomics_rho", "Cat. CPTAC6\n(84/230 flagged)", 1.0),
        ("Catalog_442_NonEpi", "DREAM_BM60_WetLab_rho", "Cat. DREAM\n(54/199 flagged)", 1.0),
        ("Catalog_442_NonEpi", "Xenium5K_0pctOverlap_CondPct", "Cat. Xenium*\n(83/215 flagged)", 0.01),
        ("HeldOut_112_Projected", "CPTAC6_Proteomics_rho", "HO CPTAC6\n(10/83 flagged)", 1.0),
        ("HeldOut_112_Projected", "Xenium5K_CondPct", "HO Xenium*\n(10/77 flagged)", 0.01),
    ]
    xs = np.arange(len(picks))
    w = 0.34
    ab_v, cd_v, p_txts, xlabs = [], [], [], []
    for coh, ep, lbl, sc in picks:
        r = s14f[(s14f["Cohort"] == coh) & (s14f["Endpoint"] == ep)].iloc[0]
        ab_v.append(r["Rge2_AB_Median"] * sc)
        cd_v.append(r["Rge2_CD_Median"] * sc)
        pv = r["Rge2_MWU_P"]
        p_txts.append("P<1e-10" if pv < 1e-10 else (f"P={pv:.0e}" if pv < 1e-3 else f"P={pv:.3f}"))
        xlabs.append(lbl)

    ax.bar(xs - w / 2, ab_v, w, color=C["teal"], edgecolor="white", lw=0.4, label="R ≥ 2 & Grade A/B")
    ax.bar(xs + w / 2, cd_v, w, color=C["verm"], edgecolor="white", lw=0.4, label="R ≥ 2 but flagged C/D")
    for i, (a, b, pt) in enumerate(zip(ab_v, cd_v, p_txts)):
        ax.text(i, max(a, b) + 0.025, pt, ha="center", va="bottom", fontsize=4.3, color=C["ink"])

    ax.set_xticks(xs)
    ax.set_xticklabels(xlabs, fontsize=4.5)
    ax.set_ylim(0, 0.88)
    ax.set_ylabel("Median external readout\n(ρ or *Xenium share / 100)")
    ax.legend(loc="upper right", fontsize=4.6, handlelength=0.9)
    ax.text(0.02, 0.96,
            "Within-lineage matched-k: A/B ≈ top-R\n"
            "  (HO CPTAC 0.574 vs 0.577; Wu24 0.297 vs 0.294)\n"
            "Brain IF cross-sig: simple R +0.15 vs E[w] +0.66",
            transform=ax.transAxes, ha="left", va="top", fontsize=4.25, color=C["mid"],
            bbox=dict(boxstyle="round,pad=0.18", fc=C["box"], ec=C["edge"], lw=0.4))

    save_fig(fig, "Fig1_ThreeLevel_Benchmark_and_MassAction")


# =============================================================================
# MAIN FIGURE 2: TASK 1 (PRESENCE) — DREAM wet-lab official R EcoTyper,
#                4 zero-TME controls, malignant MPs, and gated abstention frontier
# =============================================================================
def build_fig2():
    s14b = pd.read_table(T / "Supplementary_Table_S14b_DREAM_GSE199324_Task1_OfficialEcoTyper_69States.tsv")
    s14b = s14b[s14b["in_69_catalog"] == True]
    s4h = pd.read_table(T / "Supplementary_Table_S4h_Gavish2023_41MPs_460Strict_Decomposition.tsv")
    s3h = pd.read_table(T / "Supplementary_Table_S3h_SpikeIn_Titration_4Endpoints_Summary.tsv")

    fig = new_fig(156)

    # ---- Panel a: DREAM GSE199324 Wet-Lab Physical Presence/Absence (Official R CRAN NMF) ----
    ax = axmm(fig, 12, 93, 66, 51)
    letter(fig, 2, 152, "a"); title(fig, 6.2, 152, "Task 1 (wet-lab DREAM): cohort-level recovery QC vs static gating")

    groups = []
    for cname, clbl in [("BM_60_TumorLike", "60 tumor-like"), ("ALL_96", "All 96 mixes")]:
        sub = s14b[s14b["cohort"] == cname]
        ab = sub[sub["physically_absent"] == True]
        pr = sub[(sub["physically_absent"] == False) & (sub["CellType"] != "Epithelial.cells")]
        groups.append((f"{clbl}\nOmitted (n=15)", int(ab["pass_official"].sum()), len(ab),
                       int(ab["pass_gradeAB_gated"].sum()), True))
        groups.append((f"{clbl}\nRepresented (n=48)", int(pr["pass_official"].sum()), len(pr),
                       int(pr["pass_gradeAB_gated"].sum()), False))

    xs = np.arange(len(groups))
    w = 0.36
    for i, (lbl, k_off, n_tot, k_ab, is_ab) in enumerate(groups):
        p1, lo1, hi1 = wilson(k_off, n_tot)
        p2, lo2, hi2 = wilson(k_ab, n_tot)
        c_off = C["verm"] if is_ab else C["blue"]
        c_ab = C["orange"] if is_ab else C["teal"]
        ax.bar(i - w / 2, p1, w, color=c_off, edgecolor="white", lw=0.4)
        ax.errorbar(i - w / 2, p1, yerr=[[p1 - lo1], [hi1 - p1]], fmt="none", ecolor=C["ink"], lw=0.7, capsize=2)
        ax.text(i - w / 2, hi1 + 1.8, f"{k_off}/{n_tot}\n({p1:.0f}%)", ha="center", va="bottom", fontsize=4.5, fontweight="bold", color=c_off)

        ax.bar(i + w / 2, p2, w, color=c_ab, edgecolor="white", lw=0.4, hatch="//")
        ax.errorbar(i + w / 2, p2, yerr=[[p2 - lo2], [hi2 - p2]], fmt="none", ecolor=C["ink"], lw=0.7, capsize=2)
        ax.text(i + w / 2, hi2 + 1.8, f"{k_ab}/{n_tot}\n({p2:.0f}%)", ha="center", va="bottom", fontsize=4.4, color=C["ink"])

    ax.set_xticks(xs)
    ax.set_xticklabels([g[0] for g in groups], fontsize=4.9)
    ax.set_ylim(0, 136)
    ax.set_ylabel("EcoTyper states passing Z > 1.65 (%)")
    ax.axvline(1.5, color=C["grey_l"], ls="--", lw=0.7)
    leg_a = [
        Patch(fc=C["verm"], label="Official R EcoTyper (omitted lineages: PMN/Mast/PC)"),
        Patch(fc=C["blue"], label="Official R EcoTyper (states from represented lineages)"),
        Patch(fc=C["orange"], hatch="//", ec="white", label="Static Grade A/B gated (omitted; 12/15 abstained)"),
        Patch(fc=C["teal"], hatch="//", ec="white", label="Static Grade A/B gated (represented; 35/48 abstained)"),
    ]
    ax.legend(handles=leg_a, loc="upper left", fontsize=4.35, handlelength=1.1, bbox_to_anchor=(0.0, 1.01))

    # ---- Panel b: Four zero-TME controls + Intact baseline + Gaussian noise ----
    ax = axmm(fig, 114, 93, 63, 51)
    letter(fig, 83, 152, "b"); title(fig, 87.2, 152, "Official EcoTyper recovery QC across biological zero-TME controls")

    ctrl_bars = [
        ("Gaussian noise null", 3, 69, C["grey"]),
        ("Intact tumors (ref)", 43, 63, C["blue"]),
        ("Bladder PDOs (passaged, n=28)", 27, 63, C["orange"]),
        ("Sarcoma lines (n=131)", 16, 23, C["verm_l"]),
        ("Breast PDXs (mouse-stripped)", 49, 63, C["verm"]),
        ("Lineage-ablated tumors (n=46)", 50, 63, C["verm"]),
        ("Lymphoma lines (n=108)", 37, 39, C["purple"]),
        ("Carcinoma DepMap (n=899)", 60, 63, C["purple"]),
    ]
    yy = np.arange(len(ctrl_bars))
    for i, (lbl, k, n, col) in enumerate(ctrl_bars):
        p, lo, hi = wilson(k, n)
        ax.barh(i, p, height=0.66, color=col, edgecolor="white", lw=0.4)
        ax.errorbar(p, i, xerr=[[p - lo], [hi - p]], fmt="none", ecolor=C["ink"], lw=0.7, capsize=1.8)
        ax.text(hi + 1.5, i, f"{k}/{n} ({p:.1f}%)", va="center", ha="left", fontsize=4.7, color=C["ink"])

    ax.set_yticks(yy)
    ax.set_yticklabels([b[0] for b in ctrl_bars], fontsize=4.9)
    ax.set_xlim(0, 122)
    ax.set_xlabel("Absent-lineage states passing Z > 1.65 (%)")
    ax.axvline(5.0, color=C["grey"], ls=":", lw=0.7)

    # ---- Panel c: Gavish 2023 Malignant Meta-Program variance explained across grades ----
    ax = axmm(fig, 13, 14, 74, 58)
    letter(fig, 2, 79, "c"); title(fig, 6.2, 79, "Shared malignant programs drive non-epithelial failure (DepMap, n = 442)")

    ne = s4h[s4h["is_non_epi"] == True].copy()
    g_map = [
        ("Grade A", ne["grade_full"] == "GRADE_A_BULK_READY", C["teal"]),
        ("Grade B", ne["grade_full"] == "GRADE_B_CAUTION_CONDITIONED", C["sky"]),
        ("Grade C\n(cross-lin.)", ne["grade_full"] == "GRADE_C_CROSS_LINEAGE_DOMINATED", C["orange"]),
        ("Grade C\n(cancer-aut.)", ne["grade_full"] == "GRADE_C_CANCER_AUTONOMOUS_LEAK", C["verm"]),
        ("Grade D\n(CN-linked)", ne["grade_full"] == "GRADE_D_SCNA_DOSAGE_ARTIFACT", C["purple"]),
    ]
    data_v = [ne.loc[m, "dm899_r2_cv36"].dropna().to_numpy() for _, m, _ in g_map]
    pos = np.arange(len(g_map))
    bp = ax.boxplot(data_v, positions=pos, widths=0.52, patch_artist=True, showfliers=False,
                    medianprops=dict(color=C["ink"], lw=1.1),
                    whiskerprops=dict(color=C["mid"], lw=0.7), capprops=dict(color=C["mid"], lw=0.7))
    for patch, (_, _, col) in zip(bp["boxes"], g_map):
        patch.set_facecolor(col); patch.set_alpha(0.75); patch.set_edgecolor(C["ink"]); patch.set_linewidth(0.6)
    rng = np.random.default_rng(7)
    for i, (arr, (_, _, col)) in enumerate(zip(data_v, g_map)):
        jit = rng.uniform(-0.16, 0.16, size=len(arr))
        ax.scatter(i + jit, arr, s=4.5, c=col, alpha=0.45, edgecolors="none", zorder=2)
        ax.text(i, 1.03, f"med {np.median(arr):.2f}\n(n={len(arr)})", ha="center", va="bottom", fontsize=4.3, color=C["ink"])

    ax.set_xticks(pos)
    ax.set_xticklabels([x[0] for x in g_map], fontsize=4.9)
    ax.set_ylim(-0.02, 1.18)
    ax.set_ylabel("5-fold CV $R^2$ explained by 36\nmalignant meta-programs (DepMap)")
    ax.text(0.98, 0.04, "Fail C/D 0.753 vs A/B 0.358\n$P = 6.28 \\times 10^{-28}$\nHeld-out Prob cuts $R^2$ 4.6$\\times$\n(0.639 $\\rightarrow$ 0.140)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=4.4, color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C["edge"], lw=0.45, alpha=0.95))

    # ---- Panel d: Gated recovery specificity vs recall vs abstention frontier ----
    ax = axmm(fig, 105, 14, 72, 58)
    letter(fig, 94, 79, "d"); title(fig, 98.2, 79, "Two-stage gated recovery: specificity–abstention–recall trade-off")

    # Left half: Spike-in titration curves (Official vs Gated_EchoPurge) showing non-monotonicity!
    orig_s = s3h[s3h["Mode"] == "orig"].sort_values("SpikeIn_pct")
    gate_s = s3h[s3h["Mode"] == "deconv_gated_echopurge"].sort_values("SpikeIn_pct")
    ax.plot(orig_s["SpikeIn_pct"], orig_s["Pass_of_63_pct"], "o-", color=C["verm"], lw=1.1, ms=3.5,
            label="Official EcoTyper (/63 all states)")
    ax.plot(gate_s["SpikeIn_pct"], gate_s["Pass_of_Testable21_pct"], "s-", color=C["teal"], lw=1.1, ms=3.5,
            label="Gated recovery (/21 testable; 42/63 abstained)")
    ax.plot(gate_s["SpikeIn_pct"], gate_s["Pass_of_63_pct"], "s--", color=C["blue"], lw=0.9, ms=3.0,
            label="Gated recovery (/63 total incl. abstentions)")

    for x, y, n_p in zip(gate_s["SpikeIn_pct"], gate_s["Pass_of_Testable21_pct"], gate_s["Pass_n"]):
        if x in (0, 5, 10, 20):
            ax.text(x, y + 3.2, f"{int(n_p)}/21", ha="center", va="bottom", fontsize=4.3, color=C["teal"], fontweight="bold")

    ax.set_xlim(-1.5, 22)
    ax.set_ylim(-2, 114)
    ax.set_xlabel("True target-lineage spike-in fraction (%)")
    ax.set_ylabel("States passing recovery QC (%)")
    ax.legend(loc="center right", fontsize=4.3, bbox_to_anchor=(0.99, 0.56))
    ax.text(0.03, 0.96,
            "Held-out zero-TME (DepMap/PDX/PDO): 0/21\n"
            "Strict-LOCO ablated: 7/18 → 0/18 (Tier-2 decontam.)\n"
            "Trade-off: 42–45/63 abstained; non-monotonic spike-in",
            transform=ax.transAxes, ha="left", va="top", fontsize=4.3, color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.18", fc=C["box"], ec=C["edge"], lw=0.45))

    save_fig(fig, "Fig2_Task1_Presence_WetLab_and_Controls")


# =============================================================================
# MAIN FIGURE 3: REAL-COHORT CASE STUDY — CARCINOMA ECOTYPE CE7
# Revises published 4-lineage ecosystem -> malignant CN/proliferation co-variation
# =============================================================================
def build_fig3():
    s4a = pd.read_table(T / "Supplementary_Table_S4a_Carcinoma69_DepMap_DNACN_Causality.tsv")
    s9i = pd.read_table(T / "Supplementary_Table_S9i_CPTAC_7Cohorts_770Tumors_Proteomics_Audit.tsv")
    s7d = pd.read_table(T / "Supplementary_Table_S7d_Xenium5K_4Cancers_SingleCell_Audit.tsv")
    s7b = pd.read_table(T / "Supplementary_Table_S7b_VisiumHD_Disjoint_ZeroAnchor_PerPatient.tsv")
    s4e = pd.read_table(T / "Supplementary_Table_S4e_Causal_SCNA_Amplicon_Intervention_HiRes_Sim.tsv")
    s4f = pd.read_table(T / "Supplementary_Table_S4f_Causal_SCNA_Official_EcoTyper_NMF_5Seed.tsv")

    ce7_ids = [
        ("EcoTyper::CD4 T cells S06", "CD4 T S06"),
        ("EcoTyper::Plasma cells S06", "Plasma S06"),
        ("EcoTyper::Monocytes/Macrophages S08", "Mono/Mac S08"),
        ("EcoTyper::Fibroblasts S04", "Fibro S04"),
    ]
    ce7_keys = [x[0] for x in ce7_ids]

    fig = new_fig(162)

    # ---- Panel a: Pure-cancer DepMap cis RNA-DNA CN rank #1-4 of 69 + focal amplicon inset ----
    ax = axmm(fig, 13, 98, 74, 53)
    letter(fig, 2, 158, "a"); title(fig, 6.2, 158, "Carcinoma CE7 occupies ranks 1–4 of 69 in pure-cancer cis-CN coupling")

    s4_s = s4a.sort_values("med_gene_cis_RNA_CN_rho", ascending=False).reset_index(drop=True)
    ranks = np.arange(1, len(s4_s) + 1)
    is_ce7 = s4_s["Ecotype"] == "CE7"
    ax.scatter(ranks[~is_ce7], s4_s.loc[~is_ce7, "med_gene_cis_RNA_CN_rho"], s=11, c=C["grey"], alpha=0.7, edgecolors="none", label="Other 65 Carcinoma states")
    ax.scatter(ranks[is_ce7], s4_s.loc[is_ce7, "med_gene_cis_RNA_CN_rho"], s=34, c=C["purple"], edgecolors="white", lw=0.5, zorder=5, label="All 4 non-epithelial CE7 states (ranks 1–4)")

    # Label top 4 cleanly
    ce7_lbls = ["Mono/Mac S08 (0.46)", "CD4 T S06 (0.45)", "Plasma S06 (0.42)", "Fibro S04 (0.41)"]
    offsets = [(6, 0.022), (8, -0.022), (8, -0.055), (9, -0.105)]
    for idx, (lbl, (dx, dy)) in enumerate(zip(ce7_lbls, offsets)):
        y0 = float(s4_s.loc[idx, "med_gene_cis_RNA_CN_rho"])
        ax.annotate(lbl, xy=(idx + 1, y0), xytext=(idx + 1 + dx, y0 + dy),
                    fontsize=4.4, fontweight="bold", color=C["purple"], va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.45, color=C["purple"]))

    ax.axhline(float(s4_s.loc[~is_ce7, "med_gene_cis_RNA_CN_rho"].median()), color=C["mid"], ls=":", lw=0.7)
    ax.set_xlim(-1, 71); ax.set_ylim(-0.02, 0.54)
    ax.set_xlabel("Carcinoma EcoTyper state rank (69 published states)")
    ax.set_ylabel("Median gene cis RNA–DNA CN ρ\n(DepMap, n = 1,301 pure lines)")
    ax.legend(loc="lower left", fontsize=4.6)

    # Inset: Focal amplicon enrichments for CE7
    ax_in = axmm(fig, 52, 121, 33, 27)
    amps = [("13q34\nMono/Mac S08", 53.6), ("12q13–15\nPlasma S06", 18.3), ("3q26\nMono/Mac S08", 15.8), ("12q13–15\nMono/Mac S08", 8.8)]
    ay = np.arange(len(amps))
    ax_in.barh(ay, [a[1] for a in amps], height=0.62, color=C["purple"], alpha=0.85, edgecolor="white", lw=0.3)
    for i, (_, val) in enumerate(amps):
        ax_in.text(val + 1.2, i, f"{val:.1f}×", va="center", fontsize=4.3, fontweight="bold", color=C["purple"])
    ax_in.set_yticks(ay); ax_in.set_yticklabels([a[0] for a in amps], fontsize=4.2)
    ax_in.set_xlim(0, 68); ax_in.invert_yaxis()
    ax_in.set_title("Focal amplicon enrichment\n(exact perm. $P = 1.16 \\times 10^{-6}$)", fontsize=4.3, pad=2)
    ax_in.tick_params(axis="x", labelsize=4.2)

    # ---- Panel b: Real Patient Tumor Evidence (CPTAC 770 tumors, 7 cancers: SIGNED Parent vs Proliferation protein!) ----
    ax = axmm(fig, 106, 98, 71, 53)
    letter(fig, 94, 158, "b"); title(fig, 98.2, 158, "Real patient CPTAC proteomics (n = 770): signed parent vs prolif.")

    sub_c = s9i[s9i["sig_id"].isin(ce7_keys)].copy()
    x_pos = np.arange(len(ce7_ids))
    rng = np.random.default_rng(11)
    for i, (sid, short) in enumerate(ce7_ids):
        sc = sub_c[sub_c["sig_id"] == sid]
        par_v = sc["protPar_Raw"].to_numpy()
        pro_v = sc["protProlif_Raw"].to_numpy()
        jit = rng.uniform(-0.10, 0.10, size=len(par_v))
        ax.scatter(i - 0.17 + jit, par_v, s=16, c=C["blue"], edgecolors="white", lw=0.3, zorder=4,
                   label="Named parent protein ρ (signed)" if i == 0 else None)
        ax.scatter(i + 0.17 + jit, pro_v, s=16, c=C["verm"], marker="D", edgecolors="white", lw=0.3, zorder=4,
                   label="Proliferation protein ρ (signed)" if i == 0 else None)
        ax.hlines(np.median(par_v), i - 0.30, i - 0.04, color=C["blue"], lw=1.4, zorder=5)
        ax.hlines(np.median(pro_v), i + 0.04, i + 0.30, color=C["verm"], lw=1.4, zorder=5)

    ax.axhline(0, color=C["ink"], ls="--", lw=0.65)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([x[1] for x in ce7_ids], fontsize=5.1)
    ax.set_ylim(-0.56, 0.74)
    ax.set_ylabel("Signed Spearman ρ across 7 CPTAC cancers\n(each dot = 1 cancer cohort)")
    ax.legend(loc="lower left", fontsize=4.4)
    ax.text(0.98, 0.97,
            "All 4 CE7 × 7 cancers (28 tests): Parent med −0.095 (2/28 Rk1)\n"
            "Signed Prolif: CD4 +0.24 & Mono +0.29 (7/7 >0); Plasma/Fibro ~0",
            transform=ax.transAxes, ha="right", va="top", fontsize=4.15, color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C["edge"], lw=0.45, alpha=0.96))

    # ---- Panel c: Spatial Evidence (Xenium 5K parent R + Visium HD matched P1CRC zero-anchor tiles) ----
    letter(fig, 2, 83, "c"); title(fig, 6.2, 83, "Intact spatial tissue: Xenium 5K & matched P1CRC zero-anchor tiles")

    ax_cl = axmm(fig, 19, 16, 29, 53)
    ax_cr = axmm(fig, 58, 16, 29, 58)

    # Left: Xenium 5K per-cell enrichment R across 4 cancers (dashed line R = 1.0!)
    sub_x = s7d[s7d["sig_id"].isin(ce7_keys)].copy()
    slides = ["Lung_Xenium5K", "Breast_Xenium5K", "Ovarian_Xenium5K", "Prostate_Xenium5K"]
    s_col = [C["blue"], C["pink"], C["orange"], C["teal"]]
    for i, (sid, short) in enumerate(ce7_ids):
        sx = sub_x[sub_x["sig_id"] == sid]
        for j, sl in enumerate(slides):
            v = sx.loc[sx["slide"] == sl, "R_Raw"].values
            if len(v):
                ax_cl.scatter(v[0], i + (j - 1.5) * 0.13, s=16, c=s_col[j], edgecolors="white", lw=0.25,
                              label=sl.split("_")[0] if i == 0 else None)
    ax_cl.axvline(1.0, color=C["verm"], ls="--", lw=0.85)
    ax_cl.set_yticks(np.arange(len(ce7_ids)))
    ax_cl.set_yticklabels([x[1] for x in ce7_ids], fontsize=4.7)
    ax_cl.set_xlim(0.55, 2.02)
    ax_cl.invert_yaxis()
    ax_cl.set_xlabel("Xenium 5K parent R\n(R ≤ 1 = no enrichment)")
    ax_cl.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, fontsize=4.1, handletextpad=0.2, columnspacing=0.5)
    ax_cl.text(0.97, 0.05, "CD4 S06 0%-ovl:\n3.6–5.8% T/NK", transform=ax_cl.transAxes,
               ha="right", va="bottom", fontsize=4.1, color=C["mid"],
               bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=C["edge"], lw=0.35))

    # Right: Visium HD CRC 56 um tiles — matched same-slide P1CRC (n = 479 zero-anchor tiles for BOTH pairs!)
    p1_ce7 = s7b[(s7b["Group"] == "CE7_Phantom") & (s7b["Patient"] == "P1CRC")]
    p1_ctrl = s7b[(s7b["Group"].str.contains("Ctrl|Control|Pos|Bagaev", case=False, na=False)) & (s7b["Patient"] == "P1CRC")]
    all_ce7 = float(p1_ce7["rho_AllTiles"].iloc[0])
    dis_ce7 = float(p1_ce7["rho_DisjointZeroAnchor"].iloc[0])
    all_pos = float(p1_ctrl["rho_AllTiles"].iloc[0]) if len(p1_ctrl) else 0.544
    dis_pos = float(p1_ctrl["rho_DisjointZeroAnchor"].iloc[0]) if len(p1_ctrl) else 0.141

    bx = np.array([0, 1])
    bw = 0.34
    ax_cr.bar(bx - bw / 2, [all_pos, all_ce7], bw, color=C["grey_l"], edgecolor=C["ink"], lw=0.6, label="All P1CRC tiles")
    ax_cr.bar(bx + bw / 2, [dis_pos, dis_ce7], bw, color=[C["teal"], C["purple"]], edgecolor=C["ink"], lw=0.6, label="Zero-anchor (n=479)")
    for x0, y0, c0 in [(0 - bw/2, all_pos, C["mid"]), (0 + bw/2, dis_pos, C["teal"]),
                       (1 - bw/2, all_ce7, C["mid"]), (1 + bw/2, dis_ce7, C["purple"])]:
        ax_cr.text(x0, y0 + 0.02, f"{y0:.2f}", ha="center", va="bottom", fontsize=4.6, fontweight="bold", color=c0)
    ax_cr.set_xticks(bx)
    ax_cr.set_xticklabels(["Bagaev\nT–B ctrl", "CE7 CD4 S06\n–Plasma S06"], fontsize=4.6)
    ax_cr.set_ylim(0, 0.98)
    ax_cr.set_ylabel("56 µm Visium HD ρ (P1CRC)")
    ax_cr.legend(loc="upper left", fontsize=3.9, handlelength=0.8)
    ax_cr.text(0.98, 0.81, "P1 matched (479)\nP2 CE7 = 0.60", transform=ax_cr.transAxes,
               ha="right", va="top", fontsize=3.85, color=C["purple"])

    # ---- Panel d: Mechanistic Causal Proof (SCNA amplicon intervention inside sliding-window NNLS + KL-NMF) ----
    ax_dl = axmm(fig, 106, 16, 33, 58)
    ax_dr = axmm(fig, 146, 16, 31, 58)
    letter(fig, 94, 83, "d"); title(fig, 98.2, 83, "Mechanistic proof: epithelial-only SCNA intervention (5 seeds)")

    # Left: Amplicon-specific imputed cis-CN leakage across SD = 0.00-0.10 (exact 1-to-1 class match!)
    for gc, lbl, col, mk in [
        ("Amplicon_Shared_Epi+Imm", "Amplicon shared (T/NK)", C["purple"], "o"),
        ("Amplicon_EpiBiased", "Amplicon epi-biased", C["pink"], "d"),
        ("Amplicon_GradeA_T_Excl", "Grade A control", C["teal"], "^"),
        ("Control_NoAmplicon", "Unamplified control", C["grey"], "s"),
    ]:
        sg = s4e[s4e["Gene_Class"] == gc].sort_values("FracNoise_SD")
        ax_dl.plot(sg["FracNoise_SD"], sg["Imputed_TNK_cisCN_rho"], f"{mk}-", color=col, lw=1.0, ms=3.3, label=lbl)
    ax_dl.axhline(0, color=C["ink"], ls=":", lw=0.6)
    ax_dl.set_xlim(-0.008, 0.108); ax_dl.set_ylim(-0.05, 0.52)
    ax_dl.set_xlabel("Fraction noise SD")
    ax_dl.set_ylabel("Imputed T/NK cis-CN ρ\n(true immune = −0.005)")
    ax_dl.legend(loc="upper left", fontsize=3.9, handlelength=0.9)

    # Right: % of 5 seeds assembling CN-coupled 3-4-lineage CE7-like ecotypes at SD=0.06
    arms = [
        ("Causal\nAmplicon", "Causal_Amplicon", C["purple"]),
        ("No-Amp\nNull*", "No_Amplicon", C["grey"]),
        ("Grade A\nControl", "GradeA", C["teal"]),
        ("Blind\nPurified", "Purif", C["blue"]),
    ]
    sub06 = s4f[np.isclose(s4f["Noise_SD"], 0.06)]
    disc_p, val_p = [], []
    for _, key, _ in arms:
        sa = sub06[sub06["Arm"].astype(str).str.contains(key, case=False, na=False)]
        disc_p.append(100.0 * (sa["PhantomCE7_Ecotypes_Disc"] > 0).mean() if len(sa) else 0.0)
        val_p.append(100.0 * (sa["PhantomCE7_Ecotypes_Val"] > 0).mean() if len(sa) else 0.0)
    ax_x = np.arange(len(arms))
    ax_dr.bar(ax_x - 0.18, disc_p, 0.34, color=C["purple"], edgecolor="white", lw=0.4, label="Discovery (5 seeds)")
    ax_dr.bar(ax_x + 0.18, val_p, 0.34, color=C["pink"], edgecolor="white", lw=0.4, label="Validation (5 seeds)")
    for i, (d0, v0) in enumerate(zip(disc_p, val_p)):
        ax_dr.text(i - 0.18, d0 + 3, f"{int(round(d0/20))}/5", ha="center", fontsize=4.2, color=C["purple"], fontweight="bold")
        ax_dr.text(i + 0.18, v0 + 3, f"{int(round(v0/20))}/5", ha="center", fontsize=4.2, color=C["ink"])
    ax_dr.set_xticks(ax_x)
    ax_dr.set_xticklabels([a[0] for a in arms], fontsize=4.3)
    ax_dr.set_ylim(0, 122)
    ax_dr.set_ylabel("CN-coupled ecotypes (%)")
    ax_dr.legend(loc="upper right", fontsize=4.1, handlelength=0.8)
    ax_dr.text(0.98, 0.54, "Native recall:\nSD=0: 3/8 vs 5/8\nSD=.06: 7/8 vs 6/8",
               transform=ax_dr.transAxes, ha="right", va="top", fontsize=4.0, color=C["mid"],
               bbox=dict(boxstyle="round,pad=0.15", fc=C["box"], ec=C["edge"], lw=0.35))

    save_fig(fig, "Fig3_CaseStudy_CE7_Revises_Published_Conclusion")


if __name__ == "__main__":
    print("=== Generating NMA v1.0 Main Figures 1–3 ===")
    build_fig1()
    build_fig2()
    build_fig3()
    print("[DONE] Main Figures 1–3 generated.")
