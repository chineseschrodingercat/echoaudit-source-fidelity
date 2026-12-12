"""Generate all 5 Publication-Grade Main Figures for Nature Methods Analysis v3.0
(+ Table 1 in manuscript = 6 display items total, strictly compliant with Nature Methods art standards):
  - Writes vector PDF + 450-DPI PNG to manuscript_NM/figures (or manuscript/figures, or NM_FIG_OUT).
  - 100% self-contained from manuscript tables (no external results/ dependency).
  - Consistent Okabe-Ito colorblind-safe palette across all 5 figures
  - Readable print typography (5.5-7.0 pt at 180 mm double-column width)
  - Full distributions (boxplots/IQRs/points/dumbbells/95% Wilson CIs) instead of naked median bars
  - Zero mixed units on any single axis; zero percentage ticks above 100%
  - Zero overlapping inset boxes; zero internal S-codes or overclaiming titles

  Fig. 1: Three-task benchmark architecture, pan-TME negative selection across 22 libraries (with
          within-cancer variance-fail markers), cross-tumor variance decomposition across 100 tumors (M1),
          and zero-retraining 13-study held-out CPTAC proteomics stratification (single unit, full boxplots).
  Fig. 2: Task 1 — Omitted-lineage cohort recovery QC in DREAM physical RNA mixtures (paired dot+CI, 0-100%)
          with transcript-level marker proof, four zero-TME controls vs Gaussian null, strictly non-circular
          scRNA-only Gavish 36-MP audit (M8), and sensitivity at empirical null q95 (M5).
  Fig. 3: All-10 Carcinoma Ecotypes (CE1-CE10) unified audit heatmap (validating flagship CE9/CE10/CE3 while
          isolating CE7), DepMap within-lineage cis-CN ranking (24 lineages, #1-#4), direct TCGA discovery-cohort
          within-cancer cis-CN (#1-#3) & focal amplicon CN (9,234 tumors, 28 cancers), and signed CPTAC proteomics.
  Fig. 4: Task 2 vs Task 3 — DREAM panel A and B comparisons (boxplots + IQRs),
          Treg 14/14 dumbbell lift across Cohort A & B (8 independent clusters), Task 3B 3-method comparison
          showing 6-gene fine markers lead sublineage abundance, and cross-donor bladder titration boxplots.
  Fig. 5: Clinical proteomics (CPTAC n=770 boxplots + Wu24/CD8 IHC), Xenium 5K 0%-overlap same-slide coarsening
          paired with bin-level score vs TRUE in-bin parent cell proportion (M11), normal human cortex DLPFC
          compartment violin plot with exact (1-f)/f thresholds, and donor-level RNAScope/IF concordance.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Patch, Rectangle
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

import os

# Project root: ECHOAUDIT_ROOT if set, else two levels up (scripts/nm_v1/ or scripts/nm_analysis/ -> project root)
ROOT = Path(os.environ.get("ECHOAUDIT_ROOT") or Path(__file__).resolve().parents[2])
NM_DIR = (ROOT / "manuscript_NM") if (ROOT / "manuscript_NM").exists() else (ROOT / "manuscript")
T = NM_DIR / "tables"
OUT = Path(os.environ.get("NM_FIG_OUT") or (NM_DIR / "figures"))
OUT.mkdir(parents=True, exist_ok=True)

MM = 1.0 / 25.4
W_MM = 180.0

C = {
    "ink": "#1C242B",
    "mid": "#4A5560",
    "grey": "#8C96A0",
    "grey_l": "#D8DFE6",
    "box": "#F6F8FA",
    "edge": "#C8D1DA",
    "teal": "#009E73",     # Grade A
    "teal_l": "#8BD3BE",
    "teal_bg": "#ECF7F3",
    "sky": "#56B4E9",      # Grade B
    "blue": "#0072B2",     # Primary accent / Prob
    "orange": "#E69F00",   # Grade C cross / Residual / FineGen6
    "verm": "#D55E00",     # Grade C cancer / Omitted / Generic
    "verm_l": "#F1B38A",
    "purple": "#CC79A7",   # Grade D / CE7
    "wine": "#882255",     # Strong CE7 highlight
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 6.0,
    "axes.titlesize": 6.6,
    "axes.labelsize": 6.0,
    "xtick.labelsize": 5.5,
    "ytick.labelsize": 5.5,
    "legend.fontsize": 5.3,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "axes.edgecolor": C["ink"],
    "text.color": C["ink"],
    "axes.labelcolor": C["ink"],
    "xtick.color": C["ink"],
    "ytick.color": C["ink"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "mathtext.default": "regular",
})

GRADES_ORDER = [
    ("GRADE_A_BULK_READY", "Grade A", C["teal"]),
    ("GRADE_B_CAUTION_CONDITIONED", "Grade B", C["sky"]),
    ("GRADE_C_CROSS_LINEAGE_DOMINATED", "Grade C (cross-lin.)", C["orange"]),
    ("GRADE_C_CANCER_AUTONOMOUS_LEAK", "Grade C (cancer-aut.)", C["verm"]),
    ("GRADE_D_SCNA_DOSAGE_ARTIFACT", "Grade D (CN-linked)", C["wine"]),
]

LIB_RENAME = {
    "PanCancer_Neutrophil_Atlases": "Neutrophil atlases (Wu/Gung/Veg)",
    "Yang_Cell2024_B20": "Yang B-cell atlas",
    "Tang_Cell2023_NK14": "Tang NK-cell atlas",
    "EcoTyper_Lymphoma_44": "EcoTyper Lymphoma (2021)",
    "Goveia_CC2020_EC10": "Goveia endothelial atlas",
    "EcoTyper_Sarcoma_23": "EcoTyper Sarcoma (2024)",
    "Charoentong_2017_28": "Charoentong immune",
    "EcoTyper_69_States": "EcoTyper Carcinoma (2021)",
    "xCell_2017_64": "xCell 1.0 (2017)",
    "Bindea_2013_26": "Bindea immune",
    "Cheng_Cell2021_Myeloid15": "Cheng myeloid atlas",
    "Clinical_ICB_IOBR": "Clinical ICB (IOBR)",
    "Zheng_Science2021_T40": "Zheng T-cell atlas",
    "Salcher_TableS5_Controls": "Salcher NSCLC atlas*",
    "Published_Clinical_Benchmarks": "Published clinical panels",
    "Ma_PCTAM_7": "Ma pan-cancer TAM",
    "Rooney_2015": "Rooney immune*",
    "Danaher_2017_14": "Danaher TIL*",
    "Kotlov_LymphomaMap_27": "Kotlov LymphomaMap*",
    "Bagaev_29_Fges": "Bagaev MFP*",
    "Kieffer_CD2020_CAF7": "Kieffer CAF atlas*",
    "Swarbrick_scSubtype_4": "Swarbrick scSubtype",
}
NEG_LIBS = {"Bagaev_29_Fges", "Danaher_2017_14", "Rooney_2015", "Kotlov_LymphomaMap_27", "Salcher_TableS5_Controls", "Kieffer_CD2020_CAF7"}
# Strictly Methods-verified held-out negatively selected panels (provenance in S15n):
HELDOUT_FILTERED = {
    "NalioRamos_Cell2022",
    "Dominguez_CancerDiscov2020",
    "Caronni_Nature2023_AuthorFiltered",
    "Bill_Science2023_TableS2",
}


def new_fig(h_mm: float):
    fig = plt.figure(figsize=(W_MM * MM, h_mm * MM), dpi=450, facecolor="white")
    fig._h_mm = h_mm
    return fig


def axmm(fig, x, y, w, h):
    return fig.add_axes([x / W_MM, y / fig._h_mm, w / W_MM, h / fig._h_mm])


def phead(fig, x, y, ch, txt):
    fig.text(x / W_MM, y / fig._h_mm, ch, fontsize=8.5, fontweight="bold", ha="left", va="top", color=C["ink"])
    fig.text((x + 4.3) / W_MM, (y - 0.3) / fig._h_mm, txt, fontsize=6.8, fontweight="bold", ha="left", va="top", color=C["ink"])


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    rad = (z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / den
    return 100 * p, max(0.0, 100 * (ctr - rad)), min(100.0, 100 * (ctr + rad))


def save_fig(fig, stem: str):
    fig.savefig(OUT / f"{stem}.pdf", format="pdf", facecolor="white")
    fig.savefig(OUT / f"{stem}.png", dpi=450, facecolor="white")
    plt.close(fig)
    print(f"  [SAVED] {stem}.pdf / .png", flush=True)


def styled_boxplot(ax, data_list, positions, colors, widths=0.52, jitter_seed=7, pt_size=4.5, pt_alpha=0.45):
    bp = ax.boxplot(
        data_list, positions=positions, widths=widths, patch_artist=True, showfliers=False,
        medianprops=dict(color=C["ink"], lw=1.15),
        whiskerprops=dict(color=C["mid"], lw=0.7),
        capprops=dict(color=C["mid"], lw=0.7),
    )
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
        patch.set_edgecolor(C["ink"])
        patch.set_linewidth(0.6)
    rng = np.random.default_rng(jitter_seed)
    for pos, arr, col in zip(positions, data_list, colors):
        if len(arr) > 0:
            jit = rng.uniform(-widths * 0.28, widths * 0.28, size=len(arr))
            ax.scatter(pos + jit, arr, s=pt_size, c=col, alpha=pt_alpha, edgecolors="none", zorder=2)
    return bp


# =============================================================================
# MAIN FIGURE 1: ARCHITECTURE, NEGATIVE-SELECTION SPLIT, CROSS-TUMOR VARIANCE (M1),
#                AND ZERO-RETRAINING 13-STUDY HELD-OUT PROTEOMICS
# =============================================================================
def build_fig1():
    s6 = pd.read_table(T / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv")
    st = s6[s6["strict_cell_type"].astype(bool)].copy()
    m1 = pd.read_table(T / "Supplementary_Table_S15a_CrossSample_Variance_Decomposition_46t_100t.tsv")
    m1_100 = m1[m1["cohort"] == "PanCancer_100t_7Cancers"].copy()
    s12f = pd.read_table(T / "Supplementary_Table_S12f_HeldOut_CPTAC7_Proteomics_ZeroShot.tsv")
    s12b = pd.read_table(T / "Supplementary_Table_S12b_HeldOut_140Sigs_Frozen_GradeCard.tsv")

    fail_grades = ["GRADE_C_CROSS_LINEAGE_DOMINATED", "GRADE_C_CANCER_AUTONOMOUS_LEAK", "GRADE_D_SCNA_DOSAGE_ARTIFACT"]
    st["fail"] = st["EchoAudit_Grade"].isin(fail_grades)
    st["is_neg"] = st["library"].isin(NEG_LIBS)
    # Single-cell-derived libraries: the pan-cancer scRNA atlas group plus the scRNA-derived epithelial subtype set
    st["is_sc"] = st["library_group"].astype(str).str.startswith("Group3") | (st["library"] == "Swarbrick_scSubtype_4")

    fig = new_fig(190)

    # ---- Panel a: one score, three claims (schematic; cell counts and score bars are illustrative, not data) ----
    ax = axmm(fig, 3, 143, 116, 39)
    ax.set_xlim(0, 116); ax.set_ylim(0, 39); ax.axis("off")
    phead(fig, 2, 188, "a", "One signature score is read as three different claims")
    lin_fc, oth_fc = C["ink"], C["grey_l"]
    cols = [
        (0.0, C["verm"], "#FDF2EC", "Task 1 · Presence", "Is the named lineage present?",
         "Ground truth: RNA mixtures and tumor\nmodels that lack the lineage",
         {1, 6, 7, 12, 13}, set(), False, 0.62, 0.55),
        (39.5, C["blue"], "#EEF5FA", "Task 2 · Abundance", "Does the score track its amount?",
         "Ground truth: known RNA fractions,\nproteomics, real bulk, CD8 IHC",
         {2, 7, 11}, {0, 1, 3, 5, 6, 8, 10, 12, 14}, False, 0.30, 0.85),
        (79.0, C["teal"], "#EBF7F2", "Task 3 · State", "State change at fixed amount?",
         "Ground truth: sublineage ratios and\nstate titrations at fixed amount",
         {0, 3, 6, 8, 11, 13}, {0, 3, 6, 8, 11, 13}, True, 0.35, 0.80),
    ]
    ww = 36.5
    for x0, acc, bg, t1, t2, t3, cells_a, cells_b, shifted, sc_a, sc_b in cols:
        ax.add_patch(FancyBboxPatch((x0 + 0.6, 5.0), ww - 1.2, 32.4, boxstyle="round,pad=0.6,rounding_size=1.8", fc=bg, ec=acc, lw=0.85))
        ax.add_patch(Rectangle((x0 + 0.6, 31.9), ww - 1.2, 5.5, fc=acc, ec="none"))
        ax.text(x0 + 2.6, 34.65, t1, fontsize=5.8, fontweight="bold", color="white", va="center")
        ax.text(x0 + 2.6, 29.3, t2, fontsize=5.2, fontweight="bold", color=C["ink"], va="center")
        for gx, lab, members, is_shift, score in [(x0 + 4.6, "Sample 1", cells_a, False, sc_a),
                                                  (x0 + 21.4, "Sample 2", cells_b, shifted, sc_b)]:
            ax.text(gx + 4.6, 26.2, lab, fontsize=4.8, color=C["mid"], ha="center", va="center")
            for k in range(15):
                cx, cy = gx + (k % 5) * 2.3, 23.4 - (k // 5) * 2.3
                if k in members:
                    ax.add_patch(Circle((cx, cy), 0.92, fc=lin_fc, ec=C["orange"] if is_shift else lin_fc, lw=0.95 if is_shift else 0.3))
                else:
                    ax.add_patch(Circle((cx, cy), 0.92, fc=oth_fc, ec=C["grey"], lw=0.3))
            ax.add_patch(Rectangle((gx - 0.95, 14.5), 11.1, 1.5, fc="white", ec=C["grey"], lw=0.45))
            ax.add_patch(Rectangle((gx - 0.95, 14.5), 11.1 * score, 1.5, fc=C["mid"], ec="none"))
        ax.text(x0 + ww / 2, 12.6, "Signature score", fontsize=4.8, color=C["mid"], ha="center", va="center")
        ax.text(x0 + 2.6, 8.4, t3, fontsize=4.8, color=C["mid"], va="center", linespacing=1.25)
    for lx, fc_, ec_, lw_, lab in [(2.0, lin_fc, lin_fc, 0.3, "Named lineage"), (27.0, oth_fc, C["grey"], 0.3, "Other cells"),
                                   (49.0, lin_fc, C["orange"], 0.95, "Named lineage, altered state")]:
        ax.add_patch(Circle((lx, 1.7), 0.92, fc=fc_, ec=ec_, lw=lw_))
        ax.text(lx + 1.9, 1.7, lab, fontsize=4.9, color=C["ink"], va="center")

    # ---- Panel b: pooled mean-ownership failure by discovery data type and by design class (95% Wilson CI) ----
    axb = axmm(fig, 136, 153, 41, 25)
    phead(fig, 122, 188, "b", "Pan-TME filtering beats single-cell origin")
    grp = [
        (0.0, "Bulk-\ndesigned", st[~st["is_sc"]], C["grey"]),
        (1.0, "Single-cell\natlases", st[st["is_sc"]], C["grey"]),
        (2.5, "Negatively\nselected*", st[st["is_neg"]], C["teal"]),
        (3.5, "Other 16\nlibraries", st[~st["is_neg"]], C["verm"]),
    ]
    for xp, _, sub, col in grp:
        k, n = int(sub["fail"].sum()), len(sub)
        p, lo, hi = wilson(k, n)
        axb.bar(xp, p, 0.72, color=col, edgecolor=C["ink"], lw=0.5, alpha=0.85)
        axb.errorbar(xp, p, yerr=[[p - lo], [hi - p]], fmt="none", ecolor=C["ink"], lw=0.7, capsize=1.6, zorder=4)
        axb.text(xp, hi + 2.5, f"{p:.0f}%" if p >= 10 else f"{p:.1f}%", ha="center", va="bottom", fontsize=5.1, fontweight="bold")
    axb.axvline(1.75, color=C["grey_l"], ls="--", lw=0.75)
    axb.text(0.5, 99.0, "By discovery data", fontsize=4.8, color=C["mid"], ha="center", va="top")
    axb.text(3.0, 99.0, "By design", fontsize=4.8, color=C["mid"], ha="center", va="top")
    axb.set_xticks([g[0] for g in grp])
    axb.set_xticklabels([f"{g[1]}\n{int(g[2]['fail'].sum())}/{len(g[2])}" for g in grp], fontsize=4.8)
    axb.set_xlim(-0.6, 4.1); axb.set_ylim(0, 100); axb.set_yticks([0, 25, 50, 75, 100])
    axb.set_ylabel("Signatures failing\nmean ownership (%)")

    # ---- Panel c: grades per library; negatively selected libraries (*) below the dashed line ----
    ax = axmm(fig, 44, 18, 53, 110)
    phead(fig, 2, 136, "c", "Grades by library (22 libraries, n = 460 signatures)")
    fig.text(6.3 / W_MM, 130.8 / fig._h_mm,
             "Six pan-TME negatively selected libraries (*) below dashed line; diamonds, variance failure",
             fontsize=5.1, color=C["mid"], ha="left", va="top")

    ctab = pd.crosstab(st["library"], st["EchoAudit_Grade"])
    for g, _, _ in GRADES_ORDER:
        if g not in ctab.columns:
            ctab[g] = 0
    ctab = ctab[[g for g, _, _ in GRADES_ORDER]]
    ctab["tot"] = ctab.sum(axis=1)
    ctab["fail_pct"] = 100.0 * (ctab["GRADE_C_CROSS_LINEAGE_DOMINATED"] + ctab["GRADE_C_CANCER_AUTONOMOUS_LEAK"] + ctab["GRADE_D_SCNA_DOSAGE_ARTIFACT"]) / ctab["tot"]
    ctab["is_neg"] = [k in NEG_LIBS for k in ctab.index]
    var_by_lib = m1_100.groupby("library")["withinCancer_Var_fail"].mean() * 100.0
    ctab["var_fail"] = ctab.index.map(var_by_lib)
    ctab = ctab.sort_values(["is_neg", "fail_pct", "tot"], ascending=[False, True, True])

    y_pos = np.arange(len(ctab))
    left = np.zeros(len(ctab))
    for g, _, col in GRADES_ORDER:
        w = 100.0 * ctab[g].to_numpy() / ctab["tot"].to_numpy()
        ax.barh(y_pos, w, left=left, height=0.72, color=col, edgecolor="white", lw=0.3)
        left += w
    ax.scatter(ctab["var_fail"].to_numpy(), y_pos, s=14, marker="D", fc="white", ec=C["ink"], lw=0.7, zorder=5, clip_on=False)
    n_neg = int(ctab["is_neg"].sum())
    ax.axhline(n_neg - 0.5, color=C["ink"], ls="--", lw=0.8)

    labels = [f"{LIB_RENAME.get(k, k)} ({int(ctab.loc[k, 'tot'])})" for k in ctab.index]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=5.1)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(-0.7, len(ctab) - 0.2)
    ax.set_xlabel("Share of signatures (%)")
    for i, k in enumerate(ctab.index):
        ax.text(103.5, i, f"{ctab.loc[k, 'fail_pct']:.0f}%", va="center", ha="left", fontsize=4.9, color=C["mid"])
    ax.text(103.5, len(ctab) - 0.15, "Fail", va="bottom", ha="left", fontsize=5.0, fontweight="bold")
    leg_h = [Patch(fc=col, label=lbl) for _, lbl, col in GRADES_ORDER] + [
        Line2D([0], [0], marker="D", color="none", mfc="white", mec=C["ink"], ms=3.8, label="Variance fail (100t)")
    ]
    ax.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.40, -0.075), ncol=3,
              fontsize=4.65, handlelength=0.9, handletextpad=0.45, columnspacing=1.05)

    # ---- Panel d: non-parent share of within-cancer score variance (100 tumors) by grade ----
    ax = axmm(fig, 118, 77, 59, 51)
    phead(fig, 107, 136, "d", "Non-parent variance share across 100 tumors (7 cancers)")
    g_keys = [
        ("Grade A", "GRADE_A_BULK_READY", C["teal"]),
        ("Grade B", "GRADE_B_CAUTION_CONDITIONED", C["sky"]),
        ("Grade C\ncross", "GRADE_C_CROSS_LINEAGE_DOMINATED", C["orange"]),
        ("Grade C\ncanc", "GRADE_C_CANCER_AUTONOMOUS_LEAK", C["verm"]),
        ("Grade D", "GRADE_D_SCNA_DOSAGE_ARTIFACT", C["wine"]),
    ]
    data_c = [100.0 * m1_100.loc[m1_100["EchoAudit_Grade"] == gk, "withinCancer_VarShare_nonpar"].dropna().to_numpy()
              for _, gk, _ in g_keys]
    pos_c = np.arange(len(g_keys))
    styled_boxplot(ax, data_c, pos_c, [x[2] for x in g_keys], widths=0.54, pt_size=4.0, pt_alpha=0.4)
    ax.axhline(50.0, color=C["ink"], ls="--", lw=0.75)
    for i, arr in enumerate(data_c):
        ax.text(i, 103.0, f"{np.median(arr):.0f}%", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=C["ink"])
    ax.set_xticks(pos_c)
    ax.set_xticklabels([f"{lbl} ({len(arr)})" if "\n" in lbl else f"{lbl}\n(n={len(arr)})" for (lbl, _, _), arr in zip(g_keys, data_c)], fontsize=4.9)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Non-parent share of within-cancer\nz-score variance (%)")

    # ---- Panel e: held-out studies, frozen grades against CPTAC parent protein ----
    ax = axmm(fig, 118, 15, 59, 43)
    hs = s12b[s12b["grade_short"] != "EXEMPT"].copy()
    hs["fail"] = hs["grade_short"].isin(["Grade_C", "Grade_D"])
    hs["panel"] = hs["paper_label"].astype(str)
    is_car = hs["panel"].str.startswith("Caronni")
    hs.loc[is_car & hs["sig_id"].astype(str).str.contains("MNPfilt"), "panel"] = "Caronni_Nature2023_AuthorFiltered"
    is_bill = hs["panel"].str.startswith("Bill")
    hs.loc[is_bill & hs["sig_id"].astype(str).str.contains("S2_BulkDom_"), "panel"] = "Bill_Science2023_TableS2"
    filt = hs["panel"].isin(HELDOUT_FILTERED)

    ho_c = s12f[~s12f["is_cns"]].groupby("sig_id").agg(grade=("grade", "first"), val=("protPar_Raw", "median"))
    ho_specs = [
        ("Grade A", "Grade_A", C["teal"]),
        ("Grade B", "Grade_B", C["sky"]),
        ("Grade C", "Grade_C", C["verm"]),
        ("Grade D", "Grade_D", C["wine"]),
    ]
    data_d, lbl_d, col_d = [], [], []
    for lbl, pref, col in ho_specs:
        arr = ho_c.loc[ho_c["grade"].astype(str).str.startswith(pref), "val"].dropna().to_numpy()
        data_d.append(arr)
        lbl_d.append(f"{lbl}\n(n={len(arr)})")
        col_d.append(col)
    n_eval = int(sum(len(a) for a in data_d))
    phead(fig, 107, 68, "e", f"Held-out 13 studies: CPTAC protein alignment (n = {n_eval})")
    nf_k, nf_n = int(hs.loc[filt, "fail"].sum()), int(filt.sum())
    nu_k, nu_n = int(hs.loc[~filt, "fail"].sum()), int((~filt).sum())
    fig.text(111.3 / W_MM, 63.3 / fig._h_mm,
             f"Negatively selected: {nf_k}/{nf_n} ({100*nf_k/nf_n:.1f}%) fail · other panels: "
             f"{nu_k}/{nu_n} ({100*nu_k/nu_n:.1f}%)",
             fontsize=4.9, color=C["mid"], ha="left", va="top")
    pos_d = np.arange(len(data_d))
    styled_boxplot(ax, data_d, pos_d, col_d, widths=0.52, pt_size=6.5, pt_alpha=0.55)
    ax.axhline(0, color=C["grey"], ls=":", lw=0.7)
    for i, arr in enumerate(data_d):
        if len(arr):
            ax.text(i, float(np.max(arr)) + 0.04, f"{np.median(arr):.2f}", ha="center", va="bottom",
                    fontsize=5.1, fontweight="bold", color=C["ink"])
    ax.set_xticks(pos_d)
    ax.set_xticklabels(lbl_d, fontsize=5.2)
    ax.set_ylim(-0.22, 1.02)
    ax.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("CPTAC6 parent protein\nSpearman ρ (0% overlap)")

    save_fig(fig, "Fig1_Architecture_NegativeSelection_and_Variance")


# =============================================================================
# MAIN FIGURE 2: TASK 1 — OMITTED-LINEAGE RECOVERY, ZERO-TME CONTROLS,
#                NON-CIRCULAR MP AUDIT (M8), AND CONSTRUCTIVE LOD CURVES (M5)
# =============================================================================
def build_fig2():
    s15c = pd.read_table(T / "Supplementary_Table_S15c_DREAM_OmittedLineage_Marker_TPM_Verification.tsv")
    s15d = pd.read_table(T / "Supplementary_Table_S15d_Task1_LimitOfDetection_46t_SpikeIn.tsv")
    s4h = pd.read_table(T / "Supplementary_Table_S4h_Gavish2023_41MPs_460Strict_Decomposition.tsv")
    s6 = pd.read_table(T / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv")

    fig = new_fig(158)

    # ---- Panel a: Paired dot + 95% Wilson CI (0-100%, ZERO >100% axis, ZERO legend overlap) ----
    ax = axmm(fig, 28, 92, 56, 53)
    phead(fig, 2, 154, "a", "DREAM physical mixtures: cohort recovery QC (Z > 1.65)")

    # 4 pairs cleanly plotted horizontally or vertically with exact 95% Wilson CI!
    pts = [
        ("60 tumor-like\nOmitted (n=15)", 10, 15, C["verm"], "o"),
        ("60 tumor-like\nRepresented (n=48)", 35, 48, C["blue"], "s"),
        ("All 96 mixes\nOmitted (n=15)", 14, 15, C["verm"], "o"),
        ("All 96 mixes\nRepresented (n=48)", 38, 48, C["blue"], "s"),
        ("Static A/B gate\nOmitted (12 abst.)", 3, 15, C["orange"], "^"),
        ("Static A/B gate\nRepr. (35 abst.)", 10, 48, C["teal"], "^"),
    ]
    yy = np.arange(len(pts))[::-1]
    for y0, (lbl, k, n, col, mk) in zip(yy, pts):
        p, lo, hi = wilson(k, n)
        ax.errorbar(p, y0, xerr=[[p - lo], [hi - p]], fmt=mk, color=col, ecolor=col, ms=5.5, lw=1.2, capsize=2.5, zorder=4)
        ax.text(min(hi + 2.5, 102), y0, f"{k}/{n} ({p:.0f}%)", va="center", ha="left", fontsize=5.1, color=C["ink"])
    ax.axvline(5.0, color=C["grey"], ls=":", lw=0.75)
    ax.axhline(1.5, color=C["grey_l"], ls="--", lw=0.75)
    ax.set_yticks(yy)
    ax.set_yticklabels([p[0] for p in pts], fontsize=5.0)
    ax.set_xlim(0, 122)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("EcoTyper states passing recovery QC (%)")

    # ---- Panel b: Four biological zero-TME controls vs Gaussian null at TOP (0-100% ticks) ----
    ax = axmm(fig, 118, 92, 58, 53)
    phead(fig, 89, 154, "b", "Cohort recovery QC in microenvironment-free controls")

    ctrl_bars = [
        ("Gaussian noise null (n=69)", 3, 69, C["grey"]),
        ("Intact tumors ref (n=63)", 43, 63, C["blue"]),
        ("Bladder PDOs (n=63)", 27, 63, C["orange"]),
        ("Sarcoma lines (n=23)", 16, 23, C["verm_l"]),
        ("Breast PDXs (n=63)", 49, 63, C["verm"]),
        ("Lineage-ablated (n=63)", 50, 63, C["verm"]),
        ("Lymphoma lines (n=39)", 37, 39, C["wine"]),
        ("Carcinoma DepMap (n=63)", 60, 63, C["wine"]),
    ]
    yy_b = np.arange(len(ctrl_bars))[::-1]
    for y0, (lbl, k, n, col) in zip(yy_b, ctrl_bars):
        p, lo, hi = wilson(k, n)
        ax.barh(y0, p, height=0.64, color=col, edgecolor="white", lw=0.4)
        ax.errorbar(p, y0, xerr=[[p - lo], [hi - p]], fmt="none", ecolor=C["ink"], lw=0.75, capsize=2.0)
        ax.text(hi + 2.0, y0, f"{k}/{n} ({p:.0f}%)", va="center", ha="left", fontsize=4.9, color=C["ink"])
    ax.axvline(5.0, color=C["grey"], ls=":", lw=0.75)
    ax.set_yticks(yy_b)
    ax.set_yticklabels([b[0] for b in ctrl_bars], fontsize=5.0)
    ax.set_xlim(0, 125)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("States passing Z > 1.65 (%)")

    # ---- Panel c: NEW M8 STRICTLY NON-CIRCULAR Gavish 36-MP Audit (ZERO DepMap in Group Definition!) ----
    ax = axmm(fig, 15, 16, 68, 56)
    phead(fig, 2, 80, "c", "Failing signatures follow malignant meta-programs")

    m = s4h[s4h["is_non_epi"] == True].merge(
        s6[["sig_id", "library", "cross_lineage_dominated_in_46t"]], on="sig_id", how="left", suffixes=("", "_s6")
    )
    sc_pass = m.loc[~m["cross_lineage_dominated_in_46t"].astype(bool), "dm899_r2_cv36"].dropna().to_numpy()
    sc_fail = m.loc[m["cross_lineage_dominated_in_46t"].astype(bool), "dm899_r2_cv36"].dropna().to_numpy()
    neg_sel = m.loc[m["library"].isin(NEG_LIBS), "dm899_r2_cv36"].dropna().to_numpy()
    unscr = m.loc[~m["library"].isin(NEG_LIBS), "dm899_r2_cv36"].dropna().to_numpy()

    pos_c = [0, 1, 2.4, 3.4]
    data_c = [sc_pass, sc_fail, neg_sel, unscr]
    cols_c = [C["teal"], C["verm"], C["blue"], C["orange"]]
    styled_boxplot(ax, data_c, pos_c, cols_c, widths=0.56, pt_size=4.2, pt_alpha=0.4)
    ax.axvline(1.7, color=C["grey_l"], ls="--", lw=0.8)
    for x0, arr in zip(pos_c, data_c):
        ax.text(x0, 1.02, f"med {np.median(arr):.2f}", ha="center", va="bottom", fontsize=5.0, fontweight="bold")
    ax.text(0.5, 1.12, r"$P = 1.3 \times 10^{-27}$", ha="center", fontsize=5.0, color=C["mid"])
    ax.text(2.9, 1.12, r"$P = 1.5 \times 10^{-16}$", ha="center", fontsize=5.0, color=C["mid"])
    ax.set_xticks(pos_c)
    ax.set_xticklabels([f"scRNA-only\nPass (n={len(sc_pass)})", f"scRNA-only\nFail (n={len(sc_fail)})",
                        f"Neg.-selected\n(n={len(neg_sel)})", f"Unscreened\n(n={len(unscr)})"], fontsize=5.0)
    ax.set_ylim(-0.02, 1.22)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("5-fold CV $R^2$ explained by 36\nmalignant meta-programs (DepMap)")

    # ---- Panel d: NEW M5 CONSTRUCTIVE Task 1 Limit-of-Detection (empirical null q95) ----
    ax = axmm(fig, 105, 16, 71, 56)
    phead(fig, 93, 80, "d", "Marker panels: detection limits at the null 95th percentile")

    lin_styles = [
        ("T_NK", "T / NK", C["blue"], "o"),
        ("B", "B cell", C["teal"], "s"),
        ("stroma", "Stroma", C["orange"], "^"),
        ("myeloid", "Myeloid", C["verm"], "D"),
        ("Neutrophil", "Neutrophil", C["wine"], "v"),
    ]
    for ln, lbl, col, mk in lin_styles:
        sub = s15d[s15d["Lineage"] == ln].sort_values("Spike_pct")
        ax.plot(sub["Spike_pct"], sub["Sensitivity_at_null_q95_pct"], f"{mk}-", color=col, lw=1.25, ms=4.0,
                label=f"{lbl} ({int(sub['n_markers'].iloc[0])}g)")
    ax.axhline(80.0, color=C["grey"], ls="--", lw=0.75)
    ax.text(0.11, 82.0, "80% sensitivity", fontsize=4.8, color=C["mid"], va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(0.085, 25.0)
    ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "5", "10", "20"])
    ax.set_ylim(-2, 106)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("True target-lineage RNA spike-in fraction (%)")
    ax.set_ylabel("Sensitivity at the null 95th percentile (%)\n(46 ablated tumors, 0% null)")
    ax.legend(loc="lower right", fontsize=5.0, handlelength=1.2)

    save_fig(fig, "Fig2_Task1_Presence_Controls_and_LOD")


# =============================================================================
# MAIN FIGURE 3: ALL-10 ECOTYPES AUDIT (CE1-CE10) + DEPMAP WITHIN-LINEAGE +
#                DIRECT TCGA DISCOVERY-COHORT CN (n = 9,234) + SIGNED CPTAC
# =============================================================================
def build_fig3():
    ce10 = pd.read_table(T / "Supplementary_Table_S15f_All10_Carcinoma_Ecotypes_CE1_to_CE10_Audit.tsv")
    ce10 = ce10[ce10["Ecotype"] != "Unassigned"].copy()
    m69 = pd.read_table(T / "Supplementary_Table_S15g_All69_Carcinoma_States_DepMap_TCGA_CPTAC_Xenium.tsv")
    ce7_c = pd.read_table(T / "Supplementary_Table_S15h_TCGA_CE7_PerCancer_FocalAmplicon_CN.tsv")
    s9i = pd.read_table(T / "Supplementary_Table_S9i_CPTAC_7Cohorts_770Tumors_Proteomics_Audit.tsv")

    fig = new_fig(166)

    # ---- Panel a: All 10 Carcinoma Ecotypes (CE1-CE10) Multi-Axis Audit Dot/Bar Comparison ----
    ax = axmm(fig, 17, 94, 68, 51)
    phead(fig, 2, 162, "a", "Ten ecotypes: CE3/9/10 validate; CE7 tracks copy number")

    # Clean 3-metric grouped horizontal summary (normalized visual table/barstrip: CPTAC Parent, TCGA cis-CN, DepMap within-lineage cis-CN)
    ce_ord = ce10.sort_values("CPTAC_signed_ParProt_med", ascending=True).reset_index(drop=True)
    y0 = np.arange(len(ce_ord))
    h = 0.27
    ax.barh(y0 + h, ce_ord["CPTAC_signed_ParProt_med"], h, color=C["teal"], edgecolor="white", lw=0.3, label="CPTAC6 parent protein ρ (n = 671)")
    ax.barh(y0, ce_ord["TCGA_withinCancer_cisCN_med"], h, color=C["wine"], edgecolor="white", lw=0.3, label="TCGA within-cancer cis-CN ρ")
    ax.barh(y0 - h, ce_ord["DepMap_cisCN_withinLin_med"], h, color=C["orange"], edgecolor="white", lw=0.3, label="DepMap within-lineage cis-CN ρ")
    ax.axvline(0, color=C["ink"], lw=0.7)
    # Highlight CE7 row gently
    ce7_y = int(ce_ord.index[ce_ord["Ecotype"] == "CE7"][0])
    ax.axhspan(ce7_y - 0.45, ce7_y + 0.45, color="#F9EBF2", zorder=0)

    ylabs = [f"{r['Ecotype']} ({int(r['n_GradeD_non_epi'])}D/{int(r['n_non_epi'])})" if r["n_GradeD_non_epi"] > 0
             else f"{r['Ecotype']} ({int(r['n_GradeA_non_epi'])}A/{int(r['n_non_epi'])})"
             for _, r in ce_ord.iterrows()]
    ax.set_yticks(y0)
    ax.set_yticklabels(ylabs, fontsize=5.1)
    ax.get_yticklabels()[ce7_y].set_fontweight("bold")
    ax.get_yticklabels()[ce7_y].set_color(C["wine"])
    ax.set_xlim(-0.12, 0.72)
    ax.set_xlabel("Median Spearman ρ across non-epithelial states")
    ax.legend(loc="lower center", bbox_to_anchor=(0.46, 1.02), ncol=2, fontsize=4.45, handlelength=0.85, columnspacing=0.7)

    # ---- Panel b: DepMap Within-Lineage cis-CN Rank Curve (24 lineages, n = 1,597 models) ----
    ax = axmm(fig, 105, 96, 71, 58)
    phead(fig, 94, 162, "b", "Pure cancer lines (within 24 lineages): CE7 ranks #1–#4 of 69")

    dm_ord = m69.sort_values("DepMap_cisCN_withinLineage", ascending=False).reset_index(drop=True)
    ranks = np.arange(1, len(dm_ord) + 1)
    is_ce7 = dm_ord["Ecotype"] == "CE7"
    ax.scatter(ranks[~is_ce7], dm_ord.loc[~is_ce7, "DepMap_cisCN_withinLineage"], s=11, c=C["grey"], alpha=0.8, edgecolors="none", label="Other 65 states")
    ax.scatter(ranks[is_ce7], dm_ord.loc[is_ce7, "DepMap_cisCN_withinLineage"], s=34, c=C["wine"], edgecolors="white", lw=0.5, zorder=5, label="All 4 CE7 states (ranks 1–4)")
    ax.axhline(0.10, color=C["grey"], ls=":", lw=0.7)
    ann_y = [0.465, 0.415, 0.360, 0.300]
    short_nm = {"EcoTyper::CD4 T cells S06": "CD4 S06 (0.44)", "EcoTyper::Monocytes/Macrophages S08": "Mac S08 (0.41)",
                "EcoTyper::Plasma cells S06": "PC S06 (0.40)", "EcoTyper::Fibroblasts S04": "Fib S04 (0.38)"}
    for idx_i, (_, r) in enumerate(dm_ord[is_ce7].iterrows()):
        ax.annotate(short_nm[r["sig_id"]], xy=(idx_i + 1, r["DepMap_cisCN_withinLineage"]),
                    xytext=(8, ann_y[idx_i]), fontsize=4.6, fontweight="bold", color=C["wine"],
                    arrowprops=dict(arrowstyle="-", color=C["wine"], lw=0.55))
    ax.set_xlim(-1, 71); ax.set_ylim(-0.02, 0.51)
    ax.set_xlabel("Carcinoma EcoTyper state rank (69 states)")
    ax.set_ylabel("Within-lineage cis RNA–DNA CN ρ\n(DepMap, 24 lineages ≥ 15 lines)")
    ax.legend(loc="lower left", fontsize=4.8)

    # Inset: Focal amplicon enrichment WITH exact gene counts k/n! (shifted cleanly right of CE7 labels!)
    ax_in = axmm(fig, 148, 121, 28, 28)
    amps = [("13q34\nMac S08 (4/40)", 53.6), ("12q13–15\nPC S06 (5/16)", 18.3), ("3q26\nMac S08 (2/40)", 15.8), ("12q13–15\nMac S08 (6/40)", 8.8)]
    ya = np.arange(len(amps))[::-1]
    ax_in.barh(ya, [a[1] for a in amps], height=0.62, color=C["wine"], alpha=0.85)
    for y_i, (_, v) in zip(ya, amps):
        ax_in.text(v + 1.5, y_i, f"{v:.1f}×", va="center", fontsize=4.2, color=C["wine"], fontweight="bold")
    ax_in.set_yticks(ya); ax_in.set_yticklabels([a[0] for a in amps], fontsize=3.9)
    ax_in.set_xlim(0, 72); ax_in.tick_params(axis="x", labelsize=4.0)
    ax_in.set_title("Focal amplicon fold (k/n)", fontsize=4.4, pad=1.5)

    # ---- Panel c: EXTENDED PAN-TCGA WITHIN-CANCER CN (n = 9,234 tumors, 28 cancers) ----
    phead(fig, 2, 82, "c", "Extended pan-TCGA validation (n = 9,234 tumors, 28 cancers)")
    ax_cl = axmm(fig, 15, 16, 42, 56)
    ax_cr = axmm(fig, 64, 16, 23, 56)

    # Left: All 69 states ranked by TCGA within-cancer cis-CN
    tc_ord = m69.sort_values("TCGA_withinCancer_cisCN_med", ascending=False).reset_index(drop=True)
    rt = np.arange(1, len(tc_ord) + 1)
    is_ce7_t = tc_ord["Ecotype"] == "CE7"
    ax_cl.scatter(rt[~is_ce7_t], tc_ord.loc[~is_ce7_t, "TCGA_withinCancer_cisCN_med"], s=9.5, c=C["grey"], alpha=0.8, edgecolors="none")
    ax_cl.scatter(rt[is_ce7_t], tc_ord.loc[is_ce7_t, "TCGA_withinCancer_cisCN_med"], s=28, c=C["wine"], edgecolors="white", lw=0.45, zorder=5)
    ax_cl.axhline(0, color=C["ink"], ls=":", lw=0.65)
    t_lbls = [
        (1, 0.353, "#1 PC S06 (+0.35)", (13, 0.36)),
        (2, 0.320, "#2 Mac S08 (+0.32)", (13, 0.305)),
        (3, 0.249, "#3 CD4 S06 (+0.25)", (13, 0.25)),
        (14, 0.070, "#14 Fibro S04", (25, 0.14)),
    ]
    for rx, ry, txt, xy_t in t_lbls:
        ax_cl.annotate(txt, xy=(rx, ry), xytext=xy_t, fontsize=4.5, fontweight="bold", color=C["wine"],
                       arrowprops=dict(arrowstyle="-", color=C["wine"], lw=0.5))
    ax_cl.set_xlim(-1, 71); ax_cl.set_ylim(-0.10, 0.41)
    ax_cl.set_xlabel("State rank in TCGA (69 states)")
    ax_cl.set_ylabel("TCGA within-cancer cis-CN ρ\n(median across 28 cancers)")

    # Right: Plasma cells S06 vs focal 12q13-15 copy number in every one of the 28 TCGA cancers (sorted; none omitted)
    pc_all = ce7_c[ce7_c["sig_id"] == "EcoTyper::Plasma cells S06"].sort_values("rho_12q13_15", ascending=True)
    yc = np.arange(len(pc_all))
    ax_cr.hlines(yc, 0, pc_all["rho_12q13_15"], colors=C["wine"], lw=0.6, alpha=0.6)
    ax_cr.scatter(pc_all["rho_12q13_15"], yc, s=9, color=C["wine"], edgecolors="white", lw=0.3, zorder=4)
    ax_cr.axvline(0, color=C["ink"], lw=0.6)
    ax_cr.set_yticks(yc)
    ax_cr.set_yticklabels(pc_all["cancer"].tolist(), fontsize=4.6)
    ax_cr.set_ylim(-0.8, len(pc_all) - 0.2)
    ax_cr.set_xlim(-0.12, 0.52)
    ax_cr.set_xticks([0, 0.2, 0.4])
    ax_cr.set_xlabel("PC S06 vs 12q13–15 CN ρ", fontsize=4.8)
    n_pos = int((pc_all["rho_12q13_15"] > 0).sum())
    ax_cr.set_title(f"All {len(pc_all)} cancers ({n_pos} positive)", fontsize=5.1, pad=2)

    # ---- Panel d: CPTAC 7-Cohort Signed Parent vs Proliferation Proteomics (Labeled!) ----
    ax = axmm(fig, 105, 16, 71, 50)
    phead(fig, 94, 82, "d", "CPTAC7 proteomics (n = 770): parent vs proliferation protein")

    ce7_order = [
        ("EcoTyper::CD4 T cells S06", "CD4 T S06"),
        ("EcoTyper::Plasma cells S06", "Plasma S06"),
        ("EcoTyper::Monocytes/Macrophages S08", "Mono/Mac S08"),
        ("EcoTyper::Fibroblasts S04", "Fibro S04"),
    ]
    sub9 = s9i[s9i["sig_id"].isin([x[0] for x in ce7_order])].copy()
    rng = np.random.default_rng(11)
    for i, (sid, lbl) in enumerate(ce7_order):
        ss = sub9[sub9["sig_id"] == sid]
        pv = ss["protPar_Raw"].to_numpy()
        mv = ss["protProlif_Raw"].to_numpy()
        j1 = rng.uniform(-0.11, 0.11, size=len(pv))
        j2 = rng.uniform(-0.11, 0.11, size=len(mv))
        ax.scatter(i - 0.18 + j1, pv, s=22, color=C["blue"], edgecolors="white", lw=0.4, zorder=4,
                   label="Signed parent protein ρ" if i == 0 else None)
        ax.scatter(i + 0.18 + j2, mv, s=22, marker="D", color=C["verm"], edgecolors="white", lw=0.4, zorder=4,
                   label="Signed proliferation protein ρ" if i == 0 else None)
        ax.hlines(np.median(pv), i - 0.32, i - 0.04, colors=C["blue"], lw=1.6, zorder=5)
        ax.hlines(np.median(mv), i + 0.04, i + 0.32, colors=C["verm"], lw=1.6, zorder=5)
        ax.text(i - 0.18, np.min(pv) - 0.045, f"{np.median(pv):+.2f}", ha="center", va="top", fontsize=4.6, color=C["blue"], fontweight="bold")
        ax.text(i + 0.18, np.max(mv) + 0.035, f"{np.median(mv):+.2f}", ha="center", va="bottom", fontsize=4.6, color=C["verm"], fontweight="bold")
    ax.axhline(0, color=C["ink"], ls="--", lw=0.75)
    ax.set_xticks(range(len(ce7_order)))
    ax.set_xticklabels([x[1] for x in ce7_order], fontsize=5.3)
    ax.set_ylim(-0.58, 0.62)
    ax.set_ylabel("Signed Spearman ρ across 7 CPTAC cohorts\n(each point = 1 cancer cohort)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, fontsize=4.7, handlelength=0.9, columnspacing=0.9)

    save_fig(fig, "Fig3_All10Ecotypes_and_CE7_TCGA_CN")


# =============================================================================
# MAIN FIGURE 4: TASK 2 vs TASK 3 — DREAM PANELS A AND B,
#                TREG 14/14 DUMBBELLS, FINE-MARKER SUBLINEAGE & BLADDER TITRATION
# =============================================================================
def build_fig4():
    t2 = pd.read_table(T / "Supplementary_Table_S14c_DREAM_GSE199324_Task2_ParentAbundance_390Sigs.tsv")
    t3a = pd.read_table(T / "Supplementary_Table_S14d_DREAM_GSE199324_Task3A_IntraCD4_31Sigs.tsv")
    t3b = pd.read_table(T / "Supplementary_Table_S14e_DREAM_GSE199324_Task3B_FineSublineages_277Sigs.tsv")
    s10q = pd.read_table(next(T.glob("Supplementary_Table_S10q_*.tsv")))

    fig = new_fig(166)

    # ---- Panel a: Task 2 Parent Abundance (Cohort A vs Cohort B + 60-mix vs All-96 Residual Flip, Boxplots!) ----
    ax = axmm(fig, 14, 95, 72, 49)
    phead(fig, 2, 160, "a", "Task 2 (abundance, n = 390): DREAM panels A and B")

    # Show 4 clean cohort blocks x 4 methods as slim boxplots (distributions + IQRs!)
    cohs_a = [("Cohort A\n(n=48)", "CohortA_48"), ("Cohort B\n(n=48)", "CohortB_48"),
              ("60 tumor-like\n(57–85% tum)", "BM_60_TumorLike"), ("All 96\n(0–85% tum)", "ALL_96")]
    meths_a = [("rho_Raw", "Raw", C["grey"]), ("rho_Resid", "Residual", C["orange"]),
               ("rho_Prob_C6", "Prob (broad)", C["blue"]), ("rho_Generic", "Generic markers", C["verm"])]
    width_a = 0.18
    for ci, (_, ck) in enumerate(cohs_a):
        sub = t2[t2["cohort"] == ck]
        for mi, (col, lbl, clr) in enumerate(meths_a):
            vals = sub[col].dropna().to_numpy()
            pos = ci + (mi - 1.5) * width_a
            if col == "rho_Generic":
                # Generic markers have 1 value per parent lineage; plot median + IQR errorbar cleanly!
                q25, med, q75 = np.quantile(vals, [0.25, 0.5, 0.75])
                ax.errorbar(pos, med, yerr=[[med - q25], [q75 - med]], fmt="D", color=clr, ms=4.5, lw=1.2, capsize=2.0,
                            label=lbl if ci == 0 else None, zorder=5)
            else:
                bp = ax.boxplot([vals], positions=[pos], widths=0.145, patch_artist=True, showfliers=False,
                                medianprops=dict(color=C["ink"], lw=1.0),
                                whiskerprops=dict(color=C["mid"], lw=0.55), capprops=dict(color=C["mid"], lw=0.55))
                bp["boxes"][0].set_facecolor(clr); bp["boxes"][0].set_alpha(0.8); bp["boxes"][0].set_edgecolor(C["ink"]); bp["boxes"][0].set_linewidth(0.5)
    ax.axvline(1.5, color=C["grey_l"], ls="--", lw=0.8)
    ax.axhline(0, color=C["ink"], ls=":", lw=0.65)
    ax.set_xticks(range(len(cohs_a))); ax.set_xticklabels([c[0] for c in cohs_a], fontsize=5.0)
    ax.set_ylim(-0.38, 1.06)
    ax.set_ylabel("Spearman ρ vs physical parent RNA")
    leg_a = [Patch(fc=c, ec=C["ink"], lw=0.5, label=l) for _, l, c in meths_a[:3]] + [
        Line2D([0], [0], marker="D", color=C["verm"], ms=4.2, lw=1.0, label="Generic markers (IQR)")
    ]
    ax.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, fontsize=4.6, handlelength=0.9, columnspacing=0.9)

    # ---- Panel b: Task 3A — Treg 14/14 Paired Dumbbell Lift in BOTH DREAM panels A and B ----
    phead(fig, 94, 160, "b", "Task 3A (fixed CD4): 14/14 Treg lifted in Cohort A & B (8 clusters)")
    ax_bl = axmm(fig, 118, 95, 28, 49)
    ax_br = axmm(fig, 150, 95, 28, 49)

    trA = t3a[(t3a["cohort"] == "CohortA_48") & (t3a["target"] == "Treg")].sort_values("part_Prob_F12", ascending=True).reset_index(drop=True)
    trB = t3a[(t3a["cohort"] == "CohortB_48") & (t3a["target"] == "Treg")].set_index("sig_id").reindex(trA["sig_id"]).reset_index()

    def short_treg(s):
        if "EcoTyperLymphoma" in s or "EcoTyper_Lymphoma" in s:
            st = s.split(" ")[-1] if " " in s else s.split("_")[-1]
            return f"Lymph. Treg {st}"
        if "Zheng" in s:
            tail = s.split("::")[-1].replace("CD4+ ", "").replace("CD4_", "").replace("CD4.", "")
            return f"Zheng {tail}".replace("Treg", "Treg")[:20]
        if "Charoentong" in s:
            return "Charoentong Treg"
        if "Rooney" in s:
            return "Rooney Treg"
        if "Kotlov" in s:
            return "Kotlov Treg"
        if "Bagaev" in s:
            return "Bagaev Treg"
        if "xCell" in s:
            return "xCell Tregs"
        return s.split("::")[-1][:18]

    yt = np.arange(len(trA))
    for ax_sub, df_tr, ttl, show_y in [(ax_bl, trA, "Panel A", True), (ax_br, trB, "Panel B", False)]:
        for yi, (_, r) in enumerate(df_tr.iterrows()):
            ax_sub.plot([r["part_Raw"], r["part_Prob_F12"]], [yi, yi], color=C["teal"], lw=1.2, zorder=2)
        ax_sub.scatter(df_tr["part_Raw"], yt, s=16, color=C["grey"], zorder=3, label="Raw")
        ax_sub.scatter(df_tr["part_Prob_F12"], yt, s=18, color=C["teal"], zorder=4, label="Fine-12 Prob")
        gen_med = float(df_tr["part_Generic_CD4"].median())
        treg6_med = float(df_tr["part_TregGeneric6"].median())
        ax_sub.axvline(gen_med, color=C["verm"], ls="--", lw=0.9, label="Generic CD4")
        ax_sub.axvline(treg6_med, color=C["orange"], ls="-.", lw=1.0, label="Treg markers (6g)")
        ax_sub.axvline(0, color=C["ink"], ls=":", lw=0.6)
        ax_sub.set_yticks(yt)
        ax_sub.set_yticklabels([short_treg(s) for s in df_tr["sig_id"]] if show_y else [], fontsize=4.3)
        ax_sub.set_xlim(-0.45, 0.92)
        ax_sub.set_xticks([-0.4, 0.0, 0.4, 0.8])
        ax_sub.set_title(ttl, fontsize=5.4, fontweight="bold", pad=2)
        ax_sub.set_xlabel("Partial ρ (ctrl CD4)", fontsize=4.9)
    leg_b = [
        Line2D([0], [0], marker="o", color="none", mfc=C["grey"], mec="none", ms=4.2, label="Raw"),
        Line2D([0], [0], marker="o", color="none", mfc=C["teal"], mec="none", ms=4.2, label="Fine-12 Prob"),
        Line2D([0], [0], color=C["verm"], ls="--", lw=0.95, label="Generic CD4"),
        Line2D([0], [0], color=C["orange"], ls="-.", lw=1.05, label="Treg (6g)"),
    ]
    fig.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.815, 0.903), ncol=4,
               fontsize=4.25, frameon=False, handlelength=0.95, handletextpad=0.35, columnspacing=0.55)

    # ---- Panel c: Task 3B (n = 274 Matched Fine Sublineages, Streamlined 3 Methods Across Cohorts A & B + Sublineages) ----
    ax = axmm(fig, 14, 16, 72, 56)
    phead(fig, 2, 80, "c", "Task 3B (fine sublineage, n = 274): 6-gene fine markers lead 6/7")

    b_c = t3b[t3b["part_FineGeneric6"].notna()]
    grps_c = [
        ("Cohort A\n(274)", b_c[b_c["cohort"] == "CohortA_48"]),
        ("Cohort B\n(274)", b_c[b_c["cohort"] == "CohortB_48"]),
        ("CD8 T\n(39)", b_c[(b_c["cohort"] == "BM_60_TumorLike") & (b_c["fine_target"] == "CD8_T")]),
        ("Endo\n(26)", b_c[(b_c["cohort"] == "BM_60_TumorLike") & (b_c["fine_target"] == "Endothelial")]),
        ("Fibro\n(28)", b_c[(b_c["cohort"] == "BM_60_TumorLike") & (b_c["fine_target"] == "Fibroblast")]),
        ("NK\n(34)", b_c[(b_c["cohort"] == "BM_60_TumorLike") & (b_c["fine_target"] == "NK")]),
        ("CD4 T\n(74)", b_c[(b_c["cohort"] == "BM_60_TumorLike") & (b_c["fine_target"] == "CD4_T")]),
        ("DC\n(37)", b_c[(b_c["cohort"] == "BM_60_TumorLike") & (b_c["fine_target"] == "DC")]),
        ("Macro*\n(36)", b_c[(b_c["cohort"] == "BM_60_TumorLike") & (b_c["fine_target"] == "Macrophage")]),
    ]
    wc = 0.24
    meth_c = [("part_Raw", "Raw score", C["grey"], "o"), ("part_Prob_F12", "Fine-12 Prob", C["teal"], "s"),
              ("part_FineGeneric6", "Fine generic (6g)", C["orange"], "D")]
    for gi, (_, gdf) in enumerate(grps_c):
        for mi, (col, lbl, clr, mk) in enumerate(meth_c):
            vals = gdf[col].dropna().to_numpy()
            pos = gi + (mi - 1) * wc
            q25, med, q75 = np.quantile(vals, [0.25, 0.5, 0.75])
            ax.vlines(pos, q25, q75, colors=clr, lw=1.2, zorder=3)
            ax.scatter(pos, med, s=17, marker=mk, color=clr, edgecolors=C["ink"], lw=0.4, zorder=5, label=lbl if gi == 0 else None)
    ax.axhline(0, color=C["ink"], lw=0.7)
    ax.axvline(1.5, color=C["grey_l"], ls="--", lw=0.8)
    ax.set_xticks(range(len(grps_c))); ax.set_xticklabels([g[0] for g in grps_c], fontsize=4.7)
    ax.set_ylim(-0.55, 0.95)
    ax.set_ylabel("Partial Spearman ρ (ctrl broad parent)")
    ax.legend(loc="upper left", ncol=3, fontsize=4.6, handlelength=0.85, columnspacing=0.5)

    # ---- Panel d: Cross-Donor Held-Out Bladder Intra-Lineage State Titration (Boxplots + IQRs!) ----
    ax = axmm(fig, 105, 16, 71, 50)
    phead(fig, 94, 80, "d", "Cross-donor bladder state titration (n = 157, fixed parent, 0% overlap)")

    dom_q = s10q[s10q["was_dom"] == True]
    cln_q = s10q[s10q["was_dom"] == False]
    grps_d = [("Dominated\n(57 C, 1 D)", dom_q), ("Clean Grade A/B\n(n = 99)", cln_q)]
    meths_d = [("ds_Raw", "Raw", C["grey"]), ("ds_Resid", "Residual", C["orange"]),
               ("ds_Prob2", "EchoAudit-Prob", C["teal"]), ("ds_GenericParent", "Generic parent", C["verm"])]
    wd = 0.18
    for gi, (_, gdf) in enumerate(grps_d):
        for mi, (col, lbl, clr) in enumerate(meths_d):
            vals = gdf[col].dropna().to_numpy()
            pos = gi + (mi - 1.5) * wd
            bp = ax.boxplot([vals], positions=[pos], widths=0.145, patch_artist=True, showfliers=False,
                            medianprops=dict(color=C["ink"], lw=1.05),
                            whiskerprops=dict(color=C["mid"], lw=0.6), capprops=dict(color=C["mid"], lw=0.6))
            bp["boxes"][0].set_facecolor(clr); bp["boxes"][0].set_alpha(0.8); bp["boxes"][0].set_edgecolor(C["ink"]); bp["boxes"][0].set_linewidth(0.55)
            med = float(np.median(vals))
            if (gi == 0 and col in ("ds_Raw", "ds_Prob2")) or (gi == 1 and col in ("ds_Raw", "ds_Resid", "ds_Prob2")):
                ax.text(pos, 1.04, f"{med:.2f}", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=clr if clr != C["grey"] else C["ink"])
    ax.axhline(0, color=C["ink"], ls=":", lw=0.7)
    ax.set_xticks([0, 1]); ax.set_xticklabels([g[0] for g in grps_d], fontsize=5.5)
    ax.set_ylim(-1.04, 1.38)
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_ylabel("Cross-donor held-out state ρ\n(fixed parent abundance)")
    leg_d = [Patch(fc=c, ec=C["ink"], lw=0.5, label=l) for _, l, c in meths_d]
    ax.legend(handles=leg_d, loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=4, fontsize=4.3, handlelength=0.8, columnspacing=0.55)
    ax.text(0.50, 0.96, r"DOM Prob vs Raw $P = 0.030$ · vs Generic $P = 2.1 \times 10^{-4}$",
            transform=ax.transAxes, ha="center", va="top", fontsize=4.5, color=C["mid"])

    save_fig(fig, "Fig4_Task2_vs_Task3_IndependentCohorts_and_Bladder")


# =============================================================================
# MAIN FIGURE 5: CLINICAL PROTEOMICS (CPTAC), INTACT SPATIAL BIN CELL-PROPORTION (M11),
#                AND NORMAL HUMAN CORTEX GENERALIZATION (DLPFC VIOLIN + RNASCOPE/IF)
# =============================================================================
def build_fig5():
    s9i = pd.read_table(T / "Supplementary_Table_S9i_CPTAC_7Cohorts_770Tumors_Proteomics_Audit.tsv")
    s15l = pd.read_table(T / "Supplementary_Table_S15l_Xenium5K_BinScore_vs_TrueCellProp_GeneThresh.tsv")
    s7j = pd.read_table(T / "Supplementary_Table_S7j_Xenium5K_NonCircular_Resolution_Coarsening.tsv")
    s13a = pd.read_table(T / "Supplementary_Table_S13a_Brain_DLPFC_215Sigs_Shapley_Grades_and_Provenance.tsv")
    s13b = pd.read_table(T / "Supplementary_Table_S13b_Brain_DLPFC_RealBulk_snRNA_and_RNAScope_DonorCV.tsv")
    nuc_df = (
        s13b[s13b["assay_group"] == "Nuclear_RealBulk"]
        .groupby("sig_id", as_index=False)[["RNAScope_Raw", "RNAScope_Prob2", "RNAScope_Generic", "E_w_Prob2"]]
        .mean()
        .merge(s13a[["sig_id", "Brain_Grade"]], on="sig_id", how="left")
    )

    fig = new_fig(166)

    # ---- Panel a: CPTAC Mass-Spec Proteomics (n = 770 tumors, 0% overlap, Boxplots across Grades A-D + All Carc/GBM) ----
    ax = axmm(fig, 14, 95, 72, 50)
    phead(fig, 2, 160, "a", "CPTAC proteomics (n = 770, 0% overlap): grades stratify & generic leads")

    carc = s9i[~s9i["is_cns"]].groupby("sig_id").agg(grade=("grade", "first"), Raw=("protPar_Raw", "median"), Prob=("protPar_Prob2", "median"))
    gbm = s9i[s9i["is_cns"]].groupby("sig_id").agg(grade=("grade", "first"), Raw=("protPar_Raw", "median"), Prob=("protPar_Prob2", "median"))
    grps_a = [
        ("Grade A\n(Carc)", carc[carc["grade"] == "Grade_A"]),
        ("Grade B\n(Carc)", carc[carc["grade"] == "Grade_B"]),
        ("Grade C\n(Carc)", carc[carc["grade"].str.startswith("Grade_C")]),
        ("Grade D\n(Carc)", carc[carc["grade"] == "Grade_D"]),
        ("All 440\n(6 Carc)", carc),
        ("All 428\n(GBM)", gbm),
    ]
    wa = 0.30
    for i, (_, gdf) in enumerate(grps_a):
        for j, (col, clr) in enumerate([("Raw", C["grey"]), ("Prob", C["teal"])]):
            vals = gdf[col].dropna().to_numpy()
            pos = i + (j - 0.5) * wa
            bp = ax.boxplot([vals], positions=[pos], widths=0.23, patch_artist=True, showfliers=False,
                            medianprops=dict(color=C["ink"], lw=1.0),
                            whiskerprops=dict(color=C["mid"], lw=0.55), capprops=dict(color=C["mid"], lw=0.55))
            bp["boxes"][0].set_facecolor(clr); bp["boxes"][0].set_alpha(0.8); bp["boxes"][0].set_edgecolor(C["ink"]); bp["boxes"][0].set_linewidth(0.5)
    ax.axhline(0.706, color=C["verm"], ls="--", lw=1.0, label="Generic markers (0.71 / 0.70)")
    ax.axvline(3.5, color=C["grey_l"], ls="--", lw=0.75)
    ax.axhline(0, color=C["ink"], ls=":", lw=0.6)
    ax.set_xticks(range(len(grps_a))); ax.set_xticklabels([g[0] for g in grps_a], fontsize=4.9)
    ax.set_ylim(-0.34, 0.98)
    ax.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel("RNA-to-parent-protein Spearman ρ")
    leg_a = [Patch(fc=C["grey"], ec=C["ink"], lw=0.5, label="Raw score"),
             Patch(fc=C["teal"], ec=C["ink"], lw=0.5, label="EchoAudit-Prob"),
             Line2D([0], [0], color=C["verm"], ls="--", lw=1.0, label="Generic markers (0.71)")]
    ax.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=3, fontsize=4.55, handlelength=0.9, columnspacing=0.65)

    # ---- Panel b: NEW M11 Xenium 5K Same-Slide Spatial Coarsening + Direct Bin-Level True Cell-Proportion Tracking ----
    phead(fig, 94, 160, "b", "Xenium 5K (4 organs, 0% overlap): coarsening & bin prop.")
    ax_bl = axmm(fig, 104, 96, 31, 56)
    ax_br = axmm(fig, 148, 96, 30, 56)

    # Left: Single-label bin attribution share (SingleCell -> 56 um; all five grade curves)
    orig = s7j[s7j["config"] == "Orig103_3x_ZeroOverlap"]
    scales = ["SingleCell", "16um", "32um", "56um"]
    xs = np.arange(len(scales))
    grade_specs = [
        ("Grade_A", "Grade A", C["teal"], "o", -0.12),
        ("Grade_B", "Grade B", C["sky"], "s", -0.06),
        ("Grade_C_Cross", "Grade C (cross)", C["orange"], "^", 0.00),
        ("Grade_C_Canc", "Grade C (canc)", C["verm"], "v", 0.06),
        ("Grade_D", "Grade D", C["wine"], "D", 0.12),
    ]
    for g_key, lbl, col, mk, _ in grade_specs:
        sg = orig[orig["grade"] == g_key].set_index("scale").reindex(scales)
        ax_bl.plot(xs, sg["Cond_pct"], f"{mk}-", color=col, lw=1.1, ms=3.2, label=lbl)
    ax_bl.set_xticks(xs); ax_bl.set_xticklabels(["SC", "16", "32", "56"], fontsize=4.9)
    ax_bl.set_ylim(0, 62); ax_bl.set_xlabel("Bin scale (µm)", fontsize=5.1)
    ax_bl.set_ylabel("Single-label parent share (%)", fontsize=5.1)
    ax_bl.legend(loc="upper right", fontsize=3.95, handlelength=0.85, labelspacing=0.25, borderpad=0.2)

    # Right: Direct bin-level score vs TRUE parent cell proportion (Compact56_2x, >=5 retained genes, all n=394)
    sub_b = s15l[(s15l["Config"] == "Compact56_2x_ZeroOverlap") & (s15l["Min_Retained_Genes"] == 5)]
    sc_nums = [16, 32, 56]
    xb = np.arange(len(sc_nums), dtype=float)
    for g_key, lbl, col, mk, dx in grade_specs:
        sg = sub_b[sub_b["Grade"] == g_key].set_index("Scale_um").reindex(sc_nums)
        ax_br.errorbar(xb + dx, sg["Median_BinProp_Rho"],
                       yerr=[sg["Median_BinProp_Rho"] - sg["IQR_25"], sg["IQR_75"] - sg["Median_BinProp_Rho"]],
                       fmt=f"{mk}-", color=col, lw=1.05, ms=3.2, capsize=1.5, alpha=0.9)
    ax_br.axhline(0, color=C["ink"], ls=":", lw=0.65)
    ax_br.set_xlim(-0.35, 2.35)
    ax_br.set_xticks(xb); ax_br.set_xticklabels(["16\n(2c)", "32\n(5c)", "56\n(13c)"], fontsize=4.7)
    ax_br.set_ylim(-0.22, 0.56)
    ax_br.set_xlabel("Bin scale µm (med. cells)", fontsize=5.0)
    ax_br.set_ylabel("Score vs true bin cell prop. ρ\n(≥ 5 retained genes)", fontsize=5.0)

    # ---- Panel c: normal human cortex, parent enrichment R against each compartment's (1 - f)/f threshold ----
    ax = axmm(fig, 13, 16, 46, 49)
    phead(fig, 2, 80, "c", "Cortex (n = 215): (1 − f)/f rule")

    comp_ord = ["Micro", "OPC", "EndoMural", "Astro", "Oligo", "Inhib", "Excit"]
    comp_lbl = {"EndoMural": "Endo"}
    rng = np.random.default_rng(19)
    for ci, comp in enumerate(comp_ord):
        sub = s13a[s13a["named_parent"] == comp]
        f_med = float(sub["med_parent_f"].median())
        r_thr = (1.0 - f_med) / f_med
        ax.hlines(r_thr, ci - 0.36, ci + 0.36, colors=C["ink"], linestyles="--", lw=1.1, zorder=5)
        for gk, col in [("Grade_A", C["teal"]), ("Grade_B", C["sky"]), ("Grade_C", C["verm"])]:
            sg = sub[sub["Brain_Grade"] == gk]
            if len(sg):
                jit = rng.uniform(-0.18, 0.18, size=len(sg))
                ax.scatter(ci + jit, np.clip(sg["med_parent_R"], 0.18, 450), s=10, c=col,
                           edgecolors="white", lw=0.25, alpha=0.88, zorder=4)
    ax.set_yscale("log")
    ax.set_xticks(range(len(comp_ord)))
    ax.set_xticklabels([f"{comp_lbl.get(c, c)}\n({s13a[s13a['named_parent']==c]['med_parent_f'].median()*100:.1f}%)" for c in comp_ord], fontsize=4.5)
    ax.set_ylim(0.16, 520)
    ax.set_xlabel("Compartment (median transcript fraction f)")
    ax.set_ylabel("Median parent enrichment, R")
    n_g = s13a["Brain_Grade"].value_counts()
    leg_c = [Line2D([0], [0], marker="o", color="none", mfc=C["teal"], mec="white", ms=4.2, label=f"Grade A ({int(n_g.get('Grade_A', 0))})"),
             Line2D([0], [0], marker="o", color="none", mfc=C["sky"], mec="white", ms=4.2, label=f"Grade B ({int(n_g.get('Grade_B', 0))})"),
             Line2D([0], [0], marker="o", color="none", mfc=C["verm"], mec="white", ms=4.2, label=f"Grade C ({int(n_g.get('Grade_C', 0))})"),
             Line2D([0], [0], color=C["ink"], ls="--", lw=1.1, label="(1 − f)/f")]
    ax.legend(handles=leg_c, loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=4, fontsize=4.4, handlelength=0.9, columnspacing=0.6, handletextpad=0.3)

    # ---- Panel d: expected fidelity of each signature against its real-bulk-versus-microscopy concordance ----
    ax = axmm(fig, 75, 16, 44, 49)
    phead(fig, 63, 80, "d", "Predicted fidelity tracks microscopy")
    for gk, col in [("Grade_C", C["verm"]), ("Grade_B", C["sky"]), ("Grade_A", C["teal"])]:
        sg = nuc_df[nuc_df["Brain_Grade"] == gk]
        ax.scatter(sg["E_w_Prob2"], sg["RNAScope_Raw"], s=9, c=col, edgecolors="white", lw=0.25, alpha=0.85, zorder=3)
    ok = nuc_df[["E_w_Prob2", "RNAScope_Raw"]].dropna()
    rho_ew = float(ok["E_w_Prob2"].corr(ok["RNAScope_Raw"], method="spearman"))
    ax.axhline(0, color=C["ink"], ls=":", lw=0.65)
    ax.text(0.03, 0.97, f"Spearman ρ = {rho_ew:+.2f} (n = {len(ok)})", transform=ax.transAxes, ha="left", va="top", fontsize=4.9, color=C["ink"])
    ax.set_xlim(-0.03, 0.86); ax.set_ylim(-0.78, 0.98)
    ax.set_yticks([-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Expected fidelity of the signature, E[w]")
    ax.set_ylabel("Nuclear bulk vs RNAScope/IF ρ (raw score)")

    # ---- Panel e: nuclear bulk versus RNAScope/IF by grade, raw and after leave-one-donor-out weighting ----
    ax = axmm(fig, 136, 16, 41, 49)
    phead(fig, 124, 80, "e", "Bulk vs RNAScope/IF (9 donors)")

    grps_d = [
        ("Grade A\nRaw", nuc_df[nuc_df["Brain_Grade"] == "Grade_A"]["RNAScope_Raw"].dropna().to_numpy(), C["teal"]),
        ("Grade C\nRaw", nuc_df[nuc_df["Brain_Grade"] == "Grade_C"]["RNAScope_Raw"].dropna().to_numpy(), C["verm"]),
        ("All\nRaw", nuc_df["RNAScope_Raw"].dropna().to_numpy(), C["grey"]),
        ("All\nProb", nuc_df["RNAScope_Prob2"].dropna().to_numpy(), C["blue"]),
        ("Grade C\nProb", nuc_df[nuc_df["Brain_Grade"] == "Grade_C"]["RNAScope_Prob2"].dropna().to_numpy(), C["sky"]),
    ]
    pos_d = np.arange(len(grps_d))
    styled_boxplot(ax, [g[1] for g in grps_d], pos_d, [g[2] for g in grps_d], widths=0.54, pt_size=3.2, pt_alpha=0.4)
    ax.axhline(0, color=C["ink"], ls=":", lw=0.75)
    gen_med = float(nuc_df["RNAScope_Generic"].median())
    ax.axhline(gen_med, color=C["orange"], ls="--", lw=1.0)
    for i, (_, arr, _) in enumerate(grps_d):
        med = float(np.median(arr))
        ax.text(i, 0.71, f"{med:+.2f}", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=C["ink"])
    ax.set_xticks(pos_d); ax.set_xticklabels([f"{g[0]}\n({len(g[1])})" for g in grps_d], fontsize=4.5)
    ax.set_ylim(-0.78, 1.12)
    ax.set_yticks([-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel("Nuclear bulk vs RNAScope/IF Spearman ρ")
    all_r, all_p = float(np.median(grps_d[2][1])), float(np.median(grps_d[3][1]))
    gc_r, gc_p = float(np.median(grps_d[1][1])), float(np.median(grps_d[4][1]))
    ax.text(0.03, 0.985, f"All 215: {all_r:+.2f} → {all_p:+.2f} (donor P = 0.048)\nGrade C: {gc_r:+.2f} → {gc_p:+.2f} (donor P = 0.046)\nDashed line: generic markers ({gen_med:+.2f})",
            transform=ax.transAxes, ha="left", va="top", fontsize=4.3, color=C["mid"], linespacing=1.2)

    save_fig(fig, "Fig5_Proteomics_SpatialBinProp_and_Cortex")


def main():
    print("=== Generating Main Figures 1-5 into", OUT, "===")
    build_fig1()
    # Use an isolated process so Matplotlib settings for the other figures are unchanged.
    import subprocess
    subprocess.run([sys.executable, str(Path(__file__).with_name('generate_nm_v33_panels.py'))], check=True)
    build_fig3()
    build_fig5()
    print(f"[DONE] {len(list(OUT.glob('Fig*.png')))} main-figure PNGs in {OUT}")


if __name__ == "__main__":
    main()
