"""Draw Figure 3 (Strategy x 9-Endpoint Matrix, DREAM trade-off, CE1-CE10 ecotypes, TCGA survival)
and Figure 4 (4-panel source attribution and library design) directly from distributed tables."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

from plot_details import finish, queue

ROOT = Path(os.environ.get("ECHOAUDIT_ROOT") or Path(__file__).resolve().parents[2])
NM_DIR = (
    (ROOT / "manuscript_NM")
    if (ROOT / "manuscript_NM").exists()
    else (ROOT / "manuscript")
    if (ROOT / "manuscript").exists()
    else ROOT
)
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
    "teal": "#009E73",
    "teal_l": "#8BD3BE",
    "teal_bg": "#ECF7F3",
    "sky": "#56B4E9",
    "blue": "#0072B2",
    "orange": "#E69F00",
    "verm": "#D55E00",
    "verm_l": "#F1B38A",
    "purple": "#CC79A7",
    "wine": "#882255",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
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
        "axes.spines.top": True,
        "axes.spines.right": True,
        "legend.frameon": False,
        "mathtext.default": "regular",
    }
)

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
NEG_LIBS = {
    "Bagaev_29_Fges",
    "Danaher_2017_14",
    "Rooney_2015",
    "Kotlov_LymphomaMap_27",
    "Salcher_TableS5_Controls",
    "Kieffer_CD2020_CAF7",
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


def save_fig(fig, stem: str, preserve_white_text: bool = False):
    from matplotlib.text import Text

    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["svg.hashsalt"] = "EchoAudit"
    white_items = []
    for tx in fig.findobj(Text):
        if preserve_white_text and tx.get_color() in ("white", "#FFFFFF", "#ffffff"):
            white_items.append(tx)
        tx.set_alpha(1)
        tx.set_fontfamily("Arial")
        if tx.get_fontsize() < 5.05:
            tx.set_fontsize(5.05)
    finish(fig)
    # Restore intentional white text on dark heatmap/banner tiles after plot_details.finish
    for tx in white_items:
        tx.set_color("white")
    fig.canvas.draw()

    for ext in ("svg", "png", "pdf"):
        fig.savefig(
            OUT / (stem + "." + ext),
            format=ext,
            dpi=600,
            facecolor="white",
            metadata={"Date": None} if ext == "svg" else None,
        )
    plt.close(fig)


def styled_boxplot(ax, data_list, positions, colors, widths=0.52, pt_size=4.5):
    bp = ax.boxplot(
        data_list,
        positions=positions,
        widths=widths,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color=C["ink"], lw=1.15),
        whiskerprops=dict(color=C["mid"], lw=0.7),
        capprops=dict(color=C["mid"], lw=0.7),
    )
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.44)
        patch.set_edgecolor(C["ink"])
        patch.set_linewidth(0.6)
    for pos, values, color in zip(positions, data_list, colors):
        queue(ax, pos, values, color, widths * 0.9, pt_size**0.5)
    return bp


def compute_strategy_matrix():
    """Compute exact 11-row (6 canonical published scoring methods + 5 reference comparators)
    x 8-column multi-task matrix directly from locked S14, S9i, S16i, and S18 tables."""
    s18a = pd.read_table(T / "Supplementary_Table_S18a_DREAM_MultiMethod_Summary.tsv").set_index("method")
    s18d = pd.read_table(T / "Supplementary_Table_S18d_CPTAC6_10Method_Grade_Stratification.tsv")
    s18d_all = s18d[s18d["parent"] == "all"].set_index("method")
    s18e = pd.read_table(T / "Supplementary_Table_S18e_IFN_MultiMethod_Overlap_and_StudyHeterogeneity.tsv")
    s18e_ext = s18e[s18e["dataset"] == "IFNb_Ext13"].set_index("method")

    s6 = pd.read_table(T / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv").set_index("sig_id")
    s9i = pd.read_table(T / "Supplementary_Table_S9i_CPTAC_7Cohorts_770Tumors_Proteomics_Audit.tsv")
    s9i_c = s9i[~s9i["is_cns"].astype(bool)].groupby("sig_id")[["protPar_Raw", "protPar_Prob2"]].median()
    ab_mask = s6.loc[s9i_c.index, "EchoAudit_Grade"].str.startswith(("GRADE_A", "GRADE_B"))
    cd_mask = s6.loc[s9i_c.index, "EchoAudit_Grade"].str.startswith(("GRADE_C", "GRADE_D"))

    s14c = pd.read_table(T / "Supplementary_Table_S14c_DREAM_GSE199324_Task2_ParentAbundance_390Sigs.tsv")
    s14c_all = s14c[s14c["cohort"] == "ALL_96"].set_index("sig_id")
    s14d = pd.read_table(T / "Supplementary_Table_S14d_DREAM_GSE199324_Task3A_IntraCD4_31Sigs.tsv")
    s14d_treg = s14d[(s14d["cohort"] == "ALL_96") & (s14d["target"] == "Treg")]
    s14e = pd.read_table(T / "Supplementary_Table_S14e_DREAM_GSE199324_Task3B_FineSublineages_277Sigs.tsv")
    s14e_all = s14e[(s14e["cohort"] == "ALL_96") & (s14e["part_FineGeneric6"].notna())].set_index("sig_id")
    s16i = pd.read_table(T / "Supplementary_Table_S16i_factorial_overall.tsv")
    s16_ext = s16i[s16i["study"] == "External"].set_index("method")

    rows = [
        "Mean log-expr.",
        "Gene z-score",
        "singscore",
        "ssGSEA",
        "GSVA",
        "PLAGE (PC1)",
        "Source-weighted z",
        "Fine-12 weighted z",
        "Parent markers (10g)*",
        "Sublineage markers (6g)*",
        "Response panel (margin10)*",
    ]
    # (key, label, chance, group, invert_scale, fmt_mode)
    cols = [
        ("dream_ab", "DREAM\nparent ρ\n(n=274)", 0.0, "abund", False, "f2"),
        ("cptac_ab", "CPTAC6\nGrade A/B\n(ρ, 156)", 0.0, "abund", False, "f2"),
        ("cptac_cd", "CPTAC6\nGrade C/D\n(ρ, 284)", 0.0, "abund", False, "f2"),
        ("dream_sub", "DREAM\nsublin. share\n(part. ρ, 274)", 0.0, "state", False, "f2"),
        ("dream_treg", "DREAM\nTreg / CD4\n(part. ρ, 14)", 0.0, "state", False, "f2"),
        ("ifn_top1", "IFN-β\nsource #1\n(13 donors)", 1.0 / 3.0, "resp", False, "f2"),
        ("ifn_auc", "IFN-β\ntreated vs ctrl\n(AUC, 13)", 0.5, "resp", False, "f2"),
        ("ifn_mono", "IFN-β T-sig.\nmono #1\n(of 39, ↓)", 0.0, "resp", True, "cnt39"),
    ]
    mat = np.full((len(rows), len(cols)), np.nan, dtype=float)

    core_keys = ["mean_expr", "zscore", "singscore", "ssgsea", "gsva", "plage"]
    for i, m in enumerate(core_keys):
        ifn_m = "zscore_kang" if m == "zscore" else m
        mat[i, 0] = float(s18a.loc[m, "abund274_all96"])
        mat[i, 1] = float(s18d_all.loc[m, "median_AB"])
        mat[i, 2] = float(s18d_all.loc[m, "median_CD"])
        mat[i, 3] = float(s18a.loc[m, "sub274_all96"])
        mat[i, 4] = float(s18a.loc[m, "treg14_all96"])
        mat[i, 5] = float(s18e_ext.loc[ifn_m, "top1_equal_lineage"])
        mat[i, 6] = float(s18e_ext.loc[ifn_m, "auroc_equal_lineage"])
        mat[i, 7] = float(s18e_ext.loc[ifn_m, "T_mono1_count"])

    # Row 6: Source-weighted z (official LOCO CPTAC from S9i!)
    mat[6, 0] = float(s18a.loc["source_weighted_z", "abund274_all96"])
    mat[6, 1] = float(s9i_c.loc[ab_mask, "protPar_Prob2"].median())
    mat[6, 2] = float(s9i_c.loc[cd_mask, "protPar_Prob2"].median())
    mat[6, 3] = float(s18a.loc["source_weighted_z", "sub274_all96"])
    mat[6, 4] = float(s18a.loc["source_weighted_z", "treg14_all96"])
    mat[6, 5] = float(s18e_ext.loc["source_weighted_z", "top1_equal_lineage"])
    mat[6, 6] = float(s18e_ext.loc["source_weighted_z", "auroc_equal_lineage"])
    mat[6, 7] = float(s18e_ext.loc["source_weighted_z", "T_mono1_count"])

    # Row 7: Fine-12 weighted z
    mat[7, 0] = float(s18a.loc["fine12_weighted_z", "abund274_all96"])
    mat[7, 3] = float(s18a.loc["fine12_weighted_z", "sub274_all96"])
    mat[7, 4] = float(s18a.loc["fine12_weighted_z", "treg14_all96"])

    # Row 8: Parent markers (10g)* — exact 274 DREAM denominator
    mat[8, 0] = float(s14c_all.loc[s14e_all.index, "rho_Generic"].median())
    mat[8, 3] = float(s14e_all["part_Generic"].median())
    mat[8, 4] = float(s14d_treg["part_Generic"].median())

    # Row 9: Sublineage markers (6g)*
    mat[9, 3] = float(s14e_all["part_FineGeneric6"].median())
    mat[9, 4] = float(s14d_treg["part_TregGeneric6"].median())

    # Row 10: Response panel (margin10)*
    mat[10, 5] = float(s16_ext.loc["margin10", "top1"])
    mat[10, 6] = float(s16_ext.loc["margin10", "auroc"])

    return rows, cols, mat


def build_fig3():
    """Build Figure 3: 6-Method + Comparator Synthesis Matrix, DREAM paired trade-off, CE1-CE10, TCGA survival."""
    rows, cols, mat = compute_strategy_matrix()
    s14i = pd.read_table(T / "Supplementary_Table_S14i_joint_directions.tsv")
    ce10 = pd.read_table(T / "Supplementary_Table_S15f_All10_Carcinoma_Ecotypes_CE1_to_CE10_Audit.tsv")
    ce10 = ce10[ce10["Ecotype"] != "Unassigned"].copy()
    s9a = pd.read_table(T / "Supplementary_Table_S9a_TCGA_Unified_CompleteCase_Cox_HR_95CI_527Sigs.tsv")

    fig = new_fig(196)

    # ---------------- Panel a: 6 Canonical Scoring Methods + Reference Comparators ----------------
    phead(fig, 2, 193, "a", "Six published scoring methods and reference comparators across three inference benchmarks")

    ax = axmm(fig, 47, 108, 129, 66)
    ax._frame = "none"
    n_r, n_c = mat.shape
    cmap_pos = LinearSegmentedColormap.from_list("pos", ["#F7FAFC", "#B8DFD4", "#3FA68A", "#007B63"])
    cmap_neg = LinearSegmentedColormap.from_list("neg", ["#FDECE5", "#F3B69C"])
    cmap_bad = LinearSegmentedColormap.from_list("bad", ["#F7FAFC", "#F9D6C3", "#E48D63", "#C04317"])

    ax.set_xlim(-0.5, n_c - 0.5)
    ax.set_ylim(n_r - 0.5, -0.5)

    for j in range(n_c):
        chance = cols[j][2]
        inv_bad = cols[j][4]
        fmt_mode = cols[j][5]
        col_vals = mat[:, j]
        finite_vals = col_vals[np.isfinite(col_vals)]
        col_best = float(np.min(finite_vals)) if inv_bad else float(np.max(finite_vals))
        denom = max((39.0 if inv_bad else col_best - chance), 1e-9)
        for i in range(n_r):
            v = mat[i, j]
            if not np.isfinite(v):
                ax.add_patch(Rectangle((j - 0.48, i - 0.45), 0.96, 0.90, fc="#F3F5F7", ec="white", lw=0.6))
                ax.text(j, i, "—", ha="center", va="center", fontsize=5.5, color=C["grey"])
                continue
            if inv_bad:
                frac_bad = min(1.0, max(0.0, v / 39.0))
                fc = cmap_bad(frac_bad)
                tcol = "white" if frac_bad >= 0.68 else C["ink"]
                is_best = abs(v - col_best) < 1e-6
            else:
                rel = (v - chance) / denom
                if rel < 0:
                    fc = cmap_neg(min(1.0, abs(rel)))
                    tcol = C["ink"]
                else:
                    fc = cmap_pos(min(1.0, max(0.0, rel)))
                    tcol = "white" if rel >= 0.72 else C["ink"]
                is_best = abs(v - col_best) < 1e-6
            ax.add_patch(
                Rectangle(
                    (j - 0.48, i - 0.45),
                    0.96,
                    0.90,
                    fc=fc,
                    ec=C["ink"] if is_best else "white",
                    lw=1.15 if is_best else 0.6,
                    zorder=3 if is_best else 2,
                )
            )
            lbl = f"{int(round(v))}/39" if fmt_mode == "cnt39" else f"{v:.2f}"
            ax.text(
                j,
                i,
                lbl,
                ha="center",
                va="center",
                fontsize=5.5,
                fontweight="bold" if is_best else "normal",
                color=tcol,
                zorder=4,
            )

    # Vertical separators between DREAM/CPTAC abundance (0-2), DREAM fixed-parent sublineage (3-4), IFN (5-7)
    for sep in (2.5, 4.5):
        ax.axvline(sep, color=C["ink"], lw=1.1, zorder=5)
    # Horizontal separators: 6 canonical published scoring methods (0-5) | source-weighted (6-7) | purpose-built markers (8-10)
    ax.axhline(5.5, color=C["ink"], lw=1.1, zorder=5)
    ax.axhline(7.5, color=C["mid"], lw=0.75, ls="--", zorder=5)

    ax.set_xticks(range(n_c))
    ax.set_xticklabels([c[1] for c in cols], fontsize=5.1)
    ax.set_yticks(range(n_r))
    ax.set_yticklabels(rows, fontsize=5.35)
    ax.tick_params(axis="x", pad=2.5)

    # Row-block bracket notes on far left
    fig.text(3.8 / W_MM, 155 / fig._h_mm, "Published\nscorers", fontsize=5.1, fontweight="bold", color=C["mid"], ha="left", va="center", rotation=90)
    fig.text(3.8 / W_MM, 122 / fig._h_mm, "Ref.\ncomp.", fontsize=5.1, fontweight="bold", color=C["mid"], ha="left", va="center", rotation=90)

    # Colored group headers directly above matrix
    ax_hdr = axmm(fig, 47, 175.8, 129, 9.2)
    ax_hdr.set_xlim(-0.5, n_c - 0.5)
    ax_hdr.set_ylim(0, 1)
    ax_hdr.axis("off")
    for x0, x1, col_bg, label in [
        (-0.48, 2.44, C["blue"], "Parent abundance & CPTAC grades (Task 2)"),
        (2.56, 4.44, C["teal"], "Fixed-parent sublineage\n(Task 3a, DREAM)"),
        (4.56, 7.48, C["wine"], "Fixed-parent IFN-β response (Task 3b, 13 donors)"),
    ]:
        ax_hdr.add_patch(Rectangle((x0, 0.06), x1 - x0, 0.88, fc=col_bg, ec="none", alpha=0.90))
        ax_hdr.text((x0 + x1) / 2.0, 0.50, label, ha="center", va="center", fontsize=5.15, fontweight="bold", color="white", linespacing=1.12)

    fig.text(
        47 / W_MM,
        94.0 / fig._h_mm,
        "Rows 1–6 evaluate identical published gene sets under six scoring methods (CPTAC6 rows 1–6 raw; row 7 LOCO weighted);\n*rows 9–11 are purpose-built marker panels. Col. 8 shades higher monocyte misattribution red (lower is better).",
        fontsize=5.0,
        color=C["mid"],
        ha="left",
        va="top",
    )

    # ---------------- Panel b: Paired Abundance vs Sublineage Trade-off ----------------
    phead(fig, 2, 83, "b", "Paired DREAM shifts (n = 274)")
    axb = axmm(fig, 20, 18, 43, 55)

    same = s14i[(s14i["margin"] == 0) & (s14i["panel_A"] == s14i["panel_B"])].copy()
    cats = [
        ("++", "Abund. ↑\nSublin. ↑"),
        ("+-", "Abund. ↑\nSublin. ↓"),
        ("-+", "Abund. ↓\nSublin. ↑"),
        ("--", "Abund. ↓\nSublin. ↓"),
    ]
    c6_vals = [int(same[(same["method"] == "C6") & (same["panel_A"] == k)]["n"].sum()) for k, _ in cats]
    f12_vals = [int(same[(same["method"] == "F12") & (same["panel_A"] == k)]["n"].sum()) for k, _ in cats]

    y = np.arange(len(cats))
    bh = 0.34
    axb.barh(y - bh / 2, c6_vals, bh, color=C["blue"], edgecolor=C["ink"], lw=0.45, alpha=0.88, label="Source-weighted")
    axb.barh(y + bh / 2, f12_vals, bh, color=C["teal"], edgecolor=C["ink"], lw=0.45, alpha=0.88, label="Fine-12 weighted")
    # Highlight the 57 trade-off bar subtly
    axb.axhspan(1 - 0.45, 1 + 0.45, color="#FDF2EC", zorder=0)
    for yi, (v1, v2) in enumerate(zip(c6_vals, f12_vals)):
        axb.text(v1 + 2.0, yi - bh / 2, str(v1), va="center", ha="left", fontsize=5.2, fontweight="bold" if yi == 1 else "normal")
        axb.text(v2 + 2.0, yi + bh / 2, str(v2), va="center", ha="left", fontsize=5.2, fontweight="bold" if yi == 1 else "normal")

    axb.set_yticks(y)
    axb.set_yticklabels([lbl for _, lbl in cats], fontsize=5.15)
    axb.invert_yaxis()
    axb.set_xlim(0, 124)
    axb.set_xticks([0, 30, 60, 90, 120])
    axb.set_xlabel("Signatures matching direction\nin both Panels A and B")
    axb.legend(loc="lower right", fontsize=5.05, handlelength=0.9)

    # ---------------- Panel c: All 10 Carcinoma Ecotypes (CE1-CE10) ----------------
    phead(fig, 68, 83, "c", "Ten carcinoma ecotypes (CE1–CE10)")
    axc = axmm(fig, 84, 18, 49, 55)

    ce_ord = ce10.sort_values("CPTAC_signed_ParProt_med", ascending=True).reset_index(drop=True)
    y0 = np.arange(len(ce_ord))
    h = 0.27
    axc.barh(y0 + h, ce_ord["CPTAC_signed_ParProt_med"], h, color=C["teal"], edgecolor="white", lw=0.25, label="CPTAC6 protein (n=671)")
    axc.barh(y0, ce_ord["TCGA_withinCancer_cisCN_med"], h, color=C["wine"], edgecolor="white", lw=0.25, label="TCGA cis-CN (n=9,234)")
    axc.barh(y0 - h, ce_ord["DepMap_cisCN_withinLin_med"], h, color=C["orange"], edgecolor="white", lw=0.25, label="DepMap cis-CN (n=1,597)")
    axc.axvline(0, color=C["ink"], lw=0.7)
    ce7_y = int(ce_ord.index[ce_ord["Ecotype"] == "CE7"][0])
    axc.axhspan(ce7_y - 0.45, ce7_y + 0.45, color="#F9EBF2", zorder=0)

    ylabs = [
        f"{r['Ecotype']} ({int(r['n_GradeD_non_epi'])}D/{int(r['n_non_epi'])})"
        if r["n_GradeD_non_epi"] > 0
        else f"{r['Ecotype']} ({int(r['n_GradeA_non_epi'])}A/{int(r['n_non_epi'])})"
        for _, r in ce_ord.iterrows()
    ]
    axc.set_yticks(y0)
    axc.set_yticklabels(ylabs, fontsize=5.1)
    for tl in axc.get_yticklabels():
        if tl.get_text().startswith("CE7"):
            tl.set_fontweight("bold")
    axc.set_xlim(-0.12, 0.72)
    axc.set_xticks([0.0, 0.2, 0.4, 0.6])
    axc.set_xlabel("Median Spearman ρ across\nnon-epithelial states")
    axc.legend(loc="center right", bbox_to_anchor=(0.99, 0.34), fontsize=4.9, handlelength=0.8, labelspacing=0.28)

    # ---------------- Panel d: TCGA Survival Confounding (8,086 tumors) ----------------
    phead(fig, 138, 83, "d", "TCGA survival (n = 8,086)")
    axd = axmm(fig, 148, 18, 28, 55)

    g = s9a[(s9a["EchoAudit_Grade"].str.startswith("GRADE_", na=False)) & (s9a["named_parent"] != "epithelial") & (s9a["M0_OS_P"] < 0.05)]
    ab = g[g["EchoAudit_Grade"].str.startswith(("GRADE_A", "GRADE_B"))]
    cd = g[g["EchoAudit_Grade"].str.startswith(("GRADE_C", "GRADE_D"))]
    k_ab, n_ab = int(ab["M0_nominal_loss_or_flip"].sum()), len(ab)
    k_cd, n_cd = int(cd["M0_nominal_loss_or_flip"].sum()), len(cd)

    bars_d = [
        (0, f"Grade A/B\n({k_ab}/{n_ab})", k_ab, n_ab, C["teal"]),
        (1, f"Grade C/D\n({k_cd}/{n_cd})", k_cd, n_cd, C["verm"]),
    ]
    for xp, _, k, n, col in bars_d:
        p, lo, hi = wilson(k, n)
        axd.bar(xp, p, 0.58, color=col, edgecolor=C["ink"], lw=0.55, alpha=0.88)
        axd.errorbar(xp, p, yerr=[[p - lo], [hi - p]], fmt="none", ecolor=C["ink"], lw=0.8, capsize=2.2, zorder=4)
        axd.text(xp, hi + 2.2, f"{p:.1f}%", ha="center", va="bottom", fontsize=5.5, fontweight="bold")
    axd.set_xticks([0, 1])
    axd.set_xticklabels([b[1] for b in bars_d], fontsize=5.2)
    axd.set_xlim(-0.55, 1.55)
    axd.set_ylim(0, 62)
    axd.set_yticks([0, 20, 40, 60])
    axd.set_ylabel("Nominal OS hits lost or\nreversed after adjustment (%)")

    save_fig(fig, "Fig3_Strategy_Matrix_Tradeoffs_and_CE7", preserve_white_text=True)


def build_fig4():
    """Build Figure 4: Clean 4-panel pre-projection source attribution and library design (old Fig. 1b-e)."""
    s6 = pd.read_table(T / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv")
    st = s6[s6["strict_cell_type"].astype(bool)].copy()
    m1 = pd.read_table(T / "Supplementary_Table_S15a_CrossSample_Variance_Decomposition_46t_100t.tsv")
    m1_100 = m1[m1["cohort"] == "PanCancer_100t_7Cancers"].copy()
    s12f = pd.read_table(T / "Supplementary_Table_S12f_HeldOut_CPTAC7_Proteomics_ZeroShot.tsv")
    s12b = pd.read_table(T / "Supplementary_Table_S12b_HeldOut_140Sigs_Frozen_GradeCard.tsv")

    fail_grades = [
        "GRADE_C_CROSS_LINEAGE_DOMINATED",
        "GRADE_C_CANCER_AUTONOMOUS_LEAK",
        "GRADE_D_SCNA_DOSAGE_ARTIFACT",
    ]
    st["fail"] = st["EchoAudit_Grade"].isin(fail_grades)
    st["is_neg"] = st["library"].isin(NEG_LIBS)
    st["is_sc"] = st["library_group"].astype(str).str.startswith("Group3") | (
        st["library"] == "Swarbrick_scSubtype_4"
    )

    fig = new_fig(166)

    # Panel a: grades by library (left tall column)
    ax = axmm(fig, 44, 18, 54, 136)
    phead(fig, 2, 162, "a", "Pre-projection grades by library (22 libraries, n = 460)")

    ctab = pd.crosstab(st["library"], st["EchoAudit_Grade"])
    for g, _, _ in GRADES_ORDER:
        if g not in ctab.columns:
            ctab[g] = 0
    ctab = ctab[[g for g, _, _ in GRADES_ORDER]]
    ctab["n"] = ctab.sum(axis=1)
    ctab["fail_pct"] = 100.0 * ctab[fail_grades].sum(axis=1) / ctab["n"]
    ctab["is_neg"] = ctab.index.isin(NEG_LIBS)
    var_by_lib = m1_100.groupby("library")["withinCancer_Var_fail"].mean() * 100.0
    ctab["var_fail"] = ctab.index.map(var_by_lib)
    ctab = ctab.sort_values(["is_neg", "fail_pct", "n"], ascending=[True, False, False])

    y_pos = np.arange(len(ctab))
    left = np.zeros(len(ctab))
    for g, lbl, col in GRADES_ORDER:
        vals = 100.0 * ctab[g].to_numpy() / ctab["n"].to_numpy()
        ax.barh(y_pos, vals, 0.74, left=left, color=col, edgecolor="white", lw=0.3, label=lbl)
        left += vals

    ax.scatter(
        ctab["var_fail"].to_numpy(),
        y_pos,
        s=14,
        marker="D",
        fc="white",
        ec=C["ink"],
        lw=0.7,
        zorder=5,
        clip_on=False,
    )
    for yi, lib in enumerate(ctab.index):
        ax.text(104.5, yi, f"{ctab.loc[lib, 'fail_pct']:.0f}%", va="center", ha="left", fontsize=5.1, color=C["ink"])

    n_unscreened = int((~ctab["is_neg"]).sum())
    ax.axhline(n_unscreened - 0.5, color=C["ink"], ls="--", lw=0.75)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{LIB_RENAME.get(l, l)} ({int(ctab.loc[l, 'n'])})" for l in ctab.index], fontsize=5.1)
    ax.invert_yaxis()
    ax.set_xlim(-3, 103)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Share of signatures (%)")
    ax.text(104.5, -0.95, "Fail", fontsize=5.1, fontweight="bold", ha="left", va="bottom")

    leg_h = [Patch(fc=col, ec="white", lw=0.3, label=lbl) for _, lbl, col in GRADES_ORDER] + [
        Line2D([0], [0], marker="D", ls="none", ms=3.8, mfc="white", mec=C["ink"], label="Variance fail (100t)")
    ]
    ax.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.45, -0.065), ncol=3, fontsize=5.0, handlelength=0.9, columnspacing=0.6)

    # Panel b: Source assignment by discovery platform and screening design (top right)
    axb = axmm(fig, 121, 118, 55, 36)
    phead(fig, 107, 162, "b", "Source assignment by panel design")
    grp = [
        (0.0, "Bulk-\ndesigned", st[~st["is_sc"]], C["grey"]),
        (1.0, "Single-cell\natlases", st[st["is_sc"]], C["grey"]),
        (2.4, "Screened\nlibraries*", st[st["is_neg"]], C["teal"]),
        (3.4, "Other 16\nlibraries", st[~st["is_neg"]], C["verm"]),
    ]
    for xp, _, sub, col in grp:
        k, n = int(sub["fail"].sum()), len(sub)
        p, lo, hi = wilson(k, n)
        axb.bar(xp, p, 0.70, color=col, edgecolor=C["ink"], lw=0.5, alpha=0.85)
        axb.errorbar(xp, p, yerr=[[p - lo], [hi - p]], fmt="none", ecolor=C["ink"], lw=0.75, capsize=1.8, zorder=4)
        axb.text(xp, hi + 2.5, f"{p:.0f}%" if p >= 10 else f"{p:.1f}%", ha="center", va="bottom", fontsize=5.2, fontweight="bold")
    axb.axvline(1.70, color=C["grey_l"], ls="--", lw=0.8)
    axb.set_xticks([g[0] for g in grp])
    axb.set_xticklabels([f"{g[1]}\n{int(g[2]['fail'].sum())}/{len(g[2])}" for g in grp], fontsize=5.0)
    axb.set_xlim(-0.58, 4.0)
    axb.set_ylim(0, 102)
    axb.set_yticks([0, 25, 50, 75, 100])
    axb.set_ylabel("Non-parent-led\nsignatures (%)")

    # Panel c: Explained within-cancer variation across 100 tumors (middle right)
    axc = axmm(fig, 121, 68, 55, 34)
    phead(fig, 107, 109, "c", "Explained variation across 100 tumors")
    data_c, lbl_c, col_c = [], [], []
    short_g = ["Grade A", "Grade B", "Grade C\ncross", "Grade C\ncanc", "Grade D"]
    for (g, _, col), sgl in zip(GRADES_ORDER, short_g):
        arr = (100.0 * m1_100.loc[m1_100["EchoAudit_Grade"] == g, "withinCancer_VarShare_nonpar"]).dropna().to_numpy()
        data_c.append(arr)
        lbl_c.append(f"{sgl}\n(n={len(arr)})")
        col_c.append(col)
    pos_c = np.arange(len(data_c))
    styled_boxplot(axc, data_c, pos_c, col_c, widths=0.55, pt_size=4.0)
    axc.axhline(50, color=C["mid"], ls="--", lw=0.7)
    for i, arr in enumerate(data_c):
        axc.text(i, 103.5, f"{np.median(arr):.0f}%", ha="center", va="bottom", fontsize=5.15, fontweight="bold")
    axc.set_xticks(pos_c)
    axc.set_xticklabels(lbl_c, fontsize=4.95)
    axc.set_ylim(-2, 114)
    axc.set_yticks([0, 25, 50, 75, 100])
    axc.set_ylabel("Non-parent share of\nexplained var. (%)")

    # Panel d: External 2020-2026 signatures in CPTAC6 proteomics (bottom right)
    axd = axmm(fig, 121, 18, 55, 34)
    ho_c = (
        s12f[~s12f["is_cns"]]
        .groupby("sig_id")
        .agg(grade=("grade", "first"), val=("protPar_Raw", "median"))
    )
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
    phead(fig, 107, 59, "d", f"External 2020–2026 sets in CPTAC (n = {n_eval})")
    pos_d = np.arange(len(data_d))
    styled_boxplot(axd, data_d, pos_d, col_d, widths=0.52, pt_size=6.0)
    axd.axhline(0, color=C["grey"], ls=":", lw=0.7)
    for i, arr in enumerate(data_d):
        if len(arr):
            axd.text(i, float(np.max(arr)) + 0.04, f"{np.median(arr):.2f}", ha="center", va="bottom", fontsize=5.15, fontweight="bold")
    axd.set_xticks(pos_d)
    axd.set_xticklabels(lbl_d, fontsize=5.1)
    axd.set_ylim(-0.22, 1.04)
    axd.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axd.set_ylabel("CPTAC6 parent protein\nSpearman ρ (0% overlap)")

    save_fig(fig, "Fig4_Source_Attribution_and_Library_Design")


if __name__ == "__main__":
    build_fig3()
    build_fig4()
    print(f"Rendered Fig3 and Fig4 -> {OUT}")
