"""Nature Methods Analysis (v1.0) — Main Figures 4, 5, and 6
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

C = dict(
    teal="#009E73", teal_l="#93D5BF", teal_bg="#E7F5EF",
    sky="#56B4E9", blue="#0072B2", blue_l="#9CCAE6",
    orange="#E69F00", verm="#D55E00", verm_l="#F2B38A",
    purple="#882255", pink="#CC79A7",
    ink="#1F2933", mid="#52606D", grey="#8C96A3", grey_l="#CBD2D9", grey_xl="#ECEFF3",
    box="#F5F7FA", edge="#9AA5B1",
)
FS_T, FS_A, FS_K = 6.8, 6.2, 5.5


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


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", dpi=450)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=450)
    plt.close(fig)
    print(f"  [SAVED] {stem}.pdf / .png")


# =============================================================================
# MAIN FIGURE 4: TASK 2 vs TASK 3 METHOD-ORDER REVERSAL IN WET-LAB PHYSICAL
#                MIXTURES (DREAM GSE199324) AND CROSS-DONOR TITRATION (S10q)
# =============================================================================
def build_fig4():
    t2 = pd.read_table(T / "Supplementary_Table_S14c_DREAM_GSE199324_Task2_ParentAbundance_390Sigs.tsv")
    t3a = pd.read_table(T / "Supplementary_Table_S14d_DREAM_GSE199324_Task3A_IntraCD4_31Sigs.tsv")
    t3b = pd.read_table(T / "Supplementary_Table_S14e_DREAM_GSE199324_Task3B_FineSublineages_277Sigs.tsv")
    s10q = pd.read_table(T / "Supplementary_Table_S10q_Bladder_DonorSplit_State_Titration_157Sigs.tsv")

    fig = new_fig(166)

    # ---- Panel a: DREAM Task 2 (Parent Abundance, n = 390, 60 tumor-like & All 96) ----
    ax = axmm(fig, 13, 100, 73, 55)
    letter(fig, 2, 162, "a"); title(fig, 6.2, 162, "Task 2 (wet-lab DREAM): generic markers lead; residual effect varies")

    bm2 = t2[t2["cohort"] == "BM_60_TumorLike"]
    groups = [
        ("Grade A\n(n=80)", bm2[bm2["grade"].str.startswith("GRADE_A")]),
        ("Grade B\n(n=75)", bm2[bm2["grade"].str.startswith("GRADE_B")]),
        ("Grade C\n(n=216)", bm2[bm2["grade"].str.startswith("GRADE_C")]),
        ("Grade D\n(n=19)", bm2[bm2["grade"].str.startswith("GRADE_D")]),
        ("All 390\n(60 mixes)", bm2),
    ]
    xs = np.arange(len(groups))
    w = 0.23
    for j, (col, lbl, clr) in enumerate([
        ("rho_Raw", "Raw score", C["grey"]),
        ("rho_Resid", "Purity+Prolif Resid", C["orange"]),
        ("rho_Prob_C6", "EchoAudit-Prob (C6)", C["blue"]),
    ]):
        vals = [g[col].median() for _, g in groups]
        ax.bar(xs + (j - 1) * w, vals, w, color=clr, edgecolor="white", lw=0.35, label=lbl)
        for i, v in enumerate(vals):
            if i in (0, 3, 4):
                ax.text(i + (j - 1) * w, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=4.1, color=C["ink"])

    gen_bm = float(bm2["rho_Generic"].median())
    ax.axhline(gen_bm, color=C["verm"], ls="--", lw=1.0, label=f"GenericParentMarkers ({gen_bm:.3f} 60-mix; 0.864 all-96)")
    ax.set_xticks(xs)
    ax.set_xticklabels([g[0] for g in groups], fontsize=4.9)
    ax.set_ylim(-0.02, 0.96)
    ax.set_ylabel("Median Spearman ρ vs physical\nparent RNA (60 tumor-like, 57–85%)")
    ax.legend(loc="upper right", fontsize=4.15, handlelength=1.0)
    ax.text(0.02, 0.97, "DOM (235): Raw 0.20 → Prob 0.51\nResid: 60-mix 0.36→0.45;\n  All 96: 0.60→0.34 (Hard -30%)",
            transform=ax.transAxes, ha="left", va="top", fontsize=4.15, color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.18", fc=C["box"], ec=C["edge"], lw=0.4))

    # ---- Panel b: DREAM Task 3A (Pure Intra-CD4 Substates, ctrl exact Total_CD4 RNA) ----
    ax = axmm(fig, 105, 100, 72, 55)
    letter(fig, 94, 162, "b"); title(fig, 98.2, 162, "Task 3A (wet-lab DREAM): intra-CD4 states favor clean & Fine-12")

    a96 = t3a[t3a["cohort"] == "ALL_96"]
    b60 = t3a[t3a["cohort"] == "BM_60_TumorLike"]
    cats_b = [
        ("Clean A/B\nAll 96 (12)", a96[~a96["is_dom"]]),
        ("Clean A/B\n60-mix (12)", b60[~b60["is_dom"]]),
        ("Dom C/D\n60-mix (19)", b60[b60["is_dom"]]),
        ("Treg\n60-mix (14)", b60[b60["target"] == "Treg"]),
        ("Naive CD4\n60-mix (4)", b60[b60["target"] == "Naive_CD4"]),
        ("Mem CD4*\n60-mix (13)", b60[b60["target"] == "Memory_CD4"]),
    ]
    xb = np.arange(len(cats_b))
    wb = 0.20
    for j, (col, lbl, clr) in enumerate([
        ("part_Raw", "Raw", C["grey"]),
        ("part_Prob_C6", "Prob (C6)", C["sky"]),
        ("part_Prob_F12", "Prob (Fine-12)", C["teal"]),
        ("part_Generic_CD4", "Generic CD4", C["verm"]),
    ]):
        vals = [g[col].median() for _, g in cats_b]
        ax.bar(xb + (j - 1.5) * wb, vals, wb, color=clr, edgecolor="white", lw=0.3, label=lbl)
    ax.axhline(0, color=C["ink"], lw=0.65)
    ax.axvline(2.5, color=C["grey_l"], ls="--", lw=0.7)
    ax.set_xticks(xb)
    ax.set_xticklabels([c[0] for c in cats_b], fontsize=4.45)
    ax.set_ylim(-0.27, 0.72)
    ax.set_ylabel("Partial Spearman ρ vs substate ratio\n(controlling for exact Total CD4 RNA)")
    ax.legend(loc="upper left", ncol=2, fontsize=4.2, handlelength=0.9, columnspacing=0.6)
    ax.text(0.98, 0.97,
            "Clean > Generic: $P_{\\mathrm{samp}} = 0.002$\n"
            "Treg: 14/14 lifted by Fine-12 (+0.49)\n"
            "*Purified Mem CD4 top only 4/13",
            transform=ax.transAxes, ha="right", va="top", fontsize=4.15, color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.17", fc="white", ec=C["edge"], lw=0.4))

    # ---- Panel c: DREAM Task 3B (277 Fine Sublineages + 6-gene Granularity-Matched Fine Markers) ----
    ax = axmm(fig, 13, 16, 73, 61)
    letter(fig, 2, 84, "c"); title(fig, 6.2, 84, "Task 3B (wet-lab DREAM): fine markers lead abundance; Fine-12 lifts sigs")

    b3 = t3b[t3b["cohort"] == "BM_60_TumorLike"]
    b3_comp = b3[b3["part_FineGeneric6"].notna()]
    sub_order = [
        ("ALL 274", b3_comp),
        ("CD8 T\n(39)", b3[b3["fine_target"] == "CD8_T"]),
        ("Endo\n(26)", b3[b3["fine_target"] == "Endothelial"]),
        ("Fibro\n(28)", b3[b3["fine_target"] == "Fibroblast"]),
        ("NK\n(34)", b3[b3["fine_target"] == "NK"]),
        ("CD4 T\n(74)", b3[b3["fine_target"] == "CD4_T"]),
        ("DC\n(37)", b3[b3["fine_target"] == "DC"]),
        ("Macro*\n(36)", b3[b3["fine_target"] == "Macrophage"]),
    ]
    xc = np.arange(len(sub_order))
    wc = 0.165
    for j, (col, lbl, clr) in enumerate([
        ("part_Raw", "Raw", C["grey"]),
        ("part_Prob_C6", "Prob (C6)", C["sky"]),
        ("part_Prob_F12", "Prob (Fine-12)", C["teal"]),
        ("part_Generic", "Broad generic", C["verm"]),
        ("part_FineGeneric6", "Fine generic (6g)", C["orange"]),
    ]):
        vals = [g[col].median() for _, g in sub_order]
        ax.bar(xc + (j - 2.0) * wc, vals, wc, color=clr, edgecolor="white", lw=0.25, label=lbl)
    ax.axhline(0, color=C["ink"], lw=0.65)
    ax.axvline(0.5, color=C["grey_l"], ls="--", lw=0.7)
    ax.set_xticks(xc)
    ax.set_xticklabels([s[0] for s in sub_order], fontsize=4.5)
    ax.set_ylim(-0.46, 0.96)
    ax.set_ylabel("Partial Spearman ρ vs fine ratio\n(60 tumor-like, ctrl Broad Parent RNA)")
    ax.legend(loc="upper left", ncol=2, fontsize=3.95, handlelength=0.85, columnspacing=0.45)
    ax.text(0.98, 0.97,
            "Fine-12 > C6 ($P_{\\mathrm{samp}} = 0.034$, $P_{\\mathrm{J10}} = 0.001$)\n"
            "Fine generic (6g) +0.284 (+0.290 all 96), leads 6/7 · *DC>Macro",
            transform=ax.transAxes, ha="right", va="top", fontsize=3.85, color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=C["edge"], lw=0.38))

    # ---- Panel d: Cross-Donor Bladder State Titration (S10q, n = 157, 0% overlap) ----
    ax = axmm(fig, 105, 16, 72, 61)
    letter(fig, 94, 84, "d"); title(fig, 98.2, 84, "Cross-donor bladder titration: Prob lifts Grade C; clean stay raw")

    dom_q = s10q[s10q["was_dom"] == True]
    cln_q = s10q[s10q["was_dom"] == False]
    groups_d = [("All 157\nsignatures", s10q), ("Dominated\n(57 C, 1 D)", dom_q), ("Clean A/B\n(n = 99)", cln_q)]
    xd = np.arange(len(groups_d))
    wd = 0.165
    methods_d = [
        ("ds_Raw", "Raw", C["grey"]),
        ("ds_Resid", "Purity+Prolif Resid", C["orange"]),
        ("ds_Hard", "Hard purify", C["blue_l"]),
        ("ds_Prob2", "EchoAudit-Prob", C["teal"]),
        ("ds_GenericParent", "Generic parent", C["verm"]),
    ]
    for j, (col, lbl, clr) in enumerate(methods_d):
        vals = [g[col].median() for _, g in groups_d]
        ax.bar(xd + (j - 2.0) * wd, vals, wd, color=clr, edgecolor="white", lw=0.3, label=lbl)
        for i, v in enumerate(vals):
            if (i == 1 and col in ("ds_Raw", "ds_Prob2")) or (i == 2 and col in ("ds_Raw", "ds_Resid", "ds_Prob2")):
                ax.text(i + (j - 2.0) * wd, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=4.2, fontweight="bold", color=C["ink"])

    ax.axhline(0, color=C["ink"], lw=0.65)
    ax.set_xticks(xd)
    ax.set_xticklabels([g[0] for g in groups_d], fontsize=5.1)
    ax.set_ylim(-0.16, 0.82)
    ax.set_ylabel("Cross-donor held-out state ρ\n(fixed parent, 0% gene overlap)")
    ax.legend(loc="upper left", ncol=2, fontsize=4.2, handlelength=0.9, columnspacing=0.5)
    ax.text(0.02, 0.03,
            "DOM Prob (0.30) > Raw (0.12, $P = 0.030$) & Generic ($P = 2.1 \\times 10^{-4}$)\n"
            "vs Resid ($P=0.90$) / Hard ($P=0.96$) · Clean A/B: keep Raw/Resid",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=3.95, color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.15", fc=C["box"], ec=C["edge"], lw=0.38))

    save_fig(fig, "Fig4_Task2_vs_Task3_MethodOrder_Reversal_DREAM_and_Bladder")


# =============================================================================
# MAIN FIGURE 5: SAME-SLIDE SPATIAL RESOLUTION (XENIUM 5K 0%-OVERLAP) AND
#                NON-ONCOLOGY HUMAN PREFRONTAL CORTEX (DLPFC, HUUKI-MYERS 2025)
# =============================================================================
def build_fig5():
    s7j = pd.read_table(T / "Supplementary_Table_S7j_Xenium5K_NonCircular_Resolution_Coarsening.tsv")
    s13a = pd.read_table(T / "Supplementary_Table_S13a_Brain_DLPFC_215Sigs_Shapley_Grades_and_Provenance.tsv")
    s13b = pd.read_table(T / "Supplementary_Table_S13b_Brain_DLPFC_RealBulk_snRNA_and_RNAScope_DonorCV.tsv")

    fig = new_fig(162)

    # ---- Panel a: Same-slide 0%-overlap Xenium 5K physical resolution coarsening (4 cancers) ----
    ax = axmm(fig, 13, 96, 73, 55)
    letter(fig, 2, 158, "a"); title(fig, 6.2, 158, "Same-slide Xenium 5K coarsening (0% marker overlap, 4 cancers)")

    orig = s7j[s7j["config"] == "Orig103_3x_ZeroOverlap"]
    comp = s7j[s7j["config"] == "Compact56_2x_ZeroOverlap"]
    scales = ["SingleCell", "16um", "32um", "56um"]
    sc_lbls = ["Single cell", "16 µm", "32 µm", "56 µm"]
    xs = np.arange(len(scales))

    for g_key, lbl, col, mk in [
        ("Grade_A", "Grade A (n=70)", C["teal"], "o"),
        ("Grade_B", "Grade B (n=70)", C["sky"], "s"),
        ("Grade_C_Cross", "Grade C cross-lin.", C["orange"], "^"),
        ("Grade_C_Canc", "Grade C cancer-aut.", C["verm"], "v"),
        ("Grade_D", "Grade D (n=19)", C["purple"], "D"),
    ]:
        sg = orig[orig["grade"] == g_key].set_index("scale").reindex(scales)
        ax.plot(xs, sg["Cond_pct"], f"{mk}-", color=col, lw=1.15, ms=3.8, label=lbl)
        if g_key == "Grade_A":
            ax.plot(xs, sg["Lo_pct"], "o:", color=C["teal"], lw=0.95, ms=3.0, label="Grade A uncond. lower bound")
            for i, yv in enumerate(sg["Cond_pct"]):
                ax.text(i, yv + 2.2, f"{yv:.1f}%", ha="center", va="bottom", fontsize=4.5, fontweight="bold", color=C["teal"])
        if g_key == "Grade_D":
            ax.text(0.05, float(sg.loc["SingleCell", "Cond_pct"]) + 1.8, f"{float(sg.loc['SingleCell', 'Cond_pct']):.1f}%", fontsize=4.3, color=C["purple"])

    ax.set_xticks(xs); ax.set_xticklabels(sc_lbls, fontsize=5.2)
    ax.set_ylim(-1, 70)
    ax.set_xlabel("Physical bin scale on identical 4-cancer Xenium 5K slides")
    ax.set_ylabel("Bin-level single-label parent share (%)")
    ax.legend(loc="upper right", fontsize=3.95, handlelength=0.9, ncol=2, columnspacing=0.45, bbox_to_anchor=(1.0, 1.01))

    # Inset: Compact56_2x breast-augmented gate cleanly placed in open right-middle band (zero overlap!)
    ax_in = axmm(fig, 56, 118, 28, 17)
    for g_key, col in [("Grade_A", C["teal"]), ("Grade_D", C["purple"])]:
        sg = comp[comp["grade"] == g_key].set_index("scale").reindex(scales)
        ax_in.plot(xs, sg["Cond_pct"], "o-", color=col, lw=0.95, ms=2.4)
    ax_in.set_xticks(xs); ax_in.set_xticklabels(["SC", "16", "32", "56"], fontsize=3.9)
    ax_in.set_ylim(0, 44); ax_in.tick_params(axis="y", labelsize=3.9)
    ax_in.set_title("Breast-aug. 2× (0%-ovl)\nA: 33.7→15.2% (R 14.3×)", fontsize=3.8, pad=1.2)

    # ---- Panel b: Normal human DLPFC unified boundary R > (1-f)/f (canonical fixed-background Shapley) ----
    ax = axmm(fig, 105, 96, 72, 55)
    letter(fig, 94, 158, "b"); title(fig, 98.2, 158, "Normal human cortex (DLPFC, n = 215): unified mass-action law")

    fg = np.logspace(np.log10(2.5e-3), np.log10(0.95), 300)
    r_raw = (1.0 - fg) / fg
    ax.fill_between(fg, r_raw, 800, color=C["teal_bg"], lw=0, zorder=0)
    ax.plot(fg, r_raw, color=C["ink"], ls="--", lw=0.95, zorder=2)

    n_a = int((s13a["Brain_Grade"] == "Grade_A").sum())
    n_b = int((s13a["Brain_Grade"] == "Grade_B").sum())
    n_c = int((s13a["Brain_Grade"] == "Grade_C").sum())
    for gk, glbl, gcol, mk, sz in [
        ("Grade_A", f"Brain Grade A ({n_a})", C["teal"], "o", 15),
        ("Grade_B", f"Brain Grade B ({n_b})", C["sky"], "o", 12),
        ("Grade_C", f"Brain Grade C fail ({n_c}; {100*n_c/len(s13a):.1f}%)", C["verm"], "s", 9.5),
    ]:
        sub = s13a[s13a["Brain_Grade"] == gk]
        ax.scatter(np.clip(sub["med_parent_f"], 2.8e-3, 0.90), np.clip(sub["med_parent_R"], 0.16, 480.0),
                   s=sz, c=gcol, marker=mk, edgecolors="white", lw=0.25, alpha=0.88, label=glbl, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(2.6e-3, 0.98); ax.set_ylim(0.06, 560)
    ax.set_xlabel("Median parent nuclear transcript fraction, f")
    ax.set_ylabel("Median parent enrichment, R")
    ax.legend(loc="lower left", fontsize=4.2, handletextpad=0.3)
    gt50 = s13a["med_parent_MolShare"] > 0.50
    ppv_k = int(s13a.loc[gt50, "Shapley_rank1"].sum())
    ppv_n = int(gt50.sum())
    ax.text(0.03, 0.97,
            "Zero cancer cells · 19 blocks, 10 donors\n"
            "Canonical fixed-background Shapley\n"
            f"$R > (1-f)/f$ PPV: {100*ppv_k/max(ppv_n,1):.1f}% ({ppv_k}/{ppv_n})\n"
            "Excit 73.9% f: 0/26 fail; Glia/Vasc: 87–100%",
            transform=ax.transAxes, ha="left", va="top", fontsize=4.15, color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C["edge"], lw=0.45, alpha=0.94))

    # ---- Panel c: DLPFC snRNA Pseudobulk (LODO EchoAudit-Prob vs GenericParentMarkers) ----
    ax = axmm(fig, 13, 15, 73, 58)
    letter(fig, 2, 80, "c"); title(fig, 6.2, 80, "DLPFC snRNA pseudobulk: LODO Prob (zero cancer env.)")

    pb = s13b[s13b["protocol"] == "snRNA_Pseudobulk"]
    nA = int((pb["Brain_Grade"] == "Grade_A").sum())
    nB = int((pb["Brain_Grade"] == "Grade_B").sum())
    nC = int((pb["Brain_Grade"] == "Grade_C").sum())
    grps_c = [
        (f"Grade A\n({nA})", pb[pb["Brain_Grade"] == "Grade_A"]),
        (f"Grade B\n({nB})", pb[pb["Brain_Grade"] == "Grade_B"]),
        (f"Grade C\n({nC})", pb[pb["Brain_Grade"] == "Grade_C"]),
        ("All 215\nNuc %", pb),
        ("Grade C\nTx frac f", pb[pb["Brain_Grade"] == "Grade_C"]),
        ("All 215\nTx frac f", pb),
    ]
    xc = np.arange(len(grps_c))
    wc = 0.25
    raw_c, prob_c, gen_c = [], [], []
    for i, (_, g) in enumerate(grps_c):
        pref = "snRNA_nuc" if i < 4 else "snRNA_tx"
        raw_c.append(g[f"{pref}_Raw"].median())
        prob_c.append(g[f"{pref}_Prob2"].median())
        gen_c.append(g[f"{pref}_Generic"].median())

    ax.bar(xc - wc, raw_c, wc, color=C["grey"], edgecolor="white", lw=0.35, label="Raw score")
    ax.bar(xc, prob_c, wc, color=C["teal"], edgecolor="white", lw=0.35, label="LODO EchoAudit-Prob (zero cancer env.)")
    ax.bar(xc + wc, gen_c, wc, color=C["verm_l"], edgecolor=C["verm"], lw=0.45, label="Brain GenericParentMarkers")
    for i in (0, 2, 3, 4, 5):
        ax.text(i, prob_c[i] + 0.02, f"{prob_c[i]:.2f}", ha="center", va="bottom", fontsize=4.1, fontweight="bold", color=C["teal"])
    ax.axvline(3.5, color=C["grey_l"], ls="--", lw=0.75)
    ax.set_xticks(xc); ax.set_xticklabels([g[0] for g in grps_c], fontsize=4.7)
    ax.set_ylim(0, 1.36)
    ax.set_ylabel("Median Spearman ρ across 19 blocks\n(10 donors, zero donor leakage)")
    ax.legend(loc="upper left", fontsize=4.0, handlelength=0.95)
    ax.text(0.98, 0.97, "All 215 Nuc %: 0.46 → 0.58 (donor P = 0.046)\nAll 215 Tx f: 0.62 → 0.89 (donor P = 0.002)\nGrade C Tx f: 0.70 → 0.91 (donor P = 0.002)",
            transform=ax.transAxes, ha="right", va="top", fontsize=3.85, color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=C["edge"], lw=0.4))

    # ---- Panel d: DLPFC Real Bulk RNA-seq (EH9625) vs Orthogonal RNAScope/IF Microscopy ----
    ax = axmm(fig, 105, 15, 72, 58)
    letter(fig, 94, 80, "d"); title(fig, 98.2, 80, "DLPFC real bulk vs RNAScope/IF (n = 9 donors): donor-level lift")

    v9_dir = ROOT / "results" / "v9_brain_dlpfc"
    nuc_df = pd.read_table(v9_dir / "brain_dlpfc_nuclear_realbulk_215sigs.tsv")
    wb_df = pd.read_table(v9_dir / "brain_dlpfc_wholetissue_realbulk_215sigs.tsv")
    cyto_df = pd.read_table(v9_dir / "brain_dlpfc_cytoplasmic_realbulk_215sigs.tsv")
    assays = [
        ("Nuclear bulk\n(matched)", nuc_df),
        ("Whole-tissue\n(mismatched)", wb_df),
        ("Cytoplasmic\n(mismatched)", cyto_df),
    ]
    xd = np.arange(len(assays))
    wd = 0.17
    series_d = [
        ("Grade A Raw", lambda df: df[df["Brain_Grade"] == "Grade_A"]["RNAScope_Raw"].median(), C["teal_l"]),
        ("Grade C Raw", lambda df: df[df["Brain_Grade"] == "Grade_C"]["RNAScope_Raw"].median(), C["verm_l"]),
        ("All 215 Raw", lambda df: df["RNAScope_Raw"].median(), C["grey"]),
        ("All 215 LODO Prob", lambda df: df["RNAScope_Prob2"].median(), C["teal"]),
        ("GenericMarkers", lambda df: df["RNAScope_Generic"].median(), C["verm"]),
    ]
    for j, (lbl, fn, clr) in enumerate(series_d):
        vals = [float(fn(df)) for _, df in assays]
        if lbl == "GenericMarkers":
            ax.scatter(xd + (j - 2.0) * wd, vals, s=24, marker="D", color=clr, edgecolors="white", lw=0.4, zorder=5, label=lbl)
            ax.text(0 + (j - 2.0) * wd, vals[0] + 0.015, f"{vals[0]:+.2f}", ha="center", va="bottom", fontsize=4.0, fontweight="bold", color=clr)
        else:
            ax.bar(xd + (j - 2.0) * wd, vals, wd, color=clr, edgecolor="white", lw=0.3, label=lbl)
            if j in (0, 1, 3):
                ax.text(0 + (j - 2.0) * wd, vals[0] + (0.012 if vals[0] >= 0 else -0.016),
                        f"{vals[0]:+.2f}", ha="center", va="bottom" if vals[0] >= 0 else "top",
                        fontsize=4.1, fontweight="bold", color=C["ink"])

    ax.axhline(0, color=C["ink"], lw=0.65)
    ax.set_xticks(xd); ax.set_xticklabels([a[0] for a in assays], fontsize=5.0)
    ax.set_ylim(-0.27, 0.44)
    ax.set_ylabel("Median Spearman ρ vs orthogonal\nRNAScope/IF cell proportions (0% ovl)")
    ax.legend(loc="upper right", ncol=2, fontsize=4.0, handlelength=0.85, columnspacing=0.45)
    ax.text(0.98, 0.03,
            "Matched Nuclear: Gr A +0.31 vs Gr C −0.19\n"
            "  All 215 −0.09 → +0.12 (donor P = 0.048)\n"
            "  Gr C −0.19 → +0.04 (donor P = 0.046)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=4.0, color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.16", fc=C["box"], ec=C["edge"], lw=0.38))

    save_fig(fig, "Fig5_Spatial_Coarsening_and_Brain_DLPFC")


# =============================================================================
# MAIN FIGURE 6: PAN-CANCER ORTHOGONAL VALIDATION (CPTAC, WU24, IHC),
#                13-STUDY HELD-OUT, AND THREE-TASK DECISION GUIDE
# =============================================================================
def build_fig6():
    s9i = pd.read_table(T / "Supplementary_Table_S9i_CPTAC_7Cohorts_770Tumors_Proteomics_Audit.tsv")
    s10n = pd.read_table(T / "Supplementary_Table_S10n_Wu2021_Breast24_RealMatchedBulk_Audit.tsv")
    s10k = pd.read_table(T / "Supplementary_Table_S10k_ZeroThreshold_PosteriorWeighting_IMvigor210_CD8.tsv")
    s12f = pd.read_table(T / "Supplementary_Table_S12f_HeldOut_CPTAC7_Proteomics_ZeroShot.tsv")
    s12g = pd.read_table(T / "Supplementary_Table_S12g_HeldOut_Xenium5K_4Organs_ZeroShot.tsv")
    s12e = pd.read_table(T / "Supplementary_Table_S12e_HeldOut_Wu24_RealBulk_ZeroShot.tsv")
    s12d = pd.read_table(T / "Supplementary_Table_S12d_HeldOut_Unseen54_ZeroShot.tsv")

    fig = new_fig(166)

    # ---- Panel a: CPTAC 7-Cohort Mass-Spec Proteomics (n = 770, 0% overlap, full denominators) ----
    ax = axmm(fig, 13, 100, 73, 55)
    letter(fig, 2, 162, "a"); title(fig, 6.2, 162, "CPTAC mass-spec proteomics (n = 770): full-denominator benchmark")

    carc = s9i[~s9i["is_cns"]].groupby("sig_id").agg(
        grade=("grade", "first"), Raw=("protPar_Raw", "median"),
        Res=("protPar_Resid", "median"), Prob=("protPar_Prob2", "median")
    )
    gbm = s9i[s9i["is_cns"]].groupby("sig_id").agg(
        grade=("grade", "first"), Raw=("protPar_Raw", "median"),
        Res=("protPar_Resid", "median"), Prob=("protPar_Prob2", "median")
    )
    grps_a = [
        ("Grade A\n(Carc)", carc[carc["grade"] == "Grade_A"]),
        ("Grade B\n(Carc)", carc[carc["grade"] == "Grade_B"]),
        ("Grade C\n(Carc)", carc[carc["grade"].str.startswith("Grade_C")]),
        ("Grade D\n(Carc)", carc[carc["grade"] == "Grade_D"]),
        ("All 440\n(6 Carc)", carc),
        ("All 428\n(OOD GBM)", gbm),
    ]
    xa = np.arange(len(grps_a))
    wa = 0.24
    for j, (col, lbl, clr) in enumerate([("Raw", "Raw score", C["grey"]), ("Res", "Purity+Prolif Resid", C["orange"]), ("Prob", "EchoAudit-Prob (γ=2)", C["teal"])]):
        vals = [g[col].median() for _, g in grps_a]
        ax.bar(xa + (j - 1) * wa, vals, wa, color=clr, edgecolor="white", lw=0.35, label=lbl)
        for i in (0, 3, 4, 5):
            if j != 1 or i in (4, 5):
                ax.text(i + (j - 1) * wa, vals[i] + 0.015, f"{vals[i]:.2f}", ha="center", va="bottom", fontsize=4.0, color=C["ink"])

    ax.axhline(0.706, color=C["verm"], ls="--", lw=0.95, label="GenericParentMarkers (Carc 0.706; GBM 0.700)")
    ax.axvline(3.5, color=C["grey_l"], ls="--", lw=0.7)
    ax.set_xticks(xa); ax.set_xticklabels([g[0] for g in grps_a], fontsize=4.65)
    ax.set_ylim(0, 0.90)
    ax.set_ylabel("Median RNA-to-protein Spearman ρ\n(0% gene–protein overlap)")
    ax.legend(loc="upper left", fontsize=4.15, handlelength=0.95)
    ax.text(0.98, 0.97, "Grade D split (n=19):\n  CE7 focal (4): −0.03 → +0.03\n  Mixed broad (15): 0.13 → 0.63",
            transform=ax.transAxes, ha="right", va="top", fontsize=4.1, color=C["purple"],
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C["edge"], lw=0.38))

    # ---- Panel b: Wu 24 Real Bulk Breast (n = 390) & IMvigor210 CD8 IHC (n = 150) ----
    letter(fig, 94, 162, "b"); title(fig, 98.2, 162, "Wu 24 real matched bulk & IMvigor210 pathologist CD8 IHC")
    ax_bl = axmm(fig, 105, 100, 34, 55)
    ax_br = axmm(fig, 148, 100, 29, 55)

    # Left: Wu 24 real bulk (All 390 + Grade A vs D)
    wu_bars = [
        ("Gr A\nRaw", s10n[s10n["grade"] == "Grade_A"]["PF_Raw"].median(), C["teal_l"]),
        ("Gr D\nRaw", s10n[s10n["grade"] == "Grade_D"]["PF_Raw"].median(), C["purple"]),
        ("All\nRaw", s10n["PF_Raw"].median(), C["grey"]),
        ("All\nResid", s10n["PF_Res"].median(), C["orange"]),
        ("All\nProb", s10n["PF_Prob2"].median(), C["teal"]),
    ]
    for i, (lbl, val, col) in enumerate(wu_bars):
        ax_bl.bar(i, val, 0.66, color=col, edgecolor="white", lw=0.35)
        ax_bl.text(i, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=4.1, fontweight="bold", color=C["ink"])
    ax_bl.axhline(0.523, color=C["verm"], ls="--", lw=0.9)
    ax_bl.text(4.3, 0.535, "Generic 0.52", ha="right", va="bottom", fontsize=4.0, color=C["verm"])
    ax_bl.set_xticks(range(len(wu_bars))); ax_bl.set_xticklabels([b[0] for b in wu_bars], fontsize=4.3)
    ax_bl.set_ylim(0, 0.64)
    ax_bl.set_ylabel("Wu 24 real bulk ρ (n=390)")
    ax_bl.text(0.03, 0.96, "Prob vs Raw:\npatient P = 0.002", transform=ax_bl.transAxes, ha="left", va="top", fontsize=4.0, color=C["mid"])

    # Right: IMvigor210 CD8 IHC (All 40 vs Dom 17)
    prob_col = "IvD_q90Env_g2" if "IvD_q90Env_g2" in s10k.columns else [c for c in s10k.columns if "IvD" in c and "g2" in c][0]
    all40_raw = float(s10k["IvD_Raw"].median()); all40_prob = float(s10k[prob_col].median())
    dom17 = s10k[s10k["was_dom"] == True]
    dom17_raw = float(dom17["IvD_Raw"].median()); dom17_prob = float(dom17[prob_col].median())
    ix = np.array([0, 1])
    ax_br.bar(ix - 0.18, [all40_raw, dom17_raw], 0.34, color=C["grey"], edgecolor="white", lw=0.35, label="Raw")
    ax_br.bar(ix + 0.18, [all40_prob, dom17_prob], 0.34, color=C["teal"], edgecolor="white", lw=0.35, label="Prob (held-out)")
    for x0, v0 in [(0-0.18, all40_raw), (0+0.18, all40_prob), (1-0.18, dom17_raw), (1+0.18, dom17_prob)]:
        ax_br.text(x0, v0 + 0.008, f"{v0:.2f}", ha="center", va="bottom", fontsize=4.1, fontweight="bold", color=C["ink"])
    ax_br.axhline(0.916, color=C["verm"], ls="--", lw=0.9)
    ax_br.text(1.4, 0.922, "Generic 0.916", ha="right", va="bottom", fontsize=4.0, color=C["verm"])
    ax_br.set_xticks(ix); ax_br.set_xticklabels(["All 40\nCD8 sets", "Dom 17\nCD8 sets"], fontsize=4.5)
    ax_br.set_ylim(0.65, 1.00)
    ax_br.set_ylabel("CD8 IHC AUROC (n=150)")
    ax_br.legend(loc="lower left", fontsize=4.0, handlelength=0.8)

    # ---- Panel c: Zero-retraining 13-study held-out validation (2020-2026, n = 124 strict) ----
    ax = axmm(fig, 13, 15, 73, 60)
    letter(fig, 2, 82, "c"); title(fig, 6.2, 82, "Zero-retraining held-out validation (13 studies, 2020–2026, n = 124)")

    # Monotonic Grade A -> B -> C -> D across 4 external modalities (all normalized 0-1!)
    ho_c = s12f[~s12f["is_cns"]].groupby("sig_id").agg(grade=("grade", "first"), val=("protPar_Raw", "median"))
    ho_x = s12g.groupby("sig_id").agg(grade=("grade", "first"), val=("Cond_Raw", "median"))
    ho_x["val"] = ho_x["val"] / 100.0
    ho_w = s12e.set_index("sig_id")[["grade", "PF_Raw"]].rename(columns={"PF_Raw": "val"})
    ho_u = s12d.groupby("sig_id").agg(grade=("grade", "first"), val=("molShare_Raw", "median"))

    def med_by_g(df, gpref):
        m = df["grade"].astype(str).str.startswith(gpref)
        return float(df.loc[m, "val"].median()) if m.any() else np.nan

    mods = [
        ("CPTAC6\nproteomics (ρ)", ho_c),
        ("Xenium 5K\nshare (/100)", ho_x),
        ("Wu 24\nreal bulk (ρ)", ho_w),
        ("Unseen 54t\nmol. share", ho_u),
    ]
    xm = np.arange(len(mods))
    wm = 0.20
    for j, (gp, lbl, col) in enumerate([
        ("Grade_A", "Grade A", C["teal"]),
        ("Grade_B", "Grade B", C["sky"]),
        ("Grade_C", "Grade C", C["verm"]),
        ("Grade_D", "Grade D", C["purple"]),
    ]):
        vals = [med_by_g(df, gp) for _, df in mods]
        ax.bar(xm + (j - 1.5) * wm, [0 if np.isnan(v) else v for v in vals], wm, color=col, edgecolor="white", lw=0.35, label=lbl)
        for i, v in enumerate(vals):
            if not np.isnan(v) and j in (0, 2):
                ax.text(i + (j - 1.5) * wm, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=4.1, color=C["ink"])

    ax.set_xticks(xm); ax.set_xticklabels([m[0] for m in mods], fontsize=4.8)
    ax.set_ylim(0, 0.90)
    ax.set_ylabel("Median external alignment\n(zero retraining, frozen v1.3.0)")
    ax.legend(loc="upper right", ncol=2, fontsize=4.2, handlelength=0.9)
    ax.text(0.02, 0.97,
            "39 candidates → 13 included · 30.6% fail (38/124)\n"
            "Neg.-selected: 0% fail vs unscreened: 45–100% fail\n"
            "Controls: CXCL9:SPP1 cohort-tested · TLS (EXEMPT) hurt by Prob",
            transform=ax.transAxes, ha="left", va="top", fontsize=4.05, color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.16", fc=C["box"], ec=C["edge"], lw=0.38))

    # ---- Panel d: Visual Three-Task Evidence Decision Matrix (NM Analysis centerpiece!) ----
    ax = axmm(fig, 96, 13, 81, 64)
    ax.set_xlim(0, 81); ax.set_ylim(0, 64); ax.axis("off")
    letter(fig, 94, 82, "d"); title(fig, 98.2, 82, "Evidence-matched three-task guidance for bulk and spatial projection")

    # Header bar
    ax.add_patch(Rectangle((0, 56.5), 81, 6.8, fc=C["ink"], ec="none"))
    headers = [(2, "Biological claim"), (22, "Recommended approach"), (54, "Evidence ceiling / caveat")]
    for hx, ht in headers:
        ax.text(hx, 59.9, ht, color="white", fontsize=4.7, fontweight="bold", va="center")

    rows = [
        ("1. Presence\nIs cell type\nthere?",
         "Require sample-level fine-lineage\nanchor or deconvolution check;\ndo not rely on Z > 1.65 alone",
         "Official EcoTyper passes 10–14/15\nomitted-lineage states (cohort QC);\nstatic gates abstain on 73–80%",
         C["verm"], "#FDF2EC"),
        ("2. Lineage &\nsublineage\nabundance",
         "Use granularity-matched concise\nmarkers (broad or 6-gene fine);\nProb rescues legacy Grade C/D",
         "Concise markers lead DREAM (0.86 &\n0.29), CPTAC (0.71) & Wu24 (0.52);\nresiduals depend on mix range",
         C["blue"], "#EEF5FA"),
        ("3. Intra-lineage\nstate\nFixed parent",
         "Select Grade A/B first (unmodified);\napply Fine-12 Prob for sibling-leaking\nstates (e.g., 14/14 Treg)",
         "Generic markers near zero on CD4;\nTreg lifted 0.18→0.54 (all 96); DOM\nProb > Raw (P = 0.030, bladder)",
         C["teal"], "#EBF7F2"),
        ("4. Spatial &\nnon-cancer\nGeneralization",
         "Use subcellular spatial (≤16 µm)\n& compartment-matched refs;\nprotect EXEMPT modules",
         "Bin coarsening drops single-label\nshare 3.5×; brain nuclear grades\nstratify IF (+0.31 vs −0.19)",
         C["purple"], "#F7EEF3"),
    ]
    row_h = 13.4
    for i, (c1, c2, c3, accent, bg) in enumerate(rows):
        y0 = 55.8 - (i + 1) * row_h
        ax.add_patch(Rectangle((0, y0 + 0.6), 81, row_h - 1.0, fc=bg, ec=C["grey_l"], lw=0.45))
        ax.add_patch(Rectangle((0, y0 + 0.6), 1.8, row_h - 1.0, fc=accent, ec="none"))
        ax.text(3.0, y0 + row_h / 2 + 0.1, c1, fontsize=4.35, fontweight="bold", color=accent, va="center", linespacing=1.18)
        ax.text(22.0, y0 + row_h / 2 + 0.1, c2, fontsize=4.25, color=C["ink"], va="center", linespacing=1.18)
        ax.text(54.0, y0 + row_h / 2 + 0.1, c3, fontsize=4.1, color=C["mid"], va="center", linespacing=1.18)

    save_fig(fig, "Fig6_Orthogonal_Validation_HeldOut_and_DecisionGuide")


if __name__ == "__main__":
    print("=== Generating NMA v1.0 Main Figures 4–6 ===")
    build_fig4()
    build_fig5()
    build_fig6()
    print("[DONE] Main Figures 4–6 generated.")
