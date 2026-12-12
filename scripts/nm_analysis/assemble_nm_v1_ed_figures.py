"""Nature Methods Analysis (v1.0) — Strictly 10 Extended Data Figures (NM <= 10 limit)
Copies 8 verified non-overlapping vector PDF+PNG figures from manuscript_NC/figures/
and generates 2 brand-new dedicated Extended Data Figures:
  - Extended Data Fig. 6: DREAM GSE199324 deep wet-lab validation (Cohort A/B, RM 36, purified check, 0% Neutrophils)
  - Extended Data Fig. 10: Normal human cortex (DLPFC) detailed diagnostics (7 compartments, 2-fold donor CV, snRNA vs IF)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

NM_DIR = (ROOT / "manuscript_NM") if (ROOT / "manuscript_NM").exists() else (ROOT / "manuscript")
T = NM_DIR / "tables"
NC_FIG = ROOT / "manuscript_NC" / "figures"
NM_FIG = NM_DIR / "figures"
NM_FIG.mkdir(parents=True, exist_ok=True)

MM = 1.0 / 25.4
W_MM = 180.0
C = dict(
    teal="#009E73", teal_l="#93D5BF", sky="#56B4E9", blue="#0072B2",
    orange="#E69F00", verm="#D55E00", verm_l="#F2B38A", purple="#882255", pink="#CC79A7",
    ink="#1F2933", mid="#52606D", grey="#8C96A3", grey_l="#CBD2D9", box="#F5F7FA", edge="#9AA5B1",
)
FS_T, FS_A, FS_K = 6.8, 6.2, 5.5


def apply_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
        "font.size": FS_A, "axes.titlesize": FS_T, "axes.labelsize": FS_A,
        "xtick.labelsize": FS_K, "ytick.labelsize": FS_K, "legend.fontsize": FS_K,
        "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.7, "axes.edgecolor": C["ink"], "axes.labelcolor": C["ink"],
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })


def new_fig(h_mm: float):
    apply_style()
    fig = plt.figure(figsize=(W_MM * MM, h_mm * MM), facecolor="white")
    fig._h_mm = h_mm
    return fig


def axmm(fig, x, y, w, h):
    return fig.add_axes([x / W_MM, y / fig._h_mm, w / W_MM, h / fig._h_mm])


def letter(fig, x, y, ch):
    fig.text(x / W_MM, y / fig._h_mm, ch, fontsize=8.0, fontweight="bold", color=C["ink"], ha="left", va="top")


def title(fig, x, y, txt):
    fig.text(x / W_MM, y / fig._h_mm, txt, fontsize=FS_T, fontweight="bold", color=C["ink"], ha="left", va="top")


def save_fig(fig, stem: str):
    fig.savefig(NM_FIG / f"{stem}.pdf", dpi=450)
    fig.savefig(NM_FIG / f"{stem}.png", dpi=450)
    plt.close(fig)
    print(f"  [SAVED] {stem}.pdf / .png")


def build_ed6_dream_deep():
    """Extended Data Fig. 6: DREAM GSE199324 deep wet-lab validation (Cohort A/B, RM 36, purified check, 0% Neutrophil)."""
    t2 = pd.read_table(T / "Supplementary_Table_S14c_DREAM_GSE199324_Task2_ParentAbundance_390Sigs.tsv")
    t3a = pd.read_table(T / "Supplementary_Table_S14d_DREAM_GSE199324_Task3A_IntraCD4_31Sigs.tsv")
    t3b = pd.read_table(T / "Supplementary_Table_S14e_DREAM_GSE199324_Task3B_FineSublineages_277Sigs.tsv")
    s14a2 = pd.read_table(T / "Supplementary_Table_S14a2_DREAM_GSE199324_Purified22_SanityCheck.tsv")

    fig = new_fig(152)

    # Panel a: Independent human donor Cohort A vs Cohort B + RM_36 replication on Task 2
    ax = axmm(fig, 13, 88, 73, 52)
    letter(fig, 2, 147, "a"); title(fig, 6.2, 147, "Independent donor cohorts (A vs B) & random mixes replicate Task 2")
    cohs = [("CohortA_48", "Cohort A (n=48)"), ("CohortB_48", "Cohort B (n=48)"), ("RM_36_Random", "RM 36 (random)")]
    x = np.arange(len(cohs))
    w = 0.16
    for j, (gp, lbl, col) in enumerate([
        ("GRADE_A", "Grade A Raw", C["teal"]), ("GRADE_B", "Grade B Raw", C["sky"]),
        ("GRADE_C", "Grade C Raw", C["verm"]), ("GRADE_D", "Grade D Raw", C["purple"]),
    ]):
        vals = [t2[(t2["cohort"] == ck) & (t2["grade"].str.startswith(gp))]["rho_Raw"].median() for ck, _ in cohs]
        ax.bar(x + (j - 1.5) * w, vals, w, color=col, edgecolor="white", lw=0.35, label=lbl)
        for i, v in enumerate(vals):
            if j in (0, 3):
                ax.text(i + (j - 1.5) * w, max(v, 0) + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=4.2, color=C["ink"])
    ax.axhline(0, color=C["ink"], lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([c[1] for c in cohs], fontsize=5.1)
    ax.set_ylim(-0.08, 1.00)
    ax.set_ylabel("Median parent abundance ρ (n = 390)")
    ax.legend(loc="upper right", ncol=2, fontsize=4.2, handlelength=0.9)

    # Panel b: Task 3A & 3B replication across RM_36, Cohort A, and Cohort B
    ax = axmm(fig, 105, 88, 72, 52)
    letter(fig, 94, 147, "b"); title(fig, 98.2, 147, "Task 3 substate/sublineage replication across cohorts & RM 36")
    grps = [
        ("T3A Clean\nRM 36 (12)", t3a[(t3a["cohort"] == "RM_36_Random") & (~t3a["is_dom"])], "part_Generic_CD4"),
        ("T3A Clean\nCoh A (12)", t3a[(t3a["cohort"] == "CohortA_48") & (~t3a["is_dom"])], "part_Generic_CD4"),
        ("T3A Clean\nCoh B (12)", t3a[(t3a["cohort"] == "CohortB_48") & (~t3a["is_dom"])], "part_Generic_CD4"),
        ("T3B All\nRM 36 (277)", t3b[t3b["cohort"] == "RM_36_Random"], "part_Generic"),
        ("T3B All\nCoh A (277)", t3b[t3b["cohort"] == "CohortA_48"], "part_Generic"),
        ("T3B All\nCoh B (277)", t3b[t3b["cohort"] == "CohortB_48"], "part_Generic"),
    ]
    xb = np.arange(len(grps))
    wb = 0.20
    for j, (col, lbl, clr) in enumerate([
        ("part_Raw", "Raw", C["grey"]), ("part_Prob_C6", "Prob (C6)", C["sky"]),
        ("part_Prob_F12", "Prob (Fine-12)", C["teal"]), ("GEN", "Generic", C["verm"]),
    ]):
        vals = [g[gcol].median() if col == "GEN" else g[col].median() for _, g, gcol in grps]
        ax.bar(xb + (j - 1.5) * wb, vals, wb, color=clr, edgecolor="white", lw=0.3, label=lbl)
    ax.axhline(0, color=C["ink"], lw=0.6)
    ax.axvline(2.5, color=C["grey_l"], ls="--", lw=0.7)
    ax.set_xticks(xb); ax.set_xticklabels([g[0] for g in grps], fontsize=4.3)
    ax.set_ylim(-0.22, 0.62)
    ax.set_ylabel("Median partial Spearman ρ")
    ax.legend(loc="upper right", ncol=2, fontsize=4.2, handlelength=0.9)

    # Panel c: Purified 22-population sanity check (Intra-CD4 Δlog2 + In-vitro Macro/DC polarization)
    ax = axmm(fig, 13, 14, 73, 55)
    letter(fig, 2, 76, "c"); title(fig, 6.2, 76, "Purified DREAM populations explain Memory CD4 & Macro/DC behavior")
    pur = s14a2.copy()
    tgts = [("Treg\n(11/14 top)", "Treg", C["teal"]), ("Naive CD4\n(3/4 top)", "Naive_CD4", C["blue"]), ("Memory CD4\n(4/13 top)", "Memory_CD4", C["verm"])]
    xc = np.arange(len(tgts))
    w = 0.25
    for j, (col, lbl, clr) in enumerate([("lfc_vs_otherCD4", "Δlog2 vs other CD4", C["teal"]),
                                         ("lfc_vs_cd8", "Δlog2 vs CD8 T", C["orange"]),
                                         ("lfc_vs_epi", "Δlog2 vs cancer", C["grey"])]):
        vals = [pur[pur["target"] == k][col].median() for _, k, _ in tgts]
        ax.bar(xc + (j - 1) * w, vals, w, color=clr, edgecolor="white", lw=0.35, label=lbl)
    ax.axhline(0, color=C["ink"], lw=0.65)
    ax.set_xticks(xc); ax.set_xticklabels([t[0] for t in tgts], fontsize=4.9)
    ax.set_ylim(-0.75, 3.6)
    ax.set_ylabel("Median Δlog2(TPM + 1) in purified cells")
    ax.legend(loc="upper left", fontsize=4.2, handlelength=0.9)
    ax.text(0.98, 0.96,
            "In-vitro myeloid check (purified):\n"
            "  C1QB: DC 7.0 vs Macro 2.6\n"
            "  C1QC: DC 7.4 vs Macro 2.1\n"
            "  MRC1: DC 9.3 vs Macro 6.0\n"
            "  CD163: DC 2.9 vs Macro 1.4",
            transform=ax.transAxes, ha="right", va="top", fontsize=4.15, color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.17", fc=C["box"], ec=C["edge"], lw=0.4))

    # Panel d: All 14 Treg signatures paired Raw vs Prob_F12 in 60 tumor-like mixtures (14/14 = 100% improved!)
    ax = axmm(fig, 105, 14, 72, 55)
    letter(fig, 94, 76, "d"); title(fig, 98.2, 76, "All 14/14 Treg signatures improve under Fine-12 (60 tumor-like)")
    tr = t3a[(t3a["cohort"] == "BM_60_TumorLike") & (t3a["target"] == "Treg")].sort_values("part_Prob_F12", ascending=True)
    y = np.arange(len(tr))
    for i, r in enumerate(tr.itertuples()):
        ax.plot([r.part_Raw, r.part_Prob_F12], [i, i], color=C["teal"], lw=1.0, zorder=2)
        ax.scatter(r.part_Raw, i, s=16, c=C["grey"], edgecolors="white", lw=0.25, zorder=3, label="Raw" if i == 0 else None)
        ax.scatter(r.part_Prob_F12, i, s=20, c=C["teal"], edgecolors="white", lw=0.25, zorder=4, label="Prob (Fine-12)" if i == 0 else None)
    ax.axvline(0.127, color=C["verm"], ls="--", lw=0.85, label="Generic CD4 (+0.127)")
    ax.axvline(0, color=C["ink"], ls=":", lw=0.6)
    short_n = [
        s.replace("Bagaev::Treg", "Bagaev Treg").replace("KotlovLME::Treg", "Kotlov Treg")
         .replace("Rooney_2015::Treg_Rooney_et_al", "Rooney Treg")
         .replace("xCell::Tregs", "xCell Tregs")
         .replace("EcoTyperLymphoma::Tregs ", "Lymph. Treg ")
         .replace("Charoentong2017::Regulatory T cell", "Charoentong Treg")
         .replace("ZhengSci2021::CD4+ ", "Zheng ")
         .replace("ZhengSci2021::", "Zheng ")[:26]
        for s in tr["sig_id"]
    ]
    ax.set_yticks(y); ax.set_yticklabels(short_n, fontsize=4.2)
    ax.set_xlim(-0.20, 0.74)
    ax.set_xlabel("Partial Spearman ρ vs Treg/Total_CD4 (60 tumor-like)")
    ax.legend(loc="lower right", fontsize=4.15, handlelength=0.9)

    save_fig(fig, "ExtendedData_Fig6_DREAM_GSE199324_Deep_Validation")


def build_ed10_brain_deep():
    """Extended Data Fig. 10: Normal human cortex (DLPFC) detailed diagnostics."""
    s13a = pd.read_table(T / "Supplementary_Table_S13a_Brain_DLPFC_215Sigs_Shapley_Grades_and_Provenance.tsv")
    s13b = pd.read_table(T / "Supplementary_Table_S13b_Brain_DLPFC_RealBulk_snRNA_and_RNAScope_DonorCV.tsv")
    s13c = pd.read_table(T / "Supplementary_Table_S13c_Brain_DLPFC_Summary_and_DonorBootstrap_Stats.tsv")

    fig = new_fig(146)

    # Panel a: Brain Grade A/B/C across all 7 compartments + design class
    ax = axmm(fig, 28, 80, 60, 50)
    letter(fig, 2, 141, "a"); title(fig, 6.2, 141, "DLPFC brain failure by design class and compartment (n = 215)")
    comp_order = ["Micro", "OPC", "EndoMural", "Astro", "Oligo", "Inhib", "Excit"]
    rows_a = []
    for dc, lbl in [("CrossCellType_Panel", "Cross-type panels"), ("WithinLineage_StateAtlas", "Within-lineage states")]:
        sub = s13a[s13a["design_class"] == dc]
        rows_a.append((f"{lbl} ({len(sub)})", (sub["Brain_Grade"] == "Grade_A").mean() * 100,
                       (sub["Brain_Grade"] == "Grade_B").mean() * 100, (sub["Brain_Grade"] == "Grade_C").mean() * 100,
                       int((sub["Brain_Grade"] == "Grade_C").sum()), len(sub)))
    for comp in comp_order:
        sub = s13a[s13a["named_parent"] == comp]
        rows_a.append((f"{comp} ({len(sub)})", (sub["Brain_Grade"] == "Grade_A").mean() * 100,
                       (sub["Brain_Grade"] == "Grade_B").mean() * 100, (sub["Brain_Grade"] == "Grade_C").mean() * 100,
                       int((sub["Brain_Grade"] == "Grade_C").sum()), len(sub)))

    yy = np.arange(len(rows_a))
    a_v = np.array([r[1] for r in rows_a]); b_v = np.array([r[2] for r in rows_a]); c_v = np.array([r[3] for r in rows_a])
    ax.barh(yy, a_v, height=0.68, color=C["teal"], edgecolor="white", lw=0.35, label="Grade A")
    ax.barh(yy, b_v, left=a_v, height=0.68, color=C["sky"], edgecolor="white", lw=0.35, label="Grade B")
    ax.barh(yy, c_v, left=a_v + b_v, height=0.68, color=C["verm"], edgecolor="white", lw=0.35, label="Grade C fail")
    for i, r in enumerate(rows_a):
        ax.text(101.5, i, f"{r[4]}/{r[5]} ({r[3]:.0f}%)", va="center", ha="left", fontsize=4.4, color=C["mid"])
    ax.axhline(1.5, color=C["ink"], ls="--", lw=0.7)
    ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows_a], fontsize=4.8)
    ax.invert_yaxis(); ax.set_xlim(0, 128); ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Share of brain signatures (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.44, 1.01), ncol=3, fontsize=4.3, handlelength=0.9)

    # Panel b: All 6 real-bulk extraction protocols (polyA vs RiboZeroGold x Nuc/Bulk/Cyto) vs RNAScope/IF
    ax = axmm(fig, 108, 78, 69, 50)
    letter(fig, 96, 141, "b"); title(fig, 100.2, 141, "RNAScope/IF concordance across all 6 DLPFC bulk protocols")
    prots = ["polyA_Nuc", "RiboZeroGold_Nuc", "polyA_Bulk", "RiboZeroGold_Bulk", "polyA_Cyto", "RiboZeroGold_Cyto"]
    xp = np.arange(len(prots))
    wp = 0.25
    for j, (col, lbl, clr) in enumerate([("RNAScope_Raw", "Raw (all 215)", C["grey"]),
                                         ("RNAScope_Prob2", "LODO Prob (all 215)", C["teal"]),
                                         ("RNAScope_Generic", "GenericMarkers", C["verm"])]):
        vals = [s13b[s13b["protocol"] == p][col].median() for p in prots]
        ax.bar(xp + (j - 1) * wp, vals, wp, color=clr, edgecolor="white", lw=0.3, label=lbl)
    ax.axhline(0, color=C["ink"], lw=0.65)
    ax.axvline(1.5, color=C["grey_l"], ls="--", lw=0.7)
    ax.set_xticks(xp); ax.set_xticklabels([p.replace("_", "\n") for p in prots], fontsize=4.3)
    ax.set_ylim(-0.22, 0.27)
    ax.set_ylabel("Median Spearman ρ vs RNAScope/IF")
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=3, fontsize=4.15, handlelength=0.85, columnspacing=0.55)

    # Panel c: Simple R vs E[w] vs MolShare predicting Nuclear Bulk RNAScope/IF across all 198 brain signatures
    ax = axmm(fig, 14, 13, 73, 49)
    letter(fig, 2, 68, "c"); title(fig, 6.2, 68, "Mass-action E[w] outperforms simple R on DLPFC Nuclear Bulk IF")
    nuc_m = s13b[s13b["assay_group"] == "Nuclear_RealBulk"].groupby("sig_id")[["RNAScope_Raw", "E_w_Prob2"]].mean()
    m = s13a.set_index("sig_id").join(nuc_m).dropna(subset=["RNAScope_Raw", "E_w_Prob2"])
    for gk, col in [("Grade_A", C["teal"]), ("Grade_B", C["sky"]), ("Grade_C", C["verm"])]:
        sm = m[m["Brain_Grade"] == gk]
        ax.scatter(sm["E_w_Prob2"], sm["RNAScope_Raw"], s=11, c=col, alpha=0.82, edgecolors="white", lw=0.25, label=gk.replace("_", " "))
    ax.axhline(0, color=C["ink"], ls=":", lw=0.6)
    ax.set_xlabel("Expected mass-action posterior fidelity, E[w] (zero cancer env.)")
    ax.set_ylabel("Nuclear bulk vs RNAScope/IF ρ")
    ax.legend(loc="lower right", fontsize=4.3)
    ax.text(0.03, 0.96, "Cross-sig Spearman vs RNAScope/IF (n=215):\n  E[w]: +0.661 · MolShare: +0.692\n  Simple enrichment R: +0.147",
            transform=ax.transAxes, ha="left", va="top", fontsize=4.25, color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.17", fc=C["box"], ec=C["edge"], lw=0.4))

    # Panel d: snRNA vs RNAScope/IF adjacent-section baseline + donor-fold reproducibility
    ax = axmm(fig, 108, 13, 69, 49)
    letter(fig, 96, 68, "d"); title(fig, 100.2, 68, "Adjacent-section snRNA vs RNAScope/IF ceiling & donor CV")
    # Verified Huuki-Myers adjacent-section snRNA-vs-IF correlations from S13c / Results
    adj = [("Inhib", 0.891, C["teal"]), ("OligoOPC", 0.490, C["blue"]), ("Excit", 0.415, C["sky"]),
           ("Astro", 0.310, C["orange"]), ("Micro", 0.007, C["verm"]), ("EndoMural", -0.373, C["purple"])]
    xa = np.arange(len(adj))
    ax.bar(xa, [a[1] for a in adj], 0.62, color=[a[2] for a in adj], edgecolor="white", lw=0.35)
    for i, (_, v, _) in enumerate(adj):
        ax.text(i, v + (0.03 if v >= 0 else -0.06), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=4.4, fontweight="bold", color=C["ink"])
    ax.axhline(0, color=C["ink"], lw=0.65)
    ax.set_xticks(xa); ax.set_xticklabels([a[0] for a in adj], fontsize=4.8)
    ax.set_ylim(-0.52, 1.05)
    ax.set_ylabel("snRNA vs RNAScope/IF ρ\n(same-donor adjacent sections)")
    ax.text(0.98, 0.96, "Canonical Shapley (215 clean):\n  81.9% fail · PPV 32/32 (100%)\n  Re-rank sens.: 19.1% (S13d)",
            transform=ax.transAxes, ha="right", va="top", fontsize=4.15, color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C["edge"], lw=0.4))

    save_fig(fig, "ExtendedData_Fig10_Brain_DLPFC_Diagnostics")


def build_ed3_gavish_clean():
    """Extended Data Fig. 3: Gavish 2023 36 solid Cancer MPs decomposition (zero box-over-bar overlap)."""
    V6 = ROOT / "results" / "v6_final"
    e1 = pd.read_table(V6 / "e1_460strict_gavish_mp41_decomposition.tsv")
    hits = pd.read_table(V6 / "e1_460strict_significant_mp_hits_q05.tsv")
    sp26 = pd.read_table(V6 / "e1_spatial_ecotyper2026_mp41_decomposition.tsv")
    s10j = pd.read_table(T / "Supplementary_Table_S10j_ZeroThreshold_PosteriorWeighting_LOCO_460Sigs.tsv")
    ne = e1[e1["is_non_epi"].astype(bool)].copy()
    ew_map = s10j[s10j["Method"] == "Prob_q90Env_g2"].groupby("sig_id")["MeanPostW"].mean()
    ne["ew_loco"] = ne["sig_id"].map(ew_map)

    fig = new_fig(132)

    # Panel a: DepMap 899 CV-R2 across Grades A-D (clean 1-line subtitle above axis -> ZERO bar overlap!)
    ax = axmm(fig, 13, 76, 68, 39)
    letter(fig, 2, 126.5, "a"); title(fig, 6.2, 126.5, "Malignant MP variance explained in DepMap (n = 899 lines)")
    fig.text(6.2 / W_MM, 120.8 / fig._h_mm,
             r"C/D vs A/B: $R^2$ 0.753 vs 0.358 · Mann–Whitney $P = 6.3 \times 10^{-28}$ (top: median $R^2$ / Fisher q < 0.05%)",
             fontsize=4.35, color=C["mid"], ha="left", va="top")
    g_spec = [
        ("GRADE_A_BULK_READY", "A\nbulk-ready", C["teal"]),
        ("GRADE_B_CAUTION_CONDITIONED", "B\ncaution", C["sky"]),
        ("GRADE_C_CROSS_LINEAGE_DOMINATED", "C\ncross-lin.", C["orange"]),
        ("GRADE_C_CANCER_AUTONOMOUS_LEAK", "C\ncancer-aut.", C["verm"]),
        ("GRADE_D_SCNA_DOSAGE_ARTIFACT", "D\ncopy num.", C["purple"]),
    ]
    rng = np.random.default_rng(42)
    for i, (gk, _, colr) in enumerate(g_spec):
        sub = ne[ne["grade_full"] == gk]
        vals = sub["dm899_r2_cv36"].dropna().to_numpy()
        med = float(np.median(vals))
        q25, q75 = np.percentile(vals, [25, 75])
        fish_pct = 100.0 * float((sub["n_sig_solid36_MPs_q05"] > 0).mean())
        jit = rng.uniform(-0.18, 0.18, size=len(vals))
        ax.scatter(i + jit, vals, s=6.5, color=colr, alpha=0.35, lw=0, zorder=2)
        ax.bar(i, med, 0.48, facecolor="none", edgecolor=colr, lw=1.0, zorder=3)
        ax.plot([i, i], [q25, q75], color=C["ink"], lw=1.1, zorder=4)
        ax.scatter([i], [med], s=18, color=colr, edgecolors="white", lw=0.4, zorder=5)
        ax.text(i, 1.03, f"{med:.2f}\n({fish_pct:.0f}%)", ha="center", va="bottom", fontsize=4.5,
                color=colr, fontweight="bold", linespacing=1.05)
    ax.set_xticks(range(5)); ax.set_xticklabels([g[1] for g in g_spec], fontsize=5.1)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 4.55); ax.set_ylim(-0.04, 1.24); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("5-fold CV R² on 36 solid Cancer MPs")

    # Panel b: Top 10 Gavish solid MPs
    ax = axmm(fig, 118, 76, 59, 41)
    letter(fig, 88, 126.5, "b"); title(fig, 92.2, 126.5, "Top malignant MPs enriched in Grade C/D signatures (q < 0.05)")
    cd_ids = set(ne[ne["is_fail_cd"].astype(bool)]["sig_id"])
    cd_hits = hits[hits["sig_id"].isin(cd_ids)]
    mp_cnt = cd_hits.groupby(["mp_id", "mp_name", "mp_family"]).size().reset_index(name="n_sigs").sort_values("n_sigs", ascending=False).head(10)
    fam_col = {"IFN/MHC-II": C["blue"], "EMT/MES": C["orange"], "Stress/Hypoxia": C["verm"], "Secreted": C["pink"], "Cell Cycle": C["purple"]}
    ymp = np.arange(len(mp_cnt))
    for i, r in enumerate(mp_cnt.itertuples()):
        colr = fam_col.get(r.mp_family, C["mid"])
        ax.barh(i, r.n_sigs, height=0.68, color=colr, lw=0)
        ax.text(r.n_sigs + 0.6, i, str(int(r.n_sigs)), va="center", ha="left", fontsize=4.8, color=C["ink"])
    short_mp = [str(r.mp_name).replace("Interferon/MHC-II", "IFN/MHC-II").replace(" (in vitro)", " (in v.)") for r in mp_cnt.itertuples()]
    ax.set_yticks(ymp); ax.set_yticklabels(short_mp, fontsize=4.9)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(mp_cnt) - 0.45, -0.55); ax.set_xlim(0, 38); ax.set_xticks([0, 10, 20, 30])
    ax.set_xlabel("Enriched Grade C/D signatures (BH q < 0.05)")

    # Panel c: Spatial EcoTyper 2026 SE1-SE9
    ax = axmm(fig, 21, 14, 62, 44)
    letter(fig, 2, 65.5, "c"); title(fig, 6.2, 65.5, "Spatial EcoTyper 2026 consensus SE1–SE9 malignant MP overlap")
    se_c = sp26[sp26["source"] == "SE_consensus"].sort_values("pct_in_solid36_MP", ascending=False).reset_index(drop=True)
    yse = np.arange(len(se_c))
    for i, r in enumerate(se_c.itertuples()):
        colr = C["verm"] if "Stress" in str(r.top_fisher_MP) else (
            C["blue"] if "Interferon" in str(r.top_fisher_MP) else (
                C["purple"] if "Hypoxia" in str(r.top_fisher_MP) else C["orange"]))
        ax.barh(i, r.pct_in_solid36_MP, height=0.64, color=colr, lw=0)
        mp_short = str(r.top_fisher_MP).split()[0] + " " + str(r.top_fisher_MP).split()[1].replace("Interferon/MHC-II", "IFN")
        ax.text(r.pct_in_solid36_MP + 1.5, i, f"{r.pct_in_solid36_MP:.0f}% · {mp_short} (ρ={r.dm899_max_rho:.2f})",
                va="center", ha="left", fontsize=4.4, color=C["ink"])
    ax.set_yticks(yse); ax.set_yticklabels(se_c["entity"].tolist(), fontsize=5.2, fontweight="bold")
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(se_c) - 0.45, -0.55); ax.set_xlim(0, 142); ax.set_xticks([0, 25, 50, 75])
    ax.set_xlabel("Genes in Gavish 36 solid Cancer MPs (%)")
    ax.text(0.99, 0.04, "69 non-epi W states:\n50.7% q<0.05; R²=0.603\n7 SE08 CTs→MP17\n(ρ=0.77–0.85)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=4.2, color=C["mid"], linespacing=1.15,
            bbox=dict(boxstyle="round,pad=0.18", fc=C["box"], ec=C["edge"], lw=0.4))

    # Panel d: Held-out 453 DepMap stripping
    ax = axmm(fig, 102, 14, 75, 44)
    letter(fig, 88, 65.5, "d"); title(fig, 92.2, 65.5, "Out-of-sample malignant MP stripping (453 held-out carcinoma lines)")
    ne_cd = ne[ne["is_fail_cd"].astype(bool)]
    ne_ew = ne[ne["ew_loco"] >= 0.50]
    ne_hd = ne[ne["survived_hard"].astype(bool)]
    groups_d = [
        ("Raw\n(all 442)", float(ne["pct_genes_in_solid36_MP"].median()), float(ne["te453_raw_r2_cv36"].median()), C["verm"]),
        ("Prob γ=2\n(all 442)", float(ne["te453_prob2_mp_mass_pct"].median()), float(ne["te453_prob2_r2_cv36"].median()), C["blue"]),
        ("Prob γ=2\nE[w]≥0.5 (275)", float(ne_ew["te453_prob2_mp_mass_pct"].median()), float(ne_ew["te453_prob2_r2_cv36"].median()), C["sky"]),
        ("Hard purify\n(228 surv.)", float(ne_hd["te453_hard_mp_pct"].median()), float(ne_hd["te453_hard_r2_cv36"].median()), C["teal"]),
        ("Grade C/D\nRaw → Prob2", float(ne_cd["te453_prob2_mp_mass_pct"].median()), float(ne_cd["te453_prob2_r2_cv36"].median()), C["purple"]),
    ]
    xd = np.arange(len(groups_d)); wd = 0.34
    for i, (_, mp_m, r2_v, colr) in enumerate(groups_d):
        if i == 4:
            r2_raw_cd = float(ne_cd["te453_raw_r2_cv36"].median())
            ax.bar(i - wd / 2, r2_raw_cd, wd * 0.9, facecolor="white", edgecolor=C["purple"], lw=0.9)
            ax.bar(i + wd / 2, r2_v, wd * 0.9, color=C["purple"], lw=0)
            ax.text(i - wd / 2, r2_raw_cd + 0.02, f"{r2_raw_cd:.2f}", ha="center", va="bottom", fontsize=4.6, color=C["purple"])
            ax.text(i + wd / 2, r2_v + 0.02, f"{r2_v:.2f}", ha="center", va="bottom", fontsize=4.6, color=C["purple"], fontweight="bold")
        else:
            ax.bar(i - wd / 2, mp_m / 100.0, wd * 0.9, facecolor="white", edgecolor=colr, hatch="////", lw=0.75)
            ax.bar(i + wd / 2, r2_v, wd * 0.9, color=colr, lw=0)
            ax.text(i - wd / 2, mp_m / 100.0 + 0.02, f"{mp_m:.1f}%", ha="center", va="bottom", fontsize=4.4, color=C["mid"])
            ax.text(i + wd / 2, r2_v + 0.02, f"{r2_v:.2f}", ha="center", va="bottom", fontsize=4.6, color=colr, fontweight="bold")
    ax.axvline(3.5, color=C["mid"], lw=0.55, ls=(0, (2, 2)))
    ax.text(0.50, 0.96, "Mixed rescued: Zheng ISG+ CD8 (0.81→0.09), Tang TaNK (0.72→0.03)\nZero-anchor gated out: Ma Prolif-TAM (E[w]=0.06), Yang stress-B (0.12)",
            transform=ax.transAxes, ha="center", va="top", fontsize=4.2, color=C["ink"], linespacing=1.18,
            bbox=dict(boxstyle="round,pad=0.18", fc=C["box"], ec=C["edge"], lw=0.4))
    ax.set_xticks(xd); ax.set_xticklabels([g[0] for g in groups_d], fontsize=4.8)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.02); ax.set_yticks([0, 0.25, 0.5, 0.75])
    ax.set_ylabel("Held-out CV R² (solid) / MP mass frac. (hatched)")
    ax.legend([Patch(fc="white", ec=C["mid"], hatch="////", lw=0.7), Patch(fc=C["mid"])],
              ["Solid-MP gene mass (cols 1–4)", "Held-out CV R² (col 5: C/D raw vs Prob2)"],
              loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=4.6, handlelength=0.9, columnspacing=0.5)
    save_fig(fig, "ExtendedData_Fig3_Gavish2023_41MPs_and_Stripping")


def build_ed5_clinical_and_xcell2_clean():
    """Extended Data Fig. 5: Clinical confounding (TCGA n=8,086, IMvigor210 top-20 BOR/TMB, official TIDE)
    and official xCell 2.0 multi-modal audit vs EchoAudit-Prob (replacing stale duplicate held-out panel)."""
    cox = pd.read_table(T / "Supplementary_Table_S9a_TCGA_Unified_CompleteCase_Cox_HR_95CI_527Sigs.tsv").set_index("sig_id")
    t20 = pd.read_table(T / "Supplementary_Table_S9d_IMvigor210_Top20_Raw_BOR_Artifact_Audit.tsv")
    imv_cc = pd.read_table(T / "Supplementary_Table_S9k_IMvigor210_Top20_CompleteCase_n272_OS.tsv").set_index("sig_id")
    td = pd.read_table(T / "Supplementary_Table_S8b_TIDE_WithinCancer_Stratified_46Tumors.tsv")
    s8e = pd.read_table(T / "Supplementary_Table_S8e_xCell2_46Tumors_Parent_and_Leakage.tsv")
    s8h = pd.read_table(T / "Supplementary_Table_S8h_xCell2_Wu24_RealMatchedBulk.tsv")
    s8i = pd.read_table(T / "Supplementary_Table_S8i_xCell2_CPTAC7_Proteomics.tsv")

    GRADE_COL = {
        "GRADE_A_BULK_READY": C["teal"],
        "GRADE_B_CAUTION_CONDITIONED": C["sky"],
        "GRADE_C_CROSS_LINEAGE_DOMINATED": C["orange"],
        "GRADE_C_CANCER_AUTONOMOUS_LEAK": C["verm"],
        "GRADE_D_SCNA_DOSAGE_ARTIFACT": C["purple"],
    }
    gl = {
        "GRADE_A_BULK_READY": "A",
        "GRADE_B_CAUTION_CONDITIONED": "B",
        "GRADE_C_CROSS_LINEAGE_DOMINATED": "C",
        "GRADE_C_CANCER_AUTONOMOUS_LEAK": "C",
        "GRADE_D_SCNA_DOSAGE_ARTIFACT": "D",
    }

    fig = new_fig(146)

    # a: TCGA OS forest plot
    sigs = [("TIDE::MDSC", "TIDE MDSC", 1),
            ("EcoTyper::Monocytes/Macrophages S06", "CE1 Mac S06*", 1),
            ("SpatialEcoTyper2026::SE8_consensus", "Spatial SE8", 1),
            ("EcoTyper::NK cells S03", "CE1 NK S03", 1),
            ("EcoTyper::Monocytes/Macrophages S08", "CE7 Mac S08", 1),
            ("EcoTyper::Plasma cells S06", "CE7 PC S06", 1),
            ("TIDE::Dysfunction", "TIDE Dysfunction", 1),
            ("Bagaev::T_cells", "Bagaev T cells", 0),
            ("EcoTyper::CD8 T cells S03", "CE9 CD8 S03", 0),
            ("Bagaev::CAF", "Bagaev CAF", 0),
            ("TIDE::CAF", "TIDE CAF", 0)]
    ax = axmm(fig, 26, 82, 51, 45)
    letter(fig, 2, 140.5, "a"); title(fig, 6.2, 140.5, "TCGA hazard ratios under non-parent adjustment")
    ax.axvline(1.0, color=C["ink"], lw=0.6, ls=(0, (3, 2)))
    ax.axhline(6.5, color=C["grey_l"], lw=0.5)
    for i, (sid, lbl, bad) in enumerate(sigs):
        r = cox.loc[sid]; colr = C["verm"] if bad else C["teal"]
        ax.errorbar(r["M0_HR"], i - 0.17, xerr=[[r["M0_HR"] - r["M0_CI_lo"]], [r["M0_CI_hi"] - r["M0_HR"]]],
                    fmt="o", ms=3.2, mfc="white", mec=colr, mew=0.8, ecolor=colr, elinewidth=0.7, capsize=0)
        ax.errorbar(r["M1_HR"], i + 0.17, xerr=[[r["M1_HR"] - r["M1_CI_lo"]], [r["M1_CI_hi"] - r["M1_HR"]]],
                    fmt="s", ms=3.0, mfc=colr, mec=colr, ecolor=colr, elinewidth=0.9, capsize=0)
    ax.text(1.59, 2.05, "*collinear\nSE 2.9×", ha="right", va="center", fontsize=5.1, color=C["verm"], linespacing=1.1)
    ax.set_yticks(range(len(sigs))); ax.set_yticklabels([s[1] for s in sigs])
    for t, (_, _, bad) in zip(ax.get_yticklabels(), sigs):
        t.set_color(C["verm"] if bad else C["teal"])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(sigs) - 0.4, -0.6)
    ax.set_xlim(0.68, 1.65); ax.set_xticks([0.8, 1.0, 1.2, 1.4, 1.6])
    ax.set_xlabel("OS hazard ratio per SD (95% CI; n = 8,086)")
    ax.legend([Line2D([], [], marker="o", ls="none", mfc="white", mec=C["mid"], mew=0.8, ms=3.4),
               Line2D([], [], color=C["verm"], lw=1.2),
               Line2D([], [], marker="s", ls="none", mfc=C["mid"], mec=C["mid"], ms=3.2),
               Line2D([], [], color=C["teal"], lw=1.2)],
              ["Model 0, univariate", "Flagged signatures", "Model 1, non-parent adj.", "Reference signatures"],
              loc="lower left", bbox_to_anchor=(-0.46, 1.02), ncol=2, borderaxespad=0.1, handlelength=1.0,
              columnspacing=0.8, fontsize=FS_K)

    # b: IMvigor210 top-20 raw BOR leaderboard (same n = 272)
    pick = [1, 2, 3, 6, 7, 8, 10, 14, 15, 19]
    sub = t20[t20["Raw_BOR_Rank"].isin(pick)].sort_values("Raw_BOR_Rank").reset_index(drop=True)
    short = {"xCell::Th1 cells": "xCell Th1", "TangCell2023::CD56dimCD16hi-c5-MKI67_top50": "Tang NK MKI67",
             "YangCell2024::c15_cycling_ASC": "Yang cycling ASC", "xCell::Tgd cells": "xCell Tgd",
             "MaPCTAM::Prolif-TAMs": "Ma Prolif-TAM", "EcoTyper::Plasma cells S06": "CE7 PC S06 (OS #1)",
             "EcoTyperLymphoma::T.cells.CD4 S01": "Lymphoma CD4 S01", "Charoentong2017::Activated CD4 T cell": "Charoentong act. CD4",
             "Danaher2017::NK_cells": "Danaher NK", "EcoTyper::Monocytes/Macrophages S08": "CE7 Mac S08"}
    ax = axmm(fig, 115, 82, 43, 50)
    letter(fig, 83, 140.5, "b"); title(fig, 87.2, 140.5, "IMvigor210 top-20 raw BOR predictors (18/20 Grade C/D)")
    for i, r in sub.iterrows():
        colr = GRADE_COL.get(r["EchoAudit_Grade"], C["grey"])
        z_unadj_272 = float(imv_cc.loc[r["sig_id"], "OS_Z_n272_unadj"]) if r["sig_id"] in imv_cc.index else -float(r["OS_Z_Raw"])
        z_tmb_272 = float(imv_cc.loc[r["sig_id"], "OS_Z_n272_TMBadj"]) if r["sig_id"] in imv_cc.index else -float(r["OS_TMBadj_Z_Raw"])
        ax.barh(i - 0.18, z_unadj_272, height=0.32, color="white", ec=colr, lw=0.8)
        ax.barh(i + 0.18, z_tmb_272, height=0.32, color=colr, lw=0)
        ax.text(1.04, i, f"{r['BOR_AUROC_Raw']:.2f}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=FS_K)
    ax.text(1.04, -0.95, "AUROC", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=FS_K, color=C["mid"])
    ax.axvline(1.96, color=C["mid"], lw=0.6, ls=(0, (3, 2)))
    ax.text(2.06, -0.95, "P = 0.05", fontsize=FS_K, color=C["mid"], va="center", ha="left")
    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels([f"#{int(r.Raw_BOR_Rank)} {short.get(r.sig_id, r.sig_id)} [{gl.get(r.EchoAudit_Grade, '?')}]"
                        for r in sub.itertuples()], fontsize=5.6)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(sub) - 0.45, -1.4)
    ax.set_xlim(0, 4.5); ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel("OS strength, −Wald Z (same n = 272)")
    ax.legend([Patch(fc="white", ec=C["mid"], lw=0.8), Patch(fc=C["mid"], ec="none")],
              ["Unadj. OS (n = 272)", "TMB-adjusted OS (n = 272)"], loc="lower left", bbox_to_anchor=(-0.62, 1.0),
              ncol=2, handlelength=1.0, borderaxespad=0.1, fontsize=FS_K)

    # c: Within-cancer stratified official TIDE heatmap
    mods = ["TIDE::MDSC", "TIDE::CAF", "TIDE::TAM M2", "TIDE::Dysfunction"]
    cols_ = [("rho_epithelial", "Epithelial /\nproliferative"), ("rho_stroma", "Stroma"), ("rho_T_NK", "T/NK")]
    M = td[td["TIDE_score"].isin(mods)].groupby("TIDE_score")[[c for c, _ in cols_]].median().loc[mods]
    ax = axmm(fig, 24, 14, 42, 46)
    letter(fig, 2, 68.5, "c"); title(fig, 6.2, 68.5, "Within-cancer stratified official TIDE audit")
    im = ax.imshow(M.to_numpy(), cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=FS_A,
                    color="white" if abs(v) > 0.55 else C["ink"])
    ax.set_xticks(range(3)); ax.set_xticklabels([c[1] for c in cols_])
    ax.set_yticks(range(4)); ax.set_yticklabels([m.replace("TIDE::", "") for m in mods])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cax = axmm(fig, 68.5, 18, 2.4, 38)
    cb = fig.colorbar(im, cax=cax, ticks=[-1, 0, 1])
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=FS_K, length=2, width=0.5)
    cb.set_label("Median within-cancer ρ\n(4 cancers)", fontsize=FS_K)

    # d: Official xCell 2.0 multi-modal benchmark vs EchoAudit-Prob (69 TME types, 3 references)
    ax = axmm(fig, 96, 15, 79, 43)
    letter(fig, 83, 68.5, "d")
    title(fig, 87.2, 68.5, "Official xCell 2.0 vs EchoAudit-Prob across modalities (69 TME types)")
    refs = ["PanCancer", "TMECompendium", "BlueprintEncode"]
    s8e_piv = s8e.groupby(["Ref", "Mode"])["Parent_Frac_rho"].median().unstack()
    s8h_m = s8h.groupby("Ref")[["xCell2_Raw_rho", "xCell2_Full_rho", "EchoAuditProb2_Core_rho"]].median()
    s8i_c = s8i[s8i["Domain"] == "CPTAC6_Carc"].groupby("Ref")[["xCell2_Raw_ProtRho", "xCell2_Full_ProtRho", "EchoAuditProb2_Core_ProtRho"]].median()
    s8i_g = s8i[s8i["Domain"] == "OOD_GBM"].groupby("Ref")[["xCell2_Raw_ProtRho", "xCell2_Full_ProtRho", "EchoAuditProb2_Core_ProtRho"]].median()

    # Plot mean across 3 references as bars + individual 3 references as overlaid dots!
    mods_x2 = [
        ("46 tumors\n(parent frac.)",
         [s8e_piv.loc[r, "xCell2_RawSingscore"] for r in refs],
         [s8e_piv.loc[r, "xCell2_FullSpillover"] for r in refs],
         None),
        ("Wu 24\nreal bulk",
         [s8h_m.loc[r, "xCell2_Raw_rho"] for r in refs],
         [s8h_m.loc[r, "xCell2_Full_rho"] for r in refs],
         [s8h_m.loc[r, "EchoAuditProb2_Core_rho"] for r in refs]),
        ("CPTAC6\nproteomics",
         [s8i_c.loc[r, "xCell2_Raw_ProtRho"] for r in refs],
         [s8i_c.loc[r, "xCell2_Full_ProtRho"] for r in refs],
         [s8i_c.loc[r, "EchoAuditProb2_Core_ProtRho"] for r in refs]),
        ("OOD GBM\nproteomics",
         [s8i_g.loc[r, "xCell2_Raw_ProtRho"] for r in refs],
         [s8i_g.loc[r, "xCell2_Full_ProtRho"] for r in refs],
         [s8i_g.loc[r, "EchoAuditProb2_Core_ProtRho"] for r in refs]),
    ]
    xm = np.arange(len(mods_x2)); wm = 0.25
    meth_specs = [
        ("xCell 2.0 raw singscore", C["sky"]),
        ("xCell 2.0 full NNLS spillover", C["verm"]),
        ("EchoAudit-Prob (γ = 2, Core)", C["blue"]),
    ]
    for mi, (mlbl, v_raw, v_full, v_prob) in enumerate(mods_x2):
        series = [(j, v, c) for j, (v, c) in enumerate([(v_raw, C["sky"]), (v_full, C["verm"]), (v_prob, C["blue"])]) if v is not None]
        n_s = len(series)
        for idx_s, (j, vals, colr) in enumerate(series):
            x0 = mi + (idx_s - (n_s - 1) / 2.0) * wm
            med_v = float(np.median(vals))
            ax.bar(x0, med_v, wm * 0.88, color=colr, alpha=0.88, lw=0)
            ax.scatter(np.full(len(vals), x0) + np.array([-0.04, 0.0, 0.04]), vals,
                       s=11, color="white", edgecolors=C["ink"], lw=0.55, zorder=4)
            ax.text(x0, max(vals) + 0.025, f"{med_v:.2f}", ha="center", va="bottom",
                    fontsize=4.5, fontweight="bold" if j == 2 else "normal",
                    color=C["blue"] if j == 2 else C["ink"])
    ax.set_xticks(xm); ax.set_xticklabels([m[0] for m in mods_x2], fontsize=5.2)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.08); ax.set_yticks([0, 0.25, 0.50, 0.75, 1.0])
    ax.set_ylabel("Median parent alignment (ρ)")
    ax.legend([Patch(fc=m[1]) for m in meth_specs], [m[0] for m in meth_specs],
              loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, fontsize=4.6,
              handlelength=0.85, columnspacing=0.65, borderaxespad=0.1)
    save_fig(fig, "ExtendedData_Fig5_Clinical_Confounding_TCGA_IMvigor210_TIDE")


def main():
    print("=== Assembling Strictly 10 Extended Data Figures for NMA v1.0 ===")
    # 8 verified non-overlapping vector PDF+PNG figures mapped cleanly to ED Figs 1-5 & 7-9
    copies = [
        ("ExtendedData_Fig1_Lymphoma_Sarcoma_Spatial2026", "ExtendedData_Fig1_Lymphoma_Sarcoma_Spatial2026"),
        ("ExtendedData_Fig10_HeldOut_2020_2026_StressTest_and_OverlapCI", "ExtendedData_Fig2_OverlapBootstrap_and_HeldOutDetails"),
        ("ExtendedData_Fig9_Gavish2023_41MPs_Decomposition_and_Stripping", "ExtendedData_Fig3_Gavish2023_41MPs_and_Stripping"),
        ("Fig3_VisiumHD_TissueROI_and_Disjoint_Colocalization", "ExtendedData_Fig4_VisiumHD_ROI_and_EmptyTiles"),
        ("Fig4_Clinical_Consequences_TCGA_IMvigor210_TIDE", "ExtendedData_Fig5_Clinical_Confounding_TCGA_IMvigor210_TIDE"),
        ("ExtendedData_Fig8_Unseen54_RealBulk_and_Hierarchical_Fine12", "ExtendedData_Fig7_Unseen54_and_Hierarchical_Fine12"),
        ("Supplementary_Fig11_GatedRecovery_LOCO_BayesPrism_and_ICB6", "ExtendedData_Fig8_GatedRecovery_LOCO_BayesPrism_ICB6"),
        ("ExtendedData_Fig2_xCell_Spillover_and_11Fine_VisiumHD", "ExtendedData_Fig9_xCell_Spillover_and_FineSublineage_Spatial"),
    ]
    if NC_FIG.exists():
        for src_stem, dst_stem in copies:
            for ext in (".pdf", ".png"):
                src = NC_FIG / f"{src_stem}{ext}"
                if src.exists():
                    shutil.copy2(src, NM_FIG / f"{dst_stem}{ext}")
            print(f"  [COPIED] {dst_stem}.pdf / .png")

    build_ed3_gavish_clean()
    build_ed5_clinical_and_xcell2_clean()
    import subprocess, os
    subprocess.run([sys.executable, str(Path(__file__).with_name('generate_nm_v33_ed6.py'))],
                   env=dict(os.environ, ECHOAUDIT_ROOT=str(ROOT), NM_FIG_OUT=str(NM_FIG)), check=True)
    build_ed10_brain_deep()
    print(f"[DONE] Total Main PNGs: {len(list(NM_FIG.glob('Fig*.png')))} | Total ED PNGs: {len(list(NM_FIG.glob('ExtendedData_*.png')))}")


if __name__ == "__main__":
    main()
