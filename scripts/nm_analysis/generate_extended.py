"""Extended Data panels derived from the released source tables."""

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from plot_details import finish, queue, points
from generate_overview import T, OUT
from recovery_counts import load_table


def table(key):
    return load_table(T, key)


def save_fig(fig, stem):
    mpl.rcParams["svg.hashsalt"] = "EchoAudit"
    finish(fig)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(
            OUT / (stem + "." + ext),
            dpi=600,
            metadata={"Date": None} if ext == "svg" else None,
        )
    plt.close(fig)


MM = 1.0 / 25.4
W_MM = 180.0
C = dict(
    teal="#009E73",
    teal_l="#93D5BF",
    sky="#56B4E9",
    blue="#0072B2",
    orange="#E69F00",
    verm="#D55E00",
    verm_l="#F2B38A",
    purple="#882255",
    pink="#CC79A7",
    ink="#1F2933",
    mid="#52606D",
    grey="#8C96A3",
    grey_l="#CBD2D9",
    box="#F5F7FA",
    edge="#9AA5B1",
)
FS_T, FS_A, FS_K = 6.8, 6.2, 5.5


def apply_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
            "font.size": FS_A,
            "axes.titlesize": FS_T,
            "axes.labelsize": FS_A,
            "xtick.labelsize": FS_K,
            "ytick.labelsize": FS_K,
            "legend.fontsize": FS_K,
            "legend.frameon": False,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.linewidth": 0.7,
            "axes.edgecolor": C["ink"],
            "axes.labelcolor": C["ink"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def new_fig(h_mm: float):
    apply_style()
    fig = plt.figure(figsize=(W_MM * MM, h_mm * MM), facecolor="white")
    fig._h_mm = h_mm
    return fig


def axmm(fig, x, y, w, h):
    return fig.add_axes([x / W_MM, y / fig._h_mm, w / W_MM, h / fig._h_mm])


def letter(fig, x, y, ch):
    fig.text(
        x / W_MM,
        y / fig._h_mm,
        ch,
        fontsize=8.0,
        fontweight="bold",
        color=C["ink"],
        ha="left",
        va="top",
    )


def title(fig, x, y, txt):
    fig.text(
        x / W_MM,
        y / fig._h_mm,
        txt,
        fontsize=FS_T,
        fontweight="bold",
        color=C["ink"],
        ha="left",
        va="top",
    )


def bounded_x(ax, lo, hi, ticks, lim_hi):
    ax.set_xlim(lo, lim_hi)
    ax.set_xticks(ticks)
    ax._xbounds = (lo, hi)


def _pts_per_unit(fig, ax):
    fig.canvas.draw()
    bb = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return min(bb.width / abs(x1 - x0), bb.height / abs(y1 - y0)) * 72.0 / fig.dpi


def _short_ct(c):
    s = c.replace(".", " ")
    return (
        s.replace("Monocytes and Macrophages", "Mono / Mac")
        .replace("T cells follicular helper", "Tfh")
        .replace("Endothelial cells", "Endothelial")
        .replace("Dendritic cells", "Dendritic")
    )


def controls():
    fig = new_fig(104)
    rows = table("S3a")
    gl = (
        rows.loc[rows.Cohort.eq("DepMap_108_PureMatureBCellNeoplasms")]
        .groupby("CellType")
        .Z.median()
        .sort_values(ascending=False)
    )
    gs = (
        rows.loc[rows.Cohort.eq("DepMap_131_PureSarcomaBone")]
        .groupby("CellType")
        .Z.median()
        .sort_values(ascending=False)
    )
    sec, rc = "SpatialEcotype", "med_within_SE_crossCT_H_rho"
    sp = table("S3b").query('Cohort=="DepMap_899_PureCarcinoma"').sort_values(rc, ascending=False)

    def zbars(ax, g, native):
        cols = [C["grey_l"] if native(c) or v <= 1.65 else C["verm"] for c, v in g.items()]
        ax.barh(np.arange(len(g)), g.values, height=0.66, color=cols, lw=0)
        ax.axvline(1.65, color=C["ink"], lw=0.6, ls=(0, (3, 2)))
        ax.axvline(0, color=C["ink"], lw=0.5)
        ax.set_yticks(np.arange(len(g)))
        ax.set_yticklabels([_short_ct(c) for c in g.index])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(len(g) - 0.5, -1.3)

    ax = axmm(fig, 24, 12, 33, 78)
    letter(fig, 2, 96.5, "a")
    title(fig, 6.2, 96.5, "Lymphoma EcoTyper on pure B-cell lines")
    zbars(ax, gl, lambda c: "b.cell" in c.lower() or c.lower().startswith("b cells"))
    ax.set_xlabel("Median recovery Z")
    ax = axmm(fig, 86, 12, 30, 78)
    letter(fig, 62, 96.5, "b")
    title(fig, 66.2, 96.5, "Sarcoma EcoTyper on 131 sarcoma lines")
    zbars(ax, gs, lambda c: False)
    ax.set_xlabel("Median recovery Z")

    ax = axmm(fig, 135, 12, 42, 78)
    letter(fig, 124, 96.5, "c")
    title(fig, 128.2, 96.5, "Spatial EcoTyper in cell lines")
    v = sp[rc].to_numpy(float)
    ax.barh(np.arange(len(sp)), v, height=0.66, color=C["blue"], lw=0)
    ax.axvline(0.044, color=C["ink"], lw=0.6, ls=(0, (3, 2)))

    ax.set_yticks(np.arange(len(sp)))
    ax.set_yticklabels(sp[sec].astype(str))
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(sp) - 0.5, -1.3)
    ax.set_xlim(0, 0.62)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Within-SE NMF H ρ (DepMap, n = 899)")
    return fig


def external():
    """Compare projected signatures, their protein correlations and uncertainty estimates."""
    fig = new_fig(138)
    cp, xe, wu, u54 = [table(k) for k in ["S12f", "S12g", "S12e", "S12d"]]
    sp = table("S12c").set_index("sig_id")
    e4 = table("S6d").set_index("Contrast")

    ax = axmm(fig, 13, 82, 70, 42)
    letter(fig, 2, 131.5, "a")
    title(fig, 6.2, 131.5, "External signatures by grade")
    cp_c = cp[~cp["is_cns"]].groupby(["sig_id", "grade"])["protPar_Raw"].median().reset_index()
    xe_c = xe.groupby(["sig_id", "grade"])["Cond_Raw"].median().reset_index()
    u54_c = u54.groupby(["sig_id", "grade"])["molShare_Raw"].median().reset_index()
    mods_a = [
        ("CPTAC 6\nprot. ρ", cp_c, "protPar_Raw", 1.0),
        ("Xenium\nshare", xe_c, "Cond_Raw", 0.01),
        ("Wu 24\nreal bulk ρ", wu, "PF_Raw", 1.0),
        ("External\nRNA share", u54_c, "molShare_Raw", 1.0),
    ]
    g3 = [
        ("Grade_A", "Grade A", C["teal"]),
        ("Grade_B", "Grade B", C["sky"]),
        ("Grade_C", "Grade C", C["orange"]),
    ]
    xa = np.arange(len(mods_a))
    wa = 0.25
    for i, (_, dfm, colv, scale) in enumerate(mods_a):
        for j, (gk, _, gcol) in enumerate(g3):
            v = float(dfm.loc[dfm["grade"] == gk, colv].median()) * scale
            xp = i + (j - 1) * wa
            ax.bar(xp, v, wa * 0.90, color=gcol, lw=0)
            lbl_v = f"{v * 100:.0f}%" if i in (1, 3) else f"{v:.2f}"

    ax.set_xticks(xa)
    ax.set_xticklabels([m[0] for m in mods_a], fontsize=5.0)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.94)
    ax.set_yticks([0, 0.25, 0.50, 0.75])
    ax.set_ylabel("Median concordance / share (0–1)")
    ax.legend(
        [Patch(fc=c) for _, _, c in g3],
        [l for _, l, _ in g3],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=3,
        fontsize=4.9,
        handlelength=0.85,
        columnspacing=0.6,
    )

    ax = axmm(fig, 100, 82, 77, 42)
    letter(fig, 89, 131.5, "b")
    title(fig, 93.2, 131.5, "Parent concordance by scoring method")
    cp_cd = (
        cp[~cp["is_cns"] & cp["was_dom"].astype(bool)]
        .groupby("sig_id")[["protPar_Raw", "protPar_Resid", "protPar_Hard", "protPar_Prob2"]]
        .median()
    )
    cp_a = (
        cp[~cp["is_cns"] & (cp["grade"] == "Grade_A")]
        .groupby("sig_id")[["protPar_Raw", "protPar_Resid", "protPar_Hard", "protPar_Prob2"]]
        .median()
    )
    cp_gbm = (
        cp[cp["is_cns"]]
        .groupby("sig_id")[["protPar_Raw", "protPar_Resid", "protPar_Hard", "protPar_Prob2"]]
        .median()
    )
    u54_cd = (
        u54[u54["was_dom"].astype(bool)]
        .groupby("sig_id")[["PF_Raw", "PF_Res", "PF_Hard", "PF_Prob2"]]
        .median()
    )
    b_specs = [
        (
            f"CPTAC6\nC/D ({len(cp_cd)})",
            [
                cp_cd["protPar_Raw"].median(),
                cp_cd["protPar_Resid"].median(),
                cp_cd["protPar_Hard"].median(),
                cp_cd["protPar_Prob2"].median(),
            ],
        ),
        (
            f"CPTAC6\nA ({len(cp_a)})",
            [
                cp_a["protPar_Raw"].median(),
                cp_a["protPar_Resid"].median(),
                cp_a["protPar_Hard"].median(),
                cp_a["protPar_Prob2"].median(),
            ],
        ),
        (
            f"GBM\n({len(cp_gbm)})",
            [
                cp_gbm["protPar_Raw"].median(),
                cp_gbm["protPar_Resid"].median(),
                cp_gbm["protPar_Hard"].median(),
                cp_gbm["protPar_Prob2"].median(),
            ],
        ),
        (
            f"Wu bulk\n({len(wu)})",
            [
                wu["PF_Raw"].median(),
                wu["PF_Res"].median(),
                wu["PF_Hard"].median(),
                wu["PF_Prob2"].median(),
            ],
        ),
        (
            f"External\nC/D ({len(u54_cd)})",
            [
                u54_cd["PF_Raw"].median(),
                u54_cd["PF_Res"].median(),
                u54_cd["PF_Hard"].median(),
                u54_cd["PF_Prob2"].median(),
            ],
        ),
    ]
    xb = np.arange(len(b_specs))
    wb = 0.19
    b_cols = [C["grey"], C["orange"], C["teal"], C["blue"]]
    for i, (_, vals) in enumerate(b_specs):
        for m_i, (v, colr) in enumerate(zip(vals, b_cols)):
            xp = i + (m_i - 1.5) * wb
            ax.bar(xp, v, wb * 0.90, color=colr, lw=0)

    ax.axhline(0, color=C["ink"], lw=0.45)
    ax.set_xticks(xb)
    ax.set_xticklabels([s[0] for s in b_specs], fontsize=4.8)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(-0.14, 0.88)
    ax.set_yticks([0, 0.25, 0.50, 0.75])
    ax.set_ylabel("Median parent concordance (ρ)")
    ax.legend(
        [Patch(fc=c) for c in b_cols],
        ["Raw", "Residualized", "Hard-filtered", "Source-weighted (γ=2)"],
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.01),
        ncol=4,
        fontsize=4.5,
        handlelength=0.75,
        columnspacing=0.4,
    )

    ax = axmm(fig, 35, 14, 49, 49)
    letter(fig, 2, 70.5, "c")
    title(fig, 6.2, 70.5, "Protein concordance for individual signatures")
    spots = [
        ("ChuNatMed2023::CD4/CD8_c4_Tstr", "Chu '23 TSTR [C]"),
        ("ChuNatMed2023::CD8_c5_Tisg", "Chu '23 CD8 Tisg [C]"),
        ("ChuNatMed2023::CD8_c1_Tex", "Chu '23 CD8 Tex [A]"),
        ("DominguezCD2020::LRRC15_TGFb_CAF_11g", "Dominguez LRRC15+ [A]"),
        ("CaronniNat2023::MNPfilt_IL1B+_TAMs", "Caronni MNPfilt IL1B [A]"),
        ("CaronniNat2023::scRaw_Proliferating_TAMs", "Caronni scRaw Prolif [C]"),
        ("BillSci2023::S5_Mac_SPP1_neg_top30", "Bill '23 SPP1+ [C]"),
        ("MaSci2024::B13.Cycling GCB", "Ma '24 B13 Cycling [C]"),
        ("SimkinNG2026::MP_T_cell", "Simkin '26 MP T-cell [A]"),
    ]
    ysp = np.arange(len(spots))
    for i, (sid, lbl) in enumerate(spots):
        r = sp.loc[sid]
        cr, cp2 = float(r["cptacRaw"]), float(r["cptacP2"])
        xr, xp2 = float(r["xenRaw"]), float(r["xenP2"])
        is_c = "[C]" in lbl
        col_line = C["verm"] if is_c else C["teal"]
        dy = 0.16 if abs(cr - cp2) < 0.05 else 0
        ax.plot([cr, cp2], [i - dy, i + dy], color=col_line, lw=1.0)
        ax.scatter(cr, i - dy, s=10, facecolors="white", edgecolors=col_line, lw=0.7, zorder=3)
        ax.scatter(cp2, i + dy, s=11, color=col_line, zorder=4)

    ax.axvline(0, color=C["ink"], lw=0.45)

    ax.set_yticks(ysp)
    ax.set_yticklabels([s[1] for s in spots], fontsize=4.7)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(spots) - 0.45, -1.25)
    ax.set_xlim(-0.04, 1.15)
    ax.set_xticks([0, 0.4, 0.8])
    ax.set_xlabel("CPTAC6 parent protein ρ (open, raw; filled, source-weighted)")

    ax = axmm(fig, 120, 14, 57, 49)
    letter(fig, 89, 70.5, "d")
    title(fig, 93.2, 70.5, "Sensitivity to gene sharing (95% intervals)")
    f_specs = [
        ("C1_CPTAC6_ProtRho_GradeA_vs_GradeD", "CPTAC6 ρ (A − D)", 1.0),
        ("C2_Xenium5K_CondShare_GradeA_vs_GradeD", "Xenium5K (A − D, ÷100)", 0.01),
        ("C3_WuBreast24_RealBulk_GradeA_vs_GradeD", "Wu24 bulk ρ (A − D)", 1.0),
        ("C6b_Unseen54_MolShare_GradeA_vs_GradeD", "External share (A − D)", 1.0),
        (
            "C5_TCGA_Model1_Loss_or_flip_Dom_vs_Parent",
            "TCGA loss or flip (C/D − A/B)",
            1.0,
        ),
        (
            "C4b_ICB6_TNK164_OS_Reprod_Prob2_minus_Raw",
            "ICB6 T/NK surv (Prob2 − Raw)",
            1.0,
        ),
        ("C4b_ICB5_OSOnly_TNK164_Prob2_minus_Raw", "ICB5 OS-only (Prob2 − Raw)", 1.0),
        ("C4_ICB6_GradeA_vs_GradeD (z_raw)", "ICB6 15-pair (A − D; 19 D)", 1.0),
    ]
    yf = np.arange(len(f_specs))
    ax.axvline(0.0, color=C["ink"], lw=0.6, ls=(0, (3, 2)))
    for i, (ck, lbl, sc) in enumerate(f_specs):
        r = e4.loc[ck]
        pt = float(r["point_est"]) * sc
        disj = float(r["disjoint_J05_est"]) * sc

        for dy, pref, colr, lw, ms in [
            (-0.31, "Naive_IID", C["grey"], 0.75, 2.2),
            (-0.155, "AvgLink_J10", C["blue"], 1.15, 2.8),
            (0, "J20_Block", C["teal"], 0.95, 2.4),
            (0.155, "LibParent_Block", C["orange"], 0.95, 2.4),
        ]:
            lo, hi = float(r[f"{pref}_CI_lo"]) * sc, float(r[f"{pref}_CI_hi"]) * sc
            ax.plot([lo, hi], [i + dy, i + dy], color=colr, lw=lw, solid_capstyle="round")
            ax.scatter([pt], [i + dy], s=ms * 1.45, color=colr, lw=0, zorder=4)
        ax.scatter(
            disj,
            i + 0.31,
            s=6,
            marker="D",
            facecolors="white",
            edgecolors=C["ink"],
            lw=0.55,
            zorder=5,
        )

    ax.set_yticks(yf)
    ax.set_yticklabels([f[1] for f in f_specs], fontsize=4.7)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(f_specs) - 0.45, -0.55)
    ax.set_xlim(-0.32, 0.70)
    ax.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Contrast estimate & 95% CI")
    ax.legend(
        [
            Line2D([0], [0], color=C["grey"], lw=1.0),
            Line2D([0], [0], color=C["blue"], lw=1.3),
            Line2D([0], [0], color=C["teal"], lw=1.0),
            Line2D([0], [0], color=C["orange"], lw=1.0),
            Line2D([0], [0], marker="D", ls="none", mfc="white", mec=C["ink"], ms=3.2),
        ],
        ["Naive", "AvgJ10", "J20", "Lib×Par", "Disj. J<.05"],
        loc="lower left",
        bbox_to_anchor=(-0.44, 1.02),
        ncol=5,
        fontsize=4.3,
        handlelength=0.8,
        columnspacing=0.6,
    )
    return fig


def programs():
    e1, hits, sp26 = table("S4h"), table("S4n"), table("S4i")

    s10j = pd.read_table(
        T / "Supplementary_Table_S10j_ZeroThreshold_PosteriorWeighting_LOCO_460Sigs.tsv"
    )
    ne = e1[e1["is_non_epi"].astype(bool)].copy()
    ew_map = s10j[s10j["Method"] == "Prob_q90Env_g2"].groupby("sig_id")["MeanPostW"].mean()
    ne["ew_loco"] = ne["sig_id"].map(ew_map)

    fig = new_fig(132)

    ax = axmm(fig, 13, 76, 68, 41)
    letter(fig, 2, 126.5, "a")
    title(fig, 6.2, 126.5, "Signature variance explained by malignant programs")

    g_spec = [
        ("GRADE_A_BULK_READY", "A\nparent", C["teal"]),
        ("GRADE_B_CAUTION_CONDITIONED", "B\ncaution", C["sky"]),
        ("GRADE_C_CROSS_LINEAGE_DOMINATED", "C\ncross-lin.", C["orange"]),
        ("GRADE_C_CANCER_AUTONOMOUS_LEAK", "C\ncancer-aut.", C["verm"]),
        ("GRADE_D_SCNA_DOSAGE_ARTIFACT", "D\ncopy num.", C["purple"]),
    ]

    for i, (gk, _, colr) in enumerate(g_spec):
        sub = ne[ne["grade_full"] == gk]
        vals = sub["dm899_r2_cv36"].dropna().to_numpy()
        med = float(np.median(vals))
        q25, q75 = np.percentile(vals, [25, 75])
        fish_pct = 100.0 * float((sub["n_sig_solid36_MPs_q05"] > 0).mean())
        queue(ax, i, vals, colr, 0.4, 2.1)

        ax.bar(i, med, 0.48, facecolor="none", edgecolor=colr, lw=1.0, zorder=3)
        ax.plot([i, i], [q25, q75], color=C["ink"], lw=1.1, zorder=4)

        ax.text(
            i,
            1.04,
            f"{med:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.5,
            fontweight="bold",
        )

    ax.set_xticks(range(5))
    ax.set_xticklabels([g[1] for g in g_spec], fontsize=5.1)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 4.55)
    ax.set_ylim(-0.04, 1.17)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Cross-validated R² (36 programs)")

    ax = axmm(fig, 118, 76, 59, 41)
    letter(fig, 88, 126.5, "b")
    title(
        fig,
        92.2,
        126.5,
        "Top malignant MPs enriched in Grade C/D signatures (q < 0.05)",
    )
    cd_ids = set(ne[ne["is_fail_cd"].astype(bool)]["sig_id"])
    cd_hits = hits[hits["sig_id"].isin(cd_ids)]
    mp_cnt = (
        cd_hits.groupby(["mp_id", "mp_name", "mp_family"])
        .size()
        .reset_index(name="n_sigs")
        .sort_values(["n_sigs", "mp_id"], ascending=[False, True])
        .head(10)
    )
    fam_col = {
        "IFN/MHC-II": C["blue"],
        "EMT/MES": C["orange"],
        "Stress/Hypoxia": C["verm"],
        "Secreted": C["pink"],
        "Cell Cycle": C["purple"],
    }
    ymp = np.arange(len(mp_cnt))
    for i, r in enumerate(mp_cnt.itertuples()):
        colr = fam_col.get(r.mp_family, C["mid"])
        ax.barh(i, r.n_sigs, height=0.68, color=colr, lw=0)
        ax.text(
            r.n_sigs + 0.6,
            i,
            str(int(r.n_sigs)),
            va="center",
            ha="left",
            fontsize=4.8,
            color=C["ink"],
        )
    short_mp = [
        str(r.mp_name).replace("Interferon/MHC-II", "IFN/MHC-II").replace(" (in vitro)", " (in v.)")
        for r in mp_cnt.itertuples()
    ]
    ax.set_yticks(ymp)
    ax.set_yticklabels(short_mp, fontsize=4.9)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(mp_cnt) - 0.45, -0.55)
    ax.set_xlim(0, 38)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_xlabel("Enriched Grade C/D signatures (BH q < 0.05)")

    ax = axmm(fig, 21, 14, 62, 44)
    letter(fig, 2, 65.5, "c")
    title(fig, 6.2, 65.5, "Spatial EcoTyper overlap with malignant programs")
    se_c = (
        sp26[sp26["source"] == "SE_consensus"]
        .sort_values("pct_in_solid36_MP", ascending=False)
        .reset_index(drop=True)
    )
    yse = np.arange(len(se_c))
    for i, r in enumerate(se_c.itertuples()):
        colr = (
            C["verm"]
            if "Stress" in str(r.top_fisher_MP)
            else (
                C["blue"]
                if "Interferon" in str(r.top_fisher_MP)
                else (C["purple"] if "Hypoxia" in str(r.top_fisher_MP) else C["orange"])
            )
        )
        ax.barh(i, r.pct_in_solid36_MP, height=0.64, color=colr, lw=0)
        mp_short = (
            str(r.top_fisher_MP).split()[0]
            + " "
            + str(r.top_fisher_MP).split()[1].replace("Interferon/MHC-II", "IFN")
        )
        ax.text(
            r.pct_in_solid36_MP + 1.5,
            i,
            f"{r.pct_in_solid36_MP:.0f}% · {mp_short} (ρ={r.dm899_max_rho:.2f})",
            va="center",
            ha="left",
            fontsize=4.4,
            color=C["ink"],
        )
    ax.set_yticks(yse)
    ax.set_yticklabels(se_c["entity"].tolist(), fontsize=5.2, fontweight="bold")
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(se_c) - 0.45, -0.55)
    ax.set_xlim(0, 142)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax._xbounds = (0, 100)
    ax.set_xlabel("Genes in 36 malignant programs (%)")

    ax = axmm(fig, 102, 14, 75, 44)
    letter(fig, 88, 65.5, "d")
    title(fig, 92.2, 65.5, "Malignant programs in 453 held-out cell lines")
    ne_cd = ne[ne["is_fail_cd"].astype(bool)]
    ne_ew = ne[ne["ew_loco"] >= 0.50]
    ne_hd = ne[ne["survived_hard"].astype(bool)]
    groups_d = [
        (
            "Raw\n(all 442)",
            float(ne["pct_genes_in_solid36_MP"].median()),
            float(ne["te453_raw_r2_cv36"].median()),
            C["grey"],
        ),
        (
            "Weighted\n(all 442)",
            float(ne["te453_prob2_mp_mass_pct"].median()),
            float(ne["te453_prob2_r2_cv36"].median()),
            C["blue"],
        ),
        (
            "Weighted\nE[w]≥0.5 (275)",
            float(ne_ew["te453_prob2_mp_mass_pct"].median()),
            float(ne_ew["te453_prob2_r2_cv36"].median()),
            C["sky"],
        ),
        (
            "Hard-filtered\n(228 surv.)",
            float(ne_hd["te453_hard_mp_pct"].median()),
            float(ne_hd["te453_hard_r2_cv36"].median()),
            C["teal"],
        ),
        (
            "Grade C/D\nraw → weighted",
            float(ne_cd["te453_prob2_mp_mass_pct"].median()),
            float(ne_cd["te453_prob2_r2_cv36"].median()),
            C["purple"],
        ),
    ]
    xd = np.arange(len(groups_d))
    wd = 0.34
    for i, (_, mp_m, r2_v, colr) in enumerate(groups_d):
        if i == 4:
            r2_raw_cd = float(ne_cd["te453_raw_r2_cv36"].median())
            ax.bar(
                i - wd / 2,
                r2_raw_cd,
                wd * 0.9,
                facecolor="white",
                edgecolor=C["purple"],
                lw=0.9,
            )
            ax.bar(i + wd / 2, r2_v, wd * 0.9, color=C["purple"], lw=0)
            ax.text(
                i - wd / 2,
                r2_raw_cd + 0.02,
                f"{r2_raw_cd:.2f}",
                ha="center",
                va="bottom",
                fontsize=4.6,
                color=C["purple"],
            )
            ax.text(
                i + wd / 2,
                r2_v + 0.02,
                f"{r2_v:.2f}",
                ha="center",
                va="bottom",
                fontsize=4.6,
                color=C["purple"],
                fontweight="bold",
            )
        else:
            ax.bar(
                i - wd / 2,
                mp_m / 100.0,
                wd * 0.9,
                facecolor="white",
                edgecolor=colr,
                lw=0.75,
            )
            ax.bar(i + wd / 2, r2_v, wd * 0.9, color=colr, lw=0)
            ax.text(
                i - wd / 2,
                mp_m / 100.0 + 0.02,
                f"{mp_m:.1f}%",
                ha="center",
                va="bottom",
                fontsize=4.4,
                color=C["mid"],
            )
            ax.text(
                i + wd / 2,
                r2_v + 0.02,
                f"{r2_v:.2f}",
                ha="center",
                va="bottom",
                fontsize=4.6,
                color=colr,
                fontweight="bold",
            )
    ax.axvline(3.5, color=C["mid"], lw=0.55, ls=(0, (2, 2)))

    ax.set_xticks(xd)
    ax.set_xticklabels([g[0] for g in groups_d], fontsize=4.8)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.25, 0.5, 0.75])
    ax.set_ylabel("Held-out CV R² (solid) / MP fraction (open)")
    ax.legend(
        [Patch(fc="white", ec=C["mid"], lw=0.7), Patch(fc=C["mid"])],
        ["Program gene mass (1–4)", "Held-out R² (5, raw vs weighted)"],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=2,
        fontsize=4.6,
        handlelength=0.9,
        columnspacing=0.5,
    )
    save_fig(fig, "ExtendedData_Fig3_Gavish2023_41MPs_and_Stripping")


def tissue():
    fig = new_fig(144)
    roi8, roi56 = table("S7k"), table("S7l")

    x0, y0 = float(roi8["X"].min()), float(roi8["Y"].min())
    for d in (roi8, roi56):
        d["Xr"] = d["X"] - x0
        d["Yr"] = d["Y"] - y0
    xr = (
        min(roi8["Xr"].min(), roi56["Xr"].min()) - 1.6,
        max(roi8["Xr"].max(), roi56["Xr"].max()) + 1.6,
    )
    yr = (
        min(roi8["Yr"].min(), roi56["Yr"].min()) - 1.6,
        max(roi8["Yr"].max(), roi56["Yr"].max()) + 1.6,
    )

    ax = axmm(fig, 6, 78, 78, 56)
    ax._frame = "box"
    letter(fig, 2, 139.5, "a")
    title(fig, 6.2, 139.5, f"P1CRC tissue ROI: native 8 µm singlets (n = {len(roi8):,})")
    comp = [
        ("epithelial", "Tumor epithelium", "#CDD3DA", 0.9),
        ("stroma", "Stroma / CAF", C["orange"], 1.1),
        ("myeloid", "Myeloid", C["blue"], 1.6),
        ("T_NK", "T / NK", C["teal"], 1.6),
        ("B", "B / plasma", C["pink"], 1.6),
    ]
    for ck, cl, cc, sz in comp:
        s = roi8[roi8["Compartment"] == ck]
        ax.scatter(s["Xr"], s["Yr"], s=0.280, c=cc, lw=0, marker="s", label=cl, rasterized=True)
    ax.set_xlim(*xr)
    ax.set_ylim(*yr)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(C["grey_l"])
        sp.set_linewidth(0.5)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=5,
        markerscale=5.1,
        handletextpad=0.1,
        columnspacing=0.7,
        fontsize=FS_K,
        borderaxespad=0.1,
    )

    ax = axmm(fig, 92, 78, 70, 56)
    ax._frame = "box"
    letter(fig, 90, 139.5, "b")
    title(fig, 94.2, 139.5, "CE1 Mac S06 scores in 56 µm tiles")
    ax.set_xlim(*xr)
    ax.set_ylim(*yr)
    ax.set_aspect("equal", adjustable="box")
    # Section coordinates are slightly irregular. Keep each tile inside its local spacing.
    from scipy.spatial import cKDTree

    xy = roi56[["Xr", "Yr"]].to_numpy()
    step = cKDTree(xy).query(xy, k=2, p=np.inf)[0][:, 1]
    ms = (_pts_per_unit(fig, ax) * 0.88 * np.minimum(step, np.median(step))) ** 2
    sc = roi56["score_CE1_MacS06"]
    norm = TwoSlopeNorm(vmin=float(sc.min()), vcenter=0.0, vmax=float(sc.max()))
    h = ax.scatter(
        roi56["Xr"],
        roi56["Yr"],
        c=sc,
        s=ms,
        marker="s",
        cmap="RdBu_r",
        norm=norm,
        lw=0,
        rasterized=True,
    )
    zm = (roi56["n_myeloid"] == 0) & (roi56["anc_myeloid_umi"] == 0) & (sc >= np.quantile(sc, 0.75))
    ax.scatter(
        roi56.loc[zm, "Xr"],
        roi56.loc[zm, "Yr"],
        s=(np.sqrt(ms[zm]) - 0.49) ** 2,
        marker="s",
        facecolors="none",
        edgecolors="black",
        linewidths=0.46,
        zorder=4,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(C["grey_l"])
        sp.set_linewidth(0.5)
    ax.legend(
        [Line2D([], [], marker="s", ls="none", mfc="none", mec="black", mew=0.7, ms=4)],
        [f"Top-quartile tiles with zero myeloid singlets and anchor UMIs (n = {int(zm.sum())})"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        fontsize=FS_K,
        borderaxespad=0.1,
        handletextpad=0.3,
    )
    cax = axmm(fig, 165, 88, 2.2, 36)
    cb = fig.colorbar(h, cax=cax, ticks=[-0.4, 0, 0.5, 1.0])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=FS_K, length=2, width=0.5)
    cb.set_label("CE1 Mac S06 score (z)", fontsize=FS_K)

    ax = axmm(fig, 14, 14, 67, 47)
    letter(fig, 2, 69.5, "c")
    title(fig, 6.2, 69.5, "Single-label parent share after spatial aggregation")
    scales = ["SingleCell", "16um", "32um", "56um"]
    for i, (name, label, color) in enumerate(
        [("Grade_A", "A", "teal"), ("Grade_D", "D", "purple")]
    ):
        for j, (cfg, n) in enumerate(
            [("Orig103_3x_ZeroOverlap", 103), ("Compact56_2x_ZeroOverlap", 56)]
        ):
            q = table("S7j").query("grade==@name and config==@cfg").set_index("scale").loc[scales]
            ax.plot(
                np.arange(4) + (j - 0.5) * 0.085,
                q.Cond_pct,
                marker=["o", "s"][j],
                ls=["-", "--"][j],
                color=C[color],
                ms=3.35,
                lw=1.0,
                label=f"Grade {label}, {n} genes",
            )
    ax.set(
        xticks=range(4),
        xticklabels=["Single cell", "16", "32", "56"],
        ylim=(0, 60),
        ylabel="Parent share (%)",
        xlabel="Xenium bin size (µm)",
    )
    ax.legend(loc="upper right", fontsize=5.35, handlelength=1.6)

    cp, cs = table("S7b"), table("S7c")

    pairs = [
        (
            "EcoTyper::Monocytes/Macrophages S06",
            "EcoTyper::NK cells S03",
            "CE1: Mac S06 – NK S03",
            C["verm"],
        ),
        (
            "EcoTyper::NK cells S03",
            "EcoTyper::Neutrophils S03",
            "CE1: NK S03 – PMN S03",
            C["verm"],
        ),
        (
            "EcoTyper::Monocytes/Macrophages S06",
            "EcoTyper::Neutrophils S03",
            "CE1: Mac S06 – PMN S03",
            C["verm"],
        ),
        (
            "EcoTyper::Dendritic cells S08",
            "EcoTyper::Mast cells S05",
            "CE1: DC S08 – Mast S05",
            C["orange"],
        ),
        (
            "EcoTyper::CD4 T cells S06",
            "EcoTyper::Plasma cells S06",
            "CE7: CD4 S06 – PC S06",
            C["purple"],
        ),
        ("Bagaev::T_cells", "Bagaev::B_cells", "Control: Bagaev T – B", C["teal"]),
        (
            "Bagaev::Neutrophil_signature",
            "Bagaev::CAF",
            "Control: Bagaev PMN – CAF",
            C["teal"],
        ),
    ]
    ax = axmm(fig, 124, 13, 53, 43)
    letter(fig, 90, 69.5, "d")
    title(fig, 94.2, 69.5, "Disjoint zero-anchor co-localization (3 CRC sections)")
    pm = [("o", "P1CRC"), ("s", "P2CRC"), ("^", "P5CRC")]
    for i, (s1, s2, lbl, colr) in enumerate(pairs):
        r = cs[(cs["Sig1"] == s1) & (cs["Sig2"] == s2)].iloc[0]
        rp = cp[(cp["Sig1"] == s1) & (cp["Sig2"] == s2)]
        ax.barh(i - 0.18, r["Med_rho_All"], height=0.32, color="white", ec=C["mid"], lw=0.6)
        ax.barh(i + 0.18, r["Med_rho_DisjZeroAnc"], height=0.32, color=C["grey"], lw=0)
        for j, (m, pt) in enumerate(pm):
            v = rp.loc[rp["Patient"] == pt, "rho_DisjointZeroAnchor"]
            if len(v) and np.isfinite(v.iloc[0]):
                ax.scatter(
                    v.iloc[0],
                    i + 0.18 + (j - 1) * 0.112,
                    s=7,
                    marker=m,
                    color=C["ink"],
                    edgecolors="white",
                    lw=0.3,
                    zorder=5,
                )
    ax.axvline(0, color=C["ink"], lw=0.5)
    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels([p[2] for p in pairs])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(pairs) - 0.45, -0.55)
    ax.set_xlim(-0.12, 0.85)
    ax.set_xticks([0, 0.4, 0.8])
    ax.set_xlabel("56 µm tile Spearman ρ")
    l1 = ax.legend(
        [Patch(fc="white", ec=C["mid"], lw=0.6), Patch(fc=C["grey"], ec="none")],
        ["All 56 µm tiles", "Zero-singlet, zero-anchor tiles"],
        loc="lower left",
        bbox_to_anchor=(-0.62, 1.07),
        ncol=2,
        handlelength=1.0,
        borderaxespad=0,
        fontsize=FS_K,
    )
    ax.add_artist(l1)
    ax.legend(
        [Line2D([], [], marker=m, ls="none", color=C["ink"], ms=3.2) for m, _ in pm],
        [p for _, p in pm],
        loc="lower left",
        bbox_to_anchor=(-0.62, 1.0),
        ncol=3,
        handlelength=0.8,
        borderaxespad=0,
        fontsize=FS_K,
    )
    return fig


def clinical():
    """Compare clinical endpoints and reference scores in Extended Data Fig. 5."""
    cox = pd.read_table(
        T / "Supplementary_Table_S9a_TCGA_Unified_CompleteCase_Cox_HR_95CI_527Sigs.tsv"
    ).set_index("sig_id")
    t20 = pd.read_table(T / "Supplementary_Table_S9d_IMvigor210_Top20_Raw_BOR_Artifact_Audit.tsv")
    imv_cc = pd.read_table(
        T / "Supplementary_Table_S9k_IMvigor210_Top20_CompleteCase_n272_OS.tsv"
    ).set_index("sig_id")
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

    sigs = [
        ("TIDE::MDSC", "TIDE MDSC", 1),
        ("EcoTyper::Monocytes/Macrophages S06", "CE1 Mac S06", 1),
        ("SpatialEcoTyper2026::SE8_consensus", "Spatial SE8", 1),
        ("EcoTyper::NK cells S03", "CE1 NK S03", 1),
        ("EcoTyper::Monocytes/Macrophages S08", "CE7 Mac S08", 1),
        ("EcoTyper::Plasma cells S06", "CE7 PC S06", 1),
        ("TIDE::Dysfunction", "TIDE Dysfunction", 1),
        ("Bagaev::T_cells", "Bagaev T cells", 0),
        ("EcoTyper::CD8 T cells S03", "CE9 CD8 S03", 0),
        ("Bagaev::CAF", "Bagaev CAF", 0),
        ("TIDE::CAF", "TIDE CAF", 0),
    ]
    ax = axmm(fig, 26, 82, 51, 45)
    letter(fig, 2, 140.5, "a")
    title(fig, 6.2, 140.5, "TCGA hazard ratios under non-parent adjustment")
    ax.axvline(1.0, color=C["ink"], lw=0.6, ls=(0, (3, 2)))
    ax.axhline(6.5, color=C["grey_l"], lw=0.5)
    for i, (sid, lbl, bad) in enumerate(sigs):
        r = cox.loc[sid]
        colr = C["verm"] if bad else C["teal"]
        ax.errorbar(
            r["M0_HR"],
            i - 0.17,
            xerr=[[r["M0_HR"] - r["M0_CI_lo"]], [r["M0_CI_hi"] - r["M0_HR"]]],
            fmt="o",
            ms=3.2,
            mfc="white",
            mec=colr,
            mew=0.8,
            ecolor=colr,
            elinewidth=0.7,
            capsize=0,
        )
        ax.errorbar(
            r["M1_HR"],
            i + 0.17,
            xerr=[[r["M1_HR"] - r["M1_CI_lo"]], [r["M1_CI_hi"] - r["M1_HR"]]],
            fmt="s",
            ms=3.0,
            mfc=colr,
            mec=colr,
            ecolor=colr,
            elinewidth=0.9,
            capsize=0,
        )

    ax.set_yticks(range(len(sigs)))
    ax.set_yticklabels([s[1] for s in sigs])
    for t, (_, _, bad) in zip(ax.get_yticklabels(), sigs):
        t.set_color(C["verm"] if bad else C["teal"])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(sigs) - 0.4, -0.6)
    ax.set_xlim(0.64, 1.65)
    ax.set_xticks([0.8, 1.0, 1.2, 1.4, 1.6])
    ax.set_xlabel("OS hazard ratio per SD (95% CI; n = 8,086)")
    ax.legend(
        [
            Line2D(
                [],
                [],
                marker="o",
                ls="none",
                mfc="white",
                mec=C["mid"],
                mew=0.8,
                ms=3.4,
            ),
            Line2D([], [], color=C["verm"], lw=1.2),
            Line2D([], [], marker="s", ls="none", mfc=C["mid"], mec=C["mid"], ms=3.2),
            Line2D([], [], color=C["teal"], lw=1.2),
        ],
        [
            "Model 0, univariate",
            "Flagged signatures",
            "Model 1, non-parent adj.",
            "Reference signatures",
        ],
        loc="lower left",
        bbox_to_anchor=(-0.46, 1.02),
        ncol=2,
        borderaxespad=0.1,
        handlelength=1.0,
        columnspacing=0.8,
        fontsize=FS_K,
    )

    pick = [1, 2, 3, 6, 7, 8, 10, 14, 15, 19]
    sub = t20[t20["Raw_BOR_Rank"].isin(pick)].sort_values("Raw_BOR_Rank").reset_index(drop=True)
    short = {
        "xCell::Th1 cells": "xCell Th1",
        "TangCell2023::CD56dimCD16hi-c5-MKI67_top50": "Tang NK MKI67",
        "YangCell2024::c15_cycling_ASC": "Yang cycling ASC",
        "xCell::Tgd cells": "xCell Tgd",
        "MaPCTAM::Prolif-TAMs": "Ma Prolif-TAM",
        "EcoTyper::Plasma cells S06": "CE7 PC S06 (OS #1)",
        "EcoTyperLymphoma::T.cells.CD4 S01": "Lymphoma CD4 S01",
        "Charoentong2017::Activated CD4 T cell": "Charoentong act. CD4",
        "Danaher2017::NK_cells": "Danaher NK",
        "EcoTyper::Monocytes/Macrophages S08": "CE7 Mac S08",
    }
    ax = axmm(fig, 115, 82, 43, 50)
    letter(fig, 83, 140.5, "b")
    title(fig, 87.2, 140.5, "IMvigor210 top-20 raw BOR predictors (18/20 Grade C/D)")
    for i, r in sub.iterrows():
        colr = GRADE_COL.get(r["EchoAudit_Grade"], C["grey"])
        z_unadj_272 = (
            float(imv_cc.loc[r["sig_id"], "OS_Z_n272_unadj"])
            if r["sig_id"] in imv_cc.index
            else -float(r["OS_Z_Raw"])
        )
        z_tmb_272 = (
            float(imv_cc.loc[r["sig_id"], "OS_Z_n272_TMBadj"])
            if r["sig_id"] in imv_cc.index
            else -float(r["OS_TMBadj_Z_Raw"])
        )
        ax.barh(i - 0.18, z_unadj_272, height=0.32, color="white", ec=colr, lw=0.8)
        ax.barh(i + 0.18, z_tmb_272, height=0.32, color=colr, lw=0)
        ax.text(
            1.04,
            i,
            f"{r['BOR_AUROC_Raw']:.2f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=FS_K,
        )
    ax.text(
        1.04,
        -0.95,
        "AUROC",
        transform=ax.get_yaxis_transform(),
        va="center",
        ha="left",
        fontsize=FS_K,
        color=C["mid"],
    )
    ax.axvline(1.96, color=C["mid"], lw=0.6, ls=(0, (3, 2)))

    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels(
        [
            f"#{int(r.Raw_BOR_Rank)} {short.get(r.sig_id, r.sig_id)} [{gl.get(r.EchoAudit_Grade, '?')}]"
            for r in sub.itertuples()
        ],
        fontsize=5.6,
    )
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(sub) - 0.45, -1.4)
    ax.set_xlim(0, 4.5)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel("OS strength, −Wald Z (same n = 272)")
    ax.legend(
        [Patch(fc="white", ec=C["mid"], lw=0.8), Patch(fc=C["mid"], ec="none")],
        ["Unadj. OS (n = 272)", "TMB-adjusted OS (n = 272)"],
        loc="lower left",
        bbox_to_anchor=(-0.62, 1.0),
        ncol=2,
        handlelength=1.0,
        borderaxespad=0.1,
        fontsize=FS_K,
    )

    mods = ["TIDE::MDSC", "TIDE::CAF", "TIDE::TAM M2", "TIDE::Dysfunction"]
    cols_ = [
        ("rho_epithelial", "Epithelial /\nproliferative"),
        ("rho_stroma", "Stroma"),
        ("rho_T_NK", "T/NK"),
    ]
    M = (
        td[td["TIDE_score"].isin(mods)]
        .groupby("TIDE_score")[[c for c, _ in cols_]]
        .median()
        .loc[mods]
    )
    ax = axmm(fig, 24, 14, 42, 46)
    letter(fig, 2, 68.5, "c")
    title(fig, 6.2, 68.5, "Within-cancer stratified official TIDE audit")
    im = ax.imshow(
        M.to_numpy(),
        alpha=0.62,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1),
        aspect="auto",
    )
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iat[i, j]
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=FS_A,
                color="white" if abs(v) > 0.55 else C["ink"],
            )
    ax.set_xticks(range(3))
    ax.set_xticklabels([c[1] for c in cols_])
    ax.set_yticks(range(4))
    ax.set_yticklabels([m.replace("TIDE::", "") for m in mods])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cax = axmm(fig, 68.5, 18, 2.4, 38)
    cb = fig.colorbar(im, cax=cax, ticks=[-1, 0, 1])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=FS_K, length=2, width=0.5)
    cb.set_label("Median within-cancer ρ\n(4 cancers)", fontsize=FS_K)

    ax = axmm(fig, 96, 15, 79, 43)
    letter(fig, 83, 68.5, "d")
    title(
        fig,
        87.2,
        68.5,
        "Official xCell 2.0 vs source-weighted scores (69 TME types)",
    )
    refs = ["PanCancer", "TMECompendium", "BlueprintEncode"]
    s8e_piv = s8e.groupby(["Ref", "Mode"])["Parent_Frac_rho"].median().unstack()
    s8h_m = s8h.groupby("Ref")[
        ["xCell2_Raw_rho", "xCell2_Full_rho", "EchoAuditProb2_Core_rho"]
    ].median()
    s8i_c = (
        s8i[s8i["Domain"] == "CPTAC6_Carc"]
        .groupby("Ref")[
            ["xCell2_Raw_ProtRho", "xCell2_Full_ProtRho", "EchoAuditProb2_Core_ProtRho"]
        ]
        .median()
    )
    s8i_g = (
        s8i[s8i["Domain"] == "OOD_GBM"]
        .groupby("Ref")[
            ["xCell2_Raw_ProtRho", "xCell2_Full_ProtRho", "EchoAuditProb2_Core_ProtRho"]
        ]
        .median()
    )

    mods_x2 = [
        (
            "46 tumors\n(parent frac.)",
            [s8e_piv.loc[r, "xCell2_RawSingscore"] for r in refs],
            [s8e_piv.loc[r, "xCell2_FullSpillover"] for r in refs],
            None,
        ),
        (
            "Wu 24\nreal bulk",
            [s8h_m.loc[r, "xCell2_Raw_rho"] for r in refs],
            [s8h_m.loc[r, "xCell2_Full_rho"] for r in refs],
            [s8h_m.loc[r, "EchoAuditProb2_Core_rho"] for r in refs],
        ),
        (
            "CPTAC6\nproteomics",
            [s8i_c.loc[r, "xCell2_Raw_ProtRho"] for r in refs],
            [s8i_c.loc[r, "xCell2_Full_ProtRho"] for r in refs],
            [s8i_c.loc[r, "EchoAuditProb2_Core_ProtRho"] for r in refs],
        ),
        (
            "OOD GBM\nproteomics",
            [s8i_g.loc[r, "xCell2_Raw_ProtRho"] for r in refs],
            [s8i_g.loc[r, "xCell2_Full_ProtRho"] for r in refs],
            [s8i_g.loc[r, "EchoAuditProb2_Core_ProtRho"] for r in refs],
        ),
    ]
    xm = np.arange(len(mods_x2))
    wm = 0.25
    meth_specs = [
        ("xCell 2.0 raw singscore", C["grey"]),
        ("xCell 2.0 full NNLS spillover", C["sky"]),
        ("Source-weighted (γ = 2, core)", C["blue"]),
    ]
    for mi, (mlbl, v_raw, v_full, v_prob) in enumerate(mods_x2):
        series = [
            (j, v, c)
            for j, (v, c) in enumerate(
                [(v_raw, C["grey"]), (v_full, C["sky"]), (v_prob, C["blue"])]
            )
            if v is not None
        ]
        n_s = len(series)
        for idx_s, (j, vals, colr) in enumerate(series):
            x0 = mi + (idx_s - (n_s - 1) / 2.0) * wm
            med_v = float(np.median(vals))
            ax.bar(x0, med_v, wm * 0.88, color=colr, alpha=0.88, lw=0)
            ax.scatter(
                x0 + np.array([-0.075, 0, 0.075]),
                vals,
                s=6,
                color="white",
                edgecolors=C["ink"],
                lw=0.54,
                zorder=4,
            )

            ax.text(
                x0,
                max(vals) + 0.025,
                f"{med_v:.2f}",
                ha="center",
                va="bottom",
                fontsize=4.5,
                fontweight="bold" if j == 2 else "normal",
                color=C["blue"] if j == 2 else C["ink"],
            )
    ax.set_xticks(xm)
    ax.set_xticklabels([m[0] for m in mods_x2], fontsize=5.2)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1.0])
    ax.set_ylabel("Median parent alignment (ρ)")
    ax.legend(
        [Patch(fc=m[1]) for m in meth_specs],
        [m[0] for m in meth_specs],
        loc="lower center",
        bbox_to_anchor=(0.48, 1.01),
        ncol=2,
        fontsize=4.6,
        handlelength=0.85,
        columnspacing=0.65,
        borderaxespad=0.1,
    )
    save_fig(fig, "ExtendedData_Fig5_Clinical_Confounding_TCGA_IMvigor210_TIDE")


def hierarchy():
    fig = new_fig(126)

    c3a = table("S10m")
    ax = axmm(fig, 13, 73, 70, 39)
    letter(fig, 2, 119.5, "a")
    title(fig, 6.2, 119.5, "Parent fractions in 54 external tumors")
    cohs = [
        ("Breast", "Breast\n(n = 26)"),
        ("LUAD_Ext", "LUAD ext.\n(n = 11)"),
        ("HCC", "HCC liver\n(n = 10)"),
        ("ccRCC", "ccRCC kidney\n(n = 7)"),
    ]
    xc = np.arange(len(cohs))
    wc = 0.24
    dom3 = c3a[c3a["was_dom"].astype(bool)]
    for i, (ck, _) in enumerate(cohs):
        sub = dom3[dom3["cohort"] == ck]
        vr = float(sub["PF_Raw"].median())
        vo = float(sub["PF_Res"].median())
        vp = float(sub["PF_Prob2"].median())
        ax.bar(i - wc, vr, wc * 0.90, color=C["grey"], lw=0)
        ax.bar(i, vo, wc * 0.90, color=C["orange"], lw=0)
        ax.bar(i + wc, vp, wc * 0.90, color=C["blue"], lw=0)

    ax.set_xticks(xc)
    ax.set_xticklabels([c[1] for c in cohs], fontsize=5.3)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.3, 0.6, 0.9])
    ax.set_ylabel("Parent-fraction ρ (235 dom. sigs)")
    ax.legend(
        [Patch(fc=C["grey"]), Patch(fc=C["orange"]), Patch(fc=C["blue"])],
        ["Raw", "Residualized", "Source-weighted (γ = 2)"],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=3,
        fontsize=4.8,
        handlelength=0.8,
        columnspacing=0.45,
    )

    ax = axmm(fig, 100, 73, 77, 39)
    letter(fig, 89, 119.5, "b")
    title(fig, 93.2, 119.5, "Parent assignment with equal weights per cancer type")
    a = table("S6b")
    b = table("S6c").query("parent!='Neutrophil'")
    vals = [a.fail_unw46, a.fail_eq4, b.dom46_umi, b.dom_eq4_umi, b.dom_eq7_umi]
    labels = ["Rank, 46", "Rank, 4 types", "UMI, 46", "UMI, 4 types", "UMI, 7 types"]
    for j, (q, color) in enumerate(zip(vals, ["blue", "teal", "blue", "teal", "sky"])):
        h = 100 * q.mean()
        ax.bar(j, h, 0.67, color=C[color])
        ax.text(j, h + 2, f"{h:.1f}%", ha="center", va="bottom", size=5.35)
    ax.axvline(1.5, color=C["mid"], ls="--", lw=0.5)
    ax.set(
        xticks=range(5),
        xticklabels=[f"{label}\n{q.sum()}/{len(q)}" for label, q in zip(labels, vals)],
        ylabel="Non-parent leads (%)",
        ylim=(0, 90),
    )

    h12 = table("S10o")
    h12_ab = h12[h12["grade"].isin(["Grade_A", "Grade_B"])]
    ax = axmm(fig, 13, 14, 70, 40)
    letter(fig, 2, 61.5, "c")
    title(fig, 6.2, 61.5, "Fine-lineage assignment in 45 tumors")
    cats = [
        ("Fine-12 Rank-1\nAll 357 sigs", h12, "fk", False),
        ("Fine-12 Rank-1\nGrade A+B (139)", h12_ab, "fk", False),
        ("Sibling leads\nAll broad-Rk1", h12, "sh", True),
        ("Sibling leads\nGr. A+B broad-Rk1", h12_ab, "sh", True),
    ]
    xh = np.arange(len(cats))
    wh = 0.24
    for i, (_, sub, metric, cond_b) in enumerate(cats):
        vals = []
        for sfx_b, sfx_m in [
            ("bk0", f"{metric}0"),
            ("bk6_g2", f"{metric}6_g2"),
            ("bkh_g2", f"{metric}h_g2"),
        ]:
            s_use = sub[sub[sfx_b] == 1.0] if cond_b else sub
            vals.append(100.0 * float(s_use[sfx_m].mean()))
        cols_h = [C["grey"], C["blue"], C["teal"]]
        for mi, (v, col_i) in enumerate(zip(vals, cols_h)):
            xp = i + (mi - 1) * wh
            ax.bar(xp, v, wh * 0.90, color=col_i, lw=0)
            ax.text(
                xp,
                v + 1.8,
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=4.6,
                color=col_i,
                fontweight="bold" if mi == 2 else "normal",
            )
    ax.axvline(1.5, color=C["mid"], lw=0.65, ls=(0, (3, 2)))

    ax.set_xticks(xh)
    ax.set_xticklabels([c[0] for c in cats], fontsize=4.9)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Organ–signature tests (%)")
    ax.legend(
        [Patch(fc=C["grey"]), Patch(fc=C["blue"]), Patch(fc=C["teal"])],
        [
            "Raw",
            "Source-weighted (C6)",
            "Fine-12 weighted",
        ],
        loc="lower left",
        bbox_to_anchor=(-0.04, 1.01),
        ncol=3,
        fontsize=4.8,
        handlelength=0.8,
        columnspacing=0.45,
    )

    ax = axmm(fig, 114, 14, 63, 40)
    letter(fig, 89, 61.5, "d")
    title(fig, 93.2, 61.5, "Per-sublineage Fine-12 Rank-1 (10 sublineages; γ = 2)")
    ft_agg = (
        h12.groupby("fine_type")
        .agg(
            fk0=("fk0", "mean"),
            fk6=("fk6_g2", "mean"),
            fkh=("fkh_g2", "mean"),
            rs6=("rs6_g2", "median"),
            rsh=("rsh_g2", "median"),
            n=("sig_id", "count"),
        )
        .sort_values("fkh", ascending=False)
    )
    yf = np.arange(len(ft_agg))
    for i, (ft, r) in enumerate(ft_agg.iterrows()):
        v0, v6, vh = 100.0 * r["fk0"], 100.0 * r["fk6"], 100.0 * r["fkh"]
        for u, shift, symbol, color in zip(
            [v0, v6, vh],
            [-0.297, 0, 0.297],
            ["o", "s", "D"],
            ["grey", "blue", "teal"],
        ):
            ax.scatter(u, i + shift, s=5.7, color=C[color], marker=symbol, zorder=4, lw=0)
        ax.plot([v0, v6, vh], [i - 0.297, i, i + 0.297], lw=0.8, c=C["grey"], zorder=2)

    ax.set_yticks(yf)
    ax.set_yticklabels(
        [f"{ft.replace('_', ' ')} ({int(ft_agg.loc[ft, 'n'])})" for ft in ft_agg.index],
        fontsize=5.0,
    )
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(ft_agg) - 0.34, -0.66)
    ax.set_xlim(-4, 103)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Leave-one-organ-out Fine-12 Rank-1 (%)")
    ax.legend(
        [
            Line2D([0], [0], marker="o", color="w", mfc=C["grey"], ms=4),
            Line2D([0], [0], marker="s", color="w", mfc=C["blue"], ms=4),
            Line2D([0], [0], marker="D", color="w", mfc=C["teal"], ms=4),
        ],
        ["Raw", "Source-weighted (C6)", "Fine-12 weighted"],
        loc="lower left",
        bbox_to_anchor=(-0.22, 1.01),
        ncol=3,
        fontsize=4.7,
        handletextpad=0.25,
        columnspacing=0.45,
    )
    return fig


def gating():
    """Show coverage, held-out scores, deconvolution and study-specific survival estimates."""

    fig = new_fig(148)

    ax = axmm(fig, 28, 86, 56, 44)
    letter(fig, 2, 141.0, "a")
    title(fig, 6.2, 141.0, "Two-stage recovery among eligible states")
    dg = table("S3e")
    loco_ab = table("S3i")
    pdo = table("S3j").set_index("Cohort").loc["PDO_Passaged_n28"]

    def count(text):
        k, n = map(int, text.split()[0].split("/"))
        return (100 * k / n, k, n)

    def _get_v15(coh, m):
        r = dg[(dg["Cohort"] == coh) & (dg["Method"] == m)].iloc[0]
        denom = int(r["N_Total63"]) if m == "1_Original_EcoTyper" else int(r["N_Testable21"])
        pct = (
            float(r["Pass_of_63_pct"])
            if m == "1_Original_EcoTyper"
            else float(r["Pass_of_Testable21_pct"])
        )
        return pct, int(r["N_Pass"]), denom

    def _get_loco(ev, coh, m):
        r = loco_ab[
            (loco_ab["Eval_Set"] == ev) & (loco_ab["Cohort"] == coh) & (loco_ab["Method"] == m)
        ].iloc[0]
        denom = int(r["N_Total"]) if m == "Original_EcoTyper" else int(r["N_Testable"])
        pct = (
            float(r["Pass_of_Total_pct"])
            if m == "Original_EcoTyper"
            else float(r["Pass_of_Testable_pct"])
        )
        return pct, int(r["N_Pass"]), denom

    rows_5a = [
        (
            "DepMap lines (899)",
            _get_v15("DepMap_PureCarc_n899", "1_Original_EcoTyper"),
            _get_v15("DepMap_PureCarc_n899", "3_EchoPurge_NMF_Ungated"),
            _get_v15("DepMap_PureCarc_n899", "5_DualGated_AnchorBP_EchoPurge_NMF"),
        ),
        (
            "In-vivo PDX (93)",
            _get_v15("PDX_InVivo_GSE183187_n93", "1_Original_EcoTyper"),
            _get_v15("PDX_InVivo_GSE183187_n93", "3_EchoPurge_NMF_Ungated"),
            _get_v15("PDX_InVivo_GSE183187_n93", "5_DualGated_AnchorBP_EchoPurge_NMF"),
        ),
        (
            "Bladder PDOs (28)",
            count(pdo.Official_NonEpi),
            count(pdo.Ungated_Pass),
            count(pdo.Gated_Pass),
        ),
        (
            "Ablated, LOCO (46)",
            _get_loco("All46_Strict4FoldConsensus", "Ablated", "Original_EcoTyper"),
            _get_loco("All46_Strict4FoldConsensus", "Ablated", "Ungated_Purify"),
            _get_loco("All46_Strict4FoldConsensus", "Ablated", "DualGated_StrictLOCO"),
        ),
        (
            "Intact, LOCO (46)",
            _get_loco("All46_Strict4FoldConsensus", "Intact", "Original_EcoTyper"),
            _get_loco("All46_Strict4FoldConsensus", "Intact", "Ungated_Purify"),
            _get_loco("All46_Strict4FoldConsensus", "Intact", "DualGated_StrictLOCO"),
        ),
        (
            "IMvigor210 (348)*",
            _get_v15("IMvigor210_Urothelial_n348", "1_Original_EcoTyper"),
            _get_v15("IMvigor210_Urothelial_n348", "3_EchoPurge_NMF_Ungated"),
            _get_v15("IMvigor210_Urothelial_n348", "5_DualGated_AnchorBP_EchoPurge_NMF"),
        ),
    ]
    ypos = [0, 0.92, 1.84, 2.76, 4.02, 4.94]
    offs = [-0.275, 0.0, 0.275]
    mcols = [C["verm"], C["teal_l"], C["teal"]]
    for (lbl, r0, r1, r2), yc in zip(rows_5a, ypos):
        for (pct, k, d), o, colr in zip([r0, r1, r2], offs, mcols):
            ax.barh(yc + o, pct, height=0.20, color=colr, lw=0)
            ax.text(pct + 2.0, yc + o, f"{k}/{d}", va="center", ha="left", fontsize=5.1)
    ax.axhline(3.22, color=C["grey_l"], lw=0.5)
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[0] for r in rows_5a], fontsize=5.3)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(5.40, -0.75)
    bounded_x(ax, 0, 100, [0, 50, 100], 126)
    ax.set_xlabel("Passing states (% of testable, *B gate closed in IMvigor210)")
    ax.legend(
        [Patch(fc=C["verm"]), Patch(fc=C["teal_l"]), Patch(fc=C["teal"])],
        ["EcoTyper (/63)", "Purified ungated", "Gated recovery"],
        loc="lower left",
        bbox_to_anchor=(-0.44, 1.01),
        ncol=3,
        handlelength=0.85,
        columnspacing=0.6,
        fontsize=5.2,
    )

    bm = table("S10a")
    sub = bm[bm["Scope"] == "Matched_EchoPurge_Surviving"].set_index("Method")
    prob_loco = table("S10j")
    p_g2 = prob_loco[(prob_loco["in_192"].astype(bool)) & (prob_loco["Method"] == "Prob_q90Env_g2")]
    meths = [
        ("Raw", "Raw", C["grey"]),
        ("PurityProlifResid_RNA", "Residualized", C["orange"]),
        ("DepMapOnly", "DepMap", "#DCCFEA"),
        ("SafeTME_Style", "SafeTME", "#B09AD3"),
        ("Tirosh_Style", "scRNA", "#7460A8"),
        ("SizeMatched_RandomParent", "Rand. par.", "#F0C6DA"),
        ("EchoPurge", "Hard-filtered", C["teal"]),
        ("EchoAudit_Prob", "Source-weighted", C["blue"]),
    ]
    mets = [
        ("LOCO_Shapley_pct", "LOCO\nShapley", 0.01),
        ("LOCO_Rank1_pct", "LOCO\nrank-1", 0.01),
        ("WithinCancer_ParentFrac_rho", "Parent\nabund. ρ", 1.0),
        ("WithinCancer_Partial_rho", "Partial\nstate ρ", 1.0),
    ]
    ax = axmm(fig, 105, 86, 72, 44)
    letter(fig, 92, 141.0, "b")
    title(fig, 96.2, 141.0, "Leave-one-cancer-out comparison (192 signatures)")
    x = np.arange(len(mets))
    w = 0.105
    for mi, (mk_, ml, mc) in enumerate(meths):
        vals = (
            [
                np.nan,
                np.nan,
                float(p_g2["ParentFrac"].median()),
                float(p_g2["Partial"].median()),
            ]
            if mk_ == "EchoAudit_Prob"
            else [
                float(sub.loc[mk_, c]) * sc if pd.notna(sub.loc[mk_, c]) else np.nan
                for c, _, sc in mets
            ]
        )
        xo = x + (mi - 3.5) * w
        for xi, v in zip(xo, vals):
            if np.isfinite(v):
                ax.bar([xi], [v], w * 0.9, color=mc, lw=0)
    ax.axvline(1.5, color=C["grey_l"], lw=0.6, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in mets])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("Score (n = 192)")
    ax.legend(
        [Patch(fc=m[2]) for m in meths],
        [m[1] for m in meths],
        loc="lower left",
        bbox_to_anchor=(-0.15, 1.01),
        ncol=4,
        handlelength=0.7,
        columnspacing=0.45,
        fontsize=4.7,
    )

    bp = table("S11b")
    hij = bp[bp["survives_all_valid_folds"] & bp["was_cross_lineage_dominated"]]
    b12 = table("S11e")
    b12 = b12[b12["survived_EchoPurge"]]

    def f12(ct=None):
        d = b12 if ct is None else b12[b12["Fine_CellType"] == ct]
        return [
            d[c].median()
            for c in (
                "rho_RawBulk_vs_FineTruth",
                "rho_RawBP12_Z1_vs_FineTruth",
                "rho_EchoPurgeBulk_vs_FineTruth",
                "rho_EchoPurgeBP12_Z1_vs_FineTruth",
            )
        ], len(d)

    coarse = [
        hij[c].median()
        for c in (
            "withinCancer_RawBulk_vs_FixedOrig",
            "withinCancer_RawBP_Z1_vs_FixedOrig",
            "withinCancer_LOCOEchoPurgeBulk_vs_FixedOrig",
            "withinCancer_LOCOEchoPurgeBP_Z1_vs_FixedOrig",
        )
    ]
    groups = [(f"Coarse\n({len(hij)})", coarse)]
    for ct, nm in [
        ("CD8_T", "CD8 T"),
        ("CD4_T", "CD4 T"),
        ("B_cell", "B cell"),
        (None, "all"),
    ]:
        v, n = f12(ct)
        groups.append((f"Fine-12\n{nm} ({n})", v))
    strat = [
        ("Raw bulk", C["verm_l"]),
        ("Raw + BP", C["verm"]),
        ("Purified bulk", C["teal_l"]),
        ("Purified + BP", C["teal"]),
    ]
    ax = axmm(fig, 13, 14, 71, 46)
    letter(fig, 2, 70.0, "c")
    title(fig, 6.2, 70.0, "Fixed-target correlations with BayesPrism")
    x = np.arange(len(groups))
    w = 0.19
    for si, (sl, sc) in enumerate(strat):
        vals = [g[1][si] for g in groups]
        xo = x + (si - 1.5) * w
        ax.bar(xo, vals, w * 0.92, color=sc, lw=0)
        if si == 3:
            for xi, v in zip(xo, vals):
                ax.text(
                    xi,
                    v + 0.02,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.1,
                    color=C["teal"],
                )
    ax.axvline(0.5, color=C["grey_l"], lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=5.2)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("Fixed-truth state ρ")
    ax.legend(
        [Patch(fc=s[1]) for s in strat],
        [s[0] for s in strat],
        loc="lower left",
        bbox_to_anchor=(-0.06, 1.02),
        ncol=4,
        handlelength=0.8,
        columnspacing=0.5,
        fontsize=4.9,
    )

    s9j = pd.read_table(
        T / "Supplementary_Table_S9j_ICB_6Trials_StrictLOCO_LeaveOneOut_Sensitivity.tsv"
    )
    ax = axmm(fig, 114, 14, 63, 46)
    letter(fig, 92, 70.0, "d")
    title(fig, 96.2, 70.0, "Survival associations by study subset")
    sub_j = s9j.iloc[:7].copy()
    labels_j = [
        "All 6 (5 OS+1 PFS)",
        "5 OS only (no PFS)",
        "Omit IMvigor210",
        "Omit Rose",
        "Omit Liu",
        "Omit Riaz",
        "Omit Hugo",
    ]
    yj = np.arange(len(labels_j))
    ax.barh(
        yj - 0.18,
        sub_j["Raw_hits"],
        height=0.32,
        color="white",
        ec=C["mid"],
        lw=0.8,
        label="Raw",
    )
    ax.barh(
        yj + 0.18,
        sub_j["Prob_StrictLOCO_hits"],
        height=0.32,
        color=C["blue"],
        lw=0,
        label="Source-weighted (LOCO)",
    )
    for i, (r_h, p_h) in enumerate(zip(sub_j["Raw_hits"], sub_j["Prob_StrictLOCO_hits"])):
        ax.text(
            max(r_h, p_h) + 2.5,
            i,
            f"{int(r_h)}→{int(p_h)}",
            va="center",
            ha="left",
            fontsize=4.8,
            color=C["ink"],
        )
    ax.set_yticks(yj)
    ax.set_yticklabels(labels_j, fontsize=5.1)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(labels_j) - 0.45, -0.55)
    ax.set_xlim(0, 140)
    ax.set_xticks([0, 40, 80, 120])
    ax.set_xlabel("T/NK signatures with Stouffer Meta-Z ≥ 1.96 (of 164)")
    ax.legend(loc="upper right", fontsize=4.8, handlelength=0.9)
    return fig


def within_lineage():
    fig = new_fig(100)
    xc, sf, sc = table("S8c"), table("S10g"), table("S10f")

    h = xc[xc["was_cross_lineage_dominated"]]
    ax = axmm(fig, 13, 16, 40, 62)
    letter(fig, 2, 92.5, "a")
    title(fig, 6.2, 92.5, "xCell spillover compensation vs purification")
    cats = ["Fixed-truth\nstate ρ", "Parent\nfraction ρ", "Epithelial\nleak |ρ|"]
    v = {
        "Raw xCell": (
            [
                h["rho_RawXCell_vs_FixedTruth"].median(),
                h["rho_RawXCell_vs_ParentFrac"].median(),
                h["abs_rho_RawXCell_Epi"].median(),
            ],
            C["grey"],
        ),
        "xCell spillover-comp.": (
            [
                h["rho_SpillCompXCell_vs_FixedTruth"].median(),
                h["rho_SpillCompXCell_vs_ParentFrac"].median(),
                h["abs_rho_SpillCompXCell_Epi"].median(),
            ],
            C["sky"],
        ),
        "Hard-filtered": (
            [
                h["rho_EchoPurge_vs_FixedTruth"].median(),
                h["rho_EchoPurge_vs_ParentFrac"].median(),
                h["abs_rho_EchoPurge_Epi"].median(),
            ],
            C["teal"],
        ),
    }
    x = np.arange(3)
    w = 0.26
    for k, (nm, (vals, colr)) in enumerate(v.items()):
        ax.bar(x + (k - 1) * w, vals, w * 0.92, color=colr, lw=0, label=nm)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("Median Spearman ρ")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.2, 1.05),
        ncol=2,
        handlelength=0.9,
        fontsize=FS_K,
        borderaxespad=0.1,
    )

    g = (
        sf.groupby("fine_target")
        .agg(
            n=("sig_id", "count"),
            raw=("raw_within_parent_FE", "median"),
            pur=("pur_within_parent_FE", "median"),
        )
        .sort_values("pur", ascending=False)
    )
    ax = axmm(fig, 88, 16, 36, 62)
    letter(fig, 62, 92.5, "b")
    title(fig, 66.2, 92.5, "Visium HD 8 µm: 11 fine sublineages")
    for i, (k, r) in enumerate(g.iterrows()):
        shift = 0.126 if abs(np.log10(r.raw / r.pur)) < 0.18 else 0
        ax.plot([r.raw, r.pur], [i - shift, i + shift], color=C["grey"], lw=0.8)
        ax.scatter(
            [r.raw, r.pur],
            [i - shift, i + shift],
            s=9,
            facecolors=["white", C["teal"]],
            edgecolors=[C["verm"], C["teal"]],
            lw=0.55,
            zorder=3,
        )

    ax.axvline(1, color=C["mid"], lw=0.5, ls=(0, (2, 2)))
    ax.set_xscale("log")
    ax.set_xticks([0.1, 1, 10, 100])
    ax.set_xticklabels(["0.1", "1", "10", "100"])
    ax.set_yticks(range(len(g)))
    ax.set_yticklabels([f"{k.replace('_', ' ')} ({int(n)})" for k, n in zip(g.index, g["n"])])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(g) - 0.5, -0.6)
    ax.set_xlabel("Within-parent fine enrichment (fold)")
    ax.legend(
        [
            Line2D(
                [],
                [],
                marker="o",
                ls="none",
                mfc="white",
                mec=C["verm"],
                mew=0.8,
                ms=3.4,
            ),
            Line2D([], [], marker="o", ls="none", mfc=C["teal"], mec=C["teal"], ms=3.4),
        ],
        [
            f"Raw (median {sf['raw_within_parent_FE'].median():.2f}×)",
            f"Purified (median {sf['pur_within_parent_FE'].median():.2f}×)",
        ],
        loc="lower left",
        bbox_to_anchor=(-0.71, 1.07),
        ncol=2,
        handlelength=0.8,
        fontsize=FS_K,
        borderaxespad=0.1,
    )

    ax = axmm(fig, 141, 16, 37, 62)
    letter(fig, 129, 92.5, "c")
    title(fig, 133.2, 92.5, f"Within-lineage scores ({len(sc)} groups)")
    ax.set_xlim(-0.35, 1.02)
    ax.set_ylim(-0.35, 1.02)
    points(
        ax,
        sc.med_pureParent_pair_rho_raw,
        sc.med_pureParent_pair_rho_pur,
        np.where(sc.pct_gene_collapse_ge75.ge(50), C["verm"], C["teal"]),
        3.4,
    )

    ax.plot([-0.35, 1.0], [-0.35, 1.0], color=C["grey"], ls=(0, (3, 2)), lw=0.6)
    ax.set_xlim(-0.35, 1.02)
    ax.set_ylim(-0.35, 1.02)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("Raw pairwise ρ (pure cells)")
    ax.set_ylabel("Purified pairwise ρ")
    ax.legend(
        [
            Line2D([], [], marker="o", ls="none", mfc=C["teal"], mec="white", ms=4),
            Line2D([], [], marker="o", ls="none", mfc=C["verm"], mec="white", ms=4),
        ],
        ["Distinct (< 50% overlap)", "Collapsed (≥ 50%)"],
        loc="upper left",
        fontsize=FS_K,
        borderaxespad=0.1,
    )
    return fig


def cortex():
    """Show protocol-specific microscopy comparisons and joint donor resampling."""
    s13a = pd.read_table(
        T / "Supplementary_Table_S13a_Brain_DLPFC_215Sigs_Shapley_Grades_and_Provenance.tsv"
    )
    s13b = pd.read_table(
        T / "Supplementary_Table_S13b_Brain_DLPFC_RealBulk_snRNA_and_RNAScope_DonorCV.tsv"
    )
    s13c = pd.read_table(
        T / "Supplementary_Table_S13c_Brain_DLPFC_Summary_and_DonorBootstrap_Stats.tsv"
    )

    fig = new_fig(146)

    ax = axmm(fig, 28, 80, 60, 50)
    letter(fig, 2, 141, "a")
    title(fig, 6.2, 141, "DLPFC brain failure by design class and compartment (n = 215)")
    comp_order = ["Micro", "OPC", "EndoMural", "Astro", "Oligo", "Inhib", "Excit"]
    rows_a = []
    for dc, lbl in [
        ("CrossCellType_Panel", "Cross-type panels"),
        ("WithinLineage_StateAtlas", "Within-lineage states"),
    ]:
        sub = s13a[s13a["design_class"] == dc]
        rows_a.append(
            (
                f"{lbl} ({len(sub)})",
                (sub["Brain_Grade"] == "Grade_A").mean() * 100,
                (sub["Brain_Grade"] == "Grade_B").mean() * 100,
                (sub["Brain_Grade"] == "Grade_C").mean() * 100,
                int((sub["Brain_Grade"] == "Grade_C").sum()),
                len(sub),
            )
        )
    for comp in comp_order:
        sub = s13a[s13a["named_parent"] == comp]
        rows_a.append(
            (
                f"{comp} ({len(sub)})",
                (sub["Brain_Grade"] == "Grade_A").mean() * 100,
                (sub["Brain_Grade"] == "Grade_B").mean() * 100,
                (sub["Brain_Grade"] == "Grade_C").mean() * 100,
                int((sub["Brain_Grade"] == "Grade_C").sum()),
                len(sub),
            )
        )

    yy = np.arange(len(rows_a))
    a_v = np.array([r[1] for r in rows_a])
    b_v = np.array([r[2] for r in rows_a])
    c_v = np.array([r[3] for r in rows_a])
    ax.barh(
        yy,
        a_v,
        height=0.68,
        color=C["teal"],
        edgecolor="white",
        lw=0.35,
        label="Grade A",
    )
    ax.barh(
        yy,
        b_v,
        left=a_v,
        height=0.68,
        color=C["sky"],
        edgecolor="white",
        lw=0.35,
        label="Grade B",
    )
    ax.barh(
        yy,
        c_v,
        left=a_v + b_v,
        height=0.68,
        color=C["verm"],
        edgecolor="white",
        lw=0.35,
        label="Grade C",
    )
    for i, r in enumerate(rows_a):
        ax.text(
            101.5,
            i,
            f"{r[4]}/{r[5]} ({r[3]:.0f}%)",
            va="center",
            ha="left",
            fontsize=4.4,
            color=C["mid"],
        )
    ax.axhline(1.5, color=C["ink"], ls="--", lw=0.7)
    ax.set_yticks(yy)
    ax.set_yticklabels([r[0] for r in rows_a], fontsize=4.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 128)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Share of brain signatures (%)")
    ax._xbounds = (0, 100)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.44, 1.01),
        ncol=3,
        fontsize=4.3,
        handlelength=0.9,
    )

    ax = axmm(fig, 108, 78, 69, 50)
    letter(fig, 96, 141, "b")
    title(fig, 100.2, 141, "RNAScope/IF concordance across all 6 DLPFC bulk protocols")
    prots = [
        "polyA_Nuc",
        "RiboZeroGold_Nuc",
        "polyA_Bulk",
        "RiboZeroGold_Bulk",
        "polyA_Cyto",
        "RiboZeroGold_Cyto",
    ]
    xp = np.arange(len(prots))
    wp = 0.25
    for j, (col, lbl, clr) in enumerate(
        [
            ("RNAScope_Raw", "Raw (all 215)", C["grey"]),
            ("RNAScope_Prob2", "Source-weighted, LODO (all 215)", C["blue"]),
            ("RNAScope_Generic", "Parent markers", C["verm"]),
        ]
    ):
        vals = [s13b[s13b["protocol"] == p][col].median() for p in prots]
        ax.bar(xp + (j - 1) * wp, vals, wp, color=clr, edgecolor="white", lw=0.3, label=lbl)
    ax.axhline(0, color=C["ink"], lw=0.65)
    ax.axvline(1.5, color=C["grey_l"], ls="--", lw=0.7)
    ax.set_xticks(xp)
    ax.set_xticklabels([p.replace("_", "\n") for p in prots], fontsize=4.3)
    ax.set_ylim(-0.22, 0.27)
    ax.set_ylabel("Median Spearman ρ vs RNAScope/IF")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=3,
        fontsize=4.15,
        handlelength=0.85,
        columnspacing=0.55,
    )

    ax = axmm(fig, 14, 13, 73, 49)
    letter(fig, 2, 68, "c")
    title(fig, 6.2, 68, "Signature ranking against microscopy")
    ranks = table("S13e").set_index("measure").loc[["Ew", "med_parent_MolShare", "med_parent_R"]]
    for i, (key, lab, color) in enumerate(
        [
            ("pooled", "Pooled", "blue"),
            ("within_parent_global_ranks", "Within parent", "teal"),
        ]
    ):
        ax.bar(
            np.arange(3) + 0.32 * (i - 0.5),
            ranks[key],
            width=0.30,
            label=lab,
            color=C[color],
        )
    ax.set(
        xticks=range(3),
        xticklabels=["E[w]", "Molecular share", "Enrichment R"],
        ylim=(0, 0.85),
        ylabel="Spearman ρ with microscopy concordance",
    )
    ax.legend(loc="upper center", ncol=2, handlelength=1.15)

    ax = axmm(fig, 108, 13, 69, 49)
    letter(fig, 96, 68, "d")
    title(fig, 100.2, 68, "Grade A minus C across nine donors")
    z = table("S13f").query('pooling in ["average_available","averaged_scores_on_intersection"]')
    for i, row in enumerate(z.itertuples()):
        ax.errorbar(
            i,
            row.observed,
            yerr=[[row.observed - row.lower], [row.upper - row.observed]],
            fmt="os"[row.train_scaling],
            c=C[["blue", "teal"][row.train_scaling]],
            capsize=2,
            lw=1.2,
            ms=4,
        )
    ax.axhline(0, ls=":", lw=0.65, c="black")
    ax.set(
        xticks=range(4),
        xticklabels=["Mean ρ", "Pooled scores", "Mean ρ", "Pooled scores"],
        ylabel="Difference in median ρ",
        xlim=(-0.6, 3.6),
        ylim=(-0.29, 1.68),
    )
    ax.legend(
        [
            Line2D([], [], marker=mk, c=C[color], ls="none", ms=3.6)
            for mk, color in [("o", "blue"), ("s", "teal")]
        ],
        ["Global scaling", "Training donors only"],
        loc="upper center",
        ncol=2,
        handlelength=1.05,
    )

    save_fig(fig, "ExtendedData_Fig10_Brain_DLPFC_Diagnostics")


def main():
    save_fig(controls(), "ExtendedData_Fig1_Lymphoma_Sarcoma_Spatial2026")
    save_fig(external(), "ExtendedData_Fig2_OverlapBootstrap_and_HeldOutDetails")
    save_fig(tissue(), "ExtendedData_Fig4_VisiumHD_ROI_and_EmptyTiles")
    save_fig(hierarchy(), "ExtendedData_Fig7_Unseen54_and_Hierarchical_Fine12")
    save_fig(gating(), "ExtendedData_Fig8_GatedRecovery_LOCO_BayesPrism_ICB6")
    save_fig(within_lineage(), "ExtendedData_Fig9_xCell_Spillover_and_FineSublineage_Spatial")
    programs()
    clinical()
    cortex()


if __name__ == "__main__":
    main()
