"""Draw the detection, abundance and response panels for Figures 2 and 4."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from plot_details import finish, queue, points, paired
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
from matplotlib.patches import Circle, FancyBboxPatch, Patch, Rectangle
from matplotlib.lines import Line2D

from recovery_counts import control_counts, dream_counts, load_table

import os

ROOT = Path(os.environ.get("ECHOAUDIT_ROOT") or Path(__file__).resolve().parent)
if not (ROOT / "manuscript").exists() and not (ROOT / "manuscript_NM").exists() and len(ROOT.parents) > 1 and (ROOT.parents[1] / "manuscript").exists():
    ROOT = ROOT.parents[1]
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
    "teal": "#009E73",  # Grade A
    "teal_l": "#8BD3BE",
    "teal_bg": "#ECF7F3",
    "sky": "#56B4E9",  # Grade B
    "blue": "#0072B2",  # Primary accent / Prob
    "orange": "#E69F00",  # Grade C cross / Residual / FineGen6
    "verm": "#D55E00",  # Grade C cancer / Omitted / Generic
    "verm_l": "#F1B38A",
    "purple": "#CC79A7",  # Grade D / CE7
    "wine": "#882255",  # Strong CE7 highlight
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

HELDOUT_FILTERED = {
    "NalioRamos_Cell2022",
    "Dominguez_CancerDiscov2020",
    "Caronni_Nature2023_AuthorFiltered",
    "Bill_Science2023_TableS2",
}


def new_fig(h_mm: float):
    h_mm = h_mm * 0.75 + 114
    fig = plt.figure(figsize=(W_MM * MM, h_mm * MM), dpi=450, facecolor="white")
    fig._h_mm = h_mm
    return fig


def axmm(fig, x, y, w, h):
    return fig.add_axes([x / W_MM, (y * 0.75 + 114) / fig._h_mm, w / W_MM, 0.75 * h / fig._h_mm])


def phead(fig, x, y, ch, txt):
    y = y * 0.75 + 114
    fig.text(
        x / W_MM,
        y / fig._h_mm,
        ch,
        fontsize=8.5,
        fontweight="bold",
        ha="left",
        va="top",
        color=C["ink"],
    )
    fig.text(
        (x + 4.3) / W_MM,
        (y - 0.3) / fig._h_mm,
        txt,
        fontsize=6.8,
        fontweight="bold",
        ha="left",
        va="top",
        color=C["ink"],
    )


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    rad = (z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / den
    return 100 * p, max(0.0, 100 * (ctr - rad)), min(100.0, 100 * (ctr + rad))


def styled_boxplot(ax, data_list, positions, colors, widths=0.52, pt_size=4.5, pt_alpha=0.45):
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
        queue(ax, pos, values, color, widths * 0.69, pt_size**0.5)

    return bp


def build_fig2():
    """Draw Figure 1: Three-inference schematic (a) + Task 1 presence, recovery, and physical threshold controls (b-i)."""
    s15d = pd.read_table(T / "Supplementary_Table_S15d_Task1_LimitOfDetection_46t_SpikeIn.tsv")
    s4h = pd.read_table(T / "Supplementary_Table_S4h_Gavish2023_41MPs_460Strict_Decomposition.tsv")
    s6 = pd.read_table(
        T / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv"
    )

    h_mm = 232.0
    fig = plt.figure(figsize=(W_MM * MM, h_mm * MM), dpi=450, facecolor="white")
    fig._h_mm = h_mm

    def ax_abs(x, y, w, h):
        return fig.add_axes([x / W_MM, y / h_mm, w / W_MM, h / h_mm])

    def ph_abs(x, y, ch, label):
        fig.text(x / W_MM, y / h_mm, ch, fontsize=8.5, fontweight="bold", ha="left", va="top", color=C["ink"])
        fig.text((x + 4.3) / W_MM, (y - 0.3) / h_mm, label, fontsize=6.7, fontweight="bold", ha="left", va="top", color=C["ink"])

    # ---------------- Row 1: Panel a — Three-inference schematic (full width) ----------------
    ax = ax_abs(3, 187, 174, 37)
    ax.set_xlim(0, 174)
    ax.set_ylim(0, 37)
    ax.axis("off")
    ph_abs(2, 230, "a", "One signature score is read as three different claims")

    lin_fc, oth_fc = C["ink"], C["grey_l"]
    cols_s = [
        (
            0.0,
            C["verm"],
            "#FDF2EC",
            "Task 1 · Presence",
            "Is the named lineage present?",
            "Ground truth: RNA mixtures and tumor models lacking the lineage",
            {1, 6, 7, 12, 13},
            set(),
            False,
            0.62,
            0.55,
        ),
        (
            59.0,
            C["blue"],
            "#EEF5FA",
            "Task 2 · Abundance",
            "Does the score track its amount?",
            "Ground truth: known RNA shares, proteomes, bulk RNA, CD8 IHC",
            {2, 7, 11},
            {0, 1, 3, 5, 6, 8, 10, 12, 14},
            False,
            0.30,
            0.85,
        ),
        (
            118.0,
            C["teal"],
            "#EBF7F2",
            "Task 3 · State or response",
            "State change at fixed parent amount?",
            "Ground truth: sublineage ratios, titrations, matched perturbations",
            {0, 3, 6, 8, 11, 13},
            {0, 3, 6, 8, 11, 13},
            True,
            0.35,
            0.80,
        ),
    ]
    ww = 56.0
    for x0, acc, bg, t1, t2, t3, cells_a, cells_b, shifted, sc_a, sc_b in cols_s:
        ax.add_patch(
            FancyBboxPatch(
                (x0 + 0.6, 5.2),
                ww - 1.2,
                30.8,
                boxstyle="round,pad=0.5,rounding_size=1.8",
                fc=bg,
                ec=acc,
                lw=0.85,
            )
        )
        ax.add_patch(Rectangle((x0 + 0.6, 30.8), ww - 1.2, 5.2, fc=acc, ec="none", alpha=0.86))
        ax.text(x0 + 2.6, 33.4, t1, fontsize=5.8, fontweight="bold", color="white", va="center")
        ax.text(x0 + 2.6, 28.4, t2, fontsize=5.25, fontweight="bold", color=C["ink"], va="center")
        for gx, lab, members, is_shift, score in [
            (x0 + 8.5, "Sample 1", cells_a, False, sc_a),
            (x0 + 32.5, "Sample 2", cells_b, shifted, sc_b),
        ]:
            ax.text(gx + 5.0, 25.3, lab, fontsize=5.0, color=C["mid"], ha="center", va="center")
            for k in range(15):
                cx, cy = gx + (k % 5) * 2.5, 22.5 - (k // 5) * 2.25
                if k in members:
                    ax.add_patch(
                        Circle(
                            (cx, cy),
                            0.92,
                            fc=lin_fc,
                            ec=C["orange"] if is_shift else lin_fc,
                            lw=0.95 if is_shift else 0.3,
                        )
                    )
                else:
                    ax.add_patch(Circle((cx, cy), 0.92, fc=oth_fc, ec=C["grey"], lw=0.3))
            ax.add_patch(Rectangle((gx - 1.0, 14.0), 12.2, 1.5, fc="white", ec=C["grey"], lw=0.45))
            ax.add_patch(Rectangle((gx - 1.0, 14.0), 12.2 * score, 1.5, fc=C["mid"], ec="none"))
        ax.text(x0 + ww / 2, 12.1, "Signature score", fontsize=5.0, color=C["mid"], ha="center", va="center")
        ax.text(x0 + 2.6, 8.2, t3, fontsize=4.85, color=C["mid"], va="center")
    for lx, fc_, ec_, lw_, lab in [
        (3.0, lin_fc, lin_fc, 0.3, "Named lineage"),
        (33.0, oth_fc, C["grey"], 0.3, "Other cells"),
        (60.0, lin_fc, C["orange"], 0.95, "Named lineage, altered state"),
    ]:
        ax.add_patch(Circle((lx, 1.9), 0.95, fc=fc_, ec=ec_, lw=lw_))
        ax.text(lx + 2.0, 1.9, lab, fontsize=5.1, color=C["ink"], va="center")

    # ---------------- Row 2: Panels b & c — DREAM recovery & biological controls ----------------
    ax = ax_abs(28, 134, 56, 39)
    ph_abs(2, 181, "b", "Cohort recovery in DREAM RNA mixtures (Z > 1.65)")

    recovery = dream_counts(load_table(T, "S14b"))
    pts = []
    for cohort, tag, gate in [
        ("BM_60_TumorLike", "60 tumor-like", False),
        ("ALL_96", "All 96 mixes", False),
        ("ALL_96", "Static A/B gate", True),
    ]:
        for omitted in (True, False):
            counts = recovery.loc[cohort, omitted, gate]
            name = "Omitted" if omitted else "Other"
            marker = "^" if gate else ("o" if omitted else "s")
            color = ("orange" if omitted else "teal") if gate else ("verm" if omitted else "blue")
            label = f"{tag}\n{name} ({counts.finite} finite Z)"
            pts.append((label, counts.passed, counts.candidates, C[color], marker))
    yy = np.arange(len(pts))[::-1]
    for y0, (lbl, k, n, col, mk) in zip(yy, pts):
        p_, lo, hi = wilson(k, n)
        ax.errorbar(p_, y0, xerr=[[p_ - lo], [hi - p_]], fmt=mk, color=col, ecolor=col, ms=5.0, lw=1.15, capsize=2.3, zorder=4)
        ax.text(min(hi + 5.5, 106), y0, f"{k}/{n} ({p_:.0f}%)", va="center", ha="left", fontsize=5.05, color=C["ink"])
    ax.axvline(5.0, color=C["grey"], ls=":", lw=0.75)
    ax.axhline(1.5, color=C["grey_l"], ls="--", lw=0.75)
    ax.set_yticks(yy)
    ax.set_yticklabels([p_[0] for p_ in pts], fontsize=4.95)
    ax.set_xlim(0, 132)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("EcoTyper states passing recovery QC (%)")

    ax = ax_abs(118, 134, 58, 39)
    ph_abs(89, 181, "c", "Recovery in biological controls and Gaussian noise")

    controls = control_counts(T)
    ctrl_bars = []
    for key, label, color in [
        ("noise", "Gaussian noise null", "grey"),
        ("intact", "Intact tumors ref", "blue"),
        ("organoid", "Bladder PDOs", "orange"),
        ("sarcoma", "Sarcoma lines", "verm_l"),
        ("pdx", "Breast PDXs", "verm"),
        ("ablated", "Lineage-ablated", "verm"),
        ("lymphoma", "Lymphoma lines", "wine"),
        ("carcinoma", "Carcinoma DepMap", "wine"),
    ]:
        k, n = controls[key]
        if not 0 <= k <= n or n == 0:
            raise ValueError(f"Unexpected counts for {key}: {k}/{n}")
        ctrl_bars.append((f"{label} (n={n})", k, n, C[color]))
    yy_b = np.arange(len(ctrl_bars))[::-1]
    for y0, (lbl, k, n, col) in zip(yy_b, ctrl_bars):
        p_, lo, hi = wilson(k, n)
        ax.barh(y0, p_, height=0.64, color=col, edgecolor="white", lw=0.4)
        ax.errorbar(p_, y0, xerr=[[p_ - lo], [hi - p_]], fmt="none", ecolor=C["ink"], lw=0.75, capsize=1.9)
        ax.text(hi + 3.6, y0, f"{k}/{n} ({p_:.0f}%)", va="center", ha="left", fontsize=5.0, color=C["ink"])
    ax.axvline(5.0, color=C["grey"], ls=":", lw=0.75)
    ax.set_yticks(yy_b)
    ax.set_yticklabels([b[0] for b in ctrl_bars], fontsize=4.95)
    ax.set_xlim(0, 126)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("States passing Z > 1.65 (%)")

    # ---------------- Row 3: Panels d, e, f — Malignant MPs, Sensitivity, Lung mRNA vs total RNA ----------------
    ax = ax_abs(13, 69, 44, 41)
    ph_abs(2, 118, "d", "Malignant programs (899 lines)")

    m = s4h[s4h["is_non_epi"] == True].merge(
        s6[["sig_id", "library", "cross_lineage_dominated_in_46t"]],
        on="sig_id",
        how="left",
        suffixes=("", "_s6"),
    )
    sc_pass = m.loc[~m["cross_lineage_dominated_in_46t"].astype(bool), "dm899_r2_cv36"].dropna().to_numpy()
    sc_fail = m.loc[m["cross_lineage_dominated_in_46t"].astype(bool), "dm899_r2_cv36"].dropna().to_numpy()
    neg_sel = m.loc[m["library"].isin(NEG_LIBS), "dm899_r2_cv36"].dropna().to_numpy()
    unscr = m.loc[~m["library"].isin(NEG_LIBS), "dm899_r2_cv36"].dropna().to_numpy()

    pos_c = [0, 1, 2.3, 3.3]
    data_c = [sc_pass, sc_fail, neg_sel, unscr]
    cols_c = [C["teal"], C["verm"], C["blue"], C["orange"]]
    styled_boxplot(ax, data_c, pos_c, cols_c, widths=0.55, pt_size=3.6, pt_alpha=0.4)
    ax.axvline(1.65, color=C["grey_l"], ls="--", lw=0.75)
    for x0, arr in zip(pos_c, data_c):
        ax.text(x0, 1.03, f"{np.median(arr):.2f}", ha="center", va="bottom", fontsize=5.0, fontweight="bold")
    ax.set_xticks(pos_c)
    ax.set_xticklabels(
        [f"scRNA\nPass\n({len(sc_pass)})", f"scRNA\nFail\n({len(sc_fail)})", f"Screened\n({len(neg_sel)})", f"Other\n({len(unscr)})"],
        fontsize=4.85,
    )
    ax.set_ylim(-0.02, 1.18)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("5-fold CV R² by 36\nmalignant meta-programs")

    ax = ax_abs(73, 69, 44, 41)
    ph_abs(61, 118, "e", "Sensitivity at calibration cutoff")

    lin_styles = [
        ("T_NK", "T / NK", C["blue"], "o"),
        ("B", "B cell", C["teal"], "s"),
        ("stroma", "Stroma", C["orange"], "^"),
        ("myeloid", "Myeloid", C["verm"], "D"),
        ("Neutrophil", "Neutrophil", C["wine"], "v"),
    ]
    for j, (ln, lbl, col, mk) in enumerate(lin_styles):
        sub = s15d[s15d["Lineage"] == ln].sort_values("Spike_pct")
        dose = sub.Spike_pct.to_numpy()
        ax.plot(dose * np.exp(0.078 * (j - 2)), sub.Sensitivity_at_null_q95_pct, lw=1.0, c=col, zorder=1)
        ax.plot(
            dose * np.exp(0.078 * (j - 2)),
            sub.Sensitivity_at_null_q95_pct,
            marker=mk,
            linestyle="none",
            ms=2.8,
            color=col,
            mec="white",
            mew=0.25,
            label=lbl,
            zorder=4,
        )
    ax.axhline(80.0, color=C["grey"], ls="--", lw=0.75)
    ax.set_xscale("log")
    ax.set_xlim(0.078, 26.0)
    ax.set_xticks([0.1, 0.5, 2, 10])
    ax.set_xticklabels(["0.1", "0.5", "2", "10"])
    ax.set_ylim(-2, 106)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Added target RNA (%)")
    ax.set_ylabel("Sensitivity (%)")
    ax.legend(loc="lower right", fontsize=4.85, handlelength=1.0, labelspacing=0.22)

    ax = ax_abs(133, 69, 43, 41)
    ph_abs(121, 118, "f", "Stroma-free lung mixtures")
    d = read16("s").query("method=='raw'")
    ax.axhline(d.threshold.iloc[0], ls="--", lw=0.8, color=C["mid"], label="DREAM cutoff")
    for prot, lab, k, marker in [
        ("TotalRNA", "Total RNA", "blue", "s"),
        ("mRNA", "mRNA", "verm", "o"),
    ]:
        b = d[d.protocol == prot]
        a = b.groupby("pct").score.mean()
        ax.plot(a.index, a, color=C[k], lw=1.0, label=lab)
        for series, off in [("R1", -2.2), ("R2", 0), ("R3", 2.2)]:
            r = b[b.series == series]
            ax.scatter(r.pct + off, r.score, c=C[k], marker=marker, s=11, edgecolors="white", linewidths=0.35, zorder=3)
    ax.set(
        xlim=(14, 86),
        xticks=[25, 50, 75],
        ylim=(0.76, 1.88),
        yticks=[0.8, 1.0, 1.2, 1.4, 1.6, 1.8],
        xlabel="NCI-H1975 RNA (%)",
        ylabel="Stromal marker score",
    )
    ax.legend(loc="upper left", fontsize=4.8, handlelength=1.1, labelspacing=0.22)

    # Row 4 (g, h, i) added by add_external_panels inside save_fig
    save_fig(fig, "Fig1_Task1_Presence_and_Threshold_Transfer")


def build_fig4():
    t2 = pd.read_table(
        T / "Supplementary_Table_S14c_DREAM_GSE199324_Task2_ParentAbundance_390Sigs.tsv"
    )
    t3a = pd.read_table(T / "Supplementary_Table_S14d_DREAM_GSE199324_Task3A_IntraCD4_31Sigs.tsv")
    t3b = pd.read_table(
        T / "Supplementary_Table_S14e_DREAM_GSE199324_Task3B_FineSublineages_277Sigs.tsv"
    )
    s10q = pd.read_table(next(T.glob("Supplementary_Table_S10q_*.tsv")))

    fig = new_fig(166)

    # Panel a: Task 2 Parent Abundance (Panel A vs Panel B + 60-mix vs All-96 Residual Flip, Boxplots!)
    ax = axmm(fig, 14, 95, 72, 49)
    phead(fig, 2, 160, "a", "Task 2 (abundance, n = 390) in two DREAM panels")

    # Show 4 clean cohort blocks x 4 methods as slim boxplots (distributions + IQRs!)
    cohs_a = [
        ("Panel A\n(n=48)", "CohortA_48"),
        ("Panel B\n(n=48)", "CohortB_48"),
        ("60 tumor-like\n(57–85% tum)", "BM_60_TumorLike"),
        ("All 96\n(0–85% tum)", "ALL_96"),
    ]
    meths_a = [
        ("rho_Raw", "Raw", C["grey"]),
        ("rho_Resid", "Residual", C["orange"]),
        ("rho_Prob_C6", "Prob (broad)", C["blue"]),
        ("rho_Generic", "Generic markers", C["verm"]),
    ]
    width_a = 0.18
    for ci, (_, ck) in enumerate(cohs_a):
        sub = t2[t2["cohort"] == ck]
        for mi, (col, lbl, clr) in enumerate(meths_a):
            vals = sub[col].dropna().to_numpy()
            pos = ci + (mi - 1.5) * width_a
            if col == "rho_Generic":
                # Generic markers have 1 value per parent lineage; plot median + IQR errorbar cleanly
                q25, med, q75 = np.quantile(vals, [0.25, 0.5, 0.75])
                ax.errorbar(
                    pos,
                    med,
                    yerr=[[med - q25], [q75 - med]],
                    fmt="D",
                    color=clr,
                    ms=4.5,
                    lw=1.2,
                    capsize=2.0,
                    label=lbl if ci == 0 else None,
                    zorder=5,
                )
            else:
                bp = ax.boxplot(
                    [vals],
                    positions=[pos],
                    widths=0.145,
                    patch_artist=True,
                    showfliers=False,
                    medianprops=dict(color=C["ink"], lw=1.0),
                    whiskerprops=dict(color=C["mid"], lw=0.55),
                    capprops=dict(color=C["mid"], lw=0.55),
                )
                bp["boxes"][0].set_facecolor(clr)
                bp["boxes"][0].set_alpha(0.8)
                bp["boxes"][0].set_edgecolor(C["ink"])
                bp["boxes"][0].set_linewidth(0.5)
    ax.axvline(1.5, color=C["grey_l"], ls="--", lw=0.8)
    ax.axhline(0, color=C["ink"], ls=":", lw=0.65)
    ax.set_xticks(range(len(cohs_a)))
    ax.set_xticklabels([c[0] for c in cohs_a], fontsize=5.0)
    ax.set_ylim(-0.71, 1.06)
    ax.set_ylabel("Spearman ρ vs physical parent RNA")
    leg_a = [Patch(fc=c, ec=C["ink"], lw=0.5, label=l) for _, l, c in meths_a[:3]] + [
        Line2D(
            [0],
            [0],
            marker="D",
            color=C["verm"],
            ms=4.2,
            lw=1.0,
            label="Generic markers (IQR)",
        )
    ]
    ax.legend(
        handles=leg_a,
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=2,
        fontsize=5.05,
        handlelength=0.9,
        columnspacing=0.9,
    )

    # Panel b: Task 3A — Treg 14/14 Paired Dumbbell Lift in BOTH Independent Panels A & B
    phead(fig, 94, 160, "b", "Treg scores adjusted for total CD4 RNA (14 signatures)")
    ax_bl = axmm(fig, 118, 95, 28, 49)
    ax_br = axmm(fig, 150, 95, 28, 49)

    trA = (
        t3a[(t3a["cohort"] == "CohortA_48") & (t3a["target"] == "Treg")]
        .sort_values("part_Prob_F12", ascending=True)
        .reset_index(drop=True)
    )
    trB = (
        t3a[(t3a["cohort"] == "CohortB_48") & (t3a["target"] == "Treg")]
        .set_index("sig_id")
        .reindex(trA["sig_id"])
        .reset_index()
    )

    def short_treg(s):
        if "EcoTyperLymphoma" in s or "EcoTyper_Lymphoma" in s:
            st = s.split(" ")[-1] if " " in s else s.split("_")[-1]
            return f"Lymph. Treg {st}"
        if "Zheng" in s:
            tail = s.split("::")[-1].replace("CD4+ ", "").replace("CD4_", "").replace("CD4.", "")
            return f"Zheng {tail}"[:20]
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
    for ax_sub, df_tr, ttl, show_y in [
        (ax_bl, trA, "Panel A", True),
        (ax_br, trB, "Panel B", False),
    ]:
        paired(ax_sub, df_tr.part_Raw, df_tr.part_Prob_F12, yt, C["grey"], C["teal"], 9.4)

        gen_med = float(df_tr["part_Generic_CD4"].median())
        treg6_med = float(df_tr["part_TregGeneric6"].median())
        ax_sub.axvline(gen_med, color=C["verm"], ls="--", lw=0.64, zorder=1, label="Generic CD4")
        ax_sub.axvline(
            treg6_med,
            color=C["orange"],
            ls="-.",
            lw=0.69,
            zorder=1,
            label="Treg markers (6 genes)",
        )
        ax_sub.axvline(0, color=C["ink"], ls=":", lw=0.6)
        ax_sub.set_yticks(yt)
        ax_sub.set_yticklabels(
            [short_treg(s) for s in df_tr["sig_id"]] if show_y else [], fontsize=5.05
        )
        ax_sub.set_xlim(-0.45, 0.92)
        ax_sub.set_xticks([-0.4, 0.0, 0.4, 0.8])
        ax_sub.set_title(ttl, fontsize=5.4, fontweight="bold", pad=2)
        ax_sub.set_xlabel("Partial ρ (ctrl CD4)", fontsize=5.05)
    leg_b = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            mfc=C["grey"],
            mec="none",
            ms=4.2,
            label="Raw",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            mfc=C["teal"],
            mec="none",
            ms=4.2,
            label="Fine-12 Prob",
        ),
        Line2D([0], [0], color=C["verm"], ls="--", lw=0.95, label="Generic CD4"),
        Line2D([0], [0], color=C["orange"], ls="-.", lw=1.05, label="Treg (6 genes)"),
    ]
    fig.legend(
        handles=leg_b,
        loc="lower center",
        bbox_to_anchor=(0.815, 0.944),
        ncol=4,
        fontsize=5.15,
        frameon=False,
        handlelength=0.95,
        handletextpad=0.35,
        columnspacing=0.55,
    )

    # Panel c: Task 3B (n = 274 Matched Fine Sublineages, Streamlined 3 Methods Across Cohorts A & B + Sublineages)
    ax = axmm(fig, 14, 16, 72, 56)
    phead(fig, 2, 80, "c", "DREAM panels and seven subsets in tumor-like mixtures")

    b_c = t3b[t3b["part_FineGeneric6"].notna()]
    grps_c = [
        ("Panel A\n(274)", b_c[b_c["cohort"] == "CohortA_48"]),
        ("Panel B\n(274)", b_c[b_c["cohort"] == "CohortB_48"]),
        (
            "CD8 T\n(39)",
            b_c[(b_c["cohort"] == "BM_60_TumorLike") & (b_c["fine_target"] == "CD8_T")],
        ),
        (
            "Endo\n(26)",
            b_c[(b_c["cohort"] == "BM_60_TumorLike") & (b_c["fine_target"] == "Endothelial")],
        ),
        (
            "Fibro\n(28)",
            b_c[(b_c["cohort"] == "BM_60_TumorLike") & (b_c["fine_target"] == "Fibroblast")],
        ),
        (
            "NK\n(34)",
            b_c[(b_c["cohort"] == "BM_60_TumorLike") & (b_c["fine_target"] == "NK")],
        ),
        (
            "CD4 T\n(74)",
            b_c[(b_c["cohort"] == "BM_60_TumorLike") & (b_c["fine_target"] == "CD4_T")],
        ),
        (
            "DC\n(37)",
            b_c[(b_c["cohort"] == "BM_60_TumorLike") & (b_c["fine_target"] == "DC")],
        ),
        (
            "Macro\n(36)",
            b_c[(b_c["cohort"] == "BM_60_TumorLike") & (b_c["fine_target"] == "Macrophage")],
        ),
    ]
    wc = 0.24
    meth_c = [
        ("part_Raw", "Raw score", C["grey"], "o"),
        ("part_Prob_F12", "Fine-12 Prob", C["teal"], "s"),
        ("part_FineGeneric6", "Fine generic (6 genes)", C["orange"], "D"),
    ]
    for gi, (_, gdf) in enumerate(grps_c):
        for mi, (col, lbl, clr, mk) in enumerate(meth_c):
            vals = gdf[col].dropna().to_numpy()
            pos = gi + (mi - 1) * wc
            q25, med, q75 = np.quantile(vals, [0.25, 0.5, 0.75])
            ax.vlines(pos, q25, q75, colors=clr, lw=1.2, zorder=3)
            ax.scatter(
                pos,
                med,
                s=13,
                marker=mk,
                color=clr,
                edgecolors=C["ink"],
                lw=0.4,
                zorder=5,
                label=lbl if gi == 0 else None,
            )
    ax.axhline(0, color=C["ink"], lw=0.7)
    ax.axvline(1.5, color=C["grey_l"], ls="--", lw=0.8)
    ax.set_xticks(range(len(grps_c)))
    ax.set_xticklabels([g[0] for g in grps_c], fontsize=5.05)
    ax.set_ylim(-0.55, 0.95)
    ax.set_ylabel("Partial Spearman ρ (ctrl broad parent)")
    ax.legend(
        loc="upper left",
        ncol=3,
        fontsize=5.2,
        handlelength=1.0,
        columnspacing=1.0,
        handletextpad=0.9,
    )

    # Panel d: Cross-Donor Held-Out Bladder Intra-Lineage State Titration (Boxplots + IQRs!)
    ax = axmm(fig, 105, 16, 71, 50)
    phead(fig, 94, 80, "d", "Bladder titration at fixed parent abundance (157 sets)")

    dom_q = s10q[s10q["was_dom"] == True]
    cln_q = s10q[s10q["was_dom"] == False]
    grps_d = [("Grade C/D\n(n = 58)", dom_q), ("Grade A/B\n(n = 99)", cln_q)]
    meths_d = [
        ("ds_Raw", "Raw", C["grey"]),
        ("ds_Resid", "Residual", C["orange"]),
        ("ds_Prob2", "EchoAudit-Prob", C["teal"]),
        ("ds_GenericParent", "Parent markers", C["verm"]),
    ]
    wd = 0.18
    for gi, (_, gdf) in enumerate(grps_d):
        for mi, (col, lbl, clr) in enumerate(meths_d):
            vals = gdf[col].dropna().to_numpy()
            pos = gi + (mi - 1.5) * wd
            bp = ax.boxplot(
                [vals],
                positions=[pos],
                widths=0.145,
                patch_artist=True,
                showfliers=False,
                medianprops=dict(color=C["ink"], lw=1.05),
                whiskerprops=dict(color=C["mid"], lw=0.6),
                capprops=dict(color=C["mid"], lw=0.6),
            )
            bp["boxes"][0].set_facecolor(clr)
            bp["boxes"][0].set_alpha(0.8)
            bp["boxes"][0].set_edgecolor(C["ink"])
            bp["boxes"][0].set_linewidth(0.55)
            med = float(np.median(vals))
            if (gi == 0 and col in ("ds_Raw", "ds_Prob2")) or (
                gi == 1 and col in ("ds_Raw", "ds_Resid", "ds_Prob2")
            ):
                ax.text(
                    pos,
                    1.04,
                    f"{med:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.05,
                    fontweight="bold",
                    color=clr if clr != C["grey"] else C["ink"],
                )
    ax.axhline(0, color=C["ink"], ls=":", lw=0.7)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([g[0] for g in grps_d], fontsize=5.5)
    ax.set_ylim(-1.04, 1.34)
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_ylabel("Cross-donor held-out state ρ\n(fixed parent abundance)")
    leg_d = [Patch(fc=c, ec=C["ink"], lw=0.5, label=l) for _, l, c in meths_d]
    ax.legend(
        handles=leg_d,
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=4,
        fontsize=5.05,
        handlelength=0.8,
        columnspacing=0.55,
    )

    save_fig(fig, "Fig2_Task2_vs_Task3_DREAM_Bladder_and_IFN")


def read16(code):
    return pd.read_table(next(T.glob("*_S16" + code + "_*")))


def row(ax, lab):
    ax.set(xlim=(-3, 103), xticks=[0, 20, 40, 60, 80, 100], xlabel=lab)


def add_transfer_panels(fig, n):
    native = lambda x, y, w, h: fig.add_axes(
        [x / 180, (y + 53) / fig._h_mm, w / 180, h / fig._h_mm]
    )

    def title(x, letter, s):
        fig.text(x / 180, 112 / fig._h_mm, letter, size=8.5, weight="bold", va="top")
        fig.text((x + 4.3) / 180, 111.7 / fig._h_mm, s, size=6.8, weight="bold", va="top")

    if n == 2:
        title(2, "e", "Specificity in 54 held-out tumor backgrounds")
        title(93, "f", "Stromal scores in stroma-free lung RNA mixtures")
        ax = native(19, 13, 65, 36)
        d = read16("n").query("cohort=='All' and rule=='q95' and dose==0").set_index("target")
        ax.axvline(95, ls="--", color=C["grey"], lw=0.85)
        for y, (t, k) in enumerate(
            [("stroma", "orange"), ("B", "teal"), ("myeloid", "verm"), ("T_NK", "blue")]
        ):
            a = d.loc[t]
            ax.plot([100 * a.low, 100 * a.high], [y, y], color=C[k], lw=1.25)
            ax.plot(100 * a.rate, y, "o", color=C[k], ms=4.5)
            ax.text(56, y, str(int(a.correct)) + "/54", ha="right", va="center", size=5.4)
        ax.set(
            xlim=(44, 101),
            xticks=[50, 60, 70, 80, 90, 100],
            ylim=(-0.6, 3.65),
            yticks=range(4),
            yticklabels=["Stroma", "B cells", "Myeloid", "T / NK"],
            xlabel="Specificity at the discovery cutoff (%)",
        )
        ax = native(111, 13, 65, 36)
        d = read16("s").query("method=='raw'")
        ax.axhline(d.threshold.iloc[0], ls="--", lw=0.8, color=C["mid"], label="DREAM cutoff")
        for prot, lab, k, marker in [
            ("TotalRNA", "Total RNA", "blue", "s"),
            ("mRNA", "mRNA", "verm", "o"),
        ]:
            b = d[d.protocol == prot]
            a = b.groupby("pct").score.mean()
            ax.plot(a.index, a, color=C[k], lw=1.0, label=lab)
            for series, off in [("R1", -2.2), ("R2", 0), ("R3", 2.2)]:
                r = b[b.series == series]
                ax.scatter(
                    r.pct + off,
                    r.score,
                    c=C[k],
                    marker=marker,
                    s=12,
                    edgecolors="white",
                    linewidths=0.35,
                    zorder=3,
                )
        ax.set(
            xlim=(14, 86),
            xticks=[25, 50, 75],
            ylim=(0.76, 1.86),
            yticks=[0.8, 1, 1.2, 1.4, 1.6, 1.8],
            xlabel="NCI-H1975 RNA fraction (%)",
            ylabel="Stromal marker score",
        )
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.50, 1.00),
            ncol=3,
            fontsize=5.15,
            handlelength=1.45,
            columnspacing=1.3,
        )
    else:
        title(2, "e", "Highest-scoring IFN source by mixture composition")
        title(93, "f", "Source ranking and treatment discrimination")
        ax = native(21, 13, 65, 36)
        b = read16("a").query("method=='raw'").set_index("target")
        fr = read16("aa").query("study=='External'").sort_values("fraction")
        bars = [b.loc[t, ["T_wins", "B_wins", "M_wins"]].to_numpy(dtype=int) for t in ["M", "B"]]
        bars += fr.iloc[[4, 3, 2]][["T", "B", "M"]].values.tolist()
        for y, counts in enumerate(bars):
            x = 0
            for k, z in enumerate(counts):
                width = 100 * z / sum(counts)
                if z:
                    ax.barh(
                        y,
                        width,
                        left=x,
                        color=[C["blue"], C["teal"], C["verm"]][k],
                        height=0.64,
                        alpha=0.67,
                    )
                    ax.text(
                        x + width / 2,
                        y,
                        str(z),
                        ha="center",
                        va="center",
                        size=5.45,
                        weight="bold",
                    )
                x += width
        ax.set(
            yticks=range(5),
            yticklabels=[
                "Mono. 1/3",
                "B cells 1/3",
                "T cells 50%",
                "T cells 1/3",
                "T cells 20%",
            ],
            ylim=(-0.55, 4.55),
        )
        row(ax, "Highest-scoring IFN source (%)")
        ax.set_xlim(0, 100)
        ax.legend(
            handles=[
                Patch(facecolor=C[k], label=l)
                for k, l in [
                    ("blue", "T cells"),
                    ("teal", "B cells"),
                    ("verm", "Monocytes"),
                ]
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=3,
            fontsize=5.2,
            handlelength=1.25,
        )
        ax = native(113, 13, 65, 36)
        z = read16("af")
        for j, (m, lab, col, mk) in enumerate(
            [
                ("raw", "Raw", C["mid"], "o"),
                ("weighted", "EchoAudit-Prob", C["teal"], "s"),
            ]
        ):
            for y, e in enumerate(["direct_accuracy", "auroc", "top1"]):
                r = z[(z.variant == m) & (z.endpoint == e)].iloc[0]
                v = y + 0.12 - j * 0.24
                ax.plot([r.boot_low, r.boot_high], [v, v], lw=1.15, color=col)
                ax.plot(
                    r["mean"],
                    v,
                    marker=mk,
                    color=col,
                    ms=4.2,
                    label=lab if y == 0 else None,
                )
        ax.set(
            ylim=(-0.5, 2.5),
            yticks=range(3),
            yticklabels=[
                "Fixed-cutoff\naccuracy",
                "Within-donor\nAUROC",
                "Correct\nsource",
            ],
            xlim=(0.3, 0.91),
            xticks=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            xlabel="Lineage-balanced mean",
        )
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=2,
            fontsize=5.2,
            handlelength=1.25,
        )


def add_external_panels(fig, n):
    """Physical mixtures and source-score intervals, S17a and S17e."""
    if n == 2:
        src = load_table(T, "S17a")
        for j, (name, flag) in enumerate(
            [
                ("T cells in PaMIX", "T_NK"),
                ("Neutrophils in PaMIX", "Neutrophil"),
                ("CCRF-CEM in GeoMx", "T_NK"),
            ]
        ):
            left = [0, 61, 121][j]
            fig.text(
                (left + 2) / 180,
                52 / fig._h_mm,
                "ghi"[j],
                size=8.5,
                weight="bold",
                va="top",
            )
            fig.text(
                (left + 6.3) / 180,
                51.7 / fig._h_mm,
                name,
                size=6.8,
                weight="bold",
                va="top",
            )
            ax = fig.add_axes([(left + 13) / 180, 11.8 / fig._h_mm, 43.7 / 180, 31.5 / fig._h_mm])
            t = src[(src.study == ("GeoMx" if j == 2 else "PaMIX")) & src.target.eq(flag)]
            if not j:
                ax.set(
                    xlim=(2, 17),
                    ylim=(0.62, 1.73),
                    xticks=[4, 8, 12, 16],
                    xlabel="T-cell input (%)",
                    ylabel="Mean log2(CPM + 1)",
                )
                points(ax, 100 * t.truth, t.value, C["blue"], 3.7)
            else:
                groups = (
                    [
                        t[t.truth == 0],
                        t[(t.truth > 0) & (t.truth <= 0.01)],
                        t[t.truth > 0.01],
                    ]
                    if j == 1
                    else [t[t.truth == a] for a in [0, 0.01, 0.05]]
                )
                ax.axhline(
                    groups[0].value.max(),
                    ls=":",
                    lw=0.92,
                    color=C["mid"],
                    label="Highest blank",
                    zorder=1,
                )
                for i, g in enumerate(groups):
                    queue(ax, i, g.value, [C["grey"], C["blue"], C["teal"]][i], 0.43, 3.9)
                names = (
                    ["0 (12)", ">0–1 (15)", ">1–2.5 (3)"] if j == 1 else ["0 (8)", "1 (4)", "5 (8)"]
                )
                ax.set(
                    xticks=[0, 1, 2],
                    xticklabels=names,
                    xlim=(-0.55, 2.55),
                    ylim=(0.21, 0.45) if j == 1 else (0.23, 0.49),
                    yticks=np.arange(0.25, 0.45 if j == 1 else 0.5, 0.05),
                    xlabel="Neutrophil input (%)" if j == 1 else "CCRF-CEM input (%)",
                    ylabel="Mean log2(CPM + 1)" if j == 1 else "Mean marker rank",
                )
            if j != 1:
                ax.axhline(
                    t.threshold.iloc[0],
                    color=C["verm"],
                    ls="--",
                    lw=0.88,
                    label="DREAM cutoff",
                    zorder=1,
                )
            ax.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, 1.005),
                ncol=2,
                fontsize=5.1,
                handlelength=1.05,
                columnspacing=0.66,
            )
        return
    for j, name in enumerate(["B cells", "Monocytes"]):
        x = [2, 93][j]
        fig.text(x / 180, 52.0 / fig._h_mm, "gh"[j], size=8.5, weight="bold", va="top")
        fig.text(
            (x + 4.3) / 180,
            51.7 / fig._h_mm,
            name + " in reconstructed mixtures (six donors)",
            size=6.8,
            weight="bold",
            va="top",
        )
        ax = fig.add_axes([[21, 113][j] / 180, 11.8 / fig._h_mm, 65 / 180, 31.5 / fig._h_mm])

        t = pd.read_table(next(T.glob("*_S17e_*")))
        t = t[
            (t.study == "bulk327") & (t.method == "frozen_Parse") & (t.target == ["B", "M"][j])
        ].sort_values("id", ascending=False)
        assert len(t) == 6 and t.gap.min() > 0 and t.high.min() < t.low.max()
        ax.axvline(0, ls="--", lw=0.8, color=C["mid"])
        ax.hlines(range(6), t.low, t.high, color=C["mid"], lw=1.05)
        ax.scatter(
            t.low,
            range(6),
            c=C["blue"],
            s=11,
            edgecolors="white",
            lw=0.3,
            label="Highest negative",
            zorder=3,
        )
        ax.scatter(
            t.high,
            range(6),
            c=C["verm"],
            marker="s",
            s=10,
            edgecolors="white",
            lw=0.3,
            label="Lowest positive",
            zorder=3,
        )
        ax.set(
            yticks=range(6),
            yticklabels=["Donor " + str(i) for i in t.id],
            ylim=(-0.65, 5.65),
            xlabel="Model score (logit)",
            xlim=(-20, 4),
            xticks=range(-20, 5, 4),
        )
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=2,
            fontsize=5.25,
            handlelength=1,
            columnspacing=1.5,
        )


def save_fig(fig, stem):
    is_presence = "Task1_Presence" in stem
    if is_presence:
        add_external_panels(fig, 2)
    else:
        add_transfer_panels(fig, 4)
        add_external_panels(fig, 4)

    from matplotlib.text import Text

    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["svg.hashsalt"] = "EchoAudit"
    white_items = []
    for ax in fig.axes:
        if not ax.axison:
            continue
        for edge, sp in ax.spines.items():
            sp.set_visible(True)
            sp.set_linewidth(1.0)
            sp.set_edgecolor("black")
        ax.tick_params(
            direction="out",
            length=3.5,
            width=0.8,
            color="black",
            top=False,
            right=False,
            pad=3,
        )
        ax.tick_params(which="minor", length=2.4, width=0.5, top=False, right=False)
    for tx in fig.findobj(Text):
        if tx.get_color() in ("white", "#FFFFFF", "#ffffff"):
            white_items.append(tx)
        tx.set_color("black")
        tx.set_alpha(1)
        tx.set_fontfamily("Arial")
        if "10^" in tx.get_text():
            tx.set_fontsize(7.2)
        if tx.get_fontsize() < 5.05:
            tx.set_fontsize(5.05)
    finish(fig)
    for tx in white_items:
        tx.set_color("white")
    fig.canvas.draw()
    fig.savefig(OUT / (stem + ".png"), format="png", dpi=600, facecolor="white")
    fig.savefig(
        OUT / (stem + ".svg"),
        format="svg",
        dpi=600,
        facecolor="white",
        metadata={"Date": None},
    )
    fig.savefig(OUT / (stem + ".pdf"), format="pdf", dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    build_fig2()
    build_fig4()
