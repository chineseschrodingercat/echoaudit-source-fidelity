"""Draw the DREAM panel and purified-input comparisons in Extended Data Fig. 6."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
from plot_details import finish
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import os

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE if (_HERE / "manuscript").exists() else _HERE.parents[1]
ROOT = Path(os.environ.get("ECHOAUDIT_ROOT", _ROOT))

NM_DIR = (ROOT / "manuscript_NM") if (ROOT / "manuscript_NM").exists() else (ROOT / "manuscript")
T = NM_DIR / "tables"
NM_FIG = Path(os.environ.get("NM_FIG_OUT", NM_DIR / "figures"))
NM_FIG.mkdir(parents=True, exist_ok=True)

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


def save_fig(fig, stem: str):
    mpl.rcParams["svg.fonttype"] = "none"
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["svg.hashsalt"] = "EchoAudit"
    finish(fig)

    fig.savefig(NM_FIG / f"{stem}.svg")
    fig.savefig(NM_FIG / f"{stem}.pdf", dpi=600)
    fig.savefig(NM_FIG / f"{stem}.png", dpi=600)
    plt.close(fig)


def build_ed6_dream_deep():
    """Plot abundance, sublineage, purified control and Treg results from S14."""
    t2 = pd.read_table(
        T / "Supplementary_Table_S14c_DREAM_GSE199324_Task2_ParentAbundance_390Sigs.tsv"
    )
    t3a = pd.read_table(T / "Supplementary_Table_S14d_DREAM_GSE199324_Task3A_IntraCD4_31Sigs.tsv")
    t3b = pd.read_table(
        T / "Supplementary_Table_S14e_DREAM_GSE199324_Task3B_FineSublineages_277Sigs.tsv"
    )
    s14a2 = pd.read_table(
        T / "Supplementary_Table_S14a2_DREAM_GSE199324_Purified22_SanityCheck.tsv"
    )

    fig = new_fig(152)

    # Panel a: Different immune inputs in DREAM A and B + RM_36 replication on Task 2
    ax = axmm(fig, 13, 88, 70, 52)
    letter(fig, 2, 147, "a")
    title(fig, 6.2, 147, "Task 2 in DREAM panels A and B and 36 random mixtures")
    cohs = [
        ("CohortA_48", "Panel A (n=48)"),
        ("CohortB_48", "Panel B (n=48)"),
        ("RM_36_Random", "RM 36 (random)"),
    ]
    x = np.arange(len(cohs))
    w = 0.16
    for j, (gp, lbl, col) in enumerate(
        [
            ("GRADE_A", "Grade A Raw", C["teal"]),
            ("GRADE_B", "Grade B Raw", C["sky"]),
            ("GRADE_C", "Grade C Raw", C["verm"]),
            ("GRADE_D", "Grade D Raw", C["purple"]),
        ]
    ):
        vals = [
            t2[(t2["cohort"] == ck) & (t2["grade"].str.startswith(gp))]["rho_Raw"].median()
            for ck, _ in cohs
        ]
        ax.bar(x + (j - 1.5) * w, vals, w, color=col, edgecolor="white", lw=0.35, label=lbl)
        for i, v in enumerate(vals):
            if j in (0, 3):
                ax.text(
                    i + (j - 1.5) * w,
                    max(v, 0) + 0.02,
                    f"{v + 0.0 if abs(v) >= 0.005 else 0.0:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=4.2,
                    color=C["ink"],
                )
    ax.axhline(0, color=C["ink"], lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in cohs], fontsize=5.1)
    ax.set_ylim(-0.08, 1.00)
    ax.set_ylabel("Median parent abundance ρ (n = 390)")
    ax.legend(loc="upper right", ncol=2, fontsize=4.2, handlelength=0.9)

    # Panel b: Task 3A & 3B replication across RM_36, Cohort A, and Cohort B
    ax = axmm(fig, 108, 88, 70, 52)
    letter(fig, 94, 147, "b")
    title(fig, 98.2, 147, "Task 3 sublineage shares in both panels and random mixtures")
    grps = [
        (
            "T3A A/B\nRM 36 (12)",
            t3a[(t3a["cohort"] == "RM_36_Random") & (~t3a["is_dom"])],
            "part_Generic_CD4",
        ),
        (
            "T3A A/B\nA (12)",
            t3a[(t3a["cohort"] == "CohortA_48") & (~t3a["is_dom"])],
            "part_Generic_CD4",
        ),
        (
            "T3A A/B\nB (12)",
            t3a[(t3a["cohort"] == "CohortB_48") & (~t3a["is_dom"])],
            "part_Generic_CD4",
        ),
        ("T3B All\nRM 36 (277)", t3b[t3b["cohort"] == "RM_36_Random"], "part_Generic"),
        ("T3B All\nA (277)", t3b[t3b["cohort"] == "CohortA_48"], "part_Generic"),
        ("T3B All\nB (277)", t3b[t3b["cohort"] == "CohortB_48"], "part_Generic"),
    ]
    xb = np.arange(len(grps))
    wb = 0.20
    for j, (col, lbl, clr) in enumerate(
        [
            ("part_Raw", "Raw", C["grey"]),
            ("part_Prob_C6", "Source-weighted", C["blue"]),
            ("part_Prob_F12", "Fine-12 weighted", C["teal"]),
            ("GEN", "Parent markers", C["verm"]),
        ]
    ):
        vals = [g[gcol].median() if col == "GEN" else g[col].median() for _, g, gcol in grps]
        ax.bar(
            xb + (j - 1.5) * wb,
            vals,
            wb,
            color=clr,
            edgecolor="white",
            lw=0.3,
            label=lbl,
        )
    ax.axhline(0, color=C["ink"], lw=0.6)
    ax.axvline(2.5, color=C["grey_l"], ls="--", lw=0.7)
    ax.set_xticks(xb)
    ax.set_xticklabels([g[0] for g in grps], fontsize=4.3)
    ax.set_ylim(-0.22, 0.62)
    ax.set_ylabel("Median partial Spearman ρ")
    ax.legend(loc="upper right", ncol=2, fontsize=4.2, handlelength=0.9)

    # Panel c: Purified 22-population sanity check (Intra-CD4 Δlog2 + In-vitro Macro/DC polarization)
    ax = axmm(fig, 13, 14, 70, 55)
    letter(fig, 2, 76, "c")
    title(fig, 6.2, 76, "CD4 subsets in purified DREAM inputs")
    pur = s14a2.copy()
    tgts = []
    for key, label, color in (
        ("Treg", "Treg", C["teal"]),
        ("Naive_CD4", "Naive CD4", C["blue"]),
        ("Memory_CD4", "Memory CD4", C["verm"]),
    ):
        highest = pur.loc[pur.target.eq(key), "target_highest_in_CD4"]
        tgts.append((f"{label}\n({highest.sum()}/{len(highest)} top)", key, color))
    xc = np.arange(len(tgts))
    w = 0.25
    for j, (col, lbl, clr) in enumerate(
        [
            ("lfc_vs_otherCD4", "Δlog2 vs other CD4", C["teal"]),
            ("lfc_vs_cd8", "Δlog2 vs CD8 T", C["orange"]),
            ("lfc_vs_epi", "Δlog2 vs cancer", C["grey"]),
        ]
    ):
        vals = [pur[pur["target"] == k][col].median() for _, k, _ in tgts]
        ax.bar(xc + (j - 1) * w, vals, w, color=clr, edgecolor="white", lw=0.35, label=lbl)
    ax.axhline(0, color=C["ink"], lw=0.65)
    ax.set_xticks(xc)
    ax.set_xticklabels([t[0] for t in tgts], fontsize=4.9)
    ax.set_ylim(-0.75, 3.6)
    ax.set_ylabel("Median Δlog2(TPM + 1) in purified cells")
    ax.legend(loc="upper left", fontsize=4.2, handlelength=0.9)
    # Values are the mean log2(TPM + 1) of the two purified inputs per lineage.
    # The source TPM matrix is separate from the distributed analysis tables.

    # Two Treg entries contain the same genes. Fix their order across NumPy versions.
    tr = t3a.loc[t3a.cohort.eq("BM_60_TumorLike") & t3a.target.eq("Treg")].sort_values(
        ["part_Prob_F12", "sig_id"], ascending=[True, False]
    )
    better = tr.part_Prob_F12.gt(tr.part_Raw).sum()
    prefix = "All " if better == len(tr) else ""
    ax = axmm(fig, 108, 14, 70, 55)
    letter(fig, 94, 76, "d")
    title(
        fig,
        98.2,
        76,
        f"{prefix}{better}/{len(tr)} Treg sets improve with Fine-12 (60 mixtures)",
    )
    y = np.arange(len(tr))
    for i, r in enumerate(tr.itertuples()):
        ax.plot([r.part_Raw, r.part_Prob_F12], [i, i], color=C["teal"], lw=1.0, zorder=2)
        ax.scatter(
            r.part_Raw,
            i,
            s=16,
            c=C["grey"],
            edgecolors="white",
            lw=0.25,
            zorder=3,
            label="Raw" if i == 0 else None,
        )
        ax.scatter(
            r.part_Prob_F12,
            i,
            s=20,
            c=C["teal"],
            edgecolors="white",
            lw=0.25,
            zorder=4,
            label="Fine-12 weighted" if i == 0 else None,
        )
    if tr.part_Generic_CD4.nunique() != 1:
        raise ValueError("Expected one CD4 marker baseline for the tumor-like mixtures")
    baseline = round(float(tr.part_Generic_CD4.iloc[0]), 3)
    ax.axvline(
        baseline,
        color=C["verm"],
        ls="--",
        lw=0.85,
        label=f"Parent markers ({baseline:+.3f})",
    )
    ax.axvline(0, color=C["ink"], ls=":", lw=0.6)
    short_n = [
        s.replace("Bagaev::Treg", "Bagaev Treg")
        .replace("KotlovLME::Treg", "Kotlov Treg")
        .replace("Rooney_2015::Treg_Rooney_et_al", "Rooney Treg")
        .replace("xCell::Tregs", "xCell Tregs")
        .replace("EcoTyperLymphoma::Tregs ", "Lymph. Treg ")
        .replace("Charoentong2017::Regulatory T cell", "Charoentong Treg")
        .replace("ZhengSci2021::CD4+ ", "Zheng ")
        .replace("ZhengSci2021::", "Zheng ")[:26]
        for s in tr["sig_id"]
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(short_n, fontsize=4.2)
    ax.set_xlim(-0.20, 0.74)
    ax.set_xlabel("Partial Spearman ρ vs Treg/total CD4 (60 tumor-like)")
    ax.legend(loc="lower right", fontsize=4.15, handlelength=0.9)

    save_fig(fig, "ExtendedData_Fig6_DREAM_GSE199324_Deep_Validation")


if __name__ == "__main__":
    build_ed6_dream_deep()
