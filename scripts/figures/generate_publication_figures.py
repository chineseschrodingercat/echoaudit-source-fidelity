"""Generate Main Figures 1-6 and Extended Data Figures 1-6 from analysis
outputs under results/ (Nature Methods Analysis edition: 180 mm width, 450 dpi,
single toolkit nomenclature 'EchoAudit', zero jargon overload).

Run:
    python scripts/figures/generate_publication_figures.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch, Polygon, Circle, Wedge
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

FIG_DIR = Path(os.environ.get("ECHOAUDIT_FIG_DIR", str(ROOT / "manuscript" / "figures")))
VER = ROOT / "results" / "verifications"
EXP = ROOT / "results" / "expanded_atlas"
AUD = ROOT / "results" / "echoaudit_benchmark"
V2 = ROOT / "results" / "v2_remediation"
V4 = ROOT / "results" / "v4_breadth"
V5 = ROOT / "results" / "v5_final"
V6 = ROOT / "results" / "v6_final"
V7 = ROOT / "results" / "v7_audit"

MM = 1 / 25.4
W_MM = 180.0

C = dict(
    teal="#009E73", teal_l="#93D5BF", teal_bg="#E7F5EF",
    verm="#D55E00", verm_l="#F2B38A",
    orange="#E69F00", purple="#882255", purple_l="#C99AB1",
    blue="#0072B2", sky="#56B4E9", pink="#CC79A7",
    ink="#1F2933", mid="#52606D", grey="#8C96A3", grey_l="#C9D0D8", grey_xl="#E6EAEE",
    box="#F4F6F8", edge="#9AA5B1",
)
GRADES = [
    ("GRADE_A_BULK_READY", "A", "Bulk-ready", C["teal"]),
    ("GRADE_B_CAUTION_CONDITIONED", "B", "Caution", C["sky"]),
    ("GRADE_C_CROSS_LINEAGE_HIJACKED", "C", "Cross-lineage", C["orange"]),
    ("GRADE_C_CANCER_AUTONOMOUS_LEAK", "C", "Cancer-autonomous", C["verm"]),
    ("GRADE_D_SCNA_DOSAGE_ARTIFACT", "D", "Copy-number-linked", C["purple"]),
]
GRADE_COL = {g[0]: g[3] for g in GRADES}
FS_T, FS_A, FS_K = 7.0, 6.4, 5.8

LIB_RENAME = {
    "EcoTyper_69_States": "EcoTyper Carcinoma (2021)",
    "EcoTyper_Lymphoma_44": "EcoTyper Lymphoma (2021)",
    "EcoTyper_Sarcoma_23": "EcoTyper Sarcoma (2024)",
    "Spatial_EcoTyper_2026": "Spatial EcoTyper (2026)",
    "xCell_2017_64": "xCell (2017)",
    "Bagaev_29_Fges": "Bagaev MFP",
    "Kotlov_LymphomaMap_27": "Kotlov LymphomaMap",
    "Danaher_2017_14": "Danaher TIL",
    "Bindea_2013_26": "Bindea immune",
    "Charoentong_2017_28": "Charoentong",
    "Rooney_2015": "Rooney immune",
    "Core_Lineage_Anchors": "Core lineage anchors",
    "Paper1_Anchors": "Published clinical benchmarks",
    "Salcher_TableS5_Controls": "Salcher NSCLC atlas",
    "CNS_Neutrophils": "Pan-cancer neutrophil atlases",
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


def style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
        "font.size": FS_A, "axes.titlesize": FS_T, "axes.titleweight": "normal",
        "axes.labelsize": FS_T, "axes.labelweight": "normal",
        "xtick.labelsize": FS_K, "ytick.labelsize": FS_K,
        "legend.fontsize": FS_K, "legend.frameon": False, "legend.handlelength": 1.2,
        "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2, "legend.columnspacing": 0.9,
        "legend.labelspacing": 0.28, "legend.borderpad": 0.2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.75, "axes.edgecolor": C["ink"], "axes.labelcolor": C["ink"],
        "axes.labelpad": 2.3, "axes.titlepad": 2.8, "axes.grid": False,
        "xtick.major.width": 0.75, "ytick.major.width": 0.75,
        "xtick.major.size": 2.8, "ytick.major.size": 2.8, "xtick.major.pad": 1.6, "ytick.major.pad": 1.6,
        "xtick.color": C["ink"], "ytick.color": C["ink"], "text.color": C["ink"],
        "xtick.direction": "out", "ytick.direction": "out",
        "lines.linewidth": 1.0, "patch.linewidth": 0.5, "hatch.linewidth": 0.45,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "savefig.bbox": "standard", "savefig.dpi": 900, "axes.unicode_minus": True,
    })


def new_fig(h_mm):
    style()
    return plt.figure(figsize=(W_MM * MM, h_mm * MM))


def _H(fig):
    return fig.get_figheight() / MM


def axmm(fig, x, y, w, h, **kw):
    H = _H(fig)
    return fig.add_axes([x / W_MM, y / H, w / W_MM, h / H], **kw)


def letter(fig, x, y, s):
    fig.text(x / W_MM, y / _H(fig), s, fontsize=8, fontweight="bold", ha="left", va="baseline", color="black")


def title(fig, x, y, s, **kw):
    fig.text(x / W_MM, y / _H(fig), s, fontsize=FS_T, ha="left", va="baseline", **kw)


def save(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=900)
    return stem.with_suffix(".png"), stem.with_suffix(".pdf")


def bounded_x(ax, lo, hi, ticks, lim_hi):
    ax.set_xlim(lo, lim_hi)
    ax.spines["bottom"].set_bounds(lo, hi)
    ax.set_xticks(ticks)


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


# =============================================================================== Figure 1
def fig1():
    fig = new_fig(166)

    # ---------------- a: Clean single-toolkit EchoAudit schematic (top band)
    ax = axmm(fig, 0, 118, 180, 42)
    ax.set_xlim(0, 180); ax.set_ylim(0, 42); ax.axis("off")
    letter(fig, 2, 161.5, "a")
    yb, yt, ya = 1.5, 34.0, 17.75
    hy = 37.2
    BG = "#EDF0F4"
    BG2 = "#E1E6EC"
    TEAL_BG = "#DDEFE7"

    def tint(hexcol, a):
        c = np.array(mpl.colors.to_rgb(hexcol))
        return tuple(1 - a * (1 - c))

    def block(x0, x1, y0, y1, fc):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=fc, ec="none", lw=0))

    def chevron(x0, x1, y=ya, h=6.4, col="#AAB4BF"):
        w = x1 - x0; n = 0.45 * w
        ax.add_patch(Polygon([(x0, y - h / 2), (x1 - n, y - h / 2), (x1, y), (x1 - n, y + h / 2),
                              (x0, y + h / 2), (x0 + n, y)], closed=True, fc=col, ec="none"))

    def sq(x, y, s, txt, fc, fs=FS_A):
        ax.add_patch(Rectangle((x, y - s / 2), s, s, fc=fc, ec="none"))
        ax.text(x + s / 2, y - 0.05, txt, ha="center", va="center", fontsize=fs, fontweight="bold", color="white")

    col = dict(inp=(0.5, 24.5), aud=(29.0, 74.0), grd=(78.5, 106.5), rem=(111.0, 151.0), ver=(155.5, 179.5))
    heads = dict(inp="Catalog", aud="Four-axis source-fidelity audit", grd="EchoAudit grade",
                 rem="Purify & gated recovery", ver="Verification")
    for k, (x0, _) in col.items():
        ax.text(x0, hy, heads[k], fontsize=FS_T, fontweight="bold", ha="left", va="baseline", color=C["ink"])
    keys = list(col)
    for a_, b_ in zip(keys[:-1], keys[1:]):
        chevron(col[a_][1] + 0.6, col[b_][0] - 0.6)

    # Input block
    x0, x1 = col["inp"]
    block(x0, x1, yb, yt, BG)
    cx = (x0 + x1) / 2
    for k, (dx, dy) in enumerate([(-2.2, -1.8), (-1.1, -0.9), (0.0, 0.0)]):
        ax.add_patch(Rectangle((cx - 5.2 + dx, 23.0 + dy), 10.4, 7.2, fc="white" if k == 2 else "#F8F9FB", ec="none"))
    for j, (gc, gw) in enumerate([(C["teal"], 6.2), (C["verm"], 4.4), (C["teal"], 7.2), (C["purple"], 3.4), (C["grey"], 5.2)]):
        ax.add_patch(Rectangle((cx - 4.0, 28.8 - j * 1.25), gw, 0.7, fc=gc, ec="none"))
    ax.text(x0 + 2.0, 17.8, "522 signatures", fontsize=FS_T, fontweight="bold", va="center", ha="left")
    ax.text(x0 + 2.0, 14.0, "18 frameworks", fontsize=FS_A, va="center", ha="left")
    for i, t in enumerate(["EcoTyper (2021–2026)", "xCell, TIDE, Bagaev", "scRNA subcluster atlases"]):
        ax.text(x0 + 2.0, 10.0 - i * 3.1, t, fontsize=FS_K, va="center", ha="left", color=C["mid"])

    # Four audit axes
    x0, x1 = col["aud"]
    axes4 = [("Lineage ownership", "100 scRNA tumors (7 cancers)"),
             ("Spatial origin", "Visium HD + Xenium 5K (5 organs)"),
             ("Negative controls", "Ablated, PDOs, PDX, lines"),
             ("Copy-number dosage", "cis DNA-CN, causal NNLS")]
    gap = 1.0
    bh = (yt - yb - 3 * gap) / 4
    for i, (t, d) in enumerate(axes4):
        y1 = yt - i * (bh + gap); y0 = y1 - bh; ym = (y0 + y1) / 2
        block(x0, x1, y0, y1, BG)
        block(x0, x0 + 8.8, y0, y1, BG2)
        icx, icy = x0 + 4.4, ym
        if i == 0:
            for th1, th2, cc in [(90, 216, C["teal"]), (216, 396, C["verm"]), (396, 450, C["grey"])]:
                ax.add_patch(Wedge((icx, icy), 2.5, th1, th2, fc=cc, ec="white", lw=0.4))
        elif i == 1:
            s, g = 1.05, 0.18
            pal = [[0, 0, 2, 0], [0, 3, 0, 0], [1, 0, 0, 2], [0, 0, 3, 0]]
            cmap_ = {0: "#C3CBD4", 1: C["blue"], 2: C["orange"], 3: C["teal"]}
            ox, oy = icx - 2 * s - 1.5 * g, icy - 2 * s - 1.5 * g
            for r in range(4):
                for c_ in range(4):
                    ax.add_patch(Rectangle((ox + c_ * (s + g), oy + (3 - r) * (s + g)), s, s, fc=cmap_[pal[r][c_]], ec="none"))
            ax.add_patch(Rectangle((ox - 0.4, oy - 0.4), 4 * s + 3 * g + 0.8, 4 * s + 3 * g + 0.8, fc="none", ec=C["ink"], lw=0.8))
        elif i == 2:
            for ddx, ddy in [(0, 0), (1.55, 0), (-1.55, 0), (0.78, 1.35), (-0.78, 1.35), (0.78, -1.35), (-0.78, -1.35)]:
                ax.add_patch(Circle((icx - 0.4 + ddx, icy + ddy), 0.72, fc="#9AA5B1", ec="none"))
            ax.add_patch(Circle((icx + 2.35, icy + 1.5), 0.7, fc="none", ec=C["verm"], lw=0.8, ls=(0, (1.5, 1))))
        else:
            xs = [icx - 2.8, icx - 0.8, icx - 0.8, icx + 0.8, icx + 0.8, icx + 2.8]
            ys = [icy - 1.2, icy - 1.2, icy + 1.8, icy + 1.8, icy - 1.2, icy - 1.2]
            ax.add_patch(Polygon([(icx - 0.8, icy - 1.2), (icx - 0.8, icy + 1.8), (icx + 0.8, icy + 1.8),
                                  (icx + 0.8, icy - 1.2)], closed=True, fc=tint(C["purple"], 0.35), ec="none"))
            ax.plot(xs, ys, color=C["purple"], lw=1.2)
            ax.plot([icx - 2.8, icx + 2.8], [icy - 2.1, icy - 2.1], color=C["mid"], lw=0.5)
        ax.text(x0 + 10.4, ym + 1.25, t, fontsize=FS_A, fontweight="bold", va="center", ha="left")
        ax.text(x0 + 10.4, ym - 1.65, d, fontsize=FS_K, va="center", ha="left", color=C["mid"])

    # Grades A-D
    x0, x1 = col["grd"]
    rows_g = [("A", ["Bulk-ready"], [C["teal"]]), ("B", ["Caution"], [C["sky"]]),
              ("C", ["Cross-lineage or", "cancer-autonomous"], [C["orange"], C["verm"]]),
              ("D", ["Copy-number-linked"], [C["purple"]])]
    th, tg = 6.8, 1.5
    top = (yt + yb) / 2 + (4 * th + 3 * tg) / 2
    for i, (g, lines, cols) in enumerate(rows_g):
        y1 = top - i * (th + tg); y0 = y1 - th; ym = (y0 + y1) / 2
        block(x0, x1, y0, y1, tint(cols[-1], 0.16))
        if len(cols) == 1:
            sq(x0, ym, th, g, cols[0], fs=FS_T)
        else:
            ax.add_patch(Rectangle((x0, y0), th / 2, th, fc=cols[0], ec="none"))
            ax.add_patch(Rectangle((x0 + th / 2, y0), th / 2, th, fc=cols[1], ec="none"))
            ax.text(x0 + th / 2, ym - 0.05, g, ha="center", va="center", fontsize=FS_T, fontweight="bold", color="white")
        for j, ln in enumerate(lines):
            ax.text(x0 + th + 1.1, ym + (1.3 - 2.6 * j if len(lines) > 1 else 0), ln, fontsize=FS_K, va="center", ha="left", color=C["ink"])

    # Remediation block (plain English: audit, purify, gated recovery)
    x0, x1 = col["rem"]
    block(x0, x1, yb, yt, TEAL_BG)
    for yy, gc in zip([30.6, 29.1, 27.6, 26.1, 24.6, 23.1], [C["teal"], C["verm"], C["teal"], C["purple"], C["verm"], C["teal"]]):
        ax.add_patch(Rectangle((x0 + 2.3, yy - 0.4), 4.6, 0.8, fc=gc, ec="none"))
    for xg, lab in [(x0 + 12.2, "1a"), (x0 + 18.2, "1b")]:
        ax.add_patch(Rectangle((xg, 22.3), 1.3, 9.0, fc=C["teal"], ec="none"))
        ax.text(xg + 0.65, 32.5, lab, ha="center", va="center", fontsize=FS_K, fontweight="bold", color=C["teal"])
    ax.annotate("", xy=(x0 + 11.6, 26.8), xytext=(x0 + 7.6, 26.8),
                arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.16", lw=0.9, color=C["mid"], shrinkA=0, shrinkB=0))
    ax.annotate("", xy=(x0 + 25.0, 26.8), xytext=(x0 + 20.1, 26.8),
                arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.16", lw=0.9, color=C["mid"], shrinkA=0, shrinkB=0))
    for yy in [29.1, 27.6, 26.1, 24.6]:
        ax.add_patch(Rectangle((x0 + 25.8, yy - 0.4), 4.6, 0.8, fc=C["teal"], ec="none"))
    hs_ = [[0.9, 0.2, 0.1], [0.15, 0.8, 0.2], [0.1, 0.25, 0.85]]
    for r in range(3):
        for c_ in range(3):
            ax.add_patch(Rectangle((x0 + 32.0 + c_ * 1.5, 29.0 - r * 1.5), 1.35, 1.35, fc=tint(C["teal"], hs_[r][c_]), ec="none"))
    steps = [("1a", "Parent-anchor presence gate"), ("1b", "Deconvolution proportion gate"), ("2", "Purified, floor-aware recovery")]
    for k, (lab, txt) in enumerate(steps):
        yy = 16.5 - k * 5.2
        sq(x0 + 2.3, yy, 3.8, lab, C["teal"], fs=FS_K)
        ax.text(x0 + 7.4, yy, txt, fontsize=FS_K, va="center", ha="left", color=C["ink"])

    # Verification block
    x0, x1 = col["ver"]
    block(x0, x1, yb, yt, BG)
    vers = [("CPTAC prot. (770)", C["blue"]), ("5-organ spatial", C["teal"]), ("Real bulk + LOCO", C["teal"]),
            ("TCGA (n = 8,086)", C["mid"]), ("6 ICB trials (662)", C["pink"])]
    for i, (t, cc) in enumerate(vers):
        yy = yt - 4.4 - i * 5.8
        ax.add_patch(Rectangle((x0 + 1.5, yy - 0.75), 1.5, 1.5, fc=cc, ec="none"))
        ax.text(x0 + 3.8, yy, t, fontsize=FS_K, va="center", ha="left", color=C["ink"])

    # ---------------- b: Pan-atlas 22-library EchoAudit grade distribution (tall bottom-left)
    gd = pd.read_table(AUD / "echoaudit_522sigs_master_grade_card.tsv")
    st = gd[gd["EchoAudit_Grade"] != "EXEMPT_FUNCTIONAL_OR_NONTME"].copy()
    st["lib"] = st["library"].map(lambda x: LIB_RENAME.get(x, x.replace("_", " ")))
    piv = pd.crosstab(st["lib"], st["EchoAudit_Grade"])
    for g in GRADES:
        if g[0] not in piv.columns:
            piv[g[0]] = 0
    piv["tot"] = piv[[g[0] for g in GRADES]].sum(axis=1)
    bad = ["GRADE_C_CROSS_LINEAGE_HIJACKED", "GRADE_C_CANCER_AUTONOMOUS_LEAK", "GRADE_D_SCNA_DOSAGE_ARTIFACT"]
    piv["fail"] = piv[bad].sum(axis=1) / piv["tot"]
    piv = piv.sort_values(["fail", "GRADE_A_BULK_READY"], ascending=[True, False])

    ax = axmm(fig, 44, 11, 44, 92)
    letter(fig, 2, 113.5, "b")
    title(fig, 6.2, 113.5, f"Pan-atlas grades (n = {int(piv['tot'].sum())}: 61.5% bulk, 63.4% scRNA fail)")
    yl = np.arange(len(piv))
    left = np.zeros(len(piv))
    for g, lg, name, colr in GRADES:
        v = 100 * piv[g].to_numpy() / piv["tot"].to_numpy()
        ax.barh(yl, v, left=left, height=0.72, color=colr, ec="white", lw=0.3)
        left += v
    ax.set_yticks(yl); ax.set_yticklabels([f"{n} ({int(t)})" for n, t in zip(piv.index, piv["tot"])])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(piv) - 0.4, -0.6)
    ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Strict cell-type signatures (%)")
    ax.legend([Patch(fc=g[3]) for g in GRADES], [f"{g[1]} {g[2].lower()}" for g in GRADES],
              loc="lower left", bbox_to_anchor=(-0.94, 1.008), ncol=3, handlelength=0.85, columnspacing=0.65,
              borderaxespad=0, fontsize=5.5)

    # ---------------- c: Official EcoTyper absent-lineage calls (in-distribution FIRST, top-right)
    ax = axmm(fig, 134, 67, 43, 41)
    letter(fig, 96, 113.5, "c")
    title(fig, 100.2, 113.5, "Absent-lineage calls by official EcoTyper")
    rows_b = [
        ("Lineage-ablated tumors (46)\nin-distribution, non-epi.", 50, 63, C["verm"]),
        ("In-vivo breast PDX (93)\nhuman-stroma-free, non-epi.", 49, 63, C["verm"]),
        ("Human bladder PDOs (28)\npassaged real bulk, non-epi.", 27, 63, C["verm"]),
        ("DepMap carcinoma (899)\npure lines, non-epi.", 60, 63, C["verm"]),
        ("DepMap carcinoma (899)\nnative epithelial (pos. ctrl)", 6, 6, C["mid"]),
        ("Lymphoma B lines (108)\nnon-B states", 37, 39, C["verm"]),
        ("Sarcoma lines (131)\nnon-malignant states", 16, 23, C["verm"]),
        ("Gaussian noise null\nall states", 3, 69, C["grey_l"]),
    ]
    y = np.arange(len(rows_b))
    p = np.array([100 * k / n for _, k, n, _ in rows_b])
    ci = np.array([wilson(k, n) for _, k, n, _ in rows_b])
    ax.barh(y, p, height=0.62, color=[r[3] for r in rows_b], lw=0)
    ax.errorbar(p, y, xerr=[p - ci[:, 0], ci[:, 1] - p], fmt="none", ecolor=C["ink"], elinewidth=0.75, capsize=1.4, capthick=0.75)
    for i, (_, k, n, _) in enumerate(rows_b):
        ax.text(ci[i, 1] + 2.2, i, f"{k}/{n} ({p[i]:.0f}%)", va="center", ha="left", fontsize=5.4)
    ax.axvline(5, color=C["mid"], lw=0.55, ls=(0, (3, 2)))
    ax.text(6.8, -0.7, "5%", fontsize=5.4, color=C["mid"], va="center", ha="left")
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows_b], fontsize=5.4)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(rows_b) - 0.45, -1.0)
    bounded_x(ax, 0, 100, [0, 50, 100], 148)
    ax.set_xlabel("States passing recovery QC (%)")

    # ---------------- d: Four EcoTyper releases (2021-2026) zero-TME co-variation (bottom-right)
    ax = axmm(fig, 128, 11, 43, 41)
    letter(fig, 96, 56.5, "d")
    title(fig, 100.2, 56.5, "Four EcoTyper releases (2021–2026): zero-TME co-variation")
    rows_c = [
        ("Lymphoma LE4 (2021)", 0.726, C["verm"]),
        ("Lymphoma LE9 (2021)", 0.695, C["verm"]),
        ("Carcinoma CE1 (2021)", 0.649, C["verm"]),
        ("Sarcoma E3 (2024)", 0.648, C["verm"]),
        ("Carcinoma CE7 (2021)", 0.589, C["purple"]),
        ("Spatial SE08 (2026)", 0.558, C["blue"]),
        ("Spatial SE07 (2026)", 0.515, C["blue"]),
        ("Spatial SE10 (2026)", 0.437, C["blue"]),
        ("Cross-SE pairs (bg.)", 0.044, C["grey"]),
    ]
    y = np.arange(len(rows_c))
    for i, (_, v, colr) in enumerate(rows_c):
        ax.plot([0, v], [i, i], color=colr, lw=1.4, solid_capstyle="butt")
        ax.scatter([v], [i], s=20, color=colr, zorder=3, lw=0)
        ax.text(v + 0.025, i, f"{v:.3f}", va="center", ha="left", fontsize=5.5)
    for yy in (4.5, 7.5):
        ax.axhline(yy, color=C["grey_l"], lw=0.5)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows_c], fontsize=5.5)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(rows_c) - 0.45, -0.55)
    bounded_x(ax, 0, 0.8, [0, 0.4, 0.8], 0.96)
    ax.set_xlabel("Within-ecotype NMF H ρ (pure cancer lines)")
    for (r0, r1, txt) in [(0, 4, "Bulk-imputed"), (5, 7, "scRNA/spatial")]:
        tr = ax.get_yaxis_transform()
        ax.plot([1.03, 1.03], [r0 - 0.3, r1 + 0.3], transform=tr, color=C["mid"], lw=0.55, clip_on=False)
        ax.text(1.07, (r0 + r1) / 2, txt, transform=tr, rotation=270, va="center", ha="left",
                fontsize=5.3, color=C["mid"], clip_on=False)
    return fig


# =============================================================================== Figure 2
def ce7_bands():
    cb = pd.read_table(VER / "v2_cytoband_enrichment_all69states.tsv")
    out = []
    for sid, band, lbl in [("CD4.T.cells_S06", "7q21", "CD4 T S06"),
                           ("Monocytes.and.Macrophages_S08", "13q34", "Mac S08"),
                           ("PCs_S06", "12q14", "PC S06")]:
        r = cb[(cb["ID"] == sid) & (cb["band"] == band)].iloc[0]
        out.append((f"Carcinoma CE7 · {lbl}", band, float(r["fold_enrichment"]), -np.log10(float(r["p_value"]))))
    return out


def fig2():
    fig = new_fig(152)

    # ---------------- a: Within-lineage expression fidelity
    v4 = pd.read_table(VER / "v4_all69_ecotyper_within_lineage_expression.tsv")
    v4 = v4[~v4["ID"].isin(["Endothelial.cells_S03", "Fibroblasts_S07"])].copy()
    bx = v4["BladderSC_named_to_top_ratio"].to_numpy(float)
    vy = v4["VHD_named_to_top_ratio"].to_numpy(float)
    ax = axmm(fig, 14, 96, 46, 44)
    letter(fig, 2, 146.5, "a"); title(fig, 6.2, 146.5, "Within-lineage expression fidelity in two cohorts")
    ec = v4["Ecotype"]
    grp = [("CE9 / CE10 (immune)", ec.isin(["CE9", "CE10"]), C["teal"], "o", 14, 6),
           ("CE1 (stroma-dominated)", ec == "CE1", C["orange"], "s", 14, 5),
           ("CE7 (copy-number)", ec == "CE7", C["purple"], "D", 14, 5),
           ("Other states", ~ec.isin(["CE1", "CE7", "CE9", "CE10"]), C["grey_l"], "o", 10, 2)]
    for lbl, m, colr, mk, s, z in grp:
        m = m.to_numpy()
        ax.scatter(bx[m], vy[m], s=s, c=colr, marker=mk, edgecolors="white", linewidths=0.3, label=lbl, zorder=z)
    ax.axvline(0.5, color=C["grey"], lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.axhline(0.5, color=C["grey"], lw=0.5, ls=(0, (2, 2)), zorder=1)
    lab = {"CD8.T.cells_S03": ("CD8 T S03 (CE9)", (1.10, 1.05), "left"),
           "CD4.T.cells_S06": ("CD4 T S06 (CE7)", (1.10, 0.86), "left"),
           "Monocytes.and.Macrophages_S06": ("Mac S06 (CE1)", (0.02, 0.56), "left")}
    for sid, (txt, (tx, ty), ha) in lab.items():
        r = v4[v4["ID"] == sid].iloc[0]
        ax.annotate(txt, xy=(r["BladderSC_named_to_top_ratio"], r["VHD_named_to_top_ratio"]), xytext=(tx, ty),
                    ha=ha, va="center", fontsize=FS_A, zorder=6, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=C["mid"], shrinkA=1.0, shrinkB=2.0))
    ax.set_xlim(-0.04, 1.06); ax.set_ylim(-0.04, 1.1)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("Named-to-top ratio (bladder scRNA-seq)")
    ax.set_ylabel("Named-to-top ratio (Visium HD 8 µm)")
    ax.legend(loc="lower left", bbox_to_anchor=(1.03, 0.0), handletextpad=0.2, borderaxespad=0)

    # ---------------- b: Copy-number dosage across 1,301 cancer lines
    s4 = pd.read_table(VER / "v5_depmap_all69states_dna_cn_causality.tsv")
    s4 = s4[~s4["ID"].isin(["Endothelial.cells_S03", "Fibroblasts_S07"])].sort_values(
        "med_gene_cis_RNA_CN_rho", ascending=False).reset_index(drop=True)
    assert len(s4) == 69
    ce7 = {"CD4.T.cells_S06", "Monocytes.and.Macrophages_S08", "PCs_S06", "Fibroblasts_S04"}
    cols = [C["purple"] if s in ce7 else (C["orange"] if e == "CE1" else C["grey_l"]) for s, e in zip(s4["ID"], s4["Ecotype"])]
    ax = axmm(fig, 110, 96, 67, 44)
    letter(fig, 97, 146.5, "b"); title(fig, 101.2, 146.5, "Copy-number-associated states across 1,301 cancer lines")
    ax.bar(np.arange(69), s4["med_gene_cis_RNA_CN_rho"], width=0.78, color=cols, lw=0)
    ax.axhline(0, color=C["ink"], lw=0.5)
    ax.axhline(0.35, color=C["purple"], lw=0.6, ls=(0, (3, 2)))
    ax.text(68.5, 0.362, "Grade D threshold (ρ = 0.35)", ha="right", va="bottom", fontsize=FS_K, color=C["purple"])
    ax.text(6.5, 0.545, "CE7 states rank 1–4 of 69\nmedian ρ = 0.433 vs 0.094\n"
            r"exact permutation P = 1.16 × 10$^{-6}$", ha="left", va="top", fontsize=FS_K, color=C["purple"], linespacing=1.25)
    ax.set_xlim(-1.2, 69.2); ax.set_ylim(-0.03, 0.56); ax.set_yticks([0, 0.2, 0.4])
    ax.set_xticks([0, 19, 39, 59]); ax.set_xticklabels(["1", "20", "40", "60"])
    ax.set_xlabel("Carcinoma EcoTyper states, ranked (n = 69)")
    ax.set_ylabel("Median cis RNA–DNA CN ρ")
    ax.legend([Patch(fc=C["purple"]), Patch(fc=C["orange"]), Patch(fc=C["grey_l"])],
              ["CE7", "CE1", "Other"], loc="upper right", bbox_to_anchor=(1.0, 0.6), handlelength=0.9)

    # ---------------- c: Causal SCNA amplicon intervention -> downstream official EcoTyper KL-NMF + ecotype closed loop
    scna = pd.read_table(V2 / "v18_scna_causal_intervention_hires.tsv")
    e3_5 = pd.read_table(V6 / "e3_5seed_stability.tsv")
    letter(fig, 2, 81.5, "c"); title(fig, 6.2, 81.5, "Causal SCNA leak → official EcoTyper NMF ecotype (5 seeds)")

    # c-left: sliding-window NNLS cis-CN leakage curves
    ax1 = axmm(fig, 13, 14, 37, 50)
    sds = [0.00, 0.03, 0.06, 0.10]
    x_s = np.arange(len(sds))
    scna_lines = [
        ("Amplicon_Shared_Epi+Imm", "Imputed_Epi_cisCN_rho", "Epithelial", C["mid"], "--", "s"),
        ("Amplicon_Shared_Epi+Imm", "Imputed_TNK_cisCN_rho", "T/NK (true=0)", C["purple"], "-", "o"),
        ("Amplicon_Shared_Epi+Imm", "Imputed_Myeloid_cisCN_rho", "Myeloid (true=0)", C["verm"], "-", "^"),
        ("Amplicon_GradeA_T_Excl", "Imputed_TNK_cisCN_rho", "Grade A T-excl.", C["teal"], "-", "D"),
        ("Control_NoAmplicon", "Imputed_TNK_cisCN_rho", "No-amp ctrl", C["grey"], ":", "v"),
    ]
    for gc, col_s, lbl, colr, ls, mk_s in scna_lines:
        sub_c = scna[scna["Gene_Class"] == gc].set_index("FracNoise_SD")
        ys = [float(sub_c.loc[s, col_s]) for s in sds]
        ax1.plot(x_s, ys, color=colr, ls=ls, marker=mk_s, ms=3.3, lw=1.1, label=lbl)
    ax1.axhline(0, color=C["ink"], lw=0.45)
    ax1.text(0.03, 0.36, "T/NK–Mye ρ:\n0.28→0.74→0.91", transform=ax1.transAxes,
             fontsize=4.6, color=C["purple"], va="center", ha="left", linespacing=1.15)
    ax1.set_xticks(x_s); ax1.set_xticklabels(["0.00\n(oracle)", "0.03", "0.06", "0.10"], fontsize=5.0)
    ax1.set_ylim(-0.02, 0.48); ax1.set_yticks([0, 0.2, 0.4])
    ax1.set_xlabel("Fraction noise (SD)", fontsize=FS_A)
    ax1.set_ylabel("Imputed cis DNA-CN ρ", fontsize=FS_A)
    ax1.legend(loc="lower left", bbox_to_anchor=(-0.08, 1.01), ncol=2, fontsize=4.5,
               handlelength=0.95, columnspacing=0.45, borderaxespad=0.05)

    # c-right: Downstream official EcoTyper KL-NMF + 30-bootstrap recovery (Z>1.65) + Jaccard phantom CE7 ecotypes (5 seeds)
    ax2 = axmm(fig, 60, 14, 34, 50)
    arms_e3 = [
        ("CAUSAL_AMPLICON", "Causal\namplicon", C["purple"]),
        ("NO_AMPLICON_NULL", "No-amp\nnull", C["grey"]),
        ("GRADE_A_AMPLICON_CTRL", "Grade A\namp ctrl", C["sky"]),
        ("ECHOAUDIT_PURIFIED_CAUSAL", "EchoAudit\npurified", C["teal"]),
    ]
    xe3 = np.arange(len(arms_e3)); we3 = 0.25
    for i, (ak, _, acol) in enumerate(arms_e3):
        s00 = e3_5[(e3_5["Arm"] == ak) & (e3_5["Noise_SD"] == 0.0)]
        s06 = e3_5[(e3_5["Arm"] == ak) & (e3_5["Noise_SD"] == 0.06)]
        v_d00 = 100.0 * float((s00["PhantomCE7_Ecotypes_Disc"] > 0).mean())
        v_d06 = 100.0 * float((s06["PhantomCE7_Ecotypes_Disc"] > 0).mean())
        v_v06 = 100.0 * float((s06["PhantomCE7_Ecotypes_Val"] > 0).mean())
        ax2.bar(i - we3, v_d00, we3 * 0.88, facecolor="white", edgecolor=acol, lw=0.85, zorder=2)
        ax2.bar(i, v_d06, we3 * 0.88, color=acol, lw=0, zorder=3)
        ax2.bar(i + we3, v_v06, we3 * 0.88, color=acol, alpha=0.45, hatch="///", edgecolor=acol, lw=0.5, zorder=2)
        if i == 0:
            ax2.text(i - we3 / 2, v_d00 + 2.5, "5/5 each", ha="center", va="bottom", fontsize=4.3, color=acol, fontweight="bold")
            ax2.text(i + we3 + 0.04, v_v06 + 2.5, "4/5", ha="center", va="bottom", fontsize=4.3, color=acol)
        else:
            ax2.text(i, 3.0, "0/5", ha="center", va="bottom", fontsize=4.5, color=C["ink"] if i < 3 else C["teal"], fontweight="bold")
    ax2.text(0.98, 0.86, "Causal Jaccard 0.61–0.66\n" + r"(P $\leq$ 3.4×10$^{-10}$); Val 1/5 (SD0)" + "\n& 4/5 (SD.06); no Fisher gate\nPurif. native: 6/8 → 7/8 (6–8/8)",
             transform=ax2.transAxes, ha="right", va="top", fontsize=4.1, color=C["ink"], linespacing=1.18,
             bbox=dict(boxstyle="round,pad=0.18", fc=C["box"], ec=C["edge"], lw=0.4))
    ax2.set_xticks(xe3); ax2.set_xticklabels([a[1] for a in arms_e3], fontsize=4.7)
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylim(0, 118); ax2.set_yticks([0, 50, 100])
    ax2.set_ylabel("Seeds forming phantom CE7 (%)", fontsize=FS_A)
    ax2.legend([Patch(fc="white", ec=C["purple"], lw=0.8), Patch(fc=C["purple"]),
                Patch(fc=C["purple_l"], hatch="///", ec=C["purple"], lw=0.5)],
               ["Disc (SD=0)", "Disc (SD=.06)", "Val (SD=.06)"],
               loc="lower left", bbox_to_anchor=(-0.06, 1.01), ncol=3, fontsize=4.3,
               handlelength=0.75, columnspacing=0.35, borderaxespad=0.05)

    # ---------------- d: Molecular-majority boundary
    gd = pd.read_table(V2 / "per_tumor_molecular_share_reconciliation.tsv")
    st = gd[gd["strict_cell_type"].astype(bool) & gd["med_parent_f"].notna() & gd["med_parent_R"].notna()].copy()
    st = st[(st["med_parent_f"] > 0) & (st["med_parent_R"] > 0)]
    ax = axmm(fig, 111, 14, 41, 56)
    letter(fig, 100, 81.5, "d"); title(fig, 104.2, 81.5, f"Molecular-majority boundary ({len(st)} strict signatures)")
    f = np.logspace(np.log10(1.5e-3), np.log10(0.7), 300)
    rs = (1 - f) / f
    ax.fill_between(f, rs, 1e4, color=C["teal_bg"], lw=0, zorder=0)
    ax.plot(f, rs, color=C["ink"], ls=(0, (4, 2)), lw=0.9, zorder=2)
    mk = {"GRADE_A_BULK_READY": ("o", 12), "GRADE_B_CAUTION_CONDITIONED": ("o", 10),
          "GRADE_C_CROSS_LINEAGE_HIJACKED": ("s", 10), "GRADE_C_CANCER_AUTONOMOUS_LEAK": ("^", 11),
          "GRADE_D_SCNA_DOSAGE_ARTIFACT": ("D", 13)}
    hs, ls_ = [], []
    for g, letter_g, name, colr in GRADES:
        sub = st[st["EchoAudit_Grade"] == g]
        m, s = mk[g]
        ax.scatter(sub["med_parent_f"], sub["med_parent_R"], s=s, c=colr, marker=m, edgecolors="white",
                   linewidths=0.25, alpha=0.9, zorder=3)
        hs.append(Line2D([], [], marker=m, ls="none", mfc=colr, mec="white", mew=0.3, ms=4.2))
        ls_.append(f"{letter_g} {name.lower()}")
    hs.append(Line2D([], [], color=C["ink"], ls=(0, (4, 2)), lw=0.9)); ls_.append("(1 − f) / f boundary")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1.8e-3, 0.6); ax.set_ylim(0.05, 2000)
    ax.text(2.3e-3, 1500, "Parent molecular majority\n98.3% disc. · 97.2% unseen Shapley\n(309/318 pairs · 75/77 unique)", fontsize=4.7, color=C["teal"], va="top", ha="left")
    ax.set_xlabel("Median parent transcript fraction, f")
    ax.set_ylabel("Median parent specificity ratio, R")
    ax.legend(hs, ls_, loc="upper left", bbox_to_anchor=(1.03, 1.0), borderaxespad=0, handletextpad=0.3, fontsize=5.3)
    return fig


# =============================================================================== Figure 3 (Spatial)
def _pitch(x, y):
    pts = np.c_[x, y]
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    d[d == 0] = np.inf
    return float(np.median(d.min(1)))


def _pts_per_unit(fig, ax):
    fig.canvas.draw()
    bb = ax.get_window_extent()
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    return min(bb.width / abs(x1 - x0), bb.height / abs(y1 - y0)) * 72.0 / fig.dpi


def fig3():
    fig = new_fig(144)
    roi8 = pd.read_table(V2 / "v14_p1crc_roi_8um_singlets.tsv.gz")
    roi56 = pd.read_table(V2 / "v14_p1crc_roi_56um_tiles.tsv.gz")
    x0, y0 = float(roi8["X"].min()), float(roi8["Y"].min())
    for d in (roi8, roi56):
        d["Xr"] = d["X"] - x0; d["Yr"] = d["Y"] - y0
    xr = (min(roi8["Xr"].min(), roi56["Xr"].min()) - 1, max(roi8["Xr"].max(), roi56["Xr"].max()) + 1)
    yr = (min(roi8["Yr"].min(), roi56["Yr"].min()) - 1, max(roi8["Yr"].max(), roi56["Yr"].max()) + 1)

    ax = axmm(fig, 6, 78, 78, 56)
    letter(fig, 2, 139.5, "a"); title(fig, 6.2, 139.5, f"P1CRC tissue ROI: native 8 µm singlets (n = {len(roi8):,})")
    comp = [("epithelial", "Tumor epithelium", "#CDD3DA", 0.9), ("stroma", "Stroma / CAF", C["orange"], 1.1),
            ("myeloid", "Myeloid", C["blue"], 1.6), ("T_NK", "T / NK", C["teal"], 1.6), ("B", "B / plasma", C["pink"], 1.6)]
    for ck, cl, cc, sz in comp:
        s = roi8[roi8["Compartment"] == ck]
        ax.scatter(s["Xr"], s["Yr"], s=sz, c=cc, lw=0, label=cl, rasterized=True)
    ax.set_xlim(*xr); ax.set_ylim(*yr); ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(C["grey_l"]); sp.set_linewidth(0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=5, markerscale=2.6, handletextpad=0.1,
              columnspacing=0.7, fontsize=FS_K, borderaxespad=0.1)

    ax = axmm(fig, 92, 78, 70, 56)
    letter(fig, 90, 139.5, "b"); title(fig, 94.2, 139.5, "56 µm tiles: CE1 Mac S06 on zero-myeloid stroma")
    ax.set_xlim(*xr); ax.set_ylim(*yr); ax.set_aspect("equal", adjustable="box")
    pitch = _pitch(roi56["Xr"].to_numpy(), roi56["Yr"].to_numpy())
    ms = (pitch * _pts_per_unit(fig, ax) * 0.93) ** 2
    sc = roi56["score_CE1_MacS06"]
    norm = TwoSlopeNorm(vmin=float(sc.min()), vcenter=0.0, vmax=float(sc.max()))
    h = ax.scatter(roi56["Xr"], roi56["Yr"], c=sc, s=ms, marker="s", cmap="RdBu_r", norm=norm, lw=0, rasterized=True)
    zm = (roi56["n_myeloid"] == 0) & (roi56["anc_myeloid_umi"] == 0) & (sc >= np.quantile(sc, 0.75))
    ax.scatter(roi56.loc[zm, "Xr"], roi56.loc[zm, "Yr"], s=ms * 1.05, marker="s", facecolors="none",
               edgecolors="black", linewidths=0.7, zorder=4)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(C["grey_l"]); sp.set_linewidth(0.5)
    ax.legend([Line2D([], [], marker="s", ls="none", mfc="none", mec="black", mew=0.7, ms=4)],
              [f"Top-quartile tiles with zero myeloid singlets and anchor UMIs (n = {int(zm.sum())})"],
              loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=FS_K, borderaxespad=0.1, handletextpad=0.3)
    cax = axmm(fig, 165, 88, 2.2, 36)
    cb = fig.colorbar(h, cax=cax, ticks=[-0.4, 0, 0.5, 1.0])
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=FS_K, length=2, width=0.5)
    cb.set_label("CE1 Mac S06 score (z)", fontsize=FS_K)

    # ---------------- c: Five-organ spatial parent share: CRC Visium HD 8 um vs 4-organ Xenium Prime 5K true single cells
    pou = pd.read_table(V2 / "v14_visium_hd_unconditional_POU_522sigs.tsv")
    gd = pd.read_table(AUD / "echoaudit_522sigs_master_grade_card.tsv")[["sig_id", "EchoAudit_Grade", "strict_cell_type"]]
    pou = pou.merge(gd, on="sig_id", how="inner")
    pou = pou[pou["strict_cell_type"].astype(bool) & (pou["named_parent"] != "epithelial")]
    c2_x = pd.read_table(V4 / "c2_xenium5k_4cancers_singlecell_audit.tsv")
    c2_g = c2_x.groupby(["sig_id", "grade"]).agg(cond=("Cond_Raw", "median"), lo=("Lo_Raw", "median")).reset_index()
    g_map_x = {
        "GRADE_A_BULK_READY": "Grade_A",
        "GRADE_B_CAUTION_CONDITIONED": "Grade_B",
        "GRADE_C_CROSS_LINEAGE_HIJACKED": "Grade_C_Cross",
        "GRADE_C_CANCER_AUTONOMOUS_LEAK": "Grade_C_Canc",
        "GRADE_D_SCNA_DOSAGE_ARTIFACT": "Grade_D",
    }

    ax = axmm(fig, 14, 13, 66, 50)
    letter(fig, 2, 69.5, "c"); title(fig, 6.2, 69.5, "Spatial parent share: Visium HD 8 µm vs Xenium 5K single cells")
    w3 = 0.34
    for i, (g, lg, name, colr) in enumerate(GRADES):
        d = pou[pou["EchoAudit_Grade"] == g]
        v_c = float(d["VHD_Cond_P_over_PO_pct"].median())
        v_lo = float(d["VHD_Uncond_Lower_P_over_POU_pct"].median())
        dx = c2_g[c2_g["grade"] == g_map_x[g]]
        x_c = float(dx["cond"].median())
        x_lo = float(dx["lo"].median())
        # Left bar: CRC Visium HD 8 um (open hatched); Right bar: 4-organ Xenium 5K single cells (solid)
        ax.bar(i - w3 / 2, v_c, w3 * 0.88, facecolor="white", edgecolor=colr, hatch="////", lw=0.75, zorder=2)
        ax.scatter([i - w3 / 2], [v_lo], s=11, color=colr, marker="v", lw=0, zorder=4)
        ax.bar(i + w3 / 2, x_c, w3 * 0.88, color=colr, lw=0, zorder=3)
        ax.scatter([i + w3 / 2], [x_lo], s=11, color=C["ink"], marker="v", lw=0, zorder=4)
        ax.text(i - w3 / 2, v_c + 1.5, f"{v_c:.1f}%", ha="center", va="bottom", fontsize=4.6, color=C["mid"])
        ax.text(i + w3 / 2, x_c + 1.5, f"{x_c:.1f}%", ha="center", va="bottom", fontsize=4.8, color=C["ink"], fontweight="bold")
    ax.axhline(50.0, color=C["mid"], lw=0.55, ls=(0, (3, 2)), zorder=1)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["A\nbulk-ready", "B\ncaution", "C\ncross-lin.", "C\ncancer-aut.", "D\ncopy num."], fontsize=5.3)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 4.5); ax.set_ylim(0, 78); ax.set_yticks([0, 25, 50, 75])
    ax.set_ylabel("Conditional parent share P/(P + O) (%)")
    ax.text(0.98, 0.56, "Same-slide Xenium Gr. A:\n55.9% SC → 49.5% (16 µm)\n→ 29.3% (32 µm) → 18.3% (56 µm)",
            transform=ax.transAxes, ha="right", va="top", fontsize=4.3, color=C["teal"], linespacing=1.18,
            bbox=dict(boxstyle="round,pad=0.18", fc=C["box"], ec=C["edge"], lw=0.4))
    ax.legend([Patch(fc="white", ec=C["mid"], hatch="////", lw=0.75),
               Patch(fc=C["mid"], lw=0),
               Line2D([], [], marker="v", ls="none", color=C["ink"], ms=3.5)],
              ["Hatched: CRC Visium HD 8 µm (3 slides)", "Solid: 4-organ Xenium 5K (1.25M; 31.2% singlets)", "Unconditional lower bound"],
              loc="upper right", bbox_to_anchor=(1.0, 1.01), borderaxespad=0, fontsize=4.5, handlelength=1.0)

    cp = pd.read_table(V2 / "v14_visium_hd_disjoint_anchor_coloc_per_patient.tsv")
    cs = pd.read_table(V2 / "v14_visium_hd_disjoint_anchor_coloc_summary.tsv")
    pairs = [("EcoTyper::Monocytes/Macrophages S06", "EcoTyper::NK cells S03", "CE1: Mac S06 – NK S03", C["verm"]),
             ("EcoTyper::NK cells S03", "EcoTyper::Neutrophils S03", "CE1: NK S03 – PMN S03", C["verm"]),
             ("EcoTyper::Monocytes/Macrophages S06", "EcoTyper::Neutrophils S03", "CE1: Mac S06 – PMN S03", C["verm"]),
             ("EcoTyper::Dendritic cells S08", "EcoTyper::Mast cells S05", "CE1: DC S08 – Mast S05", C["orange"]),
             ("EcoTyper::CD4 T cells S06", "EcoTyper::Plasma cells S06", "CE7: CD4 S06 – PC S06", C["purple"]),
             ("Bagaev::T_cells", "Bagaev::B_cells", "Control: Bagaev T – B", C["teal"]),
             ("Bagaev::Neutrophil_signature", "Bagaev::CAF", "Control: Bagaev PMN – CAF", C["teal"])]
    ax = axmm(fig, 124, 13, 53, 43)
    letter(fig, 90, 69.5, "d"); title(fig, 94.2, 69.5, "Disjoint zero-anchor co-localization (3 CRC sections)")
    pm = [("o", "P1CRC"), ("s", "P2CRC"), ("^", "P5CRC")]
    for i, (s1, s2, lbl, colr) in enumerate(pairs):
        r = cs[(cs["Sig1"] == s1) & (cs["Sig2"] == s2)].iloc[0]
        rp = cp[(cp["Sig1"] == s1) & (cp["Sig2"] == s2)]
        ax.barh(i - 0.18, r["Med_rho_All"], height=0.32, color="white", ec=C["mid"], lw=0.6)
        ax.barh(i + 0.18, r["Med_rho_DisjZeroAnc"], height=0.32, color=colr, lw=0)
        for m, pt in pm:
            v = rp.loc[rp["Patient"] == pt, "rho_DisjointZeroAnchor"]
            if len(v) and np.isfinite(v.iloc[0]):
                ax.scatter([float(v.iloc[0])], [i + 0.18], s=9, marker=m, color=C["ink"], lw=0, zorder=5)
    ax.axvline(0, color=C["ink"], lw=0.5)
    ax.set_yticks(range(len(pairs))); ax.set_yticklabels([p[2] for p in pairs])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(pairs) - 0.45, -0.55)
    ax.set_xlim(-0.12, 0.85); ax.set_xticks([0, 0.4, 0.8])
    ax.set_xlabel("56 µm tile Spearman ρ")
    l1 = ax.legend([Patch(fc="white", ec=C["mid"], lw=0.6), Patch(fc=C["grey"], ec="none")],
                   ["All 56 µm tiles", "Zero-singlet, zero-anchor tiles"], loc="lower left",
                   bbox_to_anchor=(-0.62, 1.07), ncol=2, handlelength=1.0, borderaxespad=0, fontsize=FS_K)
    ax.add_artist(l1)
    ax.legend([Line2D([], [], marker=m, ls="none", color=C["ink"], ms=3.2) for m, _ in pm], [p for _, p in pm],
              loc="lower left", bbox_to_anchor=(-0.62, 1.0), ncol=3, handlelength=0.8, borderaxespad=0, fontsize=FS_K)
    return fig


# =============================================================================== Figure 4 (Clinical + TIDE)
def fig4():
    fig = new_fig(146)
    cox = pd.read_table(V2 / "v14_tcga_unified_complete_case_cox_527sigs.tsv").set_index("sig_id")
    t20 = pd.read_table(V2 / "v15_imvigor210_top20_raw_bor_ghost_audit.tsv")
    ima = pd.read_table(V2 / "v15_imvigor210_disaggregated_ihc3class_bor_tmbos.tsv")
    td = pd.read_table(EXP / "v12_tide_within_cancer_stratified_46tumors.tsv")

    # ---------------- a: TCGA OS forest plot (with transparent CE1 Mac S06 collinearity callout)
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

    # ---------------- b: IMvigor210 top-20 raw BOR leaderboard (identical n = 272 complete-case OS vs TMB-adjusted OS)
    imv_cc = pd.read_table(V7 / "v7_m11_imvigor210_top20_completecase_n272.tsv").set_index("sig_id")
    pick = [1, 2, 3, 6, 7, 8, 10, 14, 15, 19]
    sub = t20[t20["Raw_BOR_Rank"].isin(pick)].sort_values("Raw_BOR_Rank").reset_index(drop=True)
    short = {"xCell::Th1 cells": "xCell Th1", "TangCell2023::CD56dimCD16hi-c5-MKI67_top50": "Tang NK MKI67",
             "YangCell2024::c15_cycling_ASC": "Yang cycling ASC", "xCell::Tgd cells": "xCell Tgd",
             "MaPCTAM::Prolif-TAMs": "Ma Prolif-TAM", "EcoTyper::Plasma cells S06": "CE7 PC S06 (OS #1)",
             "EcoTyperLymphoma::T.cells.CD4 S01": "Lymphoma CD4 S01", "Charoentong2017::Activated CD4 T cell": "Charoentong act. CD4",
             "Danaher2017::NK_cells": "Danaher NK", "EcoTyper::Monocytes/Macrophages S08": "CE7 Mac S08"}
    gl = {g[0]: g[1] for g in GRADES}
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

    # ---------------- c: Within-cancer stratified official TIDE heatmap (bottom-left)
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

    # ---------------- d: Six-trial clinical ICB reproducibility (n = 662 patients, 3 cancer types)
    icb = pd.read_table(V2 / "v18_icb_6cohorts_442sigs_long.tsv")
    cohs = sorted(icb["cohort"].unique())
    from scipy.stats import spearmanr as _spr

    # d-left: Cross-trial pairwise effect correlation (15 cohort pairs) by EchoAudit grade
    ax1 = axmm(fig, 94, 15, 36, 44)
    letter(fig, 83, 68.5, "d"); title(fig, 87.2, 68.5, "Six-trial ICB clinical reproducibility (n = 662, 3 cancers)")
    g_order = [("Grade_A", "A", C["teal"]), ("Grade_B", "B", C["sky"]),
               ("Grade_C", "C", C["orange"]), ("Grade_D", "D", C["purple"])]
    raw_meds, adj_meds = [], []
    for gk, _, _ in g_order:
        sub_g = icb[icb["grade"] == gk]
        pr = sub_g.pivot(index="sig_id", columns="cohort", values="z_raw")
        pa = sub_g.pivot(index="sig_id", columns="cohort", values="z_prolifAdj")
        rr, ra = [], []
        for ii in range(len(cohs)):
            for jj in range(ii + 1, len(cohs)):
                c1, c2 = cohs[ii], cohs[jj]
                m1 = pr[c1].notna() & pr[c2].notna()
                rr.append(float(_spr(pr.loc[m1, c1], pr.loc[m1, c2]).statistic))
                m2 = pa[c1].notna() & pa[c2].notna()
                ra.append(float(_spr(pa.loc[m2, c1], pa.loc[m2, c2]).statistic))
        raw_meds.append(float(np.median(rr)))
        adj_meds.append(float(np.median(ra)))
    xg = np.arange(4); wg = 0.34
    for ii, (_, glbl, gcol) in enumerate(g_order):
        ax1.bar([ii - wg / 2], [raw_meds[ii]], wg * 0.92, color="white", ec=gcol, lw=0.8)
        ax1.bar([ii + wg / 2], [adj_meds[ii]], wg * 0.92, color=gcol, lw=0)
        ax1.text(ii - wg / 2, max(raw_meds[ii], 0) + 0.012, f"{raw_meds[ii]:.2f}", ha="center", va="bottom", fontsize=4.6, color=C["ink"])
        if adj_meds[ii] >= 0:
            ax1.text(ii + wg / 2 + 0.03, adj_meds[ii] + 0.012, f"{adj_meds[ii]:.2f}", ha="center", va="bottom", fontsize=4.6, color=gcol)
        else:
            ax1.text(ii + wg / 2 + 0.02, adj_meds[ii] - 0.008, f"{adj_meds[ii]:.2f}", ha="center", va="top", fontsize=4.6, color=gcol)
    ax1.axhline(0, color=C["ink"], lw=0.5)
    ax1.set_xticks(xg); ax1.set_xticklabels([f"Grade\n{g[1]}" for g in g_order], fontsize=5.4)
    ax1.tick_params(axis="x", length=0)
    ax1.set_ylim(-0.06, 0.40); ax1.set_yticks([0, 0.1, 0.2, 0.3])
    ax1.set_ylabel("Cross-trial effect ρ (15 pairs)")
    ax1.legend([Patch(fc="white", ec=C["mid"], lw=0.8), Patch(fc=C["mid"], ec="none")],
               ["Raw", "Prolif.-adj."], loc="upper right", fontsize=5.1, handlelength=0.85, borderaxespad=0.1)

    # d-right: 6-trial T/NK clinical survival & response reproducibility (n = 88 surviving)
    ax2 = axmm(fig, 141, 15, 36, 44)
    tnk_s = icb[(icb["parent"] == "T_NK") & (icb["survived_hard"].astype(bool))]
    m_specs = [
        ("Raw", "z_raw", "osZ_raw", C["verm"]),
        ("Prolif-adj\nraw", "z_prolifAdj", "osZ_prolifAdj", C["orange"]),
        ("EchoAudit\npurify", "z_hard", "osZ_hard", C["teal"]),
        ("EchoAudit\nProb", "z_prob", "osZ_prob", C["blue"]),
    ]
    r_pcts, os_pcts = [], []
    for _, cz, co, _ in m_specs:
        g_m = tnk_s.groupby("sig_id").agg(
            rz=(cz, lambda x: np.nansum(x) / np.sqrt(max(x.notna().sum(), 1))),
            oz=(co, lambda x: np.nansum(x) / np.sqrt(max(x.notna().sum(), 1))),
        )
        r_pcts.append(100.0 * float((g_m["rz"] >= 1.96).mean()))
        os_pcts.append(100.0 * float((g_m["oz"] >= 1.96).mean()))
    xm = np.arange(4); wm = 0.34
    for ii, (_, _, _, mcol) in enumerate(m_specs):
        ax2.bar([ii - wm / 2], [r_pcts[ii]], wm * 0.92, color="white", ec=mcol, lw=0.8)
        ax2.bar([ii + wm / 2], [os_pcts[ii]], wm * 0.92, color=mcol, lw=0)
        ax2.text(ii - wm / 2 - 0.03, r_pcts[ii] + 1.4, f"{r_pcts[ii]:.0f}%", ha="center", va="bottom", fontsize=4.7, color=C["ink"])
        ax2.text(ii + wm / 2 + 0.03, os_pcts[ii] + 1.4, f"{os_pcts[ii]:.0f}%", ha="center", va="bottom", fontsize=4.7, color=mcol)
    ax2.set_xticks(xm); ax2.set_xticklabels([m[0] for m in m_specs], fontsize=5.1)
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylim(0, 64); ax2.set_yticks([0, 20, 40, 60])
    ax2.set_ylabel("Strict-LOCO 6-trial T/NK ≥ 1.96 (%)")
    ax2.legend([Patch(fc="white", ec=C["mid"], lw=0.8), Patch(fc=C["mid"], ec="none")],
               ["Response", "Surv. (5 OS + 1 PFS)"], loc="upper left", fontsize=4.6, handlelength=0.85, borderaxespad=0.1)
    ax2.text(0.98, 0.98, "Ext. 5-trial top-20:\nRaw 2/18 C/D vs 1/1 A\nAdj. 0/18 vs 0/1", transform=ax2.transAxes,
             ha="right", va="top", fontsize=4.3, color=C["mid"], linespacing=1.15)
    return fig


# =============================================================================== Figure 5 (Remediation & Baselines)
def fig5():
    fig = new_fig(146)

    # ---------------- a: Gated recovery across controls (with strict-LOCO ablated!)
    ax = axmm(fig, 28, 86, 56, 46)
    letter(fig, 2, 140.5, "a"); title(fig, 6.2, 140.5, "Gated recovery across negative and positive controls")
    dg = pd.read_table(V2 / "v15_dual_gated_nmf_5cohorts_summary.tsv")
    loco_ab = pd.read_table(V2 / "v16_strict_loco_ablated_vs_intact_summary.tsv")

    # Build unified 5-cohort display using strict-LOCO consensus for Real46 ablated/intact (zero overlap!)
    # and held-out DepMap/PDX/IMvigor210 from v15_dual_gated
    def _get_v15(coh, m):
        r = dg[(dg["Cohort"] == coh) & (dg["Method"] == m)].iloc[0]
        denom = int(r["N_Total63"]) if m == "1_Original_EcoTyper" else int(r["N_Testable21"])
        pct = float(r["Pass_of_63_pct"]) if m == "1_Original_EcoTyper" else float(r["Pass_of_Testable21_pct"])
        return pct, int(r["N_Pass"]), denom

    def _get_loco(ev, coh, m):
        r = loco_ab[(loco_ab["Eval_Set"] == ev) & (loco_ab["Cohort"] == coh) & (loco_ab["Method"] == m)].iloc[0]
        denom = int(r["N_Total"]) if m == "Original_EcoTyper" else int(r["N_Testable"])
        pct = float(r["Pass_of_Total_pct"]) if m == "Original_EcoTyper" else float(r["Pass_of_Testable_pct"])
        return pct, int(r["N_Pass"]), denom

    rows_5a = [
        ("DepMap lines (899)", _get_v15("DepMap_PureCarc_n899", "1_Original_EcoTyper"),
         _get_v15("DepMap_PureCarc_n899", "3_EchoPurge_NMF_Ungated"),
         _get_v15("DepMap_PureCarc_n899", "5_DualGated_AnchorBP_EchoPurge_NMF")),
        ("In-vivo PDX (93)", _get_v15("PDX_InVivo_GSE183187_n93", "1_Original_EcoTyper"),
         _get_v15("PDX_InVivo_GSE183187_n93", "3_EchoPurge_NMF_Ungated"),
         _get_v15("PDX_InVivo_GSE183187_n93", "5_DualGated_AnchorBP_EchoPurge_NMF")),
        ("Bladder PDOs (28)", (100.0 * 27 / 63, 27, 63), (0.0, 0, 21), (0.0, 0, 21)),
        ("Ablated, LOCO (46)", _get_loco("All46_Strict4FoldConsensus", "Ablated", "Original_EcoTyper"),
         _get_loco("All46_Strict4FoldConsensus", "Ablated", "Ungated_Purify"),
         _get_loco("All46_Strict4FoldConsensus", "Ablated", "DualGated_StrictLOCO")),
        ("Intact, LOCO (46)", _get_loco("All46_Strict4FoldConsensus", "Intact", "Original_EcoTyper"),
         _get_loco("All46_Strict4FoldConsensus", "Intact", "Ungated_Purify"),
         _get_loco("All46_Strict4FoldConsensus", "Intact", "DualGated_StrictLOCO")),
        ("IMvigor210 (348)", _get_v15("IMvigor210_Urothelial_n348", "1_Original_EcoTyper"),
         _get_v15("IMvigor210_Urothelial_n348", "3_EchoPurge_NMF_Ungated"),
         _get_v15("IMvigor210_Urothelial_n348", "5_DualGated_AnchorBP_EchoPurge_NMF")),
    ]
    ypos = [0, 0.92, 1.84, 2.76, 4.02, 4.94]
    offs = [-0.23, 0.0, 0.23]
    mcols = [C["verm"], C["teal_l"], C["teal"]]
    for (lbl, r0, r1, r2), yc in zip(rows_5a, ypos):
        for (pct, k, d), o, colr in zip([r0, r1, r2], offs, mcols):
            ax.barh(yc + o, pct, height=0.20, color=colr, lw=0)
            ax.text(pct + 2.0, yc + o, f"{k}/{d}", va="center", ha="left", fontsize=5.2)
    ax.text(2.0, -0.56, "Negative controls (no target lineage)", fontsize=5.3, color=C["mid"], va="center")
    ax.text(2.0, 3.45, "Positive controls", fontsize=5.3, color=C["mid"], va="center")
    ax.axhline(3.22, color=C["grey_l"], lw=0.5)
    ax.set_yticks(ypos); ax.set_yticklabels([r[0] for r in rows_5a], fontsize=5.5)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(5.40, -0.82)
    bounded_x(ax, 0, 100, [0, 50, 100], 126)
    ax.set_xlabel("Passing states (% of testable; 42–45/63 unrescuable)")
    ax.legend([Patch(fc=C["verm"]), Patch(fc=C["teal_l"]), Patch(fc=C["teal"])],
              ["Official EcoTyper (/63)", "Purified ungated", "Gated recovery"],
              loc="lower left", bbox_to_anchor=(-0.44, 1.01), ncol=3, handlelength=0.85, columnspacing=0.65, fontsize=5.5)

    # ---------------- b: 8-way strict outer-fold LOCO baselines (incl. zero-threshold EchoAudit-Prob & Random parent ctrl)
    bm = pd.read_table(V2 / "v17_unified_loco_baselines_with_random_parent.tsv")
    sub = bm[bm["Scope"] == "Matched_EchoPurge_Surviving"].set_index("Method")
    prob_loco = pd.read_table(V2 / "v18_prob_weighting_loco_460.tsv")
    p_g2 = prob_loco[(prob_loco["in_192"].astype(bool)) & (prob_loco["Method"] == "Prob_q90Env_g2")]
    meths = [
        ("Raw", "Raw", C["verm"]),
        ("PurityProlifResid_RNA", "Purity+prolif resid.", C["orange"]),
        ("DepMapOnly", "DepMap-only", "#D3D9E0"),
        ("SafeTME_Style", "SafeTME-style", C["grey"]),
        ("Tirosh_Style", "scRNA spec.", C["mid"]),
        ("SizeMatched_RandomParent", "Random parent ctrl", "#B7A6D8"),
        ("EchoPurge", "EchoAudit purify", C["teal"]),
        ("EchoAudit_Prob", "EchoAudit-Prob", C["blue"]),
    ]
    mets = [("LOCO_Shapley_pct", "LOCO\nShapley", 0.01),
            ("LOCO_Rank1_pct", "LOCO\nrank-1", 0.01),
            ("WithinCancer_ParentFrac_rho", "Parent\nabundance ρ", 1.0),
            ("WithinCancer_Partial_rho", "Within-lineage\npartial ρ", 1.0)]
    ax = axmm(fig, 105, 86, 72, 44)
    letter(fig, 92, 140.5, "b"); title(fig, 96.2, 140.5, "Strict outer-fold 4-fold LOCO baselines (n = 192)")
    x = np.arange(len(mets)); w = 0.105
    for mi, (mk_, ml, mc) in enumerate(meths):
        if mk_ == "EchoAudit_Prob":
            vals = [np.nan, np.nan, float(p_g2["ParentFrac"].median()), float(p_g2["Partial"].median())]
        else:
            vals = [float(sub.loc[mk_, c]) * sc if pd.notna(sub.loc[mk_, c]) else np.nan for c, _, sc in mets]
        xo = x + (mi - 3.5) * w
        for xi, v in zip(xo, vals):
            if np.isfinite(v):
                ax.bar([xi], [v], w * 0.9, color=mc, lw=0)
        if mk_ == "EchoPurge":
            for idx_m, (xi, v) in enumerate(zip(xo, vals)):
                if np.isfinite(v) and idx_m < 2:
                    ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=4.9, color=C["teal"])
        elif mk_ == "EchoAudit_Prob":
            for xi, v in zip(xo[2:], vals[2:]):
                if np.isfinite(v):
                    ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.0, color=C["blue"])
        elif mk_ == "SizeMatched_RandomParent":
            ax.text(xo[3], vals[3] + 0.025, f"{vals[3]:.2f}", ha="center", va="bottom", fontsize=4.8,
                    color="#5C4A82", bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.9))
    ax.axvline(1.5, color=C["grey_l"], lw=0.6, ls="--")
    ax.text(0.5, 1.09, "Filter-aligned checks", ha="center", va="top", fontsize=5.1, color=C["mid"])
    ax.text(2.5, 1.09, "Selection-independent", ha="center", va="top", fontsize=5.1, color=C["ink"])
    ax.set_xticks(x); ax.set_xticklabels([m[1] for m in mets])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.14); ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("Score (n = 192)")
    ax.legend([Patch(fc=m[2]) for m in meths], [m[1] for m in meths], loc="lower left",
              bbox_to_anchor=(-0.15, 1.01), ncol=4, handlelength=0.75, columnspacing=0.45, borderaxespad=0.1, fontsize=4.8)

    # ---------------- c: External Visium HD 8 um specificity & held-out DepMap suppression across all 6 gene-set baselines
    meths_c = [m for m in meths if m[0] not in ("SizeMatched_RandomParent", "EchoAudit_Prob")]
    ax = axmm(fig, 28, 14, 56, 48)
    letter(fig, 2, 70.5, "c"); title(fig, 6.2, 70.5, "External Visium HD specificity and cancer-line suppression")
    y = np.arange(len(meths_c))
    vh_vals = [float(sub.loc[m[0], "VHD8_R"]) for m in meths_c]
    dm_vals = [float(sub.loc[m[0], "DepMap449_HeldOut_log2TPM"]) for m in meths_c]
    ax.barh(y, vh_vals, height=0.62, color=[m[2] for m in meths_c], lw=0)
    for i, (vr, dm) in enumerate(zip(vh_vals, dm_vals)):
        ax.text(vr + 1.0, i, f"{vr:.1f}×  (DepMap {dm:.2f})", va="center", ha="left", fontsize=5.4,
                color=C["teal"] if i == len(meths_c) - 1 else C["ink"])
    ax.set_yticks(y); ax.set_yticklabels([m[1] for m in meths_c])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(meths_c) - 0.45, -0.55)
    bounded_x(ax, 0, 50, [0, 25, 50], 82)
    ax.set_xlabel("Visium HD 8 µm specificity ratio R (fold)")

    # ---------------- d: BayesPrism x EchoAudit purify synergy (coarse & fine-12)
    bp = pd.read_table(V2 / "v13_bayesprism_native_fixed_truth_loco_442sigs.tsv")
    hij = bp[bp["survives_all_valid_folds"] & bp["was_hijacked"]]
    b12 = pd.read_table(V2 / "v15_bladder_fine12_bayesprism_state_fidelity.tsv")
    b12 = b12[b12["survived_EchoPurge"]]

    def f12(ct=None):
        d = b12 if ct is None else b12[b12["Fine_CellType"] == ct]
        return [d[c].median() for c in ("rho_RawBulk_vs_FineTruth", "rho_RawBP12_Z1_vs_FineTruth",
                                        "rho_EchoPurgeBulk_vs_FineTruth", "rho_EchoPurgeBP12_Z1_vs_FineTruth")], len(d)
    coarse = [hij[c].median() for c in ("withinCancer_RawBulk_vs_FixedOrig", "withinCancer_RawBP_Z1_vs_FixedOrig",
                                        "withinCancer_LOCOEchoPurgeBulk_vs_FixedOrig", "withinCancer_LOCOEchoPurgeBP_Z1_vs_FixedOrig")]
    groups = [(f"Coarse\n46 tum. ({len(hij)})", coarse)]
    for ct, nm in [("CD8_T", "CD8 T"), ("CD4_T", "CD4 T"), ("B_cell", "B cell"), (None, "all")]:
        v, n = f12(ct)
        groups.append((f"Fine-12\n{nm} ({n})", v))
    strat = [("Raw bulk", C["verm_l"]), ("Raw + BayesPrism", C["verm"]),
             ("Purified bulk", C["teal_l"]), ("Purified + BayesPrism", C["teal"])]
    ax = axmm(fig, 105, 14, 72, 46)
    letter(fig, 92, 70.5, "d"); title(fig, 96.2, 70.5, "Synergy with native two-stage BayesPrism")
    x = np.arange(len(groups)); w = 0.19
    for si, (sl, sc) in enumerate(strat):
        vals = [g[1][si] for g in groups]
        xo = x + (si - 1.5) * w
        ax.bar(xo, vals, w * 0.92, color=sc, lw=0)
        if si == 3:
            for xi, v in zip(xo, vals):
                ax.text(xi, v + 0.022, f"{v:.2f}", ha="center", va="bottom", fontsize=5.4, color=C["teal"])
    ax.axvline(0.5, color=C["grey_l"], lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups], fontsize=5.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("Fixed-truth state ρ")
    ax.legend([Patch(fc=s[1]) for s in strat], [s[0] for s in strat], loc="lower left",
              bbox_to_anchor=(-0.10, 1.02), ncol=2, handlelength=0.9, columnspacing=1.0, borderaxespad=0.1, fontsize=5.5)
    return fig


# =============================================================================== Figure 6 (Pan-Cancer Proteomics, Real Bulk & CD8 IHC; unified gamma=2)
def fig6():
    fig = new_fig(138)
    c1 = pd.read_table(V4 / "c1_cptac_7cohorts_proteomics_long.tsv")
    c1_carc = c1[~c1["is_cns"].astype(bool)].copy()
    c1_gbm = c1[c1["is_cns"].astype(bool)].copy()
    rb = pd.read_table(V4 / "c3a_breast24_real_matched_bulk.tsv")
    ims = pd.read_table(V2 / "v15_imvigor210_disaggregated_summary.tsv").set_index("Sublineage_Group")
    imr = pd.read_table(V2 / "v16_imvigor210_cd8_residual_vs_purify.tsv")
    pcd8 = pd.read_table(V2 / "v18_prob_weighting_imvigor210_cd8.tsv")

    # ---------------- a: CPTAC 6 carcinomas (n=671, 0% overlap) Grade A->D mass-spec protein audit
    g_agg = c1_carc.groupby(["sig_id", "grade"]).agg(rho=("protPar_Raw", "median"), rk1=("protRk1_Raw", "mean")).reset_index()
    ax = axmm(fig, 13, 83, 70, 42)
    letter(fig, 2, 132.0, "a"); title(fig, 6.2, 132.0, "CPTAC mass-spec proteomics by grade (6 carcinomas, n = 671)")
    g_ord = [("Grade_A", "Grade A\n(n = 80)", C["teal"]), ("Grade_B", "Grade B\n(n = 76)", C["sky"]),
             ("Grade_C", "Grade C\n(n = 265)", C["verm"]), ("Grade_D", "Grade D\n(n = 19)", C["purple"])]
    xg = np.arange(len(g_ord)); wg = 0.34
    for i, (gk, glbl, gcol) in enumerate(g_ord):
        sub = g_agg[g_agg["grade"] == gk]
        vr = float(sub["rho"].median()); vk = float(sub["rk1"].mean())
        ax.bar(i - wg / 2, vr, wg * 0.92, color=gcol, lw=0)
        ax.bar(i + wg / 2, vk, wg * 0.92, facecolor="white", edgecolor=gcol, hatch="////", lw=0.75)
        ax.text(i - wg / 2, vr + 0.02, f"{vr:.2f}", ha="center", va="bottom", fontsize=5.1, color=C["ink"])
        ax.text(i + wg / 2, vk + 0.02, f"{100*vk:.0f}%", ha="center", va="bottom", fontsize=5.1, color=C["mid"])
    ax.set_xticks(xg); ax.set_xticklabels([g[1] for g in g_ord], fontsize=5.4)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.96); ax.set_yticks([0, 0.25, 0.50, 0.75])
    ax.set_ylabel("Protein alignment (ρ / Rank-1 fraction)")
    ax.legend([Patch(fc=C["mid"], lw=0), Patch(fc="white", ec=C["mid"], hatch="////", lw=0.75)],
              ["Solid: parent protein ρ (0% overlap)", "Hatched: protein Rank-1 fraction"],
              loc="lower left", bbox_to_anchor=(-0.03, 1.01), ncol=2, fontsize=4.85, handlelength=1.0, columnspacing=0.6)

    # ---------------- b: CPTAC orthogonal protein remediation across ALL 5 TME lineages + out-of-domain CNS GBM (unified gamma=2)
    ax = axmm(fig, 100, 83, 77, 42)
    letter(fig, 89, 132.0, "b"); title(fig, 93.2, 132.0, "Orthogonal protein remediation (5 lineages + CNS GBM; γ = 2)")
    lin_ord = [("T_NK", "T/NK"), ("myeloid", "Myeloid"), ("B", "B/PC"), ("stroma", "Stroma"), ("Neutrophil", "Neut."), ("GBM_CNS", "GBM\n(CNS)")]
    xl = np.arange(len(lin_ord)); wl = 0.19
    cols_m = [("protPar_Raw", "Raw", C["verm"]), ("protPar_Resid", "Resid.", C["grey"]),
              ("protPar_Hard", "Hard purify", C["teal"]), ("protPar_Prob2", "EchoAudit-Prob", C["blue"])]
    for i, (lk, _) in enumerate(lin_ord):
        sub = c1_gbm[c1_gbm["survived_hard"].astype(bool)] if lk == "GBM_CNS" else c1_carc[(c1_carc["parent"] == lk) & c1_carc["survived_hard"].astype(bool)]
        sub_s = sub.groupby("sig_id")[["protPar_Raw", "protPar_Resid", "protPar_Hard", "protPar_Prob2"]].median()
        for mi, (mc, mlbl, mcol) in enumerate(cols_m):
            v = float(sub_s[mc].median())
            xp = i + (mi - 1.5) * wl
            ax.bar(xp, v, wl * 0.90, color=mcol, lw=0)
            if mi == 3:
                ax.text(xp + 0.02, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=4.9, color=C["blue"], fontweight="bold")
    ax.axvline(4.5, color=C["mid"], lw=0.65, ls=(0, (3, 2)))
    ax.text(4.62, 0.91, "Out-of-domain\n(n = 99)", fontsize=4.9, color=C["mid"], va="top", ha="left", linespacing=1.15)
    ax.set_xticks(xl); ax.set_xticklabels([l[1] for l in lin_ord], fontsize=5.3)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0.35, 0.94); ax.set_yticks([0.4, 0.6, 0.8])
    ax.set_ylabel("Named-parent protein ρ")
    ax.legend([Patch(fc=m[2]) for m in cols_m], [m[1] for m in cols_m],
              loc="lower left", bbox_to_anchor=(-0.03, 1.01), ncol=4, fontsize=4.9, handlelength=0.8, columnspacing=0.5)

    # ---------------- c: Wu 2021 Breast (n=24) TRUE paired real bulk RNA-seq vs matched scRNA (unified gamma=2)
    ax = axmm(fig, 13, 14, 70, 46)
    letter(fig, 2, 68.5, "c"); title(fig, 6.2, 68.5, "Real matched bulk RNA-seq vs scRNA (Wu Breast, n = 24)")
    g_bars = [("Grade_A", "A", C["teal"]), ("Grade_B", "B", C["sky"]), ("Grade_C", "C", C["verm"]), ("Grade_D", "D", C["purple"])]
    for i, (gk, gl, gc) in enumerate(g_bars):
        v = float(rb[rb["grade"] == gk]["PF_Raw"].median())
        ax.bar(i * 0.72, v, 0.50, color=gc, lw=0)
        ax.text(i * 0.72, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=4.8, color=C["ink"])
    ax.axvline(2.70, color=C["mid"], lw=0.65, ls=(0, (3, 2)))
    ax.text(1.08, 0.52, "Raw by Grade", ha="center", va="top", fontsize=4.9, color=C["mid"])
    ax.text(4.50, 0.52, "Remediation (real bulk)", ha="center", va="top", fontsize=4.9, color=C["mid"])
    rb_surv = rb[rb["survived"].astype(bool)]
    g_rem = [(3.65, rb_surv, True), (5.35, rb, False)]
    wr = 0.26
    for cx, sub, has_h in g_rem:
        vr = float(sub["PF_Raw"].median()); vo = float(sub["PF_Res"].median()); vp = float(sub["PF_Prob2"].median())
        ax.bar(cx - 1.5 * wr, vr, wr * 0.88, color=C["verm"], lw=0)
        ax.bar(cx - 0.5 * wr, vo, wr * 0.88, color=C["grey"], lw=0)
        if has_h:
            vh = float(sub["PF_Hard"].median())
            ax.bar(cx + 0.5 * wr, vh, wr * 0.88, color=C["teal"], lw=0)
            ax.text(cx + 0.25 * wr, vh + 0.014, f"{vh:.2f}", ha="center", va="bottom", fontsize=4.5, color=C["teal"])
        else:
            ax.text(cx + 0.5 * wr, 0.03, "n/a", ha="center", va="bottom", fontsize=4.3, color=C["mid"], rotation=90)
        ax.bar(cx + 1.5 * wr, vp, wr * 0.88, color=C["blue"], lw=0)
        ax.text(cx - 1.5 * wr, vr + 0.014, f"{vr:.2f}", ha="center", va="bottom", fontsize=4.5, color=C["verm"])
        ax.text(cx + 1.82 * wr, vp + 0.016, f"{vp:.2f}", ha="center", va="bottom", fontsize=4.6, color=C["blue"], fontweight="bold")
    ax.set_xticks([0, 0.72, 1.44, 2.16, 3.65, 5.35])
    ax.set_xticklabels(["Gr. A", "Gr. B", "Gr. C", "Gr. D", "Surv.\n(205)", "All\n(390)"], fontsize=5.2)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.56); ax.set_yticks([0, 0.2, 0.4])
    ax.set_ylabel("Real bulk vs scRNA fraction ρ")
    ax.legend([Patch(fc=C["verm"]), Patch(fc=C["grey"]), Patch(fc=C["teal"]), Patch(fc=C["blue"])],
              ["Raw", "Resid.", "Hard", "EchoAudit-Prob"],
              loc="lower left", bbox_to_anchor=(0.14, 1.01), ncol=4, fontsize=4.8, handlelength=0.75, columnspacing=0.45)

    # ---------------- d: Disaggregated orthogonal pathologist CD8 IHC (IMvigor210, n=284; unified gamma=2)
    order = [("T_CD8 (CD8-specific T)", "CD8 T, all (28)"),
             ("T_CD8 (Prev-Dominated)", "CD8 T, prev.-dom. (7)"),
             ("T_CD4_Treg", "CD4 / Treg (32)"),
             ("NK (Co-infiltration)", "NK, co-infiltrating (14)"),
             ("B_and_Plasma", "B / plasma (18)"),
             ("Myeloid", "Myeloid (46)"),
             ("Stroma_CAF_Endo", "Stroma / CAF (44)")]
    ax = axmm(fig, 121, 14, 56, 46)
    letter(fig, 89, 68.5, "d"); title(fig, 93.2, 68.5, "Pathologist CD8 IHC (IMvigor210, n = 284; γ = 2)")
    for i, (gk, _) in enumerate(order):
        r = ims.loc[gk]
        for (rawc, purc, dy, mk, ms) in [("InfVsDes_Raw", "InfVsDes_Pur", -0.15, "o", 3.4),
                                         ("InfVsNonInf_All284_Raw", "InfVsNonInf_All284_Pur", 0.15, "^", 3.6)]:
            a, b = r[rawc], r[purc]
            ax.plot([a, b], [i + dy, i + dy], color=C["grey_l"], lw=1.0, zorder=1)
            ax.plot([a], [i + dy], marker=mk, ms=ms, mfc="white", mec=C["verm"], mew=0.8, ls="none", zorder=3)
            ax.plot([b], [i + dy], marker=mk, ms=ms, mfc=C["teal"], mec=C["teal"], ls="none", zorder=4)
    ax.plot([imr["IHC_IvD_Resid"].median()], [-0.15], marker="D", ms=3.0, mfc=C["orange"], mec=C["orange"], ls="none", zorder=5)
    ax.plot([imr[imr["was_dom"]]["IHC_IvD_Resid"].median()], [1 - 0.15], marker="D", ms=3.0, mfc=C["orange"], mec=C["orange"], ls="none", zorder=5)
    ax.plot([pcd8[pcd8["survived_hard"].astype(bool)]["IvD_q90Env_g2"].median()], [-0.15], marker="*", ms=4.8, mfc=C["blue"], mec="white", mew=0.25, ls="none", zorder=6)
    ax.plot([pcd8[pcd8["survived_hard"].astype(bool) & pcd8["was_dom"].astype(bool)]["IvD_q90Env_g2"].median()], [1 - 0.15], marker="*", ms=4.8, mfc=C["blue"], mec="white", mew=0.25, ls="none", zorder=6)
    ax.axvline(0.5, color=C["mid"], lw=0.5, ls=(0, (2, 2)))
    ax.set_yticks(range(len(order))); ax.set_yticklabels([o[1] for o in order], fontsize=5.3)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0.45, 0.97); ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xlabel("CD8 IHC phenotype AUROC")
    l1 = ax.legend([Line2D([], [], marker="o", ls="none", mfc="white", mec=C["verm"], mew=0.8, ms=3.2),
                    Line2D([], [], marker="D", ls="none", mfc=C["orange"], mec=C["orange"], ms=3.0),
                    Line2D([], [], marker="o", ls="none", mfc=C["teal"], mec=C["teal"], ms=3.2),
                    Line2D([], [], marker="*", ls="none", mfc=C["blue"], mec=C["blue"], ms=4.4)],
                   ["Raw", "Resid.", "Purify", "Prob (γ=2)"], loc="lower left",
                   bbox_to_anchor=(-0.56, 1.07), ncol=4, handlelength=0.65, columnspacing=0.45, borderaxespad=0, fontsize=5.0)
    ax.add_artist(l1)
    ax.legend([Line2D([], [], marker="o", ls="none", mfc=C["mid"], mec=C["mid"], ms=3.2),
               Line2D([], [], marker="^", ls="none", mfc=C["mid"], mec=C["mid"], ms=3.4)],
              ["Inflamed vs desert (150)", "Inflamed vs non-inflamed (284)"], loc="lower left",
              bbox_to_anchor=(-0.56, 1.00), ncol=2, handlelength=0.7, borderaxespad=0, fontsize=5.1)
    return fig


# =============================================================================== Extended Data Figures 1-5
def _short_ct(c):
    s = c.replace(".", " ")
    return (s.replace("Monocytes and Macrophages", "Mono / Mac").replace("T cells follicular helper", "Tfh")
             .replace("Endothelial cells", "Endothelial").replace("Dendritic cells", "Dendritic"))


def ed1():
    fig = new_fig(104)
    lym = pd.read_table(VER / "v3_lymphoma_recovery_significance_depmap.tsv")
    zc = [c for c in lym.columns if "bcell" in c.lower() and "z" in c.lower()]
    zc = zc[0] if zc else [c for c in lym.columns if c.endswith("_Z") or c == "Z"][0]
    cc = [c for c in lym.columns if "cell" in c.lower()][0]
    gl = lym.groupby(cc)[zc].median().sort_values(ascending=False)
    sar = pd.read_table(VER / "v6_sarcoma_recovery_sig_depmap.tsv")
    zs = [c for c in sar.columns if ("sarc" in c.lower() or "bone" in c.lower()) and "z" in c.lower()]
    zs = zs[0] if zs else [c for c in sar.columns if "z" in c.lower()][0]
    cs = [c for c in sar.columns if "cell" in c.lower()][0]
    gs = sar.groupby(cs)[zs].median().sort_values(ascending=False)
    sp = pd.read_table(VER / "v6_spatial_ecotyper_2026_NMF_DepMap_899_PureCarcinoma.tsv")
    sec = [c for c in sp.columns if "se" in c.lower() or "eco" in c.lower()][0]
    rc = [c for c in sp.columns if "med" in c.lower() and "rho" in c.lower()][0]
    sp = sp.sort_values(rc, ascending=False)

    def zbars(ax, g, native):
        cols = [C["grey_l"] if native(c) or v <= 1.65 else C["verm"] for c, v in g.items()]
        ax.barh(np.arange(len(g)), g.values, height=0.66, color=cols, lw=0)
        ax.axvline(1.65, color=C["ink"], lw=0.6, ls=(0, (3, 2)))
        ax.axvline(0, color=C["ink"], lw=0.5)
        ax.set_yticks(np.arange(len(g))); ax.set_yticklabels([_short_ct(c) for c in g.index])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(len(g) - 0.5, -1.3)
        ax.text(1.65, -0.95, " Z = 1.65", fontsize=FS_K, color=C["mid"], va="center", ha="left")

    ax = axmm(fig, 24, 12, 33, 78)
    letter(fig, 2, 96.5, "a"); title(fig, 6.2, 96.5, "Lymphoma EcoTyper on pure B-cell lines")
    zbars(ax, gl, lambda c: "b.cell" in c.lower() or c.lower().startswith("b cells"))
    ax.set_xlabel("Median recovery Z")
    ax = axmm(fig, 86, 12, 30, 78)
    letter(fig, 62, 96.5, "b"); title(fig, 66.2, 96.5, "Sarcoma EcoTyper on 131 sarcoma lines")
    zbars(ax, gs, lambda c: False)
    ax.set_xlabel("Median recovery Z")
    ax.legend([Patch(fc=C["verm"]), Patch(fc=C["grey_l"])], ["Called although absent", "Native or not called"],
              loc="lower right", bbox_to_anchor=(1.0, 0.0), handlelength=0.9, fontsize=FS_K)
    ax = axmm(fig, 135, 12, 42, 78)
    letter(fig, 124, 96.5, "c"); title(fig, 128.2, 96.5, "Spatial EcoTyper 2026 (out-of-distribution)")
    v = sp[rc].to_numpy(float)
    ax.barh(np.arange(len(sp)), v, height=0.66, color=C["blue"], lw=0)
    ax.axvline(0.044, color=C["ink"], lw=0.6, ls=(0, (3, 2)))
    ax.text(0.05, -0.95, " cross-SE background (0.044)", fontsize=FS_K, color=C["mid"], va="center", ha="left")
    ax.set_yticks(np.arange(len(sp))); ax.set_yticklabels(sp[sec].astype(str))
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(sp) - 0.5, -1.3)
    ax.set_xlim(0, 0.62); ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Within-SE NMF H ρ (DepMap, n = 899)")
    return fig


def ed2():
    fig = new_fig(100)
    xc = pd.read_table(V2 / "v14_xcell_spillover_compensated_benchmark.tsv")
    sf = pd.read_table(AUD / "v11_within_lineage_substate_fidelity.tsv")
    sc = pd.read_table(V2 / "v14_within_lineage_score_correlation_audit.tsv")
    h = xc[xc["was_hijacked"]]
    ax = axmm(fig, 13, 16, 40, 62)
    letter(fig, 2, 92.5, "a"); title(fig, 6.2, 92.5, "xCell spillover compensation vs purification")
    cats = ["Fixed-truth\nstate ρ", "Parent\nfraction ρ", "Epithelial\nleak |ρ|"]
    v = {"Raw xCell": ([h["rho_RawXCell_vs_FixedTruth"].median(), h["rho_RawXCell_vs_ParentFrac"].median(), h["abs_rho_RawXCell_Epi"].median()], C["verm"]),
         "xCell spillover-comp.": ([h["rho_SpillCompXCell_vs_FixedTruth"].median(), h["rho_SpillCompXCell_vs_ParentFrac"].median(), h["abs_rho_SpillCompXCell_Epi"].median()], C["grey"]),
         "EchoAudit purify": ([h["rho_EchoPurge_vs_FixedTruth"].median(), h["rho_EchoPurge_vs_ParentFrac"].median(), h["abs_rho_EchoPurge_Epi"].median()], C["teal"])}
    x = np.arange(3); w = 0.26
    for k, (nm, (vals, colr)) in enumerate(v.items()):
        ax.bar(x + (k - 1) * w, vals, w * 0.92, color=colr, lw=0, label=nm)
    ax.set_xticks(x); ax.set_xticklabels(cats); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("Median Spearman ρ")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.2, 1.05), ncol=2, handlelength=0.9, fontsize=FS_K, borderaxespad=0.1)

    g = sf.groupby("fine_target").agg(n=("sig_id", "count"), raw=("raw_within_parent_FE", "median"),
                                      pur=("pur_within_parent_FE", "median")).sort_values("pur", ascending=False)
    ax = axmm(fig, 88, 16, 36, 62)
    letter(fig, 62, 92.5, "b"); title(fig, 66.2, 92.5, "Visium HD 8 µm: 11 fine sublineages")
    for i, (k, r) in enumerate(g.iterrows()):
        ax.plot([r["raw"], r["pur"]], [i, i], color=C["grey_l"], lw=1.0, zorder=1)
        ax.plot([r["raw"]], [i], "o", ms=3.4, mfc="white", mec=C["verm"], mew=0.8, zorder=3)
        ax.plot([r["pur"]], [i], "o", ms=3.4, mfc=C["teal"], mec=C["teal"], zorder=4)
    ax.axvline(1, color=C["mid"], lw=0.5, ls=(0, (2, 2)))
    ax.set_xscale("log")
    ax.set_xticks([0.1, 1, 10, 100]); ax.set_xticklabels(["0.1", "1", "10", "100"])
    ax.set_yticks(range(len(g))); ax.set_yticklabels([f"{k.replace('_', ' ')} ({int(n)})" for k, n in zip(g.index, g["n"])])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(g) - 0.5, -0.6)
    ax.set_xlabel("Within-parent fine enrichment (fold)")
    ax.legend([Line2D([], [], marker="o", ls="none", mfc="white", mec=C["verm"], mew=0.8, ms=3.4),
               Line2D([], [], marker="o", ls="none", mfc=C["teal"], mec=C["teal"], ms=3.4)],
              [f"Raw (median {sf['raw_within_parent_FE'].median():.2f}×)",
               f"Purified (median {sf['pur_within_parent_FE'].median():.2f}×)"],
              loc="lower left", bbox_to_anchor=(-0.55, 1.0), ncol=2, handlelength=0.8, fontsize=FS_K, borderaxespad=0.1)

    ax = axmm(fig, 141, 16, 37, 62)
    letter(fig, 129, 92.5, "c"); title(fig, 133.2, 92.5, f"Within-lineage collapse audit ({len(sc)} groups)")
    for _, r in sc.iterrows():
        col_ = r["pct_gene_collapse_ge75"] >= 50.0
        ax.scatter(r["med_pureParent_pair_rho_raw"], r["med_pureParent_pair_rho_pur"], s=8 + min(r["n_pairs"], 60) * 0.45,
                   c=C["verm"] if col_ else C["teal"], marker="D" if col_ else "o", alpha=0.85, edgecolors="white", linewidths=0.3)
    ax.plot([-0.35, 1.0], [-0.35, 1.0], color=C["grey"], ls=(0, (3, 2)), lw=0.6)
    ax.set_xlim(-0.35, 1.02); ax.set_ylim(-0.35, 1.02); ax.set_xticks([0, 0.5, 1.0]); ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("Raw pairwise ρ (pure cells)"); ax.set_ylabel("Purified pairwise ρ")
    ax.legend([Line2D([], [], marker="o", ls="none", mfc=C["teal"], mec="white", ms=4),
               Line2D([], [], marker="D", ls="none", mfc=C["verm"], mec="white", ms=4)],
              ["Distinct (< 50% overlap)", "Collapsed (≥ 50%)"], loc="upper left", fontsize=FS_K, borderaxespad=0.1)
    return fig


def ed3():
    fig = new_fig(94)
    v8 = pd.read_table(EXP / "v8_tcga_pancan_cox_reattribution_527sigs.tsv").set_index("sig_id")
    imd = pd.read_table(EXP / "v8_imvigor210_527sigs_donor_correlations.tsv").set_index("sig_id")
    m = v8.join(imd, how="inner")
    cox = pd.read_table(V2 / "v14_tcga_unified_complete_case_cox_527sigs.tsv")
    ima = pd.read_table(V2 / "v15_imvigor210_disaggregated_ihc3class_bor_tmbos.tsv")
    ct = "TCGA_rho_RNA_Bagaev_CAF"
    ci = [c for c in imd.columns if "caf" in c.lower()][0]
    ok = m[ct].notna() & m[ci].notna()
    r = float(np.corrcoef(m.loc[ok, ct], m.loc[ok, ci])[0, 1])

    ax = axmm(fig, 13, 14, 44, 65)
    letter(fig, 2, 87.5, "a"); title(fig, 6.2, 87.5, "Stromal donor replication")
    ax.scatter(m.loc[ok, ct], m.loc[ok, ci], s=6, c=C["blue"], alpha=0.6, lw=0)
    ax.plot([-0.6, 1.0], [-0.6, 1.0], color=C["grey"], ls=(0, (3, 2)), lw=0.6)
    ax.text(0.04, 0.96, f"n = {int(ok.sum())}\nr = {r:.3f}", transform=ax.transAxes,
            fontsize=FS_K, va="top", ha="left")
    ax.set_xlabel("TCGA ρ with Bagaev CAF")
    ax.set_ylabel("IMvigor210 ρ with Bagaev CAF")

    ok2 = cox["M1_nonParent_OS_Z"].notna() & cox["M1_DSS_Z"].notna()
    r2 = float(np.corrcoef(cox.loc[ok2, "M1_nonParent_OS_Z"], cox.loc[ok2, "M1_DSS_Z"])[0, 1])
    ax = axmm(fig, 73, 14, 44, 65)
    letter(fig, 62, 87.5, "b"); title(fig, 66.2, 87.5, "TCGA OS vs DSS concordance")
    for flag, colr, lab in [(False, C["teal"], "Parent-dom."), (True, C["verm"], "Cross-lin.-dom.")]:
        s = ok2 & (cox["hijacked_in_46t"].astype(bool) == flag)
        ax.scatter(cox.loc[s, "M1_nonParent_OS_Z"], cox.loc[s, "M1_DSS_Z"], s=6, c=colr, alpha=0.7, lw=0, label=lab)
    ax.axvline(0, color=C["grey"], lw=0.5); ax.axhline(0, color=C["grey"], lw=0.5)
    ax.plot([-8, 12], [-8, 12], color=C["grey"], ls=(0, (3, 2)), lw=0.6)
    ax.text(0.04, 0.96, f"Model 1 (n = 7,819)\nr = {r2:.3f}",
            transform=ax.transAxes, fontsize=FS_K, va="top", ha="left")
    ax.set_xlabel("TCGA OS Cox Z (Model 1)"); ax.set_ylabel("TCGA DSS Cox Z (Model 1)")
    ax.legend(loc="lower right", fontsize=5.2, markerscale=1.4, borderaxespad=0.1)

    ax = axmm(fig, 132, 14, 45, 65)
    letter(fig, 121, 87.5, "c"); title(fig, 125.2, 87.5, "IMvigor210 BOR vs CD8 IHC (n = 456)")
    ax.axvline(0.5, color=C["grey_l"], lw=0.6, ls=(0, (2, 2)))
    ax.axhline(0.5, color=C["grey_l"], lw=0.6, ls=(0, (2, 2)))
    ima_g = ima["EchoAudit_Grade"].replace({"GRADE_C_CROSS_LINEAGE_DOMINATED": "GRADE_C_CROSS_LINEAGE_HIJACKED"})
    for g, lg, name, colr in reversed(GRADES):
        sub_i = ima[ima_g == g]
        ax.scatter(sub_i["IHC_InfVsDes_Raw"], sub_i["BOR_AUROC_Raw"], s=9 if lg in ("A", "D") else 6.5,
                   c=colr, alpha=0.82 if lg in ("A", "D") else 0.55, edgecolors="white", linewidths=0.2,
                   label=f"{lg}", zorder=4 if lg in ("A", "D") else 2)
    ima_idx = ima.set_index("sig_id")
    for sid, txt, (tx, ty), ha in [
        ("EcoTyper::Plasma cells S06", "CE7 PC S06 [D]", (0.37, 0.695), "left"),
        ("Danaher2017::NK_cells", "Danaher NK [A]", (0.94, 0.68), "right"),
    ]:
        if sid in ima_idx.index:
            rr = ima_idx.loc[sid]
            ax.annotate(txt, xy=(rr["IHC_InfVsDes_Raw"], rr["BOR_AUROC_Raw"]), xytext=(tx, ty),
                        ha=ha, va="center", fontsize=5.0, zorder=6,
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=C["mid"], shrinkA=1.0, shrinkB=1.5))
    ax.set_xlim(0.32, 0.98); ax.set_ylim(0.32, 0.74)
    ax.set_xticks([0.4, 0.6, 0.8]); ax.set_yticks([0.4, 0.5, 0.6, 0.7])
    ax.set_xlabel("CD8 IHC AUROC (n = 150)")
    ax.set_ylabel("Raw BOR AUROC (n = 298)")
    ax.legend(loc="lower left", ncol=5, handletextpad=0.05, columnspacing=0.35, fontsize=5.0, borderaxespad=0.15)
    return fig


def ed4():
    fig = new_fig(92)
    gr = pd.read_table(V2 / "v14_echopurge_threshold_sensitivity_pareto_grid.tsv")
    ax = axmm(fig, 14, 14, 42, 66)
    letter(fig, 2, 86, "a"); title(fig, 6.2, 86, f"{len(gr)}-configuration Pareto frontier")
    for cut, colr, mk in [(0.5, C["blue"], "^"), (1.0, C["teal"], "o"), (2.0, C["orange"], "s")]:
        s = gr[gr["DepMap_med_max"] == cut]
        ax.scatter(s["Pct_Surviving"], s["CRC_Med_Shapley_pct"], s=8 + 0.25 * s["VHD8_Med_R"], c=colr, marker=mk,
                   alpha=0.8, edgecolors="white", linewidths=0.3, label=f"DepMap max {cut}")
    d = gr[gr["is_default"]].iloc[0]
    ax.scatter(d["Pct_Surviving"], d["CRC_Med_Shapley_pct"], s=55, marker="*", color=C["teal"], edgecolors=C["ink"],
               linewidths=0.6, zorder=6, label="Default")
    ax.set_xlabel("Signatures retained (%)"); ax.set_ylabel("Held-out CRC Shapley share (%)")
    ax.legend(loc="lower left", fontsize=FS_K, borderaxespad=0.1, handletextpad=0.2)

    abl = pd.read_table(AUD / "v11_echopurge_6way_ablation.tsv")
    s = abl[abl["Scope"] == "Common_Matched_Surviving"].copy()
    lm = {"M0_Raw": "Raw", "M1_DepMapExprOnly": "+DepMap expr.", "M2_DepMapExpr_DNACN": "+DNA CN",
          "M3_scRNA_MassActionOnly": "scRNA only", "M4a_DepMapExpr_scRNA_NoCN": "Full, no CN", "M4b_Full_EchoPurge": "Full + CN"}
    xa = np.arange(len(s))
    letter(fig, 64, 86, "b"); title(fig, 68.2, 86, "Six-way filter component ablation")
    a1 = axmm(fig, 80, 50, 36, 30)
    a1.plot(xa, s["CRC_Med_Shapley_pct"], marker="o", ms=3.2, color=C["teal"], lw=1.0)
    a1.set_ylabel("CRC Shapley (%)"); a1.set_xticks(xa); a1.set_xticklabels([]); a1.set_ylim(0, 100); a1.set_yticks([0, 50, 100])
    a2 = axmm(fig, 80, 14, 36, 30)
    a2.plot(xa, s["VHD8_Med_R"], marker="s", ms=3.0, color=C["blue"], lw=1.0)
    a2.set_ylabel("Visium HD R (fold)"); a2.set_xticks(xa)
    a2.set_xticklabels([lm.get(m_, m_) for m_ in s["Mode"]], rotation=40, ha="right")
    a2.set_ylim(0, max(60, float(s["VHD8_Med_R"].max()) * 1.15))

    sp = pd.read_table(V2 / "v15_deconv_gated_spikein_4endpoints.tsv")
    sp = sp[sp["SpikeIn_pct"] > 0]
    ax = axmm(fig, 138, 14, 40, 66)
    letter(fig, 124, 86, "c"); title(fig, 128.2, 86, "Spike-in titration: state fidelity")
    for mk_, ml, mc, m, ls in [("deconv_gated_echopurge", "Purified (21 testable)", C["teal"], "o", "-"),
                               ("floor_only", "Floor-aware (63)", C["grey"], "s", "--"),
                               ("orig", "Official EcoTyper (63)", C["verm"], "^", ":")]:
        d = sp[sp["Mode"] == mk_].sort_values("SpikeIn_pct")
        ax.plot(d["SpikeIn_pct"], d["Med_FixedTruth_rho_Testable"], color=mc, marker=m, ls=ls, lw=1.0, ms=3.2, label=ml)
    ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_ylim(0.35, 0.68)
    ax.set_xlabel("Target-lineage spike-in (%)"); ax.set_ylabel("NMF H vs fixed truth (ρ)")
    ax.legend(loc="lower right", fontsize=FS_K, borderaxespad=0.1)
    return fig


def ed5():
    fig = new_fig(92)
    loco = pd.read_table(AUD / "v11_echopurge_4fold_loco_cv.tsv")
    ax = axmm(fig, 14, 16, 40, 62)
    letter(fig, 2, 86, "a"); title(fig, 6.2, 86, "Four-fold LOCO generalization")
    x = np.arange(len(loco)); w = 0.36
    ax.bar(x - w / 2, loco["Raw_Med_Shapley_pct"], w * 0.92, color=C["verm"], lw=0, label="Raw")
    ax.bar(x + w / 2, loco["Pur_Med_Shapley_pct"], w * 0.92, color=C["teal"], lw=0, label="EchoAudit purify")
    ax.set_xticks(x); ax.set_xticklabels([f"{c}\n({int(n)})" for c, n in zip(loco["HeldOut_Cancer"], loco["N_Test_Tumors"])])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 100); ax.set_ylabel("Held-out Shapley share (%)")
    ax.legend(loc="upper right", fontsize=FS_K, borderaxespad=0.1)

    bp = pd.read_table(V2 / "v15_bayesprism_converged_coarse_proportions.tsv").set_index("Lineage")
    o6 = ["T_NK", "stroma", "myeloid", "epithelial", "Neutrophil", "B"]
    bp = bp.loc[o6].reset_index()
    ax = axmm(fig, 74, 16, 46, 62)
    letter(fig, 62, 86, "b"); title(fig, 66.2, 86, "Converged BayesPrism, 6 coarse lineages")
    xb = np.arange(6)
    ax.bar(xb - 0.18, bp["Tumors46_S1_rho"], 0.33, color=C["sky"], lw=0, label="Stage 1")
    ax.bar(xb + 0.18, bp["Tumors46_S2_thetaf_rho"], 0.33, color=C["blue"], lw=0, label="Stage 2 final")
    ax.set_xticks(xb); ax.set_xticklabels(["T/NK", "Stroma", "Myel.", "Epith.", "PMN", "B"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.32); ax.set_yticks([0, 0.5, 1.0]); ax.spines["left"].set_bounds(0, 1.0)
    ax.set_ylabel("46-tumor LOCO Spearman ρ")
    ax.text(0.02, 0.99, "MCMC: 6,000 iter, 3,000 burn-in, thin 5\n" r"Stage 1: $\hat{R}$ = 1.03, ESS = 167" "\n"
            r"Stage 2: $\hat{R}$ = 1.02, ESS = 152", transform=ax.transAxes, fontsize=FS_K, va="top", ha="left")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=FS_K, borderaxespad=0.1, handlelength=0.9)

    b12 = pd.read_table(V2 / "v15_bladder_fine12_bayesprism_proportions.tsv").sort_values("Stage2_thetaf_Spearman_rho", ascending=False)
    ax = axmm(fig, 140, 16, 38, 62)
    letter(fig, 124, 86, "c"); title(fig, 128.2, 86, "Fine 12-type bladder BayesPrism")
    v = b12["Stage2_thetaf_Spearman_rho"].to_numpy(float)
    ax.barh(np.arange(len(b12)), v, height=0.66, color=[C["blue"] if t >= 0.75 else C["grey_l"] for t in v], lw=0)
    ax.axvline(0.75, color=C["mid"], lw=0.6, ls=(0, (3, 2)))
    ax.text(0.75, -0.95, " ρ = 0.75", fontsize=FS_K, color=C["mid"], va="center", ha="left")
    ax.set_yticks(np.arange(len(b12))); ax.set_yticklabels([c.replace("_", " ") for c in b12["Fine_CellType"]])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(b12) - 0.5, -1.3)
    ax.set_xlim(0, 1.0); ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel("Bladder LOPO proportion ρ (n = 8)")
    return fig


def ed6():
    fig = new_fig(98)

    # ---------------- a: Focal cytoband enrichment (bulk-imputed vs Spatial EcoTyper 2026)
    rows = ce7_bands() + [
        ("Sarcoma · Fibro S02", "12q14–15", 23.1, 9.02),
        ("Sarcoma · PMN S01", "13q34", 89.3, 5.32),
        ("Lymphoma · LE6", "4q13", 6.6, 7.14),
        ("Lymphoma · LE6", "chrX CTAs", 4.6, 5.52),
        ("Spatial EcoTyper 2026", "", np.nan, 0.0)]
    ax = axmm(fig, 32, 15, 30, 64)
    letter(fig, 2, 91.0, "a"); title(fig, 6.2, 91.0, "Focal cytoband amplicons (bulk vs spatial)")
    y = np.arange(len(rows))
    for i, (_, band, fe, lp) in enumerate(rows):
        if np.isfinite(fe):
            ax.plot([0, lp], [i, i], color=C["purple"], lw=1.1, solid_capstyle="butt")
            ax.scatter([lp], [i], s=14, color=C["purple"], lw=0, zorder=3)
            ax.text(1.04, i, f"{fe:.0f}×", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=5.0)
        else:
            ax.text(2.45, i, "no amplicon", va="center", ha="left", fontsize=5.0, color=C["mid"])
            ax.text(1.04, i, "–", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=5.0)
    ax.text(1.04, -0.9, "Fold", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=5.0, color=C["mid"])
    for yy in (2.5, 4.5, 6.5):
        ax.axhline(yy, color=C["grey_xl"], lw=0.5)
    ax.axvline(2.0, color=C["mid"], lw=0.6, ls=(0, (3, 2)))
    ax.set_yticks(y)
    ax.set_yticklabels([f"{a} ({b})" if b else a for a, b, _, _ in rows], fontsize=4.9)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(rows) - 0.5, -1.3)
    ax.set_xlim(0, 17.5); ax.set_xticks([0, 5, 10, 15])
    ax.set_xlabel(r"$-\mathrm{log}_{10}$ Fisher P")

    # ---------------- b: Real-bulk human bladder PDOs vs matched parental primary tumors (GSE103990)
    ax = axmm(fig, 88, 15, 36, 64)
    letter(fig, 71, 91.0, "b"); title(fig, 75.2, 91.0, "Human bladder PDOs (GSE103990)")
    pdo_rows = [
        ("Epithelial", 8.78, 8.62), ("Stroma / CAF", 2.48, 5.88), ("Myeloid", 0.22, 4.01),
        ("B / plasma", 0.05, 2.61), ("T / NK", 0.07, 2.28), ("Neutrophil", 0.19, 1.66),
    ]
    yp = np.arange(len(pdo_rows))
    ax.barh(yp - 0.18, [r[2] for r in pdo_rows], height=0.33, color=C["grey_l"], lw=0, label="Parental tumors (8)")
    ax.barh(yp + 0.18, [r[1] for r in pdo_rows], height=0.33, color=C["teal"], lw=0, label="Passaged PDOs (28)")
    for ii, (_, pv, tv) in enumerate(pdo_rows):
        ax.text(max(pv, tv) + 0.22, ii, f"{pv:.1f}/{tv:.1f}", va="center", ha="left", fontsize=4.9, color=C["mid"])
    ax.set_yticks(yp); ax.set_yticklabels([r[0] for r in pdo_rows], fontsize=5.3)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(pdo_rows) - 0.45, -0.55)
    ax.set_xlim(0, 12.2); ax.set_xticks([0, 3, 6, 9])
    ax.set_xlabel(r"Markers, median $\mathrm{log}_2$(CPM + 1)")
    ax.text(0.97, 0.05, "Official: 27/63 (43%)\nGated: 0/21 (0%)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=5.0, color=C["verm"], linespacing=1.2)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.28, 1.01), ncol=2, fontsize=4.8,
              handlelength=0.8, columnspacing=0.45, borderaxespad=0.05)

    # ---------------- c: Full-coverage EchoAudit-Prob (unified gamma=2) IMvigor210 CD8 IHC
    pcd8 = pd.read_table(V2 / "v18_prob_weighting_imvigor210_cd8.tsv")
    ax = axmm(fig, 137, 15, 40, 64)
    letter(fig, 127, 91.0, "c"); title(fig, 131.2, 91.0, "EchoAudit-Prob 100% cov. (γ = 2)")
    cd8_grps = [
        ("All CD8\n(n = 40)", pcd8, False),
        ("All dom.\nCD8 (17)", pcd8[pcd8["was_dom"].astype(bool)], False),
        ("Surv. CD8\n(n = 28)", pcd8[pcd8["survived_hard"].astype(bool)], True),
        ("Surv. dom.\nCD8 (7)", pcd8[pcd8["survived_hard"].astype(bool) & pcd8["was_dom"].astype(bool)], True),
    ]
    xc = np.arange(len(cd8_grps)); wc = 0.24
    for ii, (_, sub_c, has_hard) in enumerate(cd8_grps):
        v_raw = float(sub_c["IvD_Raw"].median())
        v_prob = float(sub_c["IvD_q90Env_g2"].median())
        ax.bar([ii - wc], [v_raw - 0.5], wc * 0.9, bottom=0.5, color=C["verm"], lw=0)
        ax.bar([ii], [v_prob - 0.5], wc * 0.9, bottom=0.5, color=C["blue"], lw=0)
        if has_hard:
            v_hard = float(sub_c["IvD_Hard"].median())
            ax.bar([ii + wc], [v_hard - 0.5], wc * 0.9, bottom=0.5, color=C["teal"], lw=0)
            ax.text(ii - 0.05, v_prob + 0.010, f"{v_prob:.2f}", ha="center", va="bottom", fontsize=4.5, color=C["blue"])
            ax.text(ii + wc + 0.05, v_hard + 0.028, f"{v_hard:.2f}", ha="center", va="bottom", fontsize=4.5, color=C["teal"])
        else:
            ax.text(ii, v_prob + 0.010, f"{v_prob:.2f}", ha="center", va="bottom", fontsize=4.7, color=C["blue"])
            ax.text(ii + wc, 0.52, "n/a", ha="center", va="bottom", fontsize=4.6, color=C["mid"], rotation=90)
    ax.set_xticks(xc); ax.set_xticklabels([g[0] for g in cd8_grps], fontsize=5.0)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0.5, 1.04); ax.set_yticks([0.5, 0.7, 0.9])
    ax.set_ylabel("IMvigor210 CD8 IHC AUROC")
    ax.text(0.03, 0.98, "LOCO E[w]≥0.5: 275 vs 236 (+16.5%)", transform=ax.transAxes,
            ha="left", va="top", fontsize=4.6, color=C["blue"])
    ax.legend([Patch(fc=C["verm"]), Patch(fc=C["blue"]), Patch(fc=C["teal"])],
              ["Raw", "Prob (γ=2)", "Hard purify"], loc="lower left",
              bbox_to_anchor=(-0.08, 1.01), ncol=3, fontsize=4.7, handlelength=0.8, columnspacing=0.4, borderaxespad=0.05)
    return fig


def ed7():
    fig = new_fig(126)

    # ---------------- a: Non-circular bladder unsupervised-subcluster state titration (n=157, unified gamma=2)
    tit = pd.read_table(V2 / "v17_noncircular_unsup_state_titration_per_sig.tsv")
    tsum = pd.read_table(V2 / "v17_noncircular_unsup_state_titration_summary.tsv").set_index("Subset")
    ptit = pd.read_table(V2 / "v18_prob_noncircular_titration.tsv")
    ptit_dom = ptit[ptit["was_dom"].astype(bool)]
    ax = axmm(fig, 13, 73, 70, 39)
    letter(fig, 2, 119.5, "a"); title(fig, 6.2, 119.5, "Non-circular unsupervised-subcluster titration (bladder; γ = 2)")
    tit_dom = tit[tit["was_dominated"].astype(bool)]
    groups = [
        ("Fixed prop.\nall (157)", [float(tit["rho_state_Raw"].median()),
          float(tit["rho_state_PurityProlifResid"].median()),
          float(tit["rho_state_EchoAuditPurify"].median()),
          float(ptit["Prob_g2_fix"].median()),
          float(tit["rho_state_SizeMatchedRandParent"].median()),
          float(tit["rho_state_GenericParentMarker"].median())]),
        ("Fixed prop.\ndom. (58)", [float(tit_dom["rho_state_Raw"].median()),
          float(tit_dom["rho_state_PurityProlifResid"].median()),
          float(tit_dom["rho_state_EchoAuditPurify"].median()),
          float(ptit_dom["Prob_g2_fix"].median()),
          float(tit_dom["rho_state_SizeMatchedRandParent"].median()),
          float(tit_dom["rho_state_GenericParentMarker"].median())]),
        ("Varying\npartial (157)", [float(tit["varF_partial_rho_Raw"].median()),
          float(tit["varF_partial_rho_Resid"].median()),
          float(tit["varF_partial_rho_Purify"].median()),
          float(ptit["Prob_g2_part"].median()),
          float(tit["varF_partial_rho_RandParent"].median()),
          float(tit["varF_partial_rho_Generic"].median())]),
        ("Varying\ndom. (58)", [float(tit_dom["varF_partial_rho_Raw"].median()),
          float(tit_dom["varF_partial_rho_Resid"].median()),
          float(tit_dom["varF_partial_rho_Purify"].median()),
          float(ptit_dom["Prob_g2_part"].median()),
          float(tit_dom["varF_partial_rho_RandParent"].median()),
          float(tit_dom["varF_partial_rho_Generic"].median())]),
    ]
    bars = [("Raw", C["verm"]), ("Resid.", C["orange"]), ("Purify", C["teal"]),
            ("Prob (γ=2)", C["blue"]), ("Rand. par.", "#B7A6D8"), ("Gen. par.", C["grey"])]
    x = np.arange(len(groups)); w = 0.132
    for bi, (bl, bc) in enumerate(bars):
        vals = [g[1][bi] for g in groups]
        xo = x + (bi - 2.5) * w
        ax.bar(xo, vals, w * 0.88, color=bc, lw=0)
        if bi in (2, 3, 5):
            dy_t = 0.018 if bi != 3 else 0.095
            dx_t = -0.02 if bi == 2 else (0.025 if bi == 3 else 0.0)
            for xi, v in zip(xo, vals):
                ax.text(xi + dx_t, v + dy_t, f"{v:.2f}", ha="center", va="bottom", fontsize=4.0, color=bc if bi != 5 else C["mid"])
    ax.axvline(1.5, color=C["grey_l"], lw=0.6)
    ax.text(0.50, 0.98, "2-fold donor-split (58 dom.): Gen. = 0.00, Raw = 0.12, Prob = 0.30 (paired Δ = +0.34, " + r"P = 2.1×10$^{-4}$" + ")",
            transform=ax.transAxes, ha="center", va="top", fontsize=4.0, color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.14", fc=C["box"], ec=C["edge"], lw=0.4))
    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups], fontsize=5.0)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.24); ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("Subcluster-tracking Spearman ρ")
    ax.legend([Patch(fc=b[1]) for b in bars], [b[0] for b in bars], loc="lower left",
              bbox_to_anchor=(-0.08, 1.01), ncol=6, handlelength=0.65, columnspacing=0.35, fontsize=4.2)

    # ---------------- b: Per-lineage bladder subcluster tracking vs malignant leakage (n=157)
    ax = axmm(fig, 111, 73, 66, 39)
    letter(fig, 89, 119.5, "b"); title(fig, 93.2, 119.5, "Per-lineage state tracking vs malignant leakage (n = 157)")
    gft = tit.groupby("Fine_CellType").agg(
        n=("sig_id", "count"), s_raw=("rho_state_Raw", "median"), s_pur=("rho_state_EchoAuditPurify", "median"),
        m_raw=("abs_rho_MalProlif_Raw", "median"), m_pur=("abs_rho_MalProlif_Purify", "median"),
    ).sort_values("s_pur", ascending=False)
    y = np.arange(len(gft))
    for i, (ft, r) in enumerate(gft.iterrows()):
        ax.plot([r["s_raw"], r["s_pur"]], [i - 0.14, i - 0.14], color=C["teal_l"], lw=1.0, zorder=1)
        ax.scatter([r["s_raw"]], [i - 0.14], s=13, facecolors="white", edgecolors=C["teal"], linewidths=0.75, zorder=3)
        ax.scatter([r["s_pur"]], [i - 0.14], s=15, color=C["teal"], lw=0, zorder=4)
        ax.plot([r["m_raw"], r["m_pur"]], [i + 0.16, i + 0.16], color=C["verm_l"], lw=1.0, zorder=1)
        ax.scatter([r["m_raw"]], [i + 0.16], s=13, marker="s", facecolors="white", edgecolors=C["verm"], linewidths=0.75, zorder=3)
        ax.scatter([r["m_pur"]], [i + 0.16], s=15, marker="s", color=C["verm"], lw=0, zorder=4)
    ax.set_yticks(y); ax.set_yticklabels([f"{k.replace('_', ' ')} ({int(n)})" for k, n in zip(gft.index, gft["n"])], fontsize=5.1)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(gft) - 0.45, -0.55)
    ax.set_xlim(0.0, 1.04); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("State ρ (↑) or malignant proliferation |ρ| (↓)")
    ax.legend([Line2D([], [], marker="o", ls="none", mfc="white", mec=C["teal"], mew=0.75, ms=3.2),
               Line2D([], [], marker="o", ls="none", mfc=C["teal"], mec=C["teal"], ms=3.2),
               Line2D([], [], marker="s", ls="none", mfc="white", mec=C["verm"], mew=0.75, ms=3.2),
               Line2D([], [], marker="s", ls="none", mfc=C["verm"], mec=C["verm"], ms=3.2)],
              ["State (raw)", "State (pur.)", "Mal. (raw)", "Mal. (pur.)"],
              loc="lower left", bbox_to_anchor=(-0.22, 1.01), ncol=4, handlelength=0.7, columnspacing=0.45, fontsize=4.7)

    # ---------------- c: 4-organ non-CRC Xenium Prime 5K single-cell remediation (unified gamma=2)
    c2 = pd.read_table(V4 / "c2_xenium5k_4cancers_singlecell_audit.tsv")
    ax = axmm(fig, 13, 14, 70, 40)
    letter(fig, 2, 61.5, "c"); title(fig, 6.2, 61.5, "10x Xenium Prime 5K out-of-sample remediation (4 organs; γ = 2)")
    sl_ord = [("Lung_Xenium5K", "Lung\n(267k)"), ("Breast_Xenium5K", "Breast\n(447k)"),
              ("Ovarian_Xenium5K", "Ovarian\n(367k)"), ("Prostate_Xenium5K", "Prostate\n(169k)")]
    xs = np.arange(len(sl_ord)); ws = 0.24
    for i, (sk, _) in enumerate(sl_ord):
        sub = c2[(c2["slide"] == sk) & c2["survived_hard"].astype(bool)]
        vr = float(sub["Cond_Raw"].median()); vh = float(sub["Cond_Hard"].median()); vp = float(sub["Cond_Prob2"].median())
        ax.bar(i - ws, vr, ws * 0.90, color=C["verm"], lw=0)
        ax.bar(i, vh, ws * 0.90, color=C["teal"], lw=0)
        ax.bar(i + ws, vp, ws * 0.90, color=C["blue"], lw=0)
        ax.text(i - ws, vr + 1.8, f"{vr:.0f}%", ha="center", va="bottom", fontsize=4.6, color=C["verm"], zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.35, alpha=0.92) if 43 <= vr <= 52 else None)
        ax.text(i, vh + 1.8, f"{vh:.0f}%", ha="center", va="bottom", fontsize=4.6, color=C["teal"], zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.35, alpha=0.92) if 43 <= vh <= 52 else None)
        ax.text(i + ws, vp + 1.8, f"{vp:.0f}%", ha="center", va="bottom", fontsize=4.6, color=C["blue"])
    ax.axhline(50.0, color=C["mid"], lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.set_xticks(xs); ax.set_xticklabels([s[1] for s in sl_ord], fontsize=5.3)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 96); ax.set_yticks([0, 25, 50, 75])
    ax.set_ylabel("Single-cell parent share P/(P + O) (%)")
    ax.legend([Patch(fc=C["verm"]), Patch(fc=C["teal"]), Patch(fc=C["blue"])],
              ["Raw", "Hard purify", "EchoAudit-Prob (γ = 2)"],
              loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, fontsize=5.0, handlelength=0.85, columnspacing=0.6)

    # ---------------- d: 56 um zero-cell & zero-anchor co-localization on 5,000-gene Xenium panel (honest partial persistence)
    c2c = pd.read_table(V4 / "c2_xenium5k_4cancers_56um_empty_coloc.tsv")
    ax = axmm(fig, 121, 14, 56, 40)
    letter(fig, 89, 61.5, "d"); title(fig, 93.2, 61.5, "56 µm empty-tile co-localization (5K panel, 4 organs)")
    p_ord = [
        "CE1 Mac S06 - PMN S03", "CE1 DC S08 - Mast S05", "CE7 CD4 S06 - PC S06",
        "CE1 Mac S06 - NK S03", "CE1 NK S03 - PMN S03",
        "Control: Bagaev T - B", "Control: Bagaev PMN - CAF",
    ]
    p_short = [
        "CE1 Mac S06–PMN S03", "CE1 DC S08–Mast S05", "CE7 CD4 S06–PC S06",
        "CE1 Mac S06–NK S03", "CE1 NK S03–PMN S03",
        "Ctrl: Bagaev T–B", "Ctrl: Bagaev PMN–CAF",
    ]
    yp = np.arange(len(p_ord))
    for i, pk in enumerate(p_ord):
        sub = c2c[c2c["pair"] == pk]
        ma = float(sub["rho_all"].median()); me = float(sub["rho_empty"].median())
        col_e = C["teal"] if pk.startswith("Control:") else C["verm"]
        ax.barh(i - 0.16, ma, height=0.28, color=C["grey_l"], lw=0)
        ax.barh(i + 0.16, me, height=0.28, color=col_e, lw=0)
        ax.scatter(sub["rho_empty"].to_numpy(), np.full(len(sub), i + 0.16), s=7.5, color=C["ink"], zorder=4, lw=0)
        ax.text(max(ma, me, float(sub["rho_empty"].max())) + 0.015, i, f"{me:.2f}", va="center", ha="left", fontsize=4.8, color=col_e)
    ax.axhline(4.5, color=C["mid"], lw=0.55, ls=(0, (2, 2)))
    ax.axvline(0, color=C["ink"], lw=0.45)
    ax.set_yticks(yp); ax.set_yticklabels(p_short, fontsize=5.2)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(p_ord) - 0.45, -0.55)
    ax.set_xlim(-0.04, 0.42); ax.set_xticks([0, 0.15, 0.30])
    ax.set_xlabel("Spatial Spearman ρ (dots = 4 organs)")
    ax.legend([Patch(fc=C["grey_l"]), Patch(fc=C["verm"]), Patch(fc=C["teal"])],
              ["All 56 µm tiles", "Empty tiles (flagged)", "Empty tiles (ctrl)"],
              loc="lower left", bbox_to_anchor=(-0.38, 1.01), ncol=3, fontsize=4.8, handlelength=0.8, columnspacing=0.45)
    return fig


def ed8():
    fig = new_fig(126)

    # ---------------- a: Zero-shot unseen-cancer remediation across 54 brand-new primary tumors (unified gamma=2)
    c3a = pd.read_table(V4 / "c3a_unseen54_zeroshot_audit.tsv")
    ax = axmm(fig, 13, 73, 70, 39)
    letter(fig, 2, 119.5, "a"); title(fig, 6.2, 119.5, "Zero-shot validation on 54 unseen tumors (total 100 / 7 cancers; γ = 2)")
    cohs = [("Breast", "Breast\n(n = 26)"), ("LUAD_Ext", "LUAD ext.\n(n = 11)"),
            ("HCC", "HCC liver\n(n = 10)"), ("ccRCC", "ccRCC kidney\n(n = 7)")]
    xc = np.arange(len(cohs)); wc = 0.24
    dom3 = c3a[c3a["was_dom"].astype(bool)]
    for i, (ck, _) in enumerate(cohs):
        sub = dom3[dom3["cohort"] == ck]
        vr = float(sub["PF_Raw"].median()); vo = float(sub["PF_Res"].median()); vp = float(sub["PF_Prob2"].median())
        ax.bar(i - wc, vr, wc * 0.90, color=C["verm"], lw=0)
        ax.bar(i, vo, wc * 0.90, color=C["grey"], lw=0)
        ax.bar(i + wc, vp, wc * 0.90, color=C["blue"], lw=0)
        ax.text(i - wc, vr + 0.02, f"{vr:.2f}", ha="center", va="bottom", fontsize=4.7, color=C["verm"])
        ax.text(i, vo + 0.02, f"{vo:.2f}", ha="center", va="bottom", fontsize=4.7, color=C["mid"])
        ax.text(i + wc, vp + 0.02, f"{vp:.2f}", ha="center", va="bottom", fontsize=4.8, color=C["blue"], fontweight="bold")
    ax.text(0.98, 0.97, "Unseen Grade A→D MolShare:\n64.8% → 33.0% → 11.3% → 11.1%\nTrue Shapley: 97.2% (309/318)",
            transform=ax.transAxes, ha="right", va="top", fontsize=4.5, color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.22", fc=C["box"], ec=C["edge"], lw=0.45), linespacing=1.18)
    ax.set_xticks(xc); ax.set_xticklabels([c[1] for c in cohs], fontsize=5.3)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.08); ax.set_yticks([0, 0.3, 0.6, 0.9])
    ax.set_ylabel("Parent-fraction ρ (235 dom. sigs)")
    ax.legend([Patch(fc=C["verm"]), Patch(fc=C["grey"]), Patch(fc=C["blue"])],
              ["Raw", "Purity+Prolif resid.", "EchoAudit-Prob (γ = 2)"],
              loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, fontsize=4.8, handlelength=0.8, columnspacing=0.45)

    # ---------------- b: Failure-rate invariance (Bulk-designed vs scRNA; 4-cancer & 7-cancer equal-weight robustness)
    ax = axmm(fig, 100, 73, 77, 39)
    letter(fig, 89, 119.5, "b"); title(fig, 93.2, 119.5, "Failure-rate robustness: design class & equal cancer weighting")
    rob_bars = [
        ("All strict\n(460)", 62.2, C["ink"], "286/460"),
        ("Bulk-\ndesigned", 61.5, C["verm"], "182/296"),
        ("scRNA\natlases", 63.4, C["orange"], "104/164"),
        ("46-tumor\nShapley", 63.3, C["blue"], "284/449"),
        ("4-cancer\neq. wt.", 61.5, C["teal"], "97.8% agr."),
        ("7-cancer\n(100 tum.)", 71.1, C["sky"], "97.3% agr."),
    ]
    xr = np.arange(len(rob_bars))
    for i, (lbl, val, colr, note) in enumerate(rob_bars):
        ax.bar(i, val, 0.62, color=colr, lw=0)
        ax.text(i, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=4.9, color=C["ink"], fontweight="bold")
        ax.text(i, val - 7.5, note, ha="center", va="top", fontsize=4.3, color="white", fontweight="bold")
    ax.axvline(2.5, color=C["mid"], lw=0.65, ls=(0, (3, 2)))
    ax.text(1.0, 94, "Framework class split", ha="center", va="top", fontsize=4.9, color=C["mid"])
    ax.text(4.0, 94, "Equal-weight check (r = 0.983)", ha="center", va="top", fontsize=4.9, color=C["mid"])
    ax.set_xticks(xr); ax.set_xticklabels([r[0] for r in rob_bars], fontsize=4.9)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 98); ax.set_yticks([0, 25, 50, 75])
    ax.set_ylabel("Failing / dominated signatures (%)")

    # ---------------- c: Within-compartment sibling hijacking vs Hierarchical Fine-12 posterior (unified gamma=2)
    h12 = pd.read_table(V4 / "c3b_hierarchical_fine12_audit.tsv")
    h12_ab = h12[h12["grade"].isin(["Grade_A", "Grade_B"])]
    ax = axmm(fig, 13, 14, 70, 40)
    letter(fig, 2, 61.5, "c"); title(fig, 6.2, 61.5, "Hierarchical Fine-12 posterior vs sibling hijacking (45 tumors; γ = 2)")
    cats = [
        ("Fine-12 Rank-1\nAll 357 sigs", h12, "fk", False),
        ("Fine-12 Rank-1\nGrade A+B (139)", h12_ab, "fk", False),
        ("Sibling hijack\nAll broad-Rk1", h12, "sh", True),
        ("Sibling hijack\nGr. A+B broad-Rk1", h12_ab, "sh", True),
    ]
    xh = np.arange(len(cats)); wh = 0.24
    for i, (_, sub, metric, cond_b) in enumerate(cats):
        vals = []
        for sfx_b, sfx_m in [("bk0", f"{metric}0"), ("bk6_g2", f"{metric}6_g2"), ("bkh_g2", f"{metric}h_g2")]:
            s_use = sub[sub[sfx_b] == 1.0] if cond_b else sub
            vals.append(100.0 * float(s_use[sfx_m].mean()))
        cols_h = [C["verm"], C["orange"], C["blue"]]
        for mi, (v, col_i) in enumerate(zip(vals, cols_h)):
            xp = i + (mi - 1) * wh
            ax.bar(xp, v, wh * 0.90, color=col_i, lw=0)
            ax.text(xp, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=4.6,
                    color=col_i, fontweight="bold" if mi == 2 else "normal")
    ax.axvline(1.5, color=C["mid"], lw=0.65, ls=(0, (3, 2)))
    ax.text(0.75, 95, "Higher is better ↑", ha="center", va="top", fontsize=4.8, color=C["blue"])
    ax.text(2.50, 95, "Lower is better ↓", ha="center", va="top", fontsize=4.8, color=C["verm"])
    ax.set_xticks(xh); ax.set_xticklabels([c[0] for c in cats], fontsize=4.9)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Organ–signature tests (%)")
    ax.legend([Patch(fc=C["verm"]), Patch(fc=C["orange"]), Patch(fc=C["blue"])],
              ["Raw", "Coarse-6 (γ=2)", r"Hier-Fine12 ($P_{\mathrm{broad}} \times P_{\mathrm{sib}}$)"],
              loc="lower left", bbox_to_anchor=(-0.04, 1.01), ncol=3, fontsize=4.8, handlelength=0.8, columnspacing=0.45)

    # ---------------- d: Per-sublineage Fine-12 Rank-1 & R_sib across ALL 10 multi-sibling fine cell types (unified gamma=2)
    ax = axmm(fig, 114, 14, 63, 40)
    letter(fig, 89, 61.5, "d"); title(fig, 93.2, 61.5, "Per-sublineage Fine-12 Rank-1 (10 sublineages; γ = 2)")
    ft_agg = h12.groupby("fine_type").agg(
        fk0=("fk0", "mean"), fk6=("fk6_g2", "mean"), fkh=("fkh_g2", "mean"),
        rs6=("rs6_g2", "median"), rsh=("rsh_g2", "median"), n=("sig_id", "count")
    ).sort_values("fkh", ascending=False)
    yf = np.arange(len(ft_agg))
    for i, (ft, r) in enumerate(ft_agg.iterrows()):
        v0, v6, vh = 100.0 * r["fk0"], 100.0 * r["fk6"], 100.0 * r["fkh"]
        ax.plot([v0, max(v6, vh)], [i, i], color=C["grey_l"], lw=1.2, zorder=1)
        if vh > v6 + 0.5:
            ax.plot([v6, vh], [i, i], color=C["blue"], lw=1.6, zorder=2)
        ax.scatter(v0, i, s=13, color=C["verm"], marker="o", zorder=3, lw=0)
        ax.scatter(v6, i, s=15, color=C["orange"], marker="s", zorder=4, lw=0)
        ax.scatter(vh, i, s=18, color=C["blue"], marker="D", zorder=5, lw=0)
        rs_txt = f"{r['rsh']:.0f}×" if r["rsh"] >= 10 else f"{r['rsh']:.1f}×"
        ax.text(102, i, f"R={rs_txt}", va="center", ha="left", fontsize=4.7, color=C["blue"] if r["rsh"] > r["rs6"] * 1.15 else C["mid"])
    ax.set_yticks(yf); ax.set_yticklabels([f"{ft.replace('_', ' ')} ({int(ft_agg.loc[ft, 'n'])})" for ft in ft_agg.index], fontsize=5.0)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(ft_agg) - 0.45, -0.55)
    ax.set_xlim(-3, 128); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Leave-one-organ-out Fine-12 Rank-1 (%)")
    ax.legend([Line2D([0], [0], marker="o", color="w", mfc=C["verm"], ms=4),
               Line2D([0], [0], marker="s", color="w", mfc=C["orange"], ms=4),
               Line2D([0], [0], marker="D", color="w", mfc=C["blue"], ms=4)],
              ["Raw", "Coarse-6", "Hier-Fine12 (R = sibling ratio)"],
              loc="lower left", bbox_to_anchor=(-0.22, 1.01), ncol=3, fontsize=4.7, handletextpad=0.25, columnspacing=0.45)
    return fig


def ed9():
    """Extended Data Fig. 9: Gavish Nature 2023 41 Cancer MPs mechanistic decomposition,
    Spatial EcoTyper 2026 MP mapping, and held-out 453 carcinoma line stripping.
    """
    fig = new_fig(130)
    e1 = pd.read_table(V6 / "e1_460strict_gavish_mp41_decomposition.tsv")
    hits = pd.read_table(V6 / "e1_460strict_significant_mp_hits_q05.tsv")
    sp26 = pd.read_table(V6 / "e1_spatial_ecotyper2026_mp41_decomposition.tsv")
    s10j = pd.read_table(ROOT / "manuscript" / "tables" / "Supplementary_Table_S10j_ZeroThreshold_PosteriorWeighting_LOCO_460Sigs.tsv")
    ne = e1[e1["is_non_epi"].astype(bool)].copy()
    ew_map = s10j[s10j["Method"] == "Prob_q90Env_g2"].groupby("sig_id")["MeanPostW"].mean()
    ne["ew_loco"] = ne["sig_id"].map(ew_map)

    # ---------------- a: DepMap 899 CV-R2 explained by Gavish 36 solid MPs across Grades A-D
    ax = axmm(fig, 13, 76, 68, 41)
    letter(fig, 2, 123.5, "a"); title(fig, 6.2, 123.5, "Malignant MP variance explained in DepMap (n = 899 lines)")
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
    ax.text(0.98, 0.04, "C/D vs A/B: R² 0.753 vs 0.358\n" + r"Mann–Whitney P = 6.3 × 10$^{-28}$" + "\n(top: median R² / Fisher q<0.05%)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=4.4, color=C["ink"], linespacing=1.15,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C["edge"], lw=0.45, alpha=0.95), zorder=6)
    ax.set_xticks(range(5)); ax.set_xticklabels([g[1] for g in g_spec], fontsize=5.1)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 4.55); ax.set_ylim(-0.04, 1.22); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("5-fold CV R² on 36 solid Cancer MPs")

    # ---------------- b: Top 10 Gavish solid MPs driving failing Grade C/D non-epi signatures
    ax = axmm(fig, 118, 76, 59, 41)
    letter(fig, 88, 123.5, "b"); title(fig, 92.2, 123.5, "Top malignant MPs enriched in Grade C/D signatures (q < 0.05)")
    cd_ids = set(ne[ne["is_fail_cd"].astype(bool)]["sig_id"])
    cd_hits = hits[hits["sig_id"].isin(cd_ids)]
    mp_cnt = cd_hits.groupby(["mp_id", "mp_name", "mp_family"]).size().reset_index(name="n_sigs").sort_values("n_sigs", ascending=False).head(10)
    fam_col = {
        "IFN/MHC-II": C["blue"], "EMT/MES": C["orange"], "Stress/Hypoxia": C["verm"],
        "Secreted": C["pink"], "Cell Cycle": C["purple"],
    }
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

    # ---------------- c: Spatial EcoTyper 2026 SE1-SE9 & W-matrix MP mapping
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

    # ---------------- d: Held-out 453 DepMap carcinoma stripping (Raw vs Prob2 vs Prob2 E[w]>=0.5 vs Hard Purify)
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
            # Show C/D raw vs C/D Prob2 directly as paired R2 bars for high visual clarity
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
    return fig


def ed10():
    """Extended Data Fig. 10: Zero-leakage 13-paper 2020-2026 held-out literature stress test
    (frozen echoaudit v1.3.0, gamma=2.0) AND E4 gene-overlap-aware 95% CI forest plot.
    """
    fig = new_fig(138)
    cp = pd.read_table(V6 / "e2_cptac7_proteomics_zeroshot.tsv")
    xe = pd.read_table(V6 / "e2_xenium5k_4organs_zeroshot.tsv")
    wu = pd.read_table(V6 / "e2_wu24_realbulk_zeroshot.tsv")
    u54 = pd.read_table(V6 / "e2_unseen54_zeroshot.tsv")
    sp = pd.read_table(V6 / "e2_landmark_spotlights.tsv").set_index("sig_id")
    e4 = pd.read_table(V6 / "e4_gene_overlap_aware_6contrasts.tsv").set_index("Contrast")

    # ---------------- a: Zero-shot Grade A->D monotonicity across 4 modalities on 13 unseen 2020-2026 papers
    ax = axmm(fig, 13, 82, 70, 42)
    letter(fig, 2, 131.5, "a"); title(fig, 6.2, 131.5, "13 unseen 2020–2026 papers (124 strict): Grade A→D zero-shot")
    cp_c = cp[~cp["is_cns"]].groupby(["sig_id", "grade"])["protPar_Raw"].median().reset_index()
    xe_c = xe.groupby(["sig_id", "grade"])["Cond_Raw"].median().reset_index()
    u54_c = u54.groupby(["sig_id", "grade"])["molShare_Raw"].median().reset_index()
    mods_a = [
        ("CPTAC 6\nprot. ρ", cp_c, "protPar_Raw", 1.0),
        ("Xenium 5K\nshare (÷100)", xe_c, "Cond_Raw", 0.01),
        ("Wu 24\nreal bulk ρ", wu, "PF_Raw", 1.0),
        ("Unseen 54\nMolShare", u54_c, "molShare_Raw", 1.0),
    ]
    g3 = [("Grade_A", "Grade A", C["teal"]), ("Grade_B", "Grade B", C["sky"]), ("Grade_C", "Grade C", C["orange"])]
    xa = np.arange(len(mods_a)); wa = 0.25
    for i, (_, dfm, colv, scale) in enumerate(mods_a):
        for j, (gk, _, gcol) in enumerate(g3):
            v = float(dfm.loc[dfm["grade"] == gk, colv].median()) * scale
            xp = i + (j - 1) * wa
            ax.bar(xp, v, wa * 0.90, color=gcol, lw=0)
            lbl_v = f"{v * 100:.0f}%" if i in (1, 3) else f"{v:.2f}"
            ax.text(xp, v + 0.02, lbl_v, ha="center", va="bottom", fontsize=4.5, color=gcol, fontweight="bold" if j == 0 else "normal")
    ax.text(0.98, 0.96, "Grade D (n=3): CPTAC 0.19\nUnseen54 Shapley: 99.4% (163/164)\nICB 6-trial ρ: A 0.25 > B 0.23 > C 0.04",
            transform=ax.transAxes, ha="right", va="top", fontsize=4.3, color=C["ink"], linespacing=1.18,
            bbox=dict(boxstyle="round,pad=0.18", fc=C["box"], ec=C["edge"], lw=0.4))
    ax.set_xticks(xa); ax.set_xticklabels([m[0] for m in mods_a], fontsize=5.0)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.94); ax.set_yticks([0, 0.25, 0.50, 0.75])
    ax.set_ylabel("Median concordance / share (0–1)")
    ax.legend([Patch(fc=c) for _, _, c in g3], [l for _, l, _ in g3],
              loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, fontsize=4.9, handlelength=0.85, columnspacing=0.6)

    # ---------------- b: Out-of-sample remediation on 13 unseen papers (Raw vs Resid vs Hard vs Prob2)
    ax = axmm(fig, 100, 82, 77, 42)
    letter(fig, 89, 131.5, "b"); title(fig, 93.2, 131.5, "Zero-retraining remediation across unseen papers (γ = 2)")
    cp_cd = cp[~cp["is_cns"] & cp["was_dom"].astype(bool)].groupby("sig_id")[["protPar_Raw", "protPar_Resid", "protPar_Hard", "protPar_Prob2"]].median()
    cp_a = cp[~cp["is_cns"] & (cp["grade"] == "Grade_A")].groupby("sig_id")[["protPar_Raw", "protPar_Resid", "protPar_Hard", "protPar_Prob2"]].median()
    cp_gbm = cp[cp["is_cns"]].groupby("sig_id")[["protPar_Raw", "protPar_Resid", "protPar_Hard", "protPar_Prob2"]].median()
    u54_cd = u54[u54["was_dom"].astype(bool)].groupby("sig_id")[["PF_Raw", "PF_Res", "PF_Hard", "PF_Prob2"]].median()
    b_specs = [
        ("CPTAC6\nC/D (36)", [cp_cd["protPar_Raw"].median(), cp_cd["protPar_Resid"].median(), cp_cd["protPar_Hard"].median(), cp_cd["protPar_Prob2"].median()]),
        ("CPTAC6\nGr. A (38)", [cp_a["protPar_Raw"].median(), cp_a["protPar_Resid"].median(), cp_a["protPar_Hard"].median(), cp_a["protPar_Prob2"].median()]),
        ("OOD CNS\nGBM (99)", [cp_gbm["protPar_Raw"].median(), cp_gbm["protPar_Resid"].median(), cp_gbm["protPar_Hard"].median(), cp_gbm["protPar_Prob2"].median()]),
        ("Wu 24\nBulk (106)", [wu["PF_Raw"].median(), wu["PF_Res"].median(), wu["PF_Hard"].median(), wu["PF_Prob2"].median()]),
        ("Unseen 54\nC/D (36)", [u54_cd["PF_Raw"].median(), u54_cd["PF_Res"].median(), u54_cd["PF_Hard"].median(), u54_cd["PF_Prob2"].median()]),
    ]
    xb = np.arange(len(b_specs)); wb = 0.19
    b_cols = [C["verm"], C["grey"], C["teal"], C["blue"]]
    for i, (_, vals) in enumerate(b_specs):
        for m_i, (v, colr) in enumerate(zip(vals, b_cols)):
            xp = i + (m_i - 1.5) * wb
            ax.bar(xp, v, wb * 0.90, color=colr, lw=0)
            if m_i in (0, 3) or (m_i == 1 and v < 0):
                va = "bottom" if v >= 0 else "top"
                dy = 0.02 if v >= 0 else -0.02
                ax.text(xp, v + dy, f"{v:.2f}", ha="center", va=va, fontsize=4.2, color=colr,
                        fontweight="bold" if m_i == 3 else "normal")
    ax.axhline(0, color=C["ink"], lw=0.45)
    ax.set_xticks(xb); ax.set_xticklabels([s[0] for s in b_specs], fontsize=4.8)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(-0.14, 0.88); ax.set_yticks([0, 0.25, 0.50, 0.75])
    ax.set_ylabel("Median parent concordance (ρ)")
    ax.legend([Patch(fc=c) for c in b_cols], ["Raw", "Purity+Prolif resid.", "Hard purify", "EchoAudit-Prob (γ=2)"],
              loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=4, fontsize=4.5, handlelength=0.75, columnspacing=0.4)

    # ---------------- c: Representative unseen signature spotlights (Raw -> Prob2 CPTAC protein rho & Xenium 5K)
    ax = axmm(fig, 35, 14, 49, 49)
    letter(fig, 2, 70.5, "c"); title(fig, 6.2, 70.5, "Representative unseen signatures (CPTAC ρ · Xenium %)")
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
        col_line = C["blue"] if is_c else C["teal"]
        ax.plot([cr, cp2], [i, i], color=col_line, lw=1.3, zorder=2)
        ax.scatter([cr], [i], s=14, facecolors="white", edgecolors=C["verm"] if is_c else C["teal"], lw=0.85, zorder=3)
        ax.scatter([cp2], [i], s=16, color=col_line, lw=0, zorder=4)
        x_txt = f"{xr:.0f}→{xp2:.0f}%" if np.isfinite(xr) and np.isfinite(xp2) else "—"
        ax.text(0.87, i, x_txt, va="center", ha="left", fontsize=4.3, color=col_line if is_c else C["mid"])
    ax.axvline(0, color=C["ink"], lw=0.45)
    ax.text(0.87, -0.85, "Xenium", va="center", ha="left", fontsize=4.4, color=C["mid"], fontweight="bold")
    ax.set_yticks(ysp); ax.set_yticklabels([s[1] for s in spots], fontsize=4.7)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(spots) - 0.45, -1.25); ax.set_xlim(-0.04, 1.15); ax.set_xticks([0, 0.4, 0.8])
    ax.set_xlabel("CPTAC6 parent protein ρ (open = Raw, filled = Prob γ=2)")

    # ---------------- d: E4 Gene-Overlap-Aware 95% CI Forest Plot (B = 2,000) across 6 core contrasts
    ax = axmm(fig, 120, 14, 57, 49)
    letter(fig, 89, 70.5, "d"); title(fig, 93.2, 70.5, "Gene-overlap-aware 95% CIs (B = 2,000; 460 strict)")
    f_specs = [
        ("C1_CPTAC6_ProtRho_GradeA_vs_GradeD", "CPTAC6 ρ (A − D)", 1.0),
        ("C2_Xenium5K_CondShare_GradeA_vs_GradeD", "Xenium5K (A − D, ÷100)", 0.01),
        ("C3_WuBreast24_RealBulk_GradeA_vs_GradeD", "Wu24 bulk ρ (A − D)", 1.0),
        ("C6b_Unseen54_MolShare_GradeA_vs_GradeD", "Unseen54 share (A − D)", 1.0),
        ("C5_TCGA_Model1_Attenuation_Dom_vs_Parent", "TCGA M1 loss (Dom − Par)", 1.0),
        ("C4b_ICB6_TNK164_OS_Reprod_Prob2_minus_Raw", "ICB6 T/NK surv (Prob2 − Raw)", 1.0),
        ("C4b_ICB5_OSOnly_TNK164_Prob2_minus_Raw", "ICB5 OS-only (Prob2 − Raw)", 1.0),
        ("C4_ICB6_GradeA_vs_GradeD (z_raw)", "ICB6 15-pair (A − D; nD=19)", 1.0),
    ]
    yf = np.arange(len(f_specs))
    ax.axvline(0.0, color=C["ink"], lw=0.6, ls=(0, (3, 2)))
    for i, (ck, lbl, sc) in enumerate(f_specs):
        r = e4.loc[ck]
        pt = float(r["point_est"]) * sc
        disj = float(r["disjoint_J05_est"]) * sc
        # Plot Naive (grey thin), AvgLink_J10 (blue thick), J20_Block (teal), LibParent (orange)
        for dy, pref, colr, lw, ms in [
            (-0.21, "Naive_IID", C["grey"], 0.75, 2.2),
            (-0.07, "AvgLink_J10", C["blue"], 1.15, 2.8),
            (+0.07, "J20_Block", C["teal"], 0.95, 2.4),
            (+0.21, "LibParent_Block", C["orange"], 0.95, 2.4),
        ]:
            lo, hi = float(r[f"{pref}_CI_lo"]) * sc, float(r[f"{pref}_CI_hi"]) * sc
            ax.plot([lo, hi], [i + dy, i + dy], color=colr, lw=lw, solid_capstyle="round")
            ax.scatter([pt], [i + dy], s=ms * 3.2, color=colr, lw=0, zorder=4)
        ax.scatter([disj], [i], s=14, marker="D", facecolors="white", edgecolors=C["ink"], lw=0.7, zorder=5)
        pv = float(r["AvgLink_J10_P"])
        p_txt = "P≤.001" if pv <= 0.0015 else f"P={pv:.2f}"
        ax.text(0.68, i, p_txt, va="center", ha="left", fontsize=4.3,
                color=C["blue"] if pv < 0.05 else C["mid"], fontweight="bold" if pv < 0.05 else "normal")
    ax.set_yticks(yf); ax.set_yticklabels([f[1] for f in f_specs], fontsize=4.7)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(f_specs) - 0.45, -0.55); ax.set_xlim(-0.20, 0.85); ax.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Contrast estimate & 95% CI")
    ax.legend([Line2D([0], [0], color=C["grey"], lw=1.0), Line2D([0], [0], color=C["blue"], lw=1.3),
               Line2D([0], [0], color=C["teal"], lw=1.0), Line2D([0], [0], color=C["orange"], lw=1.0),
               Line2D([0], [0], marker="D", ls="none", mfc="white", mec=C["ink"], ms=3.2)],
              ["Naive", "AvgJ10", "J20", "Lib×Par", "Disj. J<.05"],
              loc="lower left", bbox_to_anchor=(-0.44, 1.02), ncol=5, fontsize=4.3, handlelength=0.8, columnspacing=0.6)
    return fig


FIGS = {
    "Fig1_Audit_Framework_and_PanAtlas": fig1,
    "Fig2_Three_Mechanisms_and_CopyNumber_Dosage": fig2,
    "Fig3_VisiumHD_TissueROI_and_Disjoint_Colocalization": fig3,
    "Fig4_Clinical_Consequences_TCGA_IMvigor210_TIDE": fig4,
    "Fig5_Remediation_Baselines_and_BayesPrism": fig5,
    "Fig6_State_Titration_and_CD8_IHC_Validation": fig6,
    "ExtendedData_Fig1_Lymphoma_Sarcoma_Spatial2026": ed1,
    "ExtendedData_Fig2_xCell_Spillover_and_11Fine_VisiumHD": ed2,
    "ExtendedData_Fig3_IMvigor210_vs_TCGA_Replication": ed3,
    "ExtendedData_Fig4_Pareto_Ablation_and_SpikeIn": ed4,
    "ExtendedData_Fig5_4FoldLOCO_MCMC_and_Fine12_BayesPrism": ed5,
    "ExtendedData_Fig6_CausalSCNA_PDO_and_PosteriorWeighting": ed6,
    "ExtendedData_Fig7_PanCancer_Proteomics_and_Xenium5K": ed7,
    "ExtendedData_Fig8_Unseen54_RealBulk_and_Hierarchical_Fine12": ed8,
    "ExtendedData_Fig9_Gavish2023_41MPs_Decomposition_and_Stripping": ed9,
    "ExtendedData_Fig10_HeldOut_2020_2026_StressTest_and_OverlapCI": ed10,
}


def main():
    # Clean old figure files in manuscript/figures/ (already archived)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for old in FIG_DIR.glob("*.png"):
        old.unlink()
    for old in FIG_DIR.glob("*.pdf"):
        old.unlink()
    for name, fn in FIGS.items():
        fig = fn()
        save(fig, FIG_DIR / name)
        plt.close(fig)
        print("saved", name)


if __name__ == "__main__":
    main()
