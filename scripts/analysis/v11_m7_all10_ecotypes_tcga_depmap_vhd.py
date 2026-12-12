"""Estimate within-lineage and within-cancer expression–copy number correlations.

DepMap aggregates gene-level correlations. TCGA correlates state means.
Pass --visium-only to run the two-section capture-depth analysis by itself."""

from __future__ import annotations

import gzip
import io
import sys
import time
import urllib.request
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

T_NM = (
    (ROOT / "manuscript_NM" / "tables")
    if (ROOT / "manuscript_NM" / "tables").exists()
    else (ROOT / "manuscript" / "tables")
)
OUT_DIR = ROOT / "results" / "v11_nm2_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TCGA_DIR = ROOT / "data" / "tcga_pancan"
DEPMAP_DIR = ROOT / "data" / "depmap_24q4"
VHD_DIR = ROOT / "data" / "spatial_visium_hd"
CPTAC_DIR = ROOT / "temp" / "data" / "cptac"

GISTIC_URL = "https://tcga.xenahubs.net/download/TCGA.PANCAN.sampleMap/Gistic2_CopyNumber_Gistic2_all_data_by_genes.gz"
GISTIC_CACHE = TCGA_DIR / "TCGA_PANCAN_Gistic2_EcoTyper69_and_Amplicons.tsv.gz"

# Standard amplicon driver & cytoband anchor genes from S4b + canonical locus drivers
AMPLICON_GENES = {
    "13q34": [
        "CUL4A",
        "TFDP1",
        "LAMP1",
        "PCID2",
        "ING1",
        "TMCO3",
        "DCUN1D2",
        "ADPRHL1",
        "GRTP1",
        "ATP11A",
        "MCF2L",
        "F7",
        "F10",
        "PROZ",
        "CDC16",
        "UPF3A",
        "RASA3",
        "GAS6",
    ],
    "12q13_15": [
        "CDK4",
        "MDM2",
        "FRS2",
        "MARCH9",
        "METTL1",
        "OS9",
        "PFKM",
        "RAB3IP",
        "TSPAN31",
        "YEATS4",
        "HMGA2",
        "CPM",
        "CCT2",
        "BEST3",
        "LRRC10",
        "NUP107",
        "RAP1B",
        "SLC35E3",
    ],
    "3q26": [
        "PIK3CA",
        "DCUN1D1",
        "USP13",
        "MCCC1",
        "SOX2",
        "PRKCI",
        "ECT2",
        "ACTL6A",
        "FXR1",
        "DNAJC19",
        "LAMP3",
        "KLHL6",
        "SENP2",
        "MECOM",
        "TERC",
        "NCEH1",
    ],
}


def map_eco_id_to_sigid(eco_id: str) -> str:
    """Convert ecotypes.txt ID (e.g. 'CD4.T.cells_S06', 'Monocytes.and.Macrophages_S08', 'PCs_S06') to S6 sig_id."""
    ct, st = eco_id.rsplit("_", 1)
    ct_map = {
        "B.cells": "B cells",
        "CD4.T.cells": "CD4 T cells",
        "CD8.T.cells": "CD8 T cells",
        "Dendritic.cells": "Dendritic cells",
        "Endothelial.cells": "Endothelial cells",
        "Epithelial.cells": "Epithelial cells",
        "Fibroblasts": "Fibroblasts",
        "Mast.cells": "Mast cells",
        "Monocytes.and.Macrophages": "Monocytes/Macrophages",
        "NK.cells": "NK cells",
        "PCs": "Plasma cells",
        "PMNs": "Neutrophils",
    }
    return f"EcoTyper::{ct_map[ct]} {st}"


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if m.sum() < 10:
        return np.nan
    rx, ry, rz = rankdata(x[m]), rankdata(y[m]), rankdata(z[m])
    rz_c = rz - rz.mean()
    denom = float(np.dot(rz_c, rz_c))
    if denom < 1e-12:
        return float(spearmanr(rx, ry).statistic)
    ex = rx - rx.mean() - (np.dot(rx - rx.mean(), rz_c) / denom) * rz_c
    ey = ry - ry.mean() - (np.dot(ry - ry.mean(), rz_c) / denom) * rz_c
    nx, ny = np.linalg.norm(ex), np.linalg.norm(ey)
    return float(np.dot(ex, ey) / (nx * ny)) if (nx > 1e-12 and ny > 1e-12) else np.nan


def fetch_or_load_tcga_gistic(target_genes: set[str]) -> pd.DataFrame:
    if GISTIC_CACHE.exists():
        print(f"  [CACHE] Loading {GISTIC_CACHE.name} ...", flush=True)
        return pd.read_table(GISTIC_CACHE, index_col=0)
    print(
        f"  [FETCH] Streaming UCSC Xena PanCanAtlas GISTIC2 CNA ({len(target_genes)} target genes) ...",
        flush=True,
    )
    req = urllib.request.Request(GISTIC_URL, headers={"User-Agent": "Mozilla/5.0"})
    rows = []
    hdr = None
    n_seen = 0
    with urllib.request.urlopen(req, timeout=180) as resp:
        with gzip.GzipFile(fileobj=resp) as gz:
            hdr = gz.readline().decode("utf-8", errors="ignore").rstrip("\r\n").split("\t")
            for raw in gz:
                n_seen += 1
                tab = raw.find(b"\t")
                if tab <= 0:
                    continue
                gene = raw[:tab].decode("utf-8", errors="ignore").strip()
                if gene in target_genes:
                    parts = raw.decode("utf-8", errors="ignore").rstrip("\r\n").split("\t")
                    rows.append(
                        (gene, [np.nan if v in ("", "NA", "NaN") else float(v) for v in parts[1:]])
                    )
    print(
        f"  [FETCH] Scanned {n_seen:,} genes, matched {len(rows)} target genes across {len(hdr) - 1:,} TCGA samples.",
        flush=True,
    )
    df = pd.DataFrame({g: vals for g, vals in rows}, index=hdr[1:]).T
    df.index.name = "Gene"
    df.to_csv(GISTIC_CACHE, sep="\t", compression="gzip")
    return df


def load_tcga_rna_subset(target_genes: set[str], sample_cols: list[str]) -> pd.DataFrame:
    cache = TCGA_DIR / "TCGA_PANCAN_RNA_EcoTyper69_and_Amplicons.tsv.gz"
    if cache.exists():
        print(f"  [CACHE] Loading {cache.name} ...", flush=True)
        df = pd.read_table(cache, index_col=0)
        return df[[c for c in sample_cols if c in df.columns]]
    rna_p = TCGA_DIR / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz"
    print(f"  [READ] Extracting {len(target_genes)} genes from {rna_p.name} ...", flush=True)
    rows = []
    with gzip.open(rna_p, "rt", encoding="utf-8", errors="ignore") as fh:
        hdr = fh.readline().rstrip("\r\n").split("\t")
        for line in fh:
            tab = line.find("\t")
            if tab <= 0:
                continue
            gene = line[:tab].strip()
            if gene in target_genes:
                parts = line.rstrip("\r\n").split("\t")
                rows.append(
                    (gene, [np.nan if v in ("", "NA", "NaN") else float(v) for v in parts[1:]])
                )
    df = pd.DataFrame({g: vals for g, vals in rows}, index=hdr[1:]).T
    df.index.name = "Gene"
    df.to_csv(cache, sep="\t", compression="gzip")
    return df[[c for c in sample_cols if c in df.columns]]


def run_depmap_lineage_stratified(
    sig_genes: dict[str, list[str]], eco69_ids: list[str]
) -> pd.DataFrame:
    """Part 3: DepMap 24Q4 pooled AND within-OncotreeLineage (n >= 15) cis RNA-DNA CN Spearman."""
    print("\nWithin-lineage copy-number coupling in DepMap", flush=True)
    mod = pd.read_csv(DEPMAP_DIR / "Model.csv").set_index("ModelID")
    all_g = sorted(set(g for sid in eco69_ids for g in sig_genes.get(sid, [])))

    # Read only needed columns from OmicsExpression and OmicsCNGene
    def read_subset_csv(path: Path, genes_set: set[str]) -> pd.DataFrame:
        hdr = pd.read_csv(path, nrows=0).columns.tolist()
        id_col = hdr[0]
        keep = [id_col]
        rename = {}
        for c in hdr[1:]:
            sym = c.split(" (")[0].strip()
            if sym in genes_set and sym not in rename.values():
                keep.append(c)
                rename[c] = sym
        df = pd.read_csv(path, usecols=keep).set_index(id_col).rename(columns=rename)
        return df

    expr = read_subset_csv(DEPMAP_DIR / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", set(all_g))
    cn = read_subset_csv(DEPMAP_DIR / "OmicsCNGene.csv", set(all_g))
    common_m = sorted(set(expr.index) & set(cn.index) & set(mod.index))
    common_g = sorted(set(expr.columns) & set(cn.columns))
    expr = expr.loc[common_m, common_g]
    cn = cn.loc[common_m, common_g]
    lin_s = mod.loc[common_m, "OncotreeLineage"].astype(str)
    vc = lin_s.value_counts()
    big_lins = sorted(vc[vc >= 15].index.tolist())
    print(
        f"  DepMap matched models: {len(common_m)} | matched EcoTyper69 genes: {len(common_g)} | lineages >=15: {len(big_lins)}",
        flush=True,
    )

    # Precompute per-gene pooled cis-CN rho AND per-gene within-lineage median cis-CN rho
    g_pool = {}
    g_wlin = {}
    E_np = expr.to_numpy(dtype=np.float64)
    C_np = cn.to_numpy(dtype=np.float64)
    lin_masks = {ln: (lin_s.to_numpy() == ln) for ln in big_lins}

    for gi, g in enumerate(common_g):
        ev, cv = E_np[:, gi], C_np[:, gi]
        m = np.isfinite(ev) & np.isfinite(cv)
        g_pool[g] = (
            float(spearmanr(ev[m], cv[m]).statistic)
            if (m.sum() >= 20 and np.std(ev[m]) > 0 and np.std(cv[m]) > 0)
            else np.nan
        )
        lrs = []
        for ln, lm in lin_masks.items():
            mm = m & lm
            if mm.sum() >= 15 and np.std(ev[mm]) > 0 and np.std(cv[mm]) > 0:
                lrs.append(float(spearmanr(ev[mm], cv[mm]).statistic))
        g_wlin[g] = float(np.median(lrs)) if lrs else np.nan

    rows = []
    for sid in eco69_ids:
        gs = [g for g in sig_genes.get(sid, []) if g in g_pool]
        pv = [g_pool[g] for g in gs if np.isfinite(g_pool[g])]
        wv = [g_wlin[g] for g in gs if np.isfinite(g_wlin[g])]
        rows.append(
            {
                "sig_id": sid,
                "n_depmap_genes": len(pv),
                "DepMap_cisCN_pooled": float(np.median(pv)) if pv else np.nan,
                "DepMap_cisCN_withinLineage": float(np.median(wv)) if wv else np.nan,
            }
        )
    df_dm = (
        pd.DataFrame(rows)
        .sort_values("DepMap_cisCN_withinLineage", ascending=False)
        .reset_index(drop=True)
    )
    df_dm["rank_withinLineage"] = np.arange(1, len(df_dm) + 1)
    df_dm["rank_pooled"] = (
        df_dm["DepMap_cisCN_pooled"].rank(ascending=False, method="min").astype(int)
    )
    print("  Top 10 states by WITHIN-LINEAGE DepMap cis-CN rho (eliminating lineage confounding):")
    print(df_dm.head(10).to_string(index=False))
    return df_dm


def run_tcga_discovery_cn_audit(
    sig_genes: dict[str, list[str]], eco69_ids: list[str], sig2eco: dict[str, str]
):
    """Part 2: Direct TCGA discovery-cohort within-cancer RNA vs GISTIC2 CNA across all 69 states & CE1-CE10."""
    print("\nWithin-cancer coupling in TCGA", flush=True)
    all_target_genes = set(g for sid in eco69_ids for g in sig_genes.get(sid, []))
    for gs in AMPLICON_GENES.values():
        all_target_genes.update(gs)

    gistic = fetch_or_load_tcga_gistic(all_target_genes)
    surv = pd.read_table(TCGA_DIR / "Survival_SupplementalTable_S1_20171025_xena_sp.tsv")
    samp2cancer = dict(
        zip(surv["sample"].astype(str), surv["cancer type abbreviation"].astype(str))
    )

    rna = load_tcga_rna_subset(all_target_genes, list(gistic.columns))
    gistic = gistic.loc[
        ~gistic.index.duplicated(keep="first"), ~gistic.columns.duplicated(keep="first")
    ]
    rna = rna.loc[~rna.index.duplicated(keep="first"), ~rna.columns.duplicated(keep="first")]
    common_s = [
        s for s in gistic.columns if s in rna.columns and s in samp2cancer and s.endswith("-01")
    ]
    # Exclude hematologic/liquid cancers (LAML, DLBC, THYM) to match solid tumor TCGA carcinoma panel
    cancers = np.array([samp2cancer[s] for s in common_s])
    solid_m = ~np.isin(cancers, ["LAML", "DLBC", "THYM"])
    common_s = [s for s, keep in zip(common_s, solid_m) if keep]
    cancers = cancers[solid_m]
    c_counts = pd.Series(cancers).value_counts()
    valid_cancers = sorted(c_counts[c_counts >= 50].index.tolist())
    keep_c = np.isin(cancers, valid_cancers)
    common_s = [s for s, k in zip(common_s, keep_c) if k]
    cancers = cancers[keep_c]

    rna = rna[common_s]
    gistic = gistic[common_s]
    common_g = sorted(set(rna.index) & set(gistic.index))
    print(
        f"  Matched primary solid TCGA tumors: n = {len(common_s):,} across {len(valid_cancers)} cancers | matched genes: {len(common_g)}",
        flush=True,
    )

    # Pre-standardize RNA & CNA within each cancer type
    R_raw = rna.loc[common_g].to_numpy(dtype=np.float64)  # (G, N)
    C_raw = gistic.loc[common_g].to_numpy(dtype=np.float64)
    g2i = {g: i for i, g in enumerate(common_g)}

    R_z = np.full_like(R_raw, np.nan)
    C_z = np.full_like(C_raw, np.nan)
    c_masks = {}
    for ct in valid_cancers:
        m = cancers == ct
        c_masks[ct] = m
        rs = R_raw[:, m]
        mu_r = np.nanmean(rs, axis=1, keepdims=True)
        sd_r = np.nanstd(rs, axis=1, ddof=1, keepdims=True)
        R_z[:, m] = np.where(sd_r > 1e-12, (rs - mu_r) / sd_r, np.nan)
        cs = C_raw[:, m]
        mu_c = np.nanmean(cs, axis=1, keepdims=True)
        sd_c = np.nanstd(cs, axis=1, ddof=1, keepdims=True)
        C_z[:, m] = np.where(sd_c > 1e-12, (cs - mu_c) / sd_c, np.nan)

    # Focal amplicon CN scores (mean raw GISTIC2 CN across locus genes)
    amp_scores = {}
    for amp, gs in AMPLICON_GENES.items():
        ix = [g2i[g] for g in gs if g in g2i]
        amp_scores[amp] = np.nanmean(C_raw[ix], axis=0)
        print(f"  Amplicon {amp}: {len(ix)}/{len(gs)} locus genes matched in TCGA GISTIC2")

    # Compute per-state within-cancer RNA vs matched-gene CN (cis-CN) AND vs 13q34 / 12q13-15 / 3q26
    state_rows = []
    ce7_cancer_rows = []
    for sid in eco69_ids:
        ix = [g2i[g] for g in sig_genes.get(sid, []) if g in g2i]
        if len(ix) < 2:
            continue
        r_sc = np.nanmean(R_z[ix], axis=0)
        c_sc = np.nanmean(C_raw[ix], axis=0)

        cis_rhos = []
        amp_rhos = {a: [] for a in AMPLICON_GENES}
        for ct, m in c_masks.items():
            mm = m & np.isfinite(r_sc) & np.isfinite(c_sc)
            if mm.sum() >= 30:
                rv = float(spearmanr(r_sc[mm], c_sc[mm]).statistic)
                cis_rhos.append(rv)
            rec = {
                "cancer": ct,
                "n_tumors": int(m.sum()),
                "sig_id": sid,
                "cis_CN_rho": rv if mm.sum() >= 30 else np.nan,
            }
            for a, asc in amp_scores.items():
                ma = m & np.isfinite(r_sc) & np.isfinite(asc)
                if ma.sum() >= 30:
                    ar = float(spearmanr(r_sc[ma], asc[ma]).statistic)
                    amp_rhos[a].append(ar)
                    rec[f"rho_{a}"] = ar
            if sig2eco.get(sid) == "CE7":
                ce7_cancer_rows.append(rec)

        state_rows.append(
            {
                "sig_id": sid,
                "Ecotype": sig2eco.get(sid, "Unassigned"),
                "TCGA_n_genes": len(ix),
                "TCGA_withinCancer_cisCN_med": float(np.median(cis_rhos)),
                "TCGA_withinCancer_cisCN_pctPos": round(
                    100.0 * float(np.mean(np.array(cis_rhos) > 0)), 1
                ),
                "TCGA_rho_13q34_med": float(np.median(amp_rhos["13q34"])),
                "TCGA_rho_12q13_15_med": float(np.median(amp_rhos["12q13_15"])),
                "TCGA_rho_3q26_med": float(np.median(amp_rhos["3q26"])),
            }
        )

    df_st = (
        pd.DataFrame(state_rows)
        .sort_values("TCGA_withinCancer_cisCN_med", ascending=False)
        .reset_index(drop=True)
    )
    df_st["TCGA_cisCN_rank"] = np.arange(1, len(df_st) + 1)
    df_ce7_c = pd.DataFrame(ce7_cancer_rows)
    df_st.to_csv(
        OUT_DIR / "M7_TCGA_69states_withinCancer_cisCN_and_Amplicons.tsv", sep="\t", index=False
    )
    df_ce7_c.to_csv(OUT_DIR / "M7_TCGA_CE7_perCancer_Amplicon_CN.tsv", sep="\t", index=False)

    print(
        "\n  Top 12 of 69 Carcinoma EcoTyper states in TCGA DISCOVERY COHORT (within-cancer RNA vs matched-gene GISTIC2 CN):"
    )
    print(df_st.head(12).to_string(index=False))
    print("\n  CE7 4 states in TCGA:")
    print(df_st[df_st["Ecotype"] == "CE7"].to_string(index=False))
    return df_st, df_ce7_c


def aligned_singlets(meta, barcodes):
    """Align the annotated GSE280318 bins by barcode and reject unknown schemas."""
    keys = [col for col in ("barcode", "Barcode") if col in meta]
    if keys:
        meta = meta.set_index(keys[0], verify_integrity=True)
    if not meta.index.is_unique or not pd.Index(barcodes).is_unique:
        raise ValueError("Duplicated bin barcodes")
    if not pd.Index(barcodes).isin(meta.index).all():
        raise ValueError("Metadata missing H5 barcodes")
    for level, label in (
        ("DeconvolutionClass", "DeconvolutionLabel1"),
        ("Level1", "Level2"),
        ("spot_class", "first_type"),
    ):
        if {level, label}.issubset(meta.columns):
            matched = meta.loc[barcodes, [level, label]]
            mask = matched[level].eq("singlet").fillna(False).to_numpy(dtype=bool)
            labels = matched[label].astype("string").fillna("").to_numpy(dtype=str)
            if not mask.any() or not (labels[mask] != "").any():
                raise ValueError("Empty singlet labels after barcode alignment")
            return mask, labels
    raise ValueError("Unsupported deconvolution metadata schema")


def run_visium_hd_umi_control_and_overlap(sig_genes: dict[str, list[str]]):
    """Part 4: P1CRC & P2CRC Visium HD 56-um zero-anchor co-localization controlling for log10(tile total UMI) + gene overlap."""
    print("\nCE7 spatial correlations adjusted for depth", flush=True)
    ce7_sigs = [
        "EcoTyper::CD4 T cells S06",
        "EcoTyper::Plasma cells S06",
        "EcoTyper::Monocytes/Macrophages S08",
        "EcoTyper::Fibroblasts S04",
    ]
    print("  Exact pairwise gene overlap across the 4 CE7 states:")
    for i in range(len(ce7_sigs)):
        for j in range(i + 1, len(ce7_sigs)):
            g1, g2 = set(sig_genes.get(ce7_sigs[i], [])), set(sig_genes.get(ce7_sigs[j], []))
            ov = sorted(g1 & g2)
            print(
                f"    {ce7_sigs[i].split('::')[1]} ({len(g1)}g) vs {ce7_sigs[j].split('::')[1]} ({len(g2)}g): overlap = {len(ov)} {ov}"
            )

    # Load P1CRC and P2CRC 56-um tiles identically to visium_hd_spatial_audit.py
    COMPARTMENTS = {
        "epithelial": {
            "Tumor I",
            "Tumor II",
            "Tumor III",
            "Tumor IV",
            "Tumor V",
            "Epithelial",
            "Enterocyte",
            "Goblet",
            "Neuroendocrine",
            "Tuft",
        },
        "stroma": {
            "CAF",
            "Fibroblast",
            "Myofibroblast",
            "Proliferating Fibroblast",
            "Vascular Fibroblast",
            "Pericytes",
            "Smooth Muscle",
            "vSM",
            "SM Stress Response",
            "Unknown III (SM)",
            "Endothelial",
            "Lymphatic Endothelial",
            "Adipocyte",
        },
        "myeloid": {"Macrophage", "Proliferating Macrophages", "cDC I", "mRegDC", "pDC", "Mast"},
        "T_NK": {"CD4 T cell", "CD8 T cell", "NK", "T cell", "Treg"},
        "B": {"Mature B", "Memory B", "Plasma", "B cell"},
        "Neutrophil": {"Neutrophil"},
    }
    test_sigs = ce7_sigs + ["Bagaev::T_cells", "Bagaev::B_cells"]
    tnk_anchors = ["CD3D", "CD3E", "CD3G", "CD2", "TRAC", "CD8A", "CD8B", "NKG7", "GNLY", "IL7R"]
    b_anchors = [
        "MS4A1",
        "CD79A",
        "CD79B",
        "CD19",
        "MZB1",
        "JCHAIN",
        "IGKC",
        "IGHG1",
        "IGHA1",
        "SDC1",
    ]
    need_genes = (
        set(g for s in test_sigs for g in sig_genes.get(s, [])) | set(tnk_anchors) | set(b_anchors)
    )

    vhd_rows = []
    for patient, gsm in [("P1CRC", "GSM8594567"), ("P2CRC", "GSM8594568")]:
        h5_path = VHD_DIR / f"{gsm}_{patient}_filtered_feature_bc_matrix.h5"
        meta_path = VHD_DIR / f"{gsm}_{patient}_Metadata.parquet.gz"
        with gzip.open(meta_path, "rb") as fh:
            meta = pd.read_parquet(io.BytesIO(fh.read()))
        with h5py.File(h5_path, "r") as f:
            m = f["matrix"]
            features = m["features/name"].asstr()[:]
            f2i = {fn: i for i, fn in enumerate(features)}
            g_sel = sorted(g for g in need_genes if g in f2i)
            gi_sel = np.array([f2i[g] for g in g_sel], dtype=np.int64)
            gi_pos = {g: k for k, g in enumerate(g_sel)}

            barcodes = m["barcodes"].asstr()[:]
            indptr = m["indptr"][:].astype("int64")
            n_bins = len(barcodes)
            rows_b = np.array([int(bc.split("_")[2]) for bc in barcodes], dtype=np.int32)
            cols_b = np.array(
                [int(bc.split("_")[3].split("-")[0]) for bc in barcodes], dtype=np.int32
            )
            tr, tc = rows_b // 7, cols_b // 7
            tkey = tr.astype(np.int64) * 100000 + tc.astype(np.int64)
            uniq_t, inv_t, cnt_t = np.unique(tkey, return_inverse=True, return_counts=True)
            valid_t = np.where(cnt_t >= 10)[0]
            t_remap = np.full(len(uniq_t), -1, dtype=np.int32)
            t_remap[valid_t] = np.arange(len(valid_t), dtype=np.int32)
            bin_tile = t_remap[inv_t]
            n_tiles = len(valid_t)

            # Align metadata singlets
            is_sing, l2 = aligned_singlets(meta, barcodes)

            # Read matrix in chunks to build tile_lib and tile_gene_counts (len(g_sel) x n_tiles)
            tile_lib = np.zeros(n_tiles, dtype=np.float64)
            tile_gene = np.zeros((len(g_sel), n_tiles), dtype=np.float64)
            tile_tnk_s = np.zeros(n_tiles, dtype=np.int32)
            tile_b_s = np.zeros(n_tiles, dtype=np.int32)
            for c_idx, c_set in [("T_NK", COMPARTMENTS["T_NK"]), ("B", COMPARTMENTS["B"])]:
                cm = is_sing & np.isin(l2, list(c_set)) & (bin_tile >= 0)
                if cm.any():
                    np.add.at(tile_tnk_s if c_idx == "T_NK" else tile_b_s, bin_tile[cm], 1)

            if not tile_tnk_s.any() or not tile_b_s.any():
                raise ValueError(f"{patient}: no labeled T/NK or B singlets in retained tiles")
            print(
                f"{patient}: retained {n_tiles} tiles, T/NK {tile_tnk_s.sum()}, B {tile_b_s.sum()}"
            )
            chunk = 80000
            data_ds, indices_ds = m["data"], m["indices"]
            sel_mask = np.zeros(len(features), dtype=bool)
            sel_mask[gi_sel] = True
            feat_to_pos = np.full(len(features), -1, dtype=np.int32)
            feat_to_pos[gi_sel] = np.arange(len(gi_sel), dtype=np.int32)

            for s0 in range(0, n_bins, chunk):
                s1 = min(n_bins, s0 + chunk)
                bt = bin_tile[s0:s1]
                p0, p1 = int(indptr[s0]), int(indptr[s1])
                d = data_ds[p0:p1].astype(np.float64)
                ix = indices_ds[p0:p1].astype(np.int32)
                ip = indptr[s0 : s1 + 1] - p0
                lib = np.add.reduceat(d, ip[:-1])
                lib[np.diff(ip) == 0] = 0.0
                vm = bt >= 0
                if vm.any():
                    np.add.at(tile_lib, bt[vm], lib[vm])
                    # Build sparse (n_sel x chunk_valid) and multiply by tile map
                    sp = (
                        csr_matrix((d, ix, ip), shape=(s1 - s0, len(features)))
                        .tocsc()[:, gi_sel]
                        .tocsr()
                    )
                    sp_v = sp[vm]
                    bt_v = bt[vm]
                    B_map = csr_matrix(
                        (np.ones(len(bt_v)), (bt_v, np.arange(len(bt_v)))),
                        shape=(n_tiles, len(bt_v)),
                    )
                    tile_gene += (B_map @ sp_v).toarray().T

        # Score test_sigs: log1p(CP10K) -> gene z-score -> mean
        t_log = np.log1p(tile_gene * (10000.0 / np.maximum(tile_lib[None, :], 1.0)))
        gm = t_log.mean(axis=1, keepdims=True)
        gsd = t_log.std(axis=1, ddof=1, keepdims=True)
        gsd[gsd == 0] = 1.0
        t_z = (t_log - gm) / gsd

        sc = {}
        for sid in test_sigs:
            pos = [gi_pos[g] for g in sig_genes.get(sid, []) if g in gi_pos]
            sc[sid] = t_z[pos].mean(axis=0)

        # Disjoint zero-anchor mask: 0 T/NK singlets, 0 B singlets, AND 0 raw UMIs in disjoint T/NK & B canonical anchors
        tnk_a_pos = [
            gi_pos[g]
            for g in tnk_anchors
            if g in gi_pos
            and g not in set(sig_genes["EcoTyper::CD4 T cells S06"])
            and g not in set(sig_genes["Bagaev::T_cells"])
        ]
        b_a_pos = [
            gi_pos[g]
            for g in b_anchors
            if g in gi_pos
            and g not in set(sig_genes["EcoTyper::Plasma cells S06"])
            and g not in set(sig_genes["Bagaev::B_cells"])
        ]
        # Exact zero-anchor definition (also check zero raw UMI on CD3D/CD3E/CD8A + MS4A1/CD79A/MZB1/JCHAIN)
        zero_sing = (tile_tnk_s == 0) & (tile_b_s == 0)
        zero_anc = (
            zero_sing
            & (tile_gene[tnk_a_pos].sum(axis=0) == 0)
            & (tile_gene[b_a_pos].sum(axis=0) == 0)
        )
        log_umi = np.log10(np.maximum(tile_lib, 1.0))

        for pair_lbl, s1_id, s2_id in [
            ("CE7_CD4S06_vs_PlasmaS06", "EcoTyper::CD4 T cells S06", "EcoTyper::Plasma cells S06"),
            ("Bagaev_T_vs_B_ctrl", "Bagaev::T_cells", "Bagaev::B_cells"),
        ]:
            for mask_lbl, msk in [
                ("All_tiles", np.ones(n_tiles, dtype=bool)),
                ("Zero_singlet", zero_sing),
                ("Zero_anchor", zero_anc),
            ]:
                if msk.sum() < 15:
                    continue
                r_raw = float(spearmanr(sc[s1_id][msk], sc[s2_id][msk]).statistic)
                r_part = partial_spearman(sc[s1_id][msk], sc[s2_id][msk], log_umi[msk])
                med_umi = float(np.median(tile_lib[msk]))
                vhd_rows.append(
                    {
                        "Patient": patient,
                        "Pair": pair_lbl,
                        "Tile_Mask": mask_lbl,
                        "n_tiles": int(msk.sum()),
                        "Median_Tile_UMI": round(med_umi, 1),
                        "Spearman_raw": round(r_raw, 4),
                        "Partial_Spearman_ctrl_logUMI": round(r_part, 4),
                    }
                )
    df_vhd = pd.DataFrame(vhd_rows)
    df_vhd.to_csv(OUT_DIR / "M7_VisiumHD_ZeroAnchor_UMI_Control.tsv", sep="\t", index=False)
    print(
        "\n  Visium HD 56-um zero-anchor co-localization (RAW vs PARTIAL controlling for log10 Total UMI):"
    )
    print(df_vhd.to_string(index=False))
    return df_vhd


def run_cptac_missingness_audit():
    """Part 5: Report exact CPTAC TMT parent-protein marker counts & missingness rates across 7 cohorts."""
    print("\nCPTAC marker coverage and agreement", flush=True)
    # Inspect CPTAC protein matrices directly
    from cptac_7cohorts_proteomics import PARENT_PROTEIN_PANELS, COHORTS

    rows = []
    for coh_name, fn in COHORTS:
        p = CPTAC_DIR / fn
        if not p.exists():
            continue
        # Quick check of available files in cptac dir
    # Actually list files in CPTAC_DIR cleanly
    for d in sorted(CPTAC_DIR.iterdir()):
        if d.is_dir():
            pfile = list(d.glob("*protein*"))
            if pfile:
                df = pd.read_table(pfile[0], index_col=0)
                num = df.select_dtypes(include=[np.number])
                rows.append(
                    {
                        "Cohort": d.name,
                        "n_samples": num.shape[1],
                        "n_proteins": num.shape[0],
                        "overall_missing_pct": round(100.0 * float(num.isna().mean().mean()), 2),
                    }
                )
    if rows:
        print(pd.DataFrame(rows).to_string(index=False))


def main():
    t0 = time.time()
    s6 = pd.read_table(
        T_NM / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv"
    ).set_index("sig_id")
    s2b = pd.read_table(T_NM / "Supplementary_Table_S2b_Master_Catalog_522_Signatures_Genes.tsv")
    s9i = pd.read_table(
        T_NM / "Supplementary_Table_S9i_CPTAC_7Cohorts_770Tumors_Proteomics_Audit.tsv"
    )
    s7i = pd.read_table(T_NM / "Supplementary_Table_S7i_Xenium5K_NonCircular_ZeroOverlap_Audit.tsv")
    eco_df = pd.read_table(ROOT / "data" / "signatures" / "ecotyper_all12" / "ecotypes.txt")
    eco_df["sig_id"] = eco_df["ID"].map(map_eco_id_to_sigid)
    sig2eco = dict(zip(eco_df["sig_id"], eco_df["Ecotype"]))

    sig_genes = s2b.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    eco69_ids = [sid for sid in s6.index if sid.startswith("EcoTyper::")]
    print(
        f"Carcinoma EcoTyper states in S6: {len(eco69_ids)} (mapped to CE1-CE10: {sum(s in sig2eco for s in eco69_ids)})",
        flush=True,
    )

    # DepMap lineage-stratified
    df_dm = run_depmap_lineage_stratified(sig_genes, eco69_ids)
    # TCGA discovery-cohort direct within-cancer CN
    df_tcga, df_ce7_c = run_tcga_discovery_cn_audit(sig_genes, eco69_ids, sig2eco)
    # Visium HD UMI control & gene overlap
    df_vhd = run_visium_hd_umi_control_and_overlap(sig_genes)

    # Assemble Complete ALL-10 Ecotype (CE1-CE10) Unified Audit Master Table
    cptac_carc = (
        s9i[~s9i["is_cns"]]
        .groupby("sig_id")
        .agg(
            CPTAC_par_med=("protPar_Raw", "median"),
            CPTAC_prolif_med=("protProlif_Raw", "median"),
            CPTAC_n_prot=("n_prot_anchor", "median"),
        )
    )
    xen_orig = s7i[s7i["config"] == "Orig103_3x_ZeroOverlap"].set_index("sig_id")[
        ["Cond_Raw", "R_Raw"]
    ]

    m69 = s6.loc[eco69_ids, ["named_parent", "EchoAudit_Grade", "strict_cell_type"]].copy()
    m69["Ecotype"] = [sig2eco.get(s, "Unassigned") for s in m69.index]
    m69["is_fail"] = m69["EchoAudit_Grade"].str.startswith(("GRADE_C", "GRADE_D"))
    m69 = (
        m69.join(df_dm.set_index("sig_id"))
        .join(df_tcga.set_index("sig_id").drop(columns=["Ecotype"]))
        .join(cptac_carc)
        .join(xen_orig)
    )
    m69.to_csv(OUT_DIR / "M7_All69_Carcinoma_States_MasterAudit.tsv", sep="\t")

    eco_rows = []
    for ce in [f"CE{i}" for i in range(1, 11)] + ["Unassigned"]:
        sub = m69[m69["Ecotype"] == ce]
        ne = sub[sub["named_parent"] != "epithelial"]
        eco_rows.append(
            {
                "Ecotype": ce,
                "n_states_total": len(sub),
                "n_non_epi": len(ne),
                "n_fail_non_epi": int(ne["is_fail"].sum()),
                "fail_pct_non_epi": round(100.0 * ne["is_fail"].mean(), 1) if len(ne) else np.nan,
                "n_GradeA_non_epi": int((ne["EchoAudit_Grade"] == "GRADE_A_BULK_READY").sum()),
                "n_GradeD_non_epi": int(
                    (ne["EchoAudit_Grade"] == "GRADE_D_SCNA_DOSAGE_ARTIFACT").sum()
                ),
                "DepMap_cisCN_pooled_med": round(float(ne["DepMap_cisCN_pooled"].median()), 3)
                if len(ne)
                else np.nan,
                "DepMap_cisCN_withinLin_med": round(
                    float(ne["DepMap_cisCN_withinLineage"].median()), 3
                )
                if len(ne)
                else np.nan,
                "TCGA_withinCancer_cisCN_med": round(
                    float(ne["TCGA_withinCancer_cisCN_med"].median()), 3
                )
                if len(ne)
                else np.nan,
                "TCGA_13q34_med": round(float(ne["TCGA_rho_13q34_med"].median()), 3)
                if len(ne)
                else np.nan,
                "TCGA_12q13_15_med": round(float(ne["TCGA_rho_12q13_15_med"].median()), 3)
                if len(ne)
                else np.nan,
                "TCGA_3q26_med": round(float(ne["TCGA_rho_3q26_med"].median()), 3)
                if len(ne)
                else np.nan,
                "CPTAC_signed_ParProt_med": round(float(ne["CPTAC_par_med"].median()), 3)
                if len(ne)
                else np.nan,
                "CPTAC_signed_Prolif_med": round(float(ne["CPTAC_prolif_med"].median()), 3)
                if len(ne)
                else np.nan,
                "Xenium5K_0ovl_CondPct_med": round(float(ne["Cond_Raw"].median()), 1)
                if len(ne)
                else np.nan,
                "Xenium5K_0ovl_R_med": round(float(ne["R_Raw"].median()), 2) if len(ne) else np.nan,
            }
        )
    df_ce10 = pd.DataFrame(eco_rows)
    df_ce10.to_csv(OUT_DIR / "M7_All10_Ecotypes_CE1_to_CE10_AuditTable.tsv", sep="\t", index=False)
    print("\nComparison across ten carcinoma ecotypes")
    print(df_ce10.to_string(index=False))

    print(f"\nM7 audit finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    if sys.argv[1:] == ["--visium-only"]:
        catalog = pd.read_table(next(T_NM.glob("*_S2b_*")))
        sets = (
            catalog.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
        )
        run_visium_hd_umi_control_and_overlap(sets)
    elif sys.argv[1:]:
        raise SystemExit("Expected no arguments or --visium-only")
    else:
        main()
