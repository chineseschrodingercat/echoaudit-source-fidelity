"""Verify TCGA within-cancer cis-CN correlations across all 69 carcinoma EcoTyper states
on BOTH:
  1. Full pan-TCGA primary solid tumor cohort (n = 9,234 across 28 cancers; exact match to S15g)
  2. Exact overlapping EcoTyper published discovery samples (n = 5,804 primary tumors across 15/16 cancers, CHOL absent)

Uses cached PanCanAtlas RNA-seq and GISTIC2 gene-level CNA matrices alongside the
official EcoTyper carcinoma discovery sample barcode list from GitHub:
  digitalcytometry/ecotyper @ 11408e71900e15829cf4f33e1331ce47c053472d
  EcoTyper/Carcinoma/Carcinoma_Fractions/Cell_States/discovery/B.cells/9/initial_state_assignment.txt
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

T_NM = (ROOT / "manuscript_NM" / "tables") if (ROOT / "manuscript_NM" / "tables").exists() else (ROOT / "manuscript" / "tables")
TCGA_DIR = ROOT / "data" / "tcga_pancan"
DISC_URL = (
    "https://raw.githubusercontent.com/digitalcytometry/ecotyper/"
    "11408e71900e15829cf4f33e1331ce47c053472d/EcoTyper/Carcinoma/"
    "Carcinoma_Fractions/Cell_States/discovery/B.cells/9/initial_state_assignment.txt"
)
DISC_CACHE = TCGA_DIR / "ecotyper_discovery_initial_state_assignment.txt"


def fetch_discovery_barcodes() -> set[str]:
    if not DISC_CACHE.exists():
        print(f"Downloading EcoTyper discovery sample list to {DISC_CACHE.name} ...", flush=True)
        req = urllib.request.Request(DISC_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            DISC_CACHE.write_bytes(resp.read())
    df = pd.read_table(DISC_CACHE)
    col = "ID" if "ID" in df.columns else df.columns[0]
    raw_ids = df[col].astype(str).str.strip().tolist()
    # Normalize dots to hyphens and take 15-char TCGA sample barcode (TCGA-XX-XXXX-01)
    norm = set()
    for s in raw_ids:
        h = s.replace(".", "-")
        if h.startswith("TCGA-") and len(h) >= 15:
            norm.add(h[:15])
        else:
            norm.add(h)
    print(f"Loaded {len(raw_ids):,} EcoTyper discovery rows -> {len(norm):,} unique normalized 15-char TCGA barcodes", flush=True)
    return norm


def compute_within_cancer_cis_cn(
    rna: pd.DataFrame,
    gistic: pd.DataFrame,
    samples: list[str],
    samp2cancer: dict[str, str],
    sig_genes: dict[str, list[str]],
    eco69_ids: list[str],
    min_cancer_n: int = 50,
    min_valid_n: int = 30,
) -> tuple[pd.DataFrame, dict[str, int]]:
    cancers = np.array([samp2cancer[s] for s in samples])
    c_counts = pd.Series(cancers).value_counts()
    valid_cancers = sorted(c_counts[c_counts >= min_cancer_n].index.tolist())
    keep_c = np.isin(cancers, valid_cancers)
    samples_f = [s for s, k in zip(samples, keep_c) if k]
    cancers_f = cancers[keep_c]

    rna_f = rna[samples_f]
    gis_f = gistic[samples_f]
    common_g = sorted(set(rna_f.index) & set(gis_f.index))
    g2i = {g: i for i, g in enumerate(common_g)}

    R_raw = rna_f.loc[common_g].to_numpy(dtype=np.float64)
    C_raw = gis_f.loc[common_g].to_numpy(dtype=np.float64)
    R_z = np.full_like(R_raw, np.nan)
    c_masks = {}
    for ct in valid_cancers:
        m = cancers_f == ct
        c_masks[ct] = m
        rs = R_raw[:, m]
        mu_r = np.nanmean(rs, axis=1, keepdims=True)
        sd_r = np.nanstd(rs, axis=1, ddof=1, keepdims=True)
        R_z[:, m] = np.where(sd_r > 1e-12, (rs - mu_r) / sd_r, np.nan)

    rows = []
    for sid in eco69_ids:
        ix = [g2i[g] for g in sig_genes.get(sid, []) if g in g2i]
        r_sc = np.nanmean(R_z[ix], axis=0)
        c_sc = np.nanmean(C_raw[ix], axis=0)
        cis_rhos = []
        for ct, m in c_masks.items():
            mm = m & np.isfinite(r_sc) & np.isfinite(c_sc)
            if mm.sum() >= min_valid_n:
                cis_rhos.append(float(spearmanr(r_sc[mm], c_sc[mm]).statistic))
        rows.append({
            "sig_id": sid,
            "cisCN_med": float(np.median(cis_rhos)),
            "cisCN_pctPos": round(100.0 * float(np.mean(np.array(cis_rhos) > 0)), 1),
            "n_cancers": len(cis_rhos),
        })
    df = pd.DataFrame(rows).sort_values("cisCN_med", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    ct_counts = {ct: int(m.sum()) for ct, m in c_masks.items()}
    return df, ct_counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-s15g", action="store_true", help="Write verified TCGA_Disc5804_* columns into S15g.")
    args = ap.parse_args()

    s15g_path = T_NM / "Supplementary_Table_S15g_All69_Carcinoma_States_DepMap_TCGA_CPTAC_Xenium.tsv"
    s15g = pd.read_table(s15g_path)
    s2b = pd.read_table(T_NM / "Supplementary_Table_S2b_Master_Catalog_522_Signatures_Genes.tsv")
    sig_genes = s2b.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    eco69_ids = s15g["sig_id"].tolist()

    gistic = pd.read_table(TCGA_DIR / "TCGA_PANCAN_Gistic2_EcoTyper69_and_Amplicons.tsv.gz", index_col=0)
    rna = pd.read_table(TCGA_DIR / "TCGA_PANCAN_RNA_EcoTyper69_and_Amplicons.tsv.gz", index_col=0)
    surv = pd.read_table(TCGA_DIR / "Survival_SupplementalTable_S1_20171025_xena_sp.tsv")
    samp2cancer = dict(zip(surv["sample"].astype(str), surv["cancer type abbreviation"].astype(str)))

    gistic = gistic.loc[~gistic.index.duplicated(keep="first"), ~gistic.columns.duplicated(keep="first")]
    rna = rna.loc[~rna.index.duplicated(keep="first"), ~rna.columns.duplicated(keep="first")]

    # 1. Exact reproduction of full pan-TCGA (n = 9,234, 28 cancers)
    full_s = [
        s for s in gistic.columns
        if s in rna.columns and s in samp2cancer and s.endswith("-01")
        and samp2cancer[s] not in ("LAML", "DLBC", "THYM")
    ]
    df_full, ct_full = compute_within_cancer_cis_cn(rna, gistic, full_s, samp2cancer, sig_genes, eco69_ids, min_cancer_n=50, min_valid_n=30)
    print(f"\n[1] Full pan-TCGA solid primary tumors: n = {sum(ct_full.values()):,} across {len(ct_full)} cancers")
    chk = s15g[["sig_id", "TCGA_withinCancer_cisCN_med", "TCGA_cisCN_rank"]].merge(
        df_full[["sig_id", "cisCN_med", "rank"]], on="sig_id"
    )
    max_diff = float(np.max(np.abs(chk["TCGA_withinCancer_cisCN_med"] - chk["cisCN_med"])))
    exact_rank = int((chk["TCGA_cisCN_rank"] == chk["rank"]).sum())
    print(f"    Exact match vs S15g: max |delta rho| = {max_diff:.2e}, exact rank matches = {exact_rank}/69")

    # 2. Exact overlap with official EcoTyper carcinoma discovery barcodes
    disc_barcodes = fetch_discovery_barcodes()
    disc_s = [
        s for s in gistic.columns
        if s in rna.columns and s in samp2cancer and s in disc_barcodes and s.endswith("-01")
    ]
    # Check cancer distribution before min_cancer_n filter
    disc_ct_all = pd.Series([samp2cancer[s] for s in disc_s]).value_counts()
    print(f"\n[2] Exact EcoTyper discovery overlap (RNA + GISTIC2 + clinical primary -01): n = {len(disc_s):,} across {len(disc_ct_all)} cancers")
    print("    Per-cancer counts:", dict(disc_ct_all.sort_index()))

    # Recompute on exact subset of 9,234 pan-TCGA (min_cancer_n=50 -> n=5,804, 15/16 cancers, CHOL n=36 excluded)
    df_disc50, ct_disc50 = compute_within_cancer_cis_cn(rna, gistic, disc_s, samp2cancer, sig_genes, eco69_ids, min_cancer_n=50, min_valid_n=30)
    print(f"    [A] Exact subset of 9,234 pan-TCGA (n >= 50/cancer): {len(ct_disc50)} cancers | n = {sum(ct_disc50.values()):,} tumors (CHOL n=36 below cutoff)")
    m50 = df_disc50.merge(s15g[["sig_id", "Ecotype", "TCGA_withinCancer_cisCN_med", "TCGA_cisCN_rank"]], on="sig_id")
    print("        CE7 4 states (n = 5,804, 15 cancers):")
    print(m50[m50["Ecotype"] == "CE7"].to_string(index=False))

    # Also check including CHOL (n >= 30/cancer -> n=5,840, all 16/16 discovery cancers)
    df_disc16, ct_disc16 = compute_within_cancer_cis_cn(rna, gistic, disc_s, samp2cancer, sig_genes, eco69_ids, min_cancer_n=1, min_valid_n=30)
    print(f"    [B] Including CHOL (n >= 30/cancer): {len(ct_disc16)} cancers | n = {sum(ct_disc16.values()):,} tumors")
    m16 = df_disc16.merge(s15g[["sig_id", "Ecotype", "TCGA_withinCancer_cisCN_med", "TCGA_cisCN_rank"]], on="sig_id")
    print("        CE7 4 states (n = 5,840, 16 cancers):")
    print(m16[m16["Ecotype"] == "CE7"].to_string(index=False))

    if args.update_s15g:
        dmap_med = dict(zip(df_disc50["sig_id"], df_disc50["cisCN_med"]))
        dmap_rk = dict(zip(df_disc50["sig_id"], df_disc50["rank"]))
        dmap_pct = dict(zip(df_disc50["sig_id"], df_disc50["cisCN_pctPos"]))
        out = s15g.copy()
        # Insert right after TCGA_cisCN_rank
        for col in ["TCGA_Disc5804_cisCN_med", "TCGA_Disc5804_cisCN_pctPos", "TCGA_Disc5804_rank"]:
            if col in out.columns:
                out.drop(columns=[col], inplace=True)
        pos = list(out.columns).index("TCGA_cisCN_rank") + 1
        out.insert(pos, "TCGA_Disc5804_rank", out["sig_id"].map(dmap_rk).astype(int))
        out.insert(pos, "TCGA_Disc5804_cisCN_pctPos", out["sig_id"].map(dmap_pct))
        out.insert(pos, "TCGA_Disc5804_cisCN_med", out["sig_id"].map(dmap_med))
        out.to_csv(s15g_path, sep="\t", index=False)
        print(f"\n[UPDATED] Wrote TCGA_Disc5804_* columns to {s15g_path.name} ({len(out)} rows, {len(out.columns)} cols)")


if __name__ == "__main__":
    main()
