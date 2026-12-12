"""Screen Carcinoma EcoTyper cell-state signatures for chromosomal cytoband,
arm-level, and sex-chromosome enrichment using HGNC coordinates.
"""

from pathlib import Path
import re
import time
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr
from statsmodels.stats.multitest import multipletests

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

DATA = ROOT / "data"
ECO_DIR = DATA / "signatures" / "ecotyper_all12"
DEPMAP_DIR = DATA / "depmap_24q4"
HGNC_PATH = DATA / "reference" / "hgnc_complete_set.txt"
OUT_DIR = ROOT / "results" / "verifications"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_cytoband(loc_str: str):
    """Parse HGNC location string (e.g. '12q14.1', '6p21.32', '12q13-q14', 'Xp22.33', 'Yq11.221')
    into (chr, arm, major_band, sub_band). Returns (None, None, None, None) if unparseable."""
    if not isinstance(loc_str, str) or not loc_str.strip():
        return None, None, None, None
    s = loc_str.strip().split(" ")[0]
    m = re.match(r"^(\d+|X|Y)([pq])(\d+)(?:\.(\d+))?", s)
    if not m:
        # Handle e.g. '12cen' or 'mitochondria' or '22q'
        m2 = re.match(r"^(\d+|X|Y)([pq])", s)
        if m2:
            c, arm = m2.group(1), m2.group(2)
            return f"chr{c}", f"{c}{arm}", None, None
        return None, None, None, None
    c, arm, band, sub = m.group(1), m.group(2), m.group(3), m.group(4)
    # Major band is first 2 digits when >=2 digits (e.g., 12q14.1 -> 12q14, 1p36.33 -> 1p36)
    major = f"{c}{arm}{band}"
    subb = f"{c}{arm}{band}.{sub}" if sub else major
    return f"chr{c}", f"{c}{arm}", major, subb


def load_hgnc_map():
    hgnc = pd.read_table(HGNC_PATH, low_memory=False)
    hgnc = hgnc[hgnc["status"] == "Approved"].copy()
    parsed = hgnc["location"].apply(parse_cytoband)
    hgnc["chr"] = [p[0] for p in parsed]
    hgnc["arm"] = [p[1] for p in parsed]
    hgnc["band"] = [p[2] for p in parsed]
    hgnc["subband"] = [p[3] for p in parsed]

    # Primary symbol lookup + prev_symbol + alias_symbol fallbacks
    sym_map = {}
    for _, r in hgnc.iterrows():
        if pd.notna(r["chr"]):
            rec = (r["symbol"], r["chr"], r["arm"], r["band"], r["subband"], r["locus_group"])
            sym_map[str(r["symbol"])] = rec

    prev_map = {}
    alias_map = {}
    for _, r in hgnc.iterrows():
        if pd.isna(r["chr"]):
            continue
        rec = (r["symbol"], r["chr"], r["arm"], r["band"], r["subband"], r["locus_group"])
        if isinstance(r["prev_symbol"], str):
            for p in r["prev_symbol"].split("|"):
                p = p.strip()
                if p and p not in sym_map and p not in prev_map:
                    prev_map[p] = rec
        if isinstance(r["alias_symbol"], str):
            for a in r["alias_symbol"].split("|"):
                a = a.strip()
                if a and a not in sym_map and a not in prev_map and a not in alias_map:
                    alias_map[a] = rec

    # Protein-coding background universe (standard conservative background for RNA-seq)
    pc = hgnc[(hgnc["locus_group"] == "protein-coding gene") & hgnc["band"].notna()].copy()
    all_mapped = hgnc[hgnc["band"].notna()].copy()
    return sym_map, prev_map, alias_map, pc, all_mapped


def resolve_gene(g: str, sym_map, prev_map, alias_map):
    for cand in [g, g.replace(".", "-")]:
        if cand in sym_map:
            return sym_map[cand], "approved"
    for cand in [g, g.replace(".", "-")]:
        if cand in prev_map:
            return prev_map[cand], "prev_symbol"
    for cand in [g, g.replace(".", "-")]:
        if cand in alias_map:
            return alias_map[cand], "alias_symbol"
    return None, "unmapped"


def load_ecotyper_69_genes():
    ecotypes = pd.read_table(ECO_DIR / "ecotypes.txt")
    eco_map = ecotypes.set_index("ID")["Ecotype"].to_dict()
    rows = []
    for f in sorted(ECO_DIR.glob("*__gene_info.txt")):
        ct = f.name.split("__")[0]
        df = pd.read_table(f)
        for _, r in df.iterrows():
            st = str(r["State"])
            sid = f"{ct}_{st}"
            rows.append(
                dict(
                    CellType=ct,
                    State=st,
                    ID=sid,
                    Ecotype=eco_map.get(sid, "Unassigned_CE"),
                    Gene=str(r["Gene"]),
                    MaxFC=float(r["MaxFC"]) if "MaxFC" in df.columns else np.nan,
                )
            )
    return pd.DataFrame(rows)


def classify_locus_biology(band: str, genes: list):
    """Transparent annotation distinguishing classic gene families from pan-cancer SCNA amplicons."""
    gstr = " ".join(genes)
    if (
        band
        and band.startswith("6p21")
        and any(
            g.startswith("HLA-")
            or g in {"C2", "C4A", "C4B", "TAP1", "TAP2", "PSMB8", "PSMB9", "LTA", "LTB", "TNF"}
            for g in genes
        )
    ):
        return "Biological_cluster_MHC_6p21"
    if band in {"14q32", "2p11", "22q11"} and any(
        g.startswith(("IGH", "IGK", "IGL")) for g in genes
    ):
        return "Biological_cluster_IG_locus"
    if band == "1q21" and any(
        g.startswith(("S100", "SPRR", "LCE", "LOR", "IVL", "FLG")) for g in genes
    ):
        return "Biological_cluster_EDC_S100_1q21"
    if band == "4q13" and any(g.startswith("CXCL") for g in genes):
        return "Biological_cluster_CXCL_4q13"
    if band == "17q12" and any(g.startswith("CCL") for g in genes):
        return "Biological_cluster_CCL_17q12"
    if band == "12p13" and any(g.startswith(("KLR", "CLEC")) for g in genes):
        return "Biological_cluster_NK_KLR_12p13"
    if (
        band == "19q13"
        and sum(g.startswith(("KLK", "LILR", "KIR", "SIGLEC", "PSG", "CEACAM")) for g in genes) >= 2
    ):
        return "Biological_cluster_19q13_family"
    if band and band.startswith(("Xp", "Xq")):
        return "Sex_chromosome_X"
    if band and band.startswith(("Yp", "Yq")):
        return "Sex_chromosome_Y"
    if band in {"12q13", "12q14", "12q15"}:
        return "SCNA_amplicon_12q13_15_CDK4_MDM2"
    if band == "11q13":
        return "SCNA_amplicon_11q13_CCND1_PAK1"
    if band == "3q26":
        return "SCNA_amplicon_3q26_PIK3CA_DCUN1D1"
    if band == "13q34":
        return "SCNA_amplicon_13q34_CUL4A_TFDP1"
    if band in {"17q23", "17q21", "17q25"}:
        return "SCNA_amplicon_17q"
    if band in {"8q24", "8q21", "8q22"}:
        return "SCNA_amplicon_8q_MYC"
    if band in {"20q11", "20q12", "20q13"}:
        return "SCNA_amplicon_20q"
    if band in {"7p11", "7p12"}:
        return "SCNA_amplicon_7p11_EGFR"
    if band in {"19q12"}:
        return "SCNA_amplicon_19q12_CCNE1"
    return "Other_cytoband_cluster"


def main():
    t0 = time.time()
    sym_map, prev_map, alias_map, pc_bg, all_bg = load_hgnc_map()
    eco_genes = load_ecotyper_69_genes()

    # Map all EcoTyper genes to HGNC cytobands
    mapped_recs = []
    for _, r in eco_genes.iterrows():
        rec, src = resolve_gene(r["Gene"], sym_map, prev_map, alias_map)
        if rec is not None:
            hgnc_sym, chrom, arm, band, subband, lgrp = rec
        else:
            hgnc_sym, chrom, arm, band, subband, lgrp = None, None, None, None, None, None
        mapped_recs.append(
            dict(
                **r.to_dict(),
                HGNC_symbol=hgnc_sym,
                match_source=src,
                chr=chrom,
                arm=arm,
                band=band,
                subband=subband,
                locus_group=lgrp,
            )
        )
    df_g = pd.DataFrame(mapped_recs)
    df_g.to_csv(OUT_DIR / "v2_ecotyper_69states_gene_cytobands.tsv", sep="\t", index=False)

    n_tot = len(df_g)
    n_mapped = df_g["band"].notna().sum()
    print(
        f"Mapped {n_mapped}/{n_tot} ({100 * n_mapped / n_tot:.1f}%) EcoTyper gene-state entries to HGNC cytobands."
    )

    # Background counts (strict protein-coding universe and all-HGNC universe for sensitivity)
    bg_band_pc = pc_bg["band"].value_counts().to_dict()
    N_pc = len(pc_bg)
    bg_arm_pc = pc_bg["arm"].value_counts().to_dict()
    bg_chr_pc = pc_bg["chr"].value_counts().to_dict()

    # Exact Fisher enrichment per (State x Cytoband) across all 69 states

    enrich_rows = []
    state_groups = list(df_g.groupby(["ID", "CellType", "State", "Ecotype"], sort=True))
    all_bands_pc = sorted(bg_band_pc.keys())

    for (sid, ct, st, ce), grp in state_groups:
        mapped_sub = grp[grp["band"].notna()]
        n_st = len(mapped_sub)
        if n_st < 3:
            continue
        band_counts = mapped_sub["band"].value_counts()
        for b, k in band_counts.items():
            if k < 2:
                continue
            M = bg_band_pc.get(b, 0)
            if M == 0:
                continue
            # 2x2 table: [[k, n_st - k], [M - k, N_pc - M - (n_st - k)]]
            # Ensure non-negative cells if state includes non-protein-coding genes
            M_eff = max(M, int(k))
            N_eff = max(N_pc, M_eff + n_st)
            a = int(k)
            b_cell = int(n_st - k)
            c_cell = int(M_eff - k)
            d_cell = int(N_eff - M_eff - b_cell)
            odds, pval = fisher_exact([[a, b_cell], [c_cell, d_cell]], alternative="greater")
            genes_in_band = sorted(mapped_sub.loc[mapped_sub["band"] == b, "Gene"].unique())
            enrich_rows.append(
                dict(
                    ID=sid,
                    CellType=ct,
                    State=st,
                    Ecotype=ce,
                    n_state_genes_mapped=n_st,
                    band=b,
                    k_in_band=a,
                    pct_of_state=round(100.0 * a / n_st, 1),
                    bg_band_genes=M,
                    fold_enrichment=round((a / n_st) / (M_eff / N_eff), 2),
                    odds_ratio=round(float(odds), 2),
                    p_value=float(pval),
                    locus_class=classify_locus_biology(b, genes_in_band),
                    genes=", ".join(genes_in_band),
                )
            )

    df_enr = pd.DataFrame(enrich_rows)
    # Conservative BH FDR across all 69 states x all human protein-coding cytobands tested (even those with k<2)
    # We compute both: (a) BH over tested pairs (k>=2) and (b) strict Bonferroni / BH over 69 * len(all_bands_pc)
    _, df_enr["fdr_tested"], _, _ = multipletests(df_enr["p_value"].to_numpy(), method="fdr_bh")
    n_total_hypotheses = len(state_groups) * len(all_bands_pc)
    df_enr["bonferroni_all69xAllBands"] = np.minimum(1.0, df_enr["p_value"] * n_total_hypotheses)
    df_enr = df_enr.sort_values("p_value")
    df_enr.to_csv(OUT_DIR / "v2_cytoband_enrichment_all69states.tsv", sep="\t", index=False)

    # Ecotype-level pooled cytoband enrichment (unique genes per CE1-CE10)
    #    And multi-cell-type recurrent cytoband test

    ce_enr_rows = []
    for ce in [f"CE{i}" for i in range(1, 11)]:
        sub_ce = df_g[(df_g["Ecotype"] == ce) & df_g["band"].notna()]
        # Unique genes across this ecotype
        uniq_ce = sub_ce.drop_duplicates("HGNC_symbol")
        n_u = len(uniq_ce)
        b_cnts = uniq_ce["band"].value_counts()
        for b, k in b_cnts.items():
            if k < 3:
                continue
            M = bg_band_pc.get(b, 0)
            if M == 0:
                continue
            M_eff = max(M, int(k))
            N_eff = max(N_pc, M_eff + n_u)
            odds, pval = fisher_exact(
                [[int(k), int(n_u - k)], [int(M_eff - k), int(N_eff - M_eff - (n_u - k))]],
                alternative="greater",
            )
            # How many different cell types in this CE contain genes from this cytoband?
            ct_sub = sub_ce[sub_ce["band"] == b]
            n_cts = ct_sub["CellType"].nunique()
            cts_list = sorted(ct_sub["ID"].unique())
            g_list = sorted(ct_sub["Gene"].unique())
            ce_enr_rows.append(
                dict(
                    Ecotype=ce,
                    n_unique_genes_in_CE=n_u,
                    band=b,
                    k_unique_genes=int(k),
                    pct_of_CE_genes=round(100.0 * k / n_u, 1),
                    n_states_hitting_band=len(cts_list),
                    n_celltypes_hitting_band=n_cts,
                    bg_band_genes=M,
                    fold_enrichment=round((k / n_u) / (M_eff / N_eff), 2),
                    p_value=float(pval),
                    locus_class=classify_locus_biology(b, g_list),
                    states_hitting=", ".join(cts_list),
                    genes=", ".join(g_list),
                )
            )
    df_ce_enr = pd.DataFrame(ce_enr_rows)
    _, df_ce_enr["fdr_bh"], _, _ = multipletests(df_ce_enr["p_value"].to_numpy(), method="fdr_bh")
    df_ce_enr = df_ce_enr.sort_values("p_value")
    df_ce_enr.to_csv(OUT_DIR / "v2_cytoband_enrichment_by_ecotype.tsv", sep="\t", index=False)

    # Special deep-dive on CE7: all 4 states (or all CE7 states) gene-by-gene cytoband breakdown
    #    And composite amplicon test (12q13-15, 11q13, 3q26, 13q34) + DepMap 24Q4 cis-vs-trans correlation

    ce7_df = df_g[df_g["Ecotype"] == "CE7"].copy()
    print("\nCE7 genes by cytoband")
    for sid, grp in ce7_df.groupby("ID"):
        top_bands = grp["band"].value_counts().head(6).to_dict()
        print(
            f"  {sid:32s} (n={len(grp):2d} genes, mapped={grp['band'].notna().sum():2d}): top bands={top_bands}"
        )
        for _, gr in grp.sort_values(["chr", "subband"]).iterrows():
            print(
                f"      {gr['Gene']:12s} -> {str(gr['subband']):10s} (band={str(gr['band']):6s}, match={gr['match_source']})"
            )

    # Test 12q13-q15 combined amplicon locus (classic CDK4/MDM2 amplicon) in CE7
    ce7_uniq = ce7_df[ce7_df["band"].notna()].drop_duplicates("HGNC_symbol")
    amplicon_defs = {
        "12q13-q15 (CDK4/MDM2 locus)": {"12q13", "12q14", "12q15"},
        "12q13-q14 (CDK4 core)": {"12q13", "12q14"},
        "11q13 (CCND1/PAK1/RSF1 locus)": {"11q13"},
        "3q26 (PIK3CA/DCUN1D1/MCCC1 locus)": {"3q26"},
        "13q34 (CUL4A/TFDP1 locus)": {"13q34"},
        "Composite 4 pan-cancer amplicons (12q13-15 + 11q13 + 3q26 + 13q34)": {
            "12q13",
            "12q14",
            "12q15",
            "11q13",
            "3q26",
            "13q34",
        },
    }
    amp_rows = []
    for amp_name, bset in amplicon_defs.items():
        M = int(pc_bg["band"].isin(bset).sum())
        # Pooled CE7
        k_ce7 = int(ce7_uniq["band"].isin(bset).sum())
        n_ce7 = len(ce7_uniq)
        _, p_ce7 = fisher_exact(
            [[k_ce7, n_ce7 - k_ce7], [M - k_ce7, N_pc - M - (n_ce7 - k_ce7)]], alternative="greater"
        )
        fe_ce7 = (k_ce7 / n_ce7) / (M / N_pc)
        amp_rows.append(
            dict(
                Target="CE7_pooled_unique",
                Amplicon=amp_name,
                k_genes=k_ce7,
                n_total=n_ce7,
                pct=round(100.0 * k_ce7 / n_ce7, 1),
                bg_genes=M,
                fold_enrichment=round(fe_ce7, 2),
                p_value=p_ce7,
                genes=", ".join(sorted(ce7_uniq.loc[ce7_uniq["band"].isin(bset), "Gene"])),
            )
        )
        # Per-state inside CE7
        for sid, grp in ce7_df[ce7_df["band"].notna()].groupby("ID"):
            k_s = int(grp["band"].isin(bset).sum())
            n_s = len(grp)
            if k_s == 0:
                continue
            _, p_s = fisher_exact(
                [[k_s, n_s - k_s], [M - k_s, N_pc - M - (n_s - k_s)]], alternative="greater"
            )
            amp_rows.append(
                dict(
                    Target=sid,
                    Amplicon=amp_name,
                    k_genes=k_s,
                    n_total=n_s,
                    pct=round(100.0 * k_s / n_s, 1),
                    bg_genes=M,
                    fold_enrichment=round((k_s / n_s) / (M / N_pc), 2),
                    p_value=p_s,
                    genes=", ".join(sorted(grp.loc[grp["band"].isin(bset), "Gene"])),
                )
            )
    df_amp = pd.DataFrame(amp_rows)
    df_amp.to_csv(OUT_DIR / "v2_ce7_amplicon_tests.tsv", sep="\t", index=False)

    # Check chrX / chrY sex-chromosome enrichment across all 69 states

    sex_rows = []
    for (sid, ct, st, ce), grp in state_groups:
        mapped_sub = grp[grp["chr"].notna()]
        n_st = len(mapped_sub)
        for schr in ["chrY", "chrX"]:
            k = int((mapped_sub["chr"] == schr).sum())
            if k >= 2:
                M = bg_chr_pc.get(schr, 0)
                M_eff = max(M, k)
                N_eff = max(N_pc, M_eff + n_st)
                _, p = fisher_exact(
                    [[k, n_st - k], [M_eff - k, N_eff - M_eff - (n_st - k)]], alternative="greater"
                )
                if p < 0.05:
                    sex_rows.append(
                        dict(
                            ID=sid,
                            Ecotype=ce,
                            chr=schr,
                            k=k,
                            n_mapped=n_st,
                            pct=round(100.0 * k / n_st, 1),
                            bg=M,
                            fold_enrichment=round((k / n_st) / (M_eff / N_eff), 2),
                            p_value=p,
                            genes=", ".join(
                                sorted(mapped_sub.loc[mapped_sub["chr"] == schr, "Gene"])
                            ),
                        )
                    )
    df_sex = pd.DataFrame(sex_rows).sort_values("p_value") if sex_rows else pd.DataFrame()
    df_sex.to_csv(OUT_DIR / "v2_sex_chromosome_enrichment_all69states.tsv", sep="\t", index=False)

    # DepMap 24Q4 cis-cytoband vs trans-chromosome co-expression inside CE7
    #    & correlation of CE7 states with canonical oncogene amplicon drivers

    models = pd.read_csv(DEPMAP_DIR / "Model.csv", index_col="ModelID")
    expr = pd.read_csv(DEPMAP_DIR / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", index_col=0)
    info = models.loc[
        expr.index, ["CellLineName", "ModelType", "OncotreeLineage", "OncotreePrimaryDisease"]
    ].copy()
    excl = (
        info.ModelType.ne("Cell Line")
        | info.OncotreeLineage.isin(["Lymphoid", "Myeloid", "B lymphoblast", "Fibroblast"])
        | info.OncotreePrimaryDisease.eq("Non-Cancerous")
        | info.OncotreeLineage.isna()
        | info.OncotreePrimaryDisease.isna()
    )
    info = info[~excl]
    expr = expr.loc[info.index].T
    expr.index = expr.index.str.extract(r"^(.*) \(\d+\)$", expand=False)
    expr = expr.groupby(level=0, sort=False).mean()

    ce7_gene_band = ce7_uniq.set_index("Gene")["band"].to_dict()
    ce7_avail = [g for g in ce7_gene_band if g in expr.index]
    cis_rhos, trans_rhos = [], []
    cis_pairs = []
    for i in range(len(ce7_avail)):
        for j in range(i + 1, len(ce7_avail)):
            g1, g2 = ce7_avail[i], ce7_avail[j]
            r = spearmanr(expr.loc[g1], expr.loc[g2]).statistic
            b1, b2 = ce7_gene_band[g1], ce7_gene_band[g2]
            # Same cytoband or adjacent 12q13-14 amplicon
            same_amp = (b1 == b2) or ({b1, b2} <= {"12q13", "12q14", "12q15"})
            if same_amp:
                cis_rhos.append(r)
                cis_pairs.append((g1, g2, b1, b2, round(r, 3)))
            else:
                trans_rhos.append(r)

    # Check canonical amplicon drivers vs CE7 states
    drivers = [
        "CDK4",
        "MDM2",
        "HMGA2",
        "CCND1",
        "PAK1",
        "RSF1",
        "PIK3CA",
        "DCUN1D1",
        "CUL4A",
        "TFDP1",
        "MYC",
    ]
    drv_rows = []
    for sid, grp in ce7_df.groupby("ID"):
        hits = [g for g in grp["Gene"] if g in expr.index]
        sc = expr.loc[hits].mean(axis=0)
        rec = dict(State=sid, n_genes=len(hits))
        for d in drivers:
            if d in expr.index:
                rec[f"rho_{d}"] = round(float(spearmanr(sc, expr.loc[d]).statistic), 3)
        drv_rows.append(rec)
    df_drv = pd.DataFrame(drv_rows)
    df_drv.to_csv(OUT_DIR / "v2_ce7_depmap_amplicon_drivers.tsv", sep="\t", index=False)

    # Print comprehensive summary
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_rows", 100)

    print("\nCytobands enriched among the 69 states")
    sig_enr = df_enr[df_enr["fdr_tested"] < 0.05]
    print(
        f"Total state-cytoband pairs with FDR < 0.05: {len(sig_enr)} (Bonferroni across 69 x {len(all_bands_pc)} bands < 0.05: {(df_enr['bonferroni_all69xAllBands'] < 0.05).sum()})"
    )
    print(
        sig_enr[
            [
                "ID",
                "Ecotype",
                "band",
                "k_in_band",
                "n_state_genes_mapped",
                "pct_of_state",
                "fold_enrichment",
                "p_value",
                "fdr_tested",
                "locus_class",
                "genes",
            ]
        ]
        .head(35)
        .to_string(index=False)
    )

    print("\nCytoband tests after pooling each ecotype")
    print(
        df_ce_enr[df_ce_enr["fdr_bh"] < 0.05][
            [
                "Ecotype",
                "band",
                "k_unique_genes",
                "n_unique_genes_in_CE",
                "pct_of_CE_genes",
                "n_celltypes_hitting_band",
                "fold_enrichment",
                "p_value",
                "fdr_bh",
                "locus_class",
                "genes",
            ]
        ]
        .head(25)
        .to_string(index=False)
    )

    print("\nCE7 focal regions")
    print(df_amp.to_string(index=False))

    print("\nSex-chromosome enrichment at nominal P < 0.05")
    if len(df_sex) > 0:
        print(df_sex.to_string(index=False))
    else:
        print("None.")

    print(f"\nCE7 CIS-AMPLICON vs TRANS-CHROMOSOME CO-EXPRESSION IN 1,329 PURE CANCER CELL LINES")
    print(
        f"  Cis (same amplicon/band, n={len(cis_rhos)} pairs):   median rho = {np.median(cis_rhos):.3f} (IQR [{np.quantile(cis_rhos, 0.25):.3f}, {np.quantile(cis_rhos, 0.75):.3f}])"
    )
    print(
        f"  Trans (diff chromosome,  n={len(trans_rhos)} pairs): median rho = {np.median(trans_rhos):.3f} (IQR [{np.quantile(trans_rhos, 0.25):.3f}, {np.quantile(trans_rhos, 0.75):.3f}])"
    )
    print("  Top cis gene pairs in CE7:", sorted(cis_pairs, key=lambda x: -x[4])[:12])
    print("\nCE7 correlations with amplicons")
    print(df_drv.to_string(index=False))
    print(f"\nTotal runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
