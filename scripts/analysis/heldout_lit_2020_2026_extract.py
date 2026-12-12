"""Extract the 140 literature entries used in S12a and S12i.

Keep a source record for each panel and a row for each gene. HGNC aliases
are resolved only after checking the current approved symbols."""

import re
import zipfile
from pathlib import Path
import pandas as pd

import sys as _sys

_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT, literature_dir

BASE = literature_dir(ROOT)
HGNC_PATH = ROOT / "data" / "reference" / "hgnc_complete_set.txt"
OUT_DATA = ROOT / "temp" / "v6_sandbox" / "data"
OUT_DATA.mkdir(parents=True, exist_ok=True)


def load_hgnc_alias_map():
    hgnc = pd.read_table(
        HGNC_PATH, usecols=["symbol", "alias_symbol", "prev_symbol", "status"], low_memory=False
    )
    hgnc = hgnc[hgnc["status"] == "Approved"]
    approved = set(hgnc["symbol"].astype(str))
    alias2sym = {}
    for _, r in hgnc.iterrows():
        sym = str(r["symbol"])
        for col in ["prev_symbol", "alias_symbol"]:
            if pd.notna(r[col]):
                for a in str(r[col]).split("|"):
                    a = a.strip()
                    if a and a not in approved and a not in alias2sym:
                        alias2sym[a] = sym
    return approved, alias2sym


def clean_genes(raw_list, approved, alias2sym):
    out, mapped_notes = [], []
    for g in raw_list:
        gs = str(g).strip().strip('"').strip("'")
        if not gs or gs.lower() in ("nan", "none", "\\"):
            continue
        if gs in approved:
            out.append(gs)
        elif gs.upper() in approved:
            out.append(gs.upper())
        elif gs in alias2sym:
            tgt = alias2sym[gs]
            out.append(tgt)
            mapped_notes.append(f"{gs}->{tgt}")
        elif gs.upper() in alias2sym:
            tgt = alias2sym[gs.upper()]
            out.append(tgt)
            mapped_notes.append(f"{gs}->{tgt}")
        else:
            out.append(gs)
    out = list(dict.fromkeys(out))
    return out, ";".join(mapped_notes)


def main():
    approved, alias2sym = load_hgnc_alias_map()
    prov_rows = []
    gene_rows = []

    def add_sig(
        sig_id,
        paper_id,
        paper_label,
        year,
        doi,
        projection_status,
        pdf_pages,
        source_table,
        sheet_name,
        named_parent,
        strict_cell_type,
        raw_genes,
        notes="",
    ):
        genes, alias_log = clean_genes(raw_genes, approved, alias2sym)
        if len(genes) < 2:
            return
        prov_rows.append(
            dict(
                sig_id=sig_id,
                paper_id=paper_id,
                paper_label=paper_label,
                year=year,
                doi=doi,
                projection_status=projection_status,
                pdf_projection_pages=pdf_pages,
                source_table=source_table,
                sheet_name=sheet_name,
                named_parent=named_parent,
                strict_cell_type=bool(strict_cell_type),
                n_genes_raw=len(genes),
                alias_mappings=alias_log,
                notes=notes,
            )
        )
        for g in genes:
            gene_rows.append(
                dict(
                    sig_id=sig_id,
                    paper_id=paper_id,
                    named_parent=named_parent,
                    strict_cell_type=bool(strict_cell_type),
                    projection_status=projection_status,
                    gene=g,
                )
            )

    # P0-02 Xue et al., Nature 2022 (TIMELASER + 11 liver cancer neutrophil clusters)

    p_xue = BASE / "P0-02_Xue_Nature2022/supp_tables/41586_2022_5400_MOESM5_ESM.xlsx"
    df3e = pd.read_excel(p_xue, sheet_name="3e_signature of clusters", skiprows=3)
    df3e.columns = ["cluster", "gene", "pval", "avg_logFC", "pct1", "pct2", "padj"]
    for cl in sorted(c for c in df3e["cluster"].dropna().unique() if str(c).startswith("Neu_")):
        gs = df3e[df3e["cluster"] == cl]["gene"].dropna().tolist()
        add_sig(
            f"XueNat2022::{cl}",
            "P0-02",
            "Xue_Nature2022",
            2022,
            "10.1038/s41586-022-05400-x",
            "Bulk_Projected",
            "paper.pdf p.3,9-10 (TIMELASER bulk RNA-seq & TCGA-LIHC/CHOL)",
            "41586_2022_5400_MOESM5_ESM.xlsx",
            "3e_signature of clusters",
            "Neutrophil",
            True,
            gs,
            "Top-50 cluster DEGs in Table 3e (focal Neu_08_CD74, Neu_10_SPP1, Neu_11_CCL4)",
        )
    df3g = pd.read_excel(p_xue, sheet_name="3g_TIMELASER signatures", skiprows=2)
    df3g.columns = ["subtype", "gene", "cell_cluster"]
    for sub_t, grp in df3g.groupby("subtype"):
        add_sig(
            f"XueNat2022::{sub_t}",
            "P0-02",
            "Xue_Nature2022",
            2022,
            "10.1038/s41586-022-05400-x",
            "Bulk_Projected",
            "paper.pdf p.10 (Classification of TIMELASER subtypes for bulk RNA-seq, n=453)",
            "41586_2022_5400_MOESM5_ESM.xlsx",
            "3g_TIMELASER signatures",
            "EXEMPT_ECOSYSTEM",
            False,
            grp["gene"].dropna().tolist(),
            "Multi-compartment TIMELASER ecosystem subtype",
        )

    # P0-03 Ma et al., Science 2024 (15 pan-cancer B cell subsets; top 40 DEGs per supp_methods p.11)

    zp_ma = BASE / "P0-03_Ma_Science2024/supp_tables/science.adj4857_tables_s1_to_s4.zip"
    with zipfile.ZipFile(zp_ma) as zf:
        with zf.open("science.adj4857_table_s2.xlsx") as fh:
            df_ma = pd.read_excel(fh, sheet_name="1. B cell marker gene", skiprows=1)
    df_ma["avg_log2FC"] = pd.to_numeric(df_ma["avg_log2FC"], errors="coerce")
    df_ma["p_val_adj"] = pd.to_numeric(df_ma["p_val_adj"], errors="coerce")
    for cl, grp in df_ma.groupby("cluster_name"):
        g_sig = grp[(grp["p_val_adj"] < 0.05) & (grp["avg_log2FC"] > 0)].sort_values(
            "avg_log2FC", ascending=False
        )
        top40 = g_sig["geneSymbol"].dropna().head(40).tolist()
        add_sig(
            f"MaSci2024::{cl}",
            "P0-03",
            "Ma_Science2024",
            2024,
            "10.1126/science.adj4857",
            "Bulk_Spatial_Projected",
            "supp_methods.pdf p.6 (TCGA ssGSEA), p.9 (Visium ST), p.11 (ICB top-40 DEGs)",
            "science.adj4857_table_s2.xlsx",
            "1. B cell marker gene",
            "B",
            True,
            top40,
            "Top-40 significant DEGs by avg_log2FC matching supp_methods p.11",
        )

    # P0-12 Ng et al., Science 2024 (T1, T2, T3 human neutrophil signatures; Table S3 -> TCGA Table S7)

    zp_ng = BASE / "P0-12_Ng_Science2024/supp_tables/science.adf6493_tables_s1_to_s7.zip"
    with zipfile.ZipFile(zp_ng) as zf:
        with zf.open("science.adf6493_table_s3.xlsx") as fh:
            df_ng = pd.read_excel(fh, sheet_name="Gene signatures_human")
    for cl in ["T1", "T2", "T3"]:
        gs = df_ng[df_ng["TumourNeutrophilCluster"] == cl]["GeneID"].dropna().tolist()
        add_sig(
            f"NgSci2024::Neutrophil_{cl}",
            "P0-12",
            "Ng_Science2024",
            2024,
            "10.1126/science.adf6493",
            "Bulk_Spatial_Projected",
            "paper.pdf p.6-8 (Visium), p.12-13 & Table S7 (31-cancer TCGA survival)",
            "science.adf6493_table_s3.xlsx",
            "Gene signatures_human",
            "Neutrophil",
            True,
            gs,
            "Curated human T1/T2/T3 signatures scored across 31 TCGA cancers",
        )

    # P2-13 Chu et al., Nat Med 2023 (Table S12 explicit bulk deconvolution T-cell signatures incl. TSTR)

    p_chu = BASE / "P2-13_Chu_NatMed2023/supp_tables/41591_2023_2371_MOESM3_ESM.xlsx"
    df_chu12 = pd.read_excel(p_chu, sheet_name="Table S12", skiprows=1)
    for col in df_chu12.columns:
        gs = df_chu12[col].dropna().tolist()
        add_sig(
            f"ChuNatMed2023::{str(col).strip()}",
            "P2-13",
            "Chu_NatMed2023",
            2023,
            "10.1038/s41591-023-02371-y",
            "Bulk_Spatial_Projected",
            "paper.pdf p.5 (TCGA bulk Table S12), p.7-9 (ICB bulk & Visium)",
            "41591_2023_2371_MOESM3_ESM.xlsx",
            "Table S12",
            "T_NK",
            True,
            gs,
            "Verbatim bulk-deconvolution signature (includes CD4/CD8_c4_Tstr)",
        )

    # P1-07 Nalio Ramos et al., Cell 2022 (Gene-signatures used on TCGA BRCA/METABRIC/CPTAC)

    p_nr = BASE / "P1-07_NalioRamos_Cell2022/supp_tables/1-s2.0-S009286742200201X-mmc4.xlsx"
    df_nr = pd.read_excel(p_nr, sheet_name="Gene-signatures")
    nr_parent_map = {
        "Total macrophages": ("myeloid", True),
        "Folr2 macrophages": ("myeloid", True),
        "Trem2 macrophages": ("myeloid", True),
        "Tregs": ("T_NK", True),
        "Exhausted T cell": ("T_NK", True),
        "CD8+ TRMem": ("T_NK", True),
        "DC1": ("myeloid", True),
        "DC2": ("myeloid", True),
        "pDCs": ("myeloid", True),
        "Checkpoints": ("T_NK", True),
        "NK cells": ("T_NK", True),
        "TLS": ("EXEMPT_TLS", False),
        "Cytotoxicity": ("T_NK", True),
        "Mast cells": ("myeloid", True),
        "Neutrophil": ("Neutrophil", True),
        "B cells": ("B", True),
        "CD8 T cells": ("T_NK", True),
        "T cells": ("T_NK", True),
        "Endothelial cells": ("stroma", True),
        "Fibroblasts": ("stroma", True),
    }
    for raw_line in df_nr.iloc[:, 0].dropna().astype(str):
        m = re.match(r"^([^<=]+?)\s*(?:<-|=)\s*c\((.*)\)\s*$", raw_line.strip())
        if not m:
            continue
        nm = m.group(1).strip()
        gs = re.findall(r'"([^"]+)"', m.group(2))
        if nm in nr_parent_map:
            par, is_st = nr_parent_map[nm]
            add_sig(
                f"NalioRamosCell2022::{nm.replace(' ', '_')}",
                "P1-07",
                "NalioRamos_Cell2022",
                2022,
                "10.1016/j.cell.2022.02.021",
                "Bulk_Projected",
                "paper.pdf p.6,8,10,14,18 (TCGA BRCA, METABRIC, CPTAC, Finak, Wang bulk cohorts)",
                "1-s2.0-S009286742200201X-mmc4.xlsx",
                "Gene-signatures",
                par,
                is_st,
                gs,
                "Verbatim bulk survival/correlation signatures (FOLR2+ vs TREM2+ TAM control)",
            )

    # P1-08 Zhang et al., Cell 2020 (CRC myeloid clusters incl. C1QC+ vs SPP1+ TAMs; TCGA bulk GSVA)

    p_zh2 = BASE / "P1-08_Zhang_Cell2020/supp_tables/1-s2.0-S009286742030341X-mmc2.xlsx"
    df_zh10x = pd.read_excel(p_zh2, sheet_name="10x Genomics", skiprows=2)
    df_zh10x = df_zh10x.iloc[1:].copy()  # drop subheader row
    df_zh10x["AUC"] = pd.to_numeric(df_zh10x.iloc[:, 2], errors="coerce")
    for cl, grp in df_zh10x.groupby(df_zh10x.columns[1]):
        cl_s = str(cl).strip()
        if not cl_s.startswith("hM"):
            continue
        # Top-13 AUC genes matching paper.pdf p.46 Panel A ("Top 13 genes" TCGA bulk projection)
        top13 = grp.sort_values("AUC", ascending=False).iloc[:, 0].dropna().head(13).tolist()
        add_sig(
            f"ZhangCell2020::{cl_s}_top13",
            "P1-08",
            "Zhang_Cell2020",
            2020,
            "10.1016/j.cell.2020.03.048",
            "Bulk_Projected",
            "paper.pdf p.8,10,41,46 (TCGA COAD/READ bulk survival & correlative network, top 13 genes)",
            "1-s2.0-S009286742030341X-mmc2.xlsx",
            "10x Genomics",
            "myeloid",
            True,
            top13,
            "Top-13 AUC cluster markers (matching paper.pdf p.46 Panel A)",
        )
    # Also exact pairwise Table S3B top-30 for C1QC+ vs SPP1+ TAMs
    p_zh3 = BASE / "P1-08_Zhang_Cell2020/supp_tables/1-s2.0-S009286742030341X-mmc3.xlsx"
    df_zh3b = pd.read_excel(p_zh3, sheet_name="Table S3B", skiprows=1)
    df_zh3b = df_zh3b.iloc[1:].copy()
    df_zh3b["lfc"] = pd.to_numeric(df_zh3b.iloc[:, 2], errors="coerce")
    df_zh3b["padj"] = pd.to_numeric(df_zh3b.iloc[:, 5], errors="coerce")
    for grp_name in ["hM12_TAM-C1QC", "hM13_TAM-SPP1"]:
        sub = df_zh3b[(df_zh3b.iloc[:, 1] == grp_name) & (df_zh3b["padj"] < 0.05)].copy()
        sub["abs_lfc"] = sub["lfc"].abs()
        top30 = sub.sort_values("abs_lfc", ascending=False).iloc[:, 0].dropna().head(30).tolist()
        add_sig(
            f"ZhangCell2020::S3B_{grp_name}_top30",
            "P1-08",
            "Zhang_Cell2020",
            2020,
            "10.1016/j.cell.2020.03.048",
            "Bulk_Projected",
            "paper.pdf p.8,10 (Figure 3A/S7I TCGA COAD/READ survival for C1QC+ vs SPP1+ TAM)",
            "1-s2.0-S009286742030341X-mmc3.xlsx",
            "Table S3B",
            "myeloid",
            True,
            top30,
            "Top-30 DEGs separating C1QC+ vs SPP1+ TAMs",
        )

    # P1-10 Mulder et al., Immunity 2021 (Pure_scRNA_Counterfactual — NO BULK PROJECTION IN PAPER!)

    p_mul5 = BASE / "P1-10_Mulder_Immunity2021/supp_tables/1-s2.0-S1074761321002934-mmc5.xlsx"
    df_mul5 = pd.read_excel(p_mul5, sheet_name="MNP signatures", skiprows=1)
    # Right block: columns 7..12 = Macro, cMo, CD16+ Mono, cDC1, DC2/DC3, mregDC
    for col in df_mul5.columns[7:]:
        gs = df_mul5[col].dropna().tolist()
        if len(gs) >= 3:
            add_sig(
                f"MulderImm2021::MNP_Univ_{str(col).strip().replace(' ', '_').replace('/', '_')}",
                "P1-10",
                "Mulder_Immunity2021",
                2021,
                "10.1016/j.immuni.2021.07.007",
                "Pure_scRNA_Counterfactual",
                "paper.pdf 39pp verified: ZERO bulk/TCGA/Visium projection (scRNA Azimuth atlas only)",
                "1-s2.0-S1074761321002934-mmc5.xlsx",
                "MNP signatures",
                "myeloid",
                True,
                gs,
                "Counterfactual bulk test of pure scRNA universal MNP signature (NOT author bulk claim)",
            )
    p_mul4 = BASE / "P1-10_Mulder_Immunity2021/supp_tables/1-s2.0-S1074761321002934-mmc4.xlsx"
    df_mul4 = pd.read_excel(p_mul4, sheet_name="MoMac Phenogr DEGs")
    # Verified cluster IDs from Mulder Immunity 2021 paper.pdf p.5 & p.7
    mul_clusters = {
        2: "c02_HES1_Mac",
        3: "c03_TREM2_Mac",
        4: "c04_ISG_Mo",
        6: "c06_IL4I1_Mac",
        15: "c15_IL1B_Mo",
        16: "c16_C1Qhi_Mac",
    }
    for cid, cname in mul_clusters.items():
        sub = df_mul4[(df_mul4["cluster"] == cid) & (df_mul4["p_val_adj"] < 0.05)].sort_values(
            "avg_logFC", ascending=False
        )
        top30 = sub["gene"].dropna().head(30).tolist()
        add_sig(
            f"MulderImm2021::MoMac_{cname}",
            "P1-10",
            "Mulder_Immunity2021",
            2021,
            "10.1016/j.immuni.2021.07.007",
            "Pure_scRNA_Counterfactual",
            "paper.pdf 39pp verified: ZERO bulk/TCGA/Visium projection (scRNA MoMac-VERSE only)",
            "1-s2.0-S1074761321002934-mmc4.xlsx",
            "MoMac Phenogr DEGs",
            "myeloid",
            True,
            top30,
            "Counterfactual bulk test of pure scRNA MoMac-VERSE cluster DEGs (NOT author bulk claim)",
        )

    # P1-11 Caronni et al., Nature 2023 (PDAC IL1B+ TAMs: BOTH MNP-filtered TCGA markers & unfiltered scRNA markers!)

    p_car = BASE / "P1-11_Caronni_Nature2023/supp_tables/41586_2023_6685_MOESM3_ESM.xlsx"
    df_car_hr = pd.read_excel(p_car, sheet_name="TAM Markers_MNP specific_HR")
    for cl, grp in df_car_hr.groupby("Cluster"):
        gs = grp["Marker Gene"].dropna().tolist()
        if len(gs) >= 3:
            add_sig(
                f"CaronniNat2023::MNPfilt_{str(cl).replace(' ', '_')}",
                "P1-11",
                "Caronni_Nature2023",
                2023,
                "10.1038/s41586-023-06685-2",
                "Bulk_Spatial_Projected",
                "paper.pdf p.2,16-19,31 (TCGA PAAD survival after MNP-specificity negative selection + CIBERSORTx)",
                "41586_2023_6685_MOESM3_ESM.xlsx",
                "TAM Markers_MNP specific_HR",
                "myeloid",
                True,
                gs,
                "Author-screened MNP-specific bulk TAM signature (built-in pan-TME filter control)",
            )
    df_car_sc = pd.read_excel(p_car, sheet_name="scRNAseq_TAMs_Markers")
    for cl, grp in df_car_sc.groupby("Cell_population"):
        sub = grp[grp["p_value_adjusted"] < 0.05].sort_values("average_log2FC", ascending=False)
        top30 = sub["Gene"].dropna().head(30).tolist()
        add_sig(
            f"CaronniNat2023::scRaw_{str(cl).replace(' ', '_')}",
            "P1-11",
            "Caronni_Nature2023",
            2023,
            "10.1038/s41586-023-06685-2",
            "Bulk_Spatial_Projected",
            "paper.pdf p.2,14-16 (Original TAM markers before MNP filtering)",
            "41586_2023_6685_MOESM3_ESM.xlsx",
            "scRNAseq_TAMs_Markers",
            "myeloid",
            True,
            top30,
            (
                "Unfiltered TAM markers, one of four matched programs"
                if str(cl).replace(" ", "_")
                in ["FOLR2+_TAMs", "HSP+_TAMs", "IL1B+_TAMs", "SPP1+_TAMs"]
                else "Unfiltered TAM markers without a filtered counterpart"
            ),
        )

    # P2-10 Bill et al., Science 2023 (CXCL9 vs SPP1 polarity + Table S6 + Table S2 compartment-screened)

    zp_bill = BASE / "P2-10_Bill_Science2023/supp_tables/science.ade2292_tables_s1_to_s6.zip"
    with zipfile.ZipFile(zp_bill) as zf:
        with zf.open("science.ade2292_table_s5.csv") as fh:
            d_b5 = pd.read_csv(fh)
        with zf.open("science.ade2292_table_s6.xlsx") as fh:
            d_b6_cx = pd.read_excel(fh, sheet_name="CXCL9-associated")
            d_b6_sp = pd.read_excel(fh, sheet_name="SPP1-associated")
        with zf.open("science.ade2292_table_s2.csv") as fh:
            d_b2 = pd.read_csv(fh)

    mac5 = d_b5[(d_b5["cg"] == "Macrophages") & (d_b5["FDR"] < 0.05)]
    add_sig(
        "BillSci2023::S5_Mac_CXCL9_pos_top30",
        "P2-10",
        "Bill_Science2023",
        2023,
        "10.1126/science.ade2292",
        "Bulk_Projected",
        "paper.pdf p.1-6 (TCGA/FHUT/LPZG n=886 bulk HNSCC polarity analysis)",
        "science.ade2292_table_s5.csv",
        "Macrophages (cor>0)",
        "myeloid",
        True,
        mac5[mac5["cor"] > 0].sort_values("cor", ascending=False)["gene"].head(30).tolist(),
        "Top-30 macrophage genes positively correlated with CS (CXCL9:SPP1) polarity",
    )
    add_sig(
        "BillSci2023::S5_Mac_SPP1_neg_top30",
        "P2-10",
        "Bill_Science2023",
        2023,
        "10.1126/science.ade2292",
        "Bulk_Projected",
        "paper.pdf p.1-6 (TCGA/FHUT/LPZG n=886 bulk HNSCC polarity analysis)",
        "science.ade2292_table_s5.csv",
        "Macrophages (cor<0)",
        "myeloid",
        True,
        mac5[mac5["cor"] < 0].sort_values("cor", ascending=True)["gene"].head(30).tolist(),
        "Top-30 macrophage genes negatively correlated with CS (SPP1-associated branch)",
    )
    # Table S6 Mac/Mono ligand+receptor genes
    cx_mac_lr = list(
        dict.fromkeys(
            d_b6_cx[d_b6_cx["celltype.L"].astype(str).str.contains("Mac")]["gene.L"]
            .dropna()
            .tolist()
            + d_b6_cx[d_b6_cx["celltype.R"].astype(str).str.contains("Mac")]["gene.R"]
            .dropna()
            .tolist()
        )
    )
    sp_mac_lr = list(
        dict.fromkeys(
            d_b6_sp[d_b6_sp["celltype.L"].astype(str).str.contains("Mac")]["gene.L"]
            .dropna()
            .tolist()
            + d_b6_sp[d_b6_sp["celltype.R"].astype(str).str.contains("Mac")]["gene.R"]
            .dropna()
            .tolist()
        )
    )
    add_sig(
        "BillSci2023::S6_CXCL9_assoc_MacLR",
        "P2-10",
        "Bill_Science2023",
        2023,
        "10.1126/science.ade2292",
        "Bulk_Projected",
        "paper.pdf p.4 & Table S6 (CXCL9-associated Mac/Mono L-R program)",
        "science.ade2292_table_s6.xlsx",
        "CXCL9-associated",
        "myeloid",
        True,
        cx_mac_lr,
        "Macrophage L-R genes from Table S6 CXCL9-associated sheet",
    )
    add_sig(
        "BillSci2023::S6_SPP1_assoc_MacLR",
        "P2-10",
        "Bill_Science2023",
        2023,
        "10.1126/science.ade2292",
        "Bulk_Projected",
        "paper.pdf p.4 & Table S6 (SPP1-associated Mac/Mono L-R program)",
        "science.ade2292_table_s6.xlsx",
        "SPP1-associated",
        "myeloid",
        True,
        sp_mac_lr,
        "Macrophage L-R genes from Table S6 SPP1-associated sheet",
    )
    # Table S2 compartment-dominant bulk-screened signatures (built-in pan-tissue negative selection control!)
    b2_map = {
        "T_cells": "T_NK",
        "B_cells": "B",
        "Macrophages": "myeloid",
        "Dendritic_cells": "myeloid",
        "Mast_cells": "myeloid",
        "Neutrophils": "Neutrophil",
        "Fibroblasts": "stroma",
        "Endothelial_cells": "stroma",
    }
    for cg, par in b2_map.items():
        gs = d_b2[d_b2["cell_group"] == cg]["gene"].dropna().tolist()
        add_sig(
            f"BillSci2023::S2_BulkDom_{cg}",
            "P2-10",
            "Bill_Science2023",
            2023,
            "10.1126/science.ade2292",
            "Bulk_Projected",
            "paper.pdf p.1-3 & Table S2 (pan-tissue negative-selected bulk genes across 886 HNSCC)",
            "science.ade2292_table_s2.csv",
            f"cell_group={cg}",
            par,
            True,
            gs,
            "Author pan-tissue negative-selected compartment-dominant bulk genes",
        )

    # P0-04 Dominguez et al., Cancer Discov 2020 (verbatim 11-gene LRRC15+ TGFb CAF, paper.pdf p.12)

    add_sig(
        "DominguezCD2020::LRRC15_TGFb_CAF_11g",
        "P0-04",
        "Dominguez_CancerDiscov2020",
        2020,
        "10.1158/2159-8290.CD-19-0644",
        "Bulk_Projected",
        "paper.pdf p.12-14,19 (TCGA 31 cancers n=9,712 & IMvigor210 anti-PD-L1 survival)",
        "paper.pdf (p.12 inline verbatim)",
        "p.12 core 11-gene signature",
        "stroma",
        True,
        [
            "MMP11",
            "COL11A1",
            "C1QTNF3",
            "CTHRC1",
            "COL12A1",
            "COL10A1",
            "COL5A2",
            "THBS2",
            "AEBP1",
            "LRRC15",
            "ITGA11",
        ],
        "Verbatim 11-gene LRRC15+ TGFb CAF signature from paper.pdf p.12",
    )

    # P0-08 Cabrita et al., Nature 2020 (verbatim 9-gene TLS signature, Extended Data Table 4 p.16)

    # Verified directly from rendered image cabrita2020_ED_Table4_p16.png (*Gene unique to the tumours with TLS)
    add_sig(
        "CabritaNat2020::TLS_9gene_EDTable4",
        "P0-08",
        "Cabrita_Nature2020",
        2020,
        "10.1038/s41586-019-1914-8",
        "Bulk_Projected",
        "paper.pdf p.4-7,16 (TCGA SKCM & 4 ICB cohorts; Extended Data Table 4 9-gene TLS signature)",
        "paper.pdf (p.16 Extended Data Table 4)",
        "Starred (*) TLS-unique genes",
        "B",
        True,  # Note: TLS is B+T composite; we audit under B AND also evaluate B+T_NK combined in spotlight
        ["CD79B", "EIF1AY", "PTGDS", "RBP5", "SKAP1", "LAT", "CCR6", "CETP", "CD1D"],
        "Verbatim 9-gene Cabrita TLS signature (B+T composite; note multi-lineage B/T nature in spotlight)",
    )
    # Also mark it explicitly in notes; wait: to avoid misclassifying a B+T composite as strict single-lineage B,
    # let's set Cabrita TLS as EXEMPT_TLS (strict_cell_type=False) AND evaluate it in the dedicated TLS/ICB spotlight
    prov_rows[-1]["named_parent"] = "EXEMPT_TLS"
    prov_rows[-1]["strict_cell_type"] = False
    for r in gene_rows[-9:]:
        r["named_parent"] = "EXEMPT_TLS"
        r["strict_cell_type"] = False

    # P2-06 Tang et al., Cancer Cell 2025 (Table S5 TLS & immune signatures; Stereo-seq + TCGA bulk)

    p_tang = BASE / "P2-06_Tang_CancerCell2025/supp_tables/1-s2.0-S1535610825001126-mmc4.xlsx"
    df_t5 = pd.read_excel(p_tang, skiprows=1)
    tang_map = {
        "TLS signature": ("EXEMPT_TLS", False),
        "Conforming TLS": ("EXEMPT_TLS", False),
        "Deviating TLS": ("EXEMPT_TLS", False),
        "Tryptophan signature": ("EXEMPT_METABOLIC", False),
        "HEV signature": ("stroma", True),
        "BCR signaling": ("B", True),
        "Macrophage Activation": ("myeloid", True),
        "B- and T-cell proliferation": ("T_NK", True),
        "B cell SHM": ("B", True),
        "Tfh costimulation": ("T_NK", True),
        "Tfh function": ("T_NK", True),
        "Effector memory molecules": ("T_NK", True),
        "Regulatory T cell": ("T_NK", True),
        "Type 17 T helper cell": ("T_NK", True),
        "IL1R2-Neutrophil": ("Neutrophil", True),
    }
    for _, row in df_t5.iterrows():
        nm = str(row.iloc[0]).strip()
        if nm in tang_map:
            par, is_st = tang_map[nm]
            gs = [g.strip() for g in str(row.iloc[1]).split("/") if g.strip()]
            add_sig(
                f"TangCC2025::{nm.replace(' ', '_').replace('&', 'and')}",
                "P2-06",
                "Tang_CancerCell2025",
                2025,
                "10.1016/j.ccell.2025.03.011",
                "Bulk_Spatial_Projected",
                "paper.pdf p.4,7,11,16,20 (Stereo-seq Bin50 + TCGA/bulk HCC GSVA scoring)",
                "1-s2.0-S1535610825001126-mmc4.xlsx",
                "Table S5",
                par,
                is_st,
                gs,
                "Verbatim Table S5 gene sets for Stereo-seq & bulk scoring",
            )

    # P2-01 Simkin et al., Nat Genet 2026 (2026 HNSCC spatial & bulk metaprograms; Table S2)

    p_sim = BASE / "P2-01_Simkin_NatGenet2026/supp_tables/41588_2026_2723_MOESM4_ESM.xlsx"
    df_s2 = pd.read_excel(p_sim, sheet_name="Supplementary Table 2", skiprows=2)
    sim_map = {
        "Fibroblast": ("stroma", True),
        "Endothelial": ("stroma", True),
        "Macrophage": ("myeloid", True),
        "T_cell": ("T_NK", True),
        "B_cell": ("B", True),
        "Epithelial": ("epithelial", True),
        "pEMT": ("EXEMPT_MALIGNANT_STATE", False),
        "Cell_Cycle": ("EXEMPT_MALIGNANT_STATE", False),
        "Hypoxia": ("EXEMPT_MALIGNANT_STATE", False),
        "Inflammatory": ("EXEMPT_SHARED_NICHE", False),
        "Senescence": ("EXEMPT_MALIGNANT_STATE", False),
    }
    for col, (par, is_st) in sim_map.items():
        if col in df_s2.columns:
            gs = df_s2[col].dropna().tolist()
            add_sig(
                f"SimkinNG2026::MP_{col}",
                "P2-01",
                "Simkin_NatGenet2026",
                2026,
                "10.1038/s41588-026-02723-7",
                "Bulk_Spatial_Projected",
                "paper.pdf p.2-3,7,12,16-19 (Visium, Visium HD & n=887 HNSCC bulk RNA-seq)",
                "41588_2026_2723_MOESM4_ESM.xlsx",
                "Supplementary Table 2",
                par,
                is_st,
                gs,
                "2026 HNSCC spatial & bulk NMF metaprograms (50 genes each)",
            )

    df_prov = pd.DataFrame(prov_rows)
    df_genes = pd.DataFrame(gene_rows)
    if not df_prov.sig_id.is_unique or df_genes.duplicated(["sig_id", "gene"]).any():
        raise ValueError("Duplicate signature or gene after mapping")
    # Keep source strings and list entries that need curation separately.
    flagged = df_genes[df_genes.gene.str.contains(r"\s", regex=True)]
    flagged.to_csv(OUT_DATA / "literature_gene_review.tsv", sep="\t", index=False)
    if len(flagged):
        print(f"Check {len(flagged)} gene names containing spaces in literature_gene_review.tsv")
    df_prov.to_csv(OUT_DATA / "heldout_lit_provenance.tsv", sep="\t", index=False)
    df_genes.to_csv(OUT_DATA / "heldout_lit_genes.tsv", sep="\t", index=False)

    print(f"Extracted {len(df_prov)} entries from {df_prov.paper_id.nunique()} studies")
    print("By strict_cell_type & projection_status:")
    print(pd.crosstab(df_prov["projection_status"], df_prov["strict_cell_type"]).to_string())
    print("\nStrict cell-type signatures by paper & named_parent:")
    st = df_prov[df_prov["strict_cell_type"]]
    print(pd.crosstab(st["paper_label"], st["named_parent"], margins=True).to_string())
    print(f"\nSaved {OUT_DATA / 'heldout_lit_provenance.tsv'} and heldout_lit_genes.tsv")


if __name__ == "__main__":
    main()
