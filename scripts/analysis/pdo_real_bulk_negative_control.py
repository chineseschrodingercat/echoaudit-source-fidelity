"""Evaluate carcinoma states in bladder organoid RNA profiles from GSE103990."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gzip, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from echoaudit_benchmark import DATA, load_46_tumors
from echopurge_loco_ablation import load_depmap_split, build_training_reference
from bayesprism_native_and_controls import (
    LIN6,
    CT_TO_PAR,
    load_ecotyper69_specs,
    _nmf_30boot_flexible_worker,
    run_bayesprism_cohort_native,
    V2_DIR,
)

PDO_DIR = DATA / "pdo_real_bulk"
V2_DIR.mkdir(parents=True, exist_ok=True)


def load_lee2018_pdo():
    titles, descs, chars_ct = [], [], []
    with gzip.open(
        PDO_DIR / "Lee2018_GSE103990_series_matrix.txt.gz", "rt", encoding="utf-8", errors="ignore"
    ) as f:
        for ln in f:
            if ln.startswith("!Sample_title"):
                titles = [x.strip('"') for x in ln.strip().split("\t")[1:]]
            elif ln.startswith("!Sample_description"):
                vals = [x.strip('"') for x in ln.strip().split("\t")[1:]]
                if vals and vals[0].startswith("MS"):
                    descs = vals
            elif ln.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip('"') for x in ln.strip().split("\t")[1:]]
                if vals and vals[0].startswith("cell type:"):
                    chars_ct = [v.replace("cell type: ", "") for v in vals]

    meta = pd.DataFrame({"sample_id": descs, "title": titles, "cell_type": chars_ct})
    meta["is_pdo"] = meta["cell_type"].str.contains("organoid", case=False)
    meta["is_passaged_pdo"] = meta["is_pdo"] & (~meta["title"].str.endswith("orgP0"))

    df = pd.read_table(PDO_DIR / "Lee2018_GSE103990_normcounts.txt.gz", index_col=0)
    syms = [str(x).split("_", 1)[1] if "_" in str(x) else str(x) for x in df.index]
    df["symbol"] = syms
    df = df.groupby("symbol").sum()
    cpm = df.div(df.sum(axis=0).replace(0, 1.0), axis=1) * 1e6
    log_cpm = np.log2(cpm + 1.0)
    return meta, cpm, log_cpm


def main():
    t0 = time.time()
    print("Patient-derived organoids in GSE103990")

    meta, cpm, log_cpm = load_lee2018_pdo()
    pdo_all_ids = [s for s in meta[meta["is_pdo"]]["sample_id"] if s in log_cpm.columns]
    pdo_pass_ids = [s for s in meta[meta["is_passaged_pdo"]]["sample_id"] if s in log_cpm.columns]
    tum_ids = [s for s in meta[~meta["is_pdo"]]["sample_id"] if s in log_cpm.columns]
    print(
        f"Loaded Lee et al. Cell 2018 (GSE103990): {len(pdo_all_ids)} all PDOs ({len(pdo_pass_ids)} passaged P>=1), "
        f"{len(tum_ids)} matched parental primary tumors; G={len(log_cpm)} symbols",
        flush=True,
    )

    # Verify canonical TME marker absence in Pure PDOs vs Matched Parental Tumors
    check_markers = {
        "Epithelial (positive)": ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1"],
        "T/NK cells (absent)": ["CD3D", "CD3E", "CD8A", "NKG7", "PTPRC"],
        "Myeloid (absent)": ["CD68", "C1QA", "C1QB", "CSF1R", "CD163"],
        "B/Plasma (absent)": ["MS4A1", "CD79A", "MZB1", "JCHAIN", "IGHG1"],
        "Stroma/CAF/Endo (absent)": ["COL1A1", "COL1A2", "FAP", "DCN", "PECAM1", "VWF"],
        "Neutrophil (absent)": ["FCGR3B", "CSF3R", "CXCR2", "CEACAM8"],
    }
    print("\nExpression of lineage markers")
    for lbl, gs in check_markers.items():
        av = [g for g in gs if g in log_cpm.index]
        m_all = float(log_cpm.loc[av, pdo_all_ids].median().median())
        m_pass = float(log_cpm.loc[av, pdo_pass_ids].median().median())
        m_tum = float(log_cpm.loc[av, tum_ids].median().median())
        print(
            f"  {lbl:28s}: All PDOs={m_all:5.2f} | Passaged PDOs={m_pass:5.2f} | Matched Primary Tumors={m_tum:5.2f}"
        )

    # Bladder-held-out training reference (CRC + NSCLC + Melanoma + 446 DepMap; zero bladder tumors!)
    samples_all = load_46_tumors()
    tr_no_bl = {k: v for k, v in samples_all.items() if k[0] != "Bladder"}
    all_genes = sorted(
        set.intersection(*(set(v[0]) for v in samples_all.values())) | set(log_cpm.index)
    )
    expr_dm, dm_train_ids, _, gene_cis_rho_train, _ = load_depmap_split(all_genes, seed=42)
    ref_nb, _ = build_training_reference(tr_no_bl, expr_dm, dm_train_ids, gene_cis_rho_train)
    specs_ct = load_ecotyper69_specs(ref_nb)

    anchors = {}
    for ln in ["T_NK", "myeloid", "B", "stroma", "Neutrophil"]:
        mol_thr = 0.55 if ln == "Neutrophil" else 0.75
        sub = ref_nb[
            (ref_nb["DepMapTrain_med_log2TPM"] < 0.5)
            & (ref_nb["DepMapTrain_q90_log2TPM"] < 1.5)
            & (ref_nb[f"R_{ln}"] >= 10.0)
            & (ref_nb[f"MolShare_{ln}"] >= mol_thr)
            & (ref_nb[f"CPM_{ln}"] >= 15.0)
        ].sort_values(f"R_{ln}", ascending=False)
        anchors[ln] = list(sub.index[:6])

    # Build 6-compartment training prior phi_ref strictly from 3 non-bladder cancers (CRC + NSCLC + Melanoma)
    common_bp = sorted(set.intersection(*(set(v[0]) for v in tr_no_bl.values())) & set(cpm.index))
    gidx_bp = pd.Index(common_bp)
    phi_sum = np.zeros((6, len(common_bp)), dtype=np.float64)
    for k, (gi_s, mat, _) in tr_no_bl.items():
        m6 = mat[:6, gi_s.get_indexer(gidx_bp)].astype(np.float64)
        libs = m6.sum(axis=1, keepdims=True)
        phi_sum += np.divide(m6, np.maximum(libs, 1.0))
    phi_ref = np.maximum(phi_sum / np.maximum(phi_sum.sum(axis=1, keepdims=True), 1e-12), 1e-8)
    phi_ref /= phi_ref.sum(axis=1, keepdims=True)

    # Run native two-stage BayesPrism separately on pure PDOs and matched parental tumors (so cohort MAP doesn't mix them!)
    print("\nPresence filters trained outside bladder cancer", flush=True)
    gate_pass = {}
    bp_epi_med = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for cname, sids in [
            ("PDO_Passaged_n28", pdo_pass_ids),
            ("PDO_All_n34", pdo_all_ids),
            ("Parental_Tumors_n8", tum_ids),
        ]:
            X_list = [np.round(cpm.loc[common_bp, s].to_numpy()).astype(np.float64) for s in sids]
            _, _, _, thf_map, _, _, _ = run_bayesprism_cohort_native(
                sids,
                X_list,
                phi_ref,
                mal_idx=2,
                chain_len=2000,
                burn_in=1000,
                thin=4,
                seed_base=42,
                ex=ex,
            )
            bp_df = pd.DataFrame({s: thf_map[s] for s in sids}, index=LIN6).T
            bp_epi_med[cname] = float(bp_df["epithelial"].median())
            gate_pass[cname] = {}
            print(f"  [{cname}] BayesPrism median epithelial theta_f = {bp_epi_med[cname]:.3f}")
            for ln in ["T_NK", "myeloid", "B", "stroma", "Neutrophil"]:
                av = [g for g in anchors[ln] if g in log_cpm.index]
                q75_anc = float(np.quantile(log_cpm.loc[av, sids].median(axis=0), 0.75))
                q75_bp = float(np.quantile(bp_df[ln], 0.75))
                bp_thr = 0.010 if ln == "Neutrophil" else 0.025
                ok = (q75_anc >= 1.0) and (q75_bp >= bp_thr)
                gate_pass[cname][ln] = ok
                print(f"    {ln:10s}: Anchor_q75={q75_anc:5.2f} | BP_q75={q75_bp:.4f} -> PASS={ok}")

    # Official Carcinoma EcoTyper 69-state 30-bootstrap recovery QC vs EchoAudit Gated Recovery
    print("\nCarcinoma recovery before and after gating", flush=True)
    summary_rows = []
    per_state_rows = []
    for cname, sids in [
        ("PDO_Passaged_n28", pdo_pass_ids),
        ("PDO_All_n34", pdo_all_ids),
        ("Parental_Tumors_n8", tum_ids),
    ]:
        mat_sub = log_cpm.loc[:, sids]
        n_raw_nonepi, n_raw_epi = 0, 0
        n_test_pur, n_ungated_pass, n_gated_pass = 0, 0, 0
        z_raw_list = []

        for sp in specs_ct:
            ct = sp["ct"]
            par = CT_TO_PAR[ct]
            is_epi = par == "epithelial"
            genes_w = sp["genes"]
            avail = np.array([g in mat_sub.index for g in genes_w], dtype=bool)
            raw_mat = np.zeros((len(genes_w), len(sids)), dtype=np.float64)
            for gi_i, g in enumerate(genes_w):
                if g in mat_sub.index:
                    raw_mat[gi_i] = mat_sub.loc[g].to_numpy(dtype=np.float64)

            # Official unmodified EcoTyper
            out_orig = _nmf_30boot_flexible_worker(
                (
                    ct,
                    "orig",
                    cname,
                    raw_mat,
                    sp["W_full"],
                    sp["init_st"],
                    sp["g_idx"],
                    sp["mp_rows"],
                    None,
                    "row_indep",
                    None,
                    None,
                )
            )
            # Purified floor-aware EcoTyper
            out_pur = _nmf_30boot_flexible_worker(
                (
                    ct,
                    "echopurge_floor",
                    cname,
                    raw_mat,
                    sp["W_full"],
                    sp["init_st"],
                    sp["g_idx"],
                    sp["mp_rows"],
                    sp["keep_mask"],
                    "row_indep",
                    None,
                    None,
                )
            )
            pur_by_id = {r["ID"]: r for r in out_pur}
            for r in out_orig:
                sid_ec = r["ID"]
                pr = pur_by_id[sid_ec]
                if r["Pass_QC"]:
                    if is_epi:
                        n_raw_epi += 1
                    else:
                        n_raw_nonepi += 1
                if not is_epi:
                    z_raw_list.append(r["Z"])
                    testable = pr["n_markers_kept"] >= 4
                    if testable:
                        n_test_pur += 1
                        if pr["Pass_QC"]:
                            n_ungated_pass += 1
                            if gate_pass[cname][par]:
                                n_gated_pass += 1
                    per_state_rows.append(
                        dict(
                            Cohort=cname,
                            CellType=ct,
                            Parent=par,
                            ID=sid_ec,
                            Orig_Z=round(float(r["Z"]), 3),
                            Orig_Pass=bool(r["Pass_QC"]),
                            Pur_Markers=int(pr["n_markers_kept"]),
                            Testable=testable,
                            Ungated_Pass=bool(pr["Pass_QC"]) if testable else False,
                            Gated_Pass=bool(pr["Pass_QC"] and gate_pass[cname][par])
                            if testable
                            else False,
                        )
                    )

        summary_rows.append(
            dict(
                Cohort=cname,
                N_Samples=len(sids),
                BP_Med_Epi=round(bp_epi_med[cname], 3),
                Official_NonEpi=f"{n_raw_nonepi}/63 ({100 * n_raw_nonepi / 63:.1f}%)",
                Official_MedZ=round(float(np.nanmedian(z_raw_list)), 2),
                Official_Epi=f"{n_raw_epi}/6",
                Testable_Pur=n_test_pur,
                Ungated_Pass=f"{n_ungated_pass}/{n_test_pur}",
                Gated_Pass=f"{n_gated_pass}/{n_test_pur} ({100 * n_gated_pass / max(n_test_pur, 1):.1f}%)",
            )
        )

    df_b4 = pd.DataFrame(summary_rows)
    df_b4.to_csv(V2_DIR / "v18_pdo_real_bulk_negative_control.tsv", sep="\t", index=False)
    pd.DataFrame(per_state_rows).to_csv(
        V2_DIR / "v18_pdo_real_bulk_per_state.tsv", sep="\t", index=False
    )
    print(df_b4.to_string(index=False))
    print(f"\nCompleted in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
