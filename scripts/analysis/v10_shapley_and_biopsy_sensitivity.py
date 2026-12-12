"""Compare two attribution rules and quantify the effect of excluding melanoma."""

from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

for _cand in (
    ROOT / "echoaudit_pkg" / "src",
    Path(__file__).resolve().parents[2] / "echoaudit_pkg" / "src",
):
    if _cand.exists():
        sys.path.insert(0, str(_cand))
        break
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from echoaudit.metrics import exact_shapley_shares
from pan_atlas_46tumors_audit import LINEAGES, load_46_tumors

T_NM = (
    (ROOT / "manuscript_NM" / "tables")
    if (ROOT / "manuscript_NM" / "tables").exists()
    else (ROOT / "manuscript" / "tables")
)


def compute_rerank_shapley_7(mat_7xG: np.ndarray, sig_gene_idxs: list[np.ndarray]) -> np.ndarray:
    L, G = mat_7xG.shape
    n_coal = 1 << L
    v_mat = np.zeros((len(sig_gene_idxs), n_coal), dtype=np.float64)
    for mask in range(1, n_coal):
        bits = [i for i in range(L) if (mask >> i) & 1]
        vec = mat_7xG[bits].sum(axis=0)
        rk = rankdata(vec, method="average")
        rk_norm = (rk - 0.5) / float(G)
        for si, gidx in enumerate(sig_gene_idxs):
            if len(gidx) > 0:
                v_mat[si, mask] = float(rk_norm[gidx].mean())
    fact = [1, 1, 2, 6, 24, 120, 720, 5040]
    shap = np.zeros((len(sig_gene_idxs), L), dtype=np.float64)
    for i in range(L):
        bit = 1 << i
        for mask in range(n_coal):
            if mask & bit:
                continue
            k = mask.bit_count()
            w = (fact[k] * fact[L - k - 1]) / float(fact[L])
            shap[:, i] += w * (v_mat[:, mask | bit] - v_mat[:, mask])
    pos = np.maximum(shap, 0.0)
    s_tot = pos.sum(axis=1, keepdims=True)
    out = np.full((len(sig_gene_idxs), L), np.nan, dtype=np.float64)
    for si, gidx in enumerate(sig_gene_idxs):
        if len(gidx) > 0 and s_tot[si, 0] > 1e-12:
            out[si] = pos[si] / s_tot[si, 0]
    return out


def main():
    t0 = time.time()
    print("Sensitivity to the definition of source attribution")

    s6 = pd.read_table(
        T_NM / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv"
    )
    s2b = pd.read_table(T_NM / "Supplementary_Table_S2b_Master_Catalog_522_Signatures_Genes.tsv")
    strict = s6[s6["strict_cell_type"].astype(bool)].copy().reset_index(drop=True)
    sig2g = s2b.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()

    samples = load_46_tumors()
    s_keys = sorted(samples.keys())
    n_t = len(s_keys)
    n_s = len(strict)
    l2i = {ln: i for i, ln in enumerate(LINEAGES)}
    par_idx = np.array([l2i[p] for p in strict["named_parent"]], dtype=int)

    sh_fix = np.full((n_t, n_s, 7), np.nan, dtype=np.float64)
    sh_rr = np.full((n_t, n_s, 7), np.nan, dtype=np.float64)
    is_mel = np.array([k[0] == "Melanoma" for k in s_keys], dtype=bool)

    for ti, key in enumerate(s_keys):
        gidx, mat, _ = samples[key]
        g2i = {g: i for i, g in enumerate(gidx)}
        idxs = []
        for sid in strict["sig_id"]:
            glist = sig2g.get(sid, [])
            ix = [g2i[g] for g in glist if g in g2i]
            if len(ix) < 2:
                ix = [g2i.get(g) if g in g2i else g2i.get(g.replace(".", "-")) for g in glist]
                ix = [x for x in ix if x is not None]
            ix_arr = (
                np.array(sorted(set(ix)), dtype=np.int64)
                if len(ix) >= 2
                else np.array([], dtype=np.int64)
            )
            idxs.append(ix_arr)
        for si, ix in enumerate(idxs):
            if len(ix) >= 2 and mat[:, ix].sum() > 0:
                sh_fix[ti, si] = exact_shapley_shares(mat, ix)
        sh_rr[ti] = compute_rerank_shapley_7(mat, idxs)

    def eval_fail(arr_3d):
        # Match pan_atlas_46tumors_audit.py identically: top among the 6 named lineages (excluding 'other')
        med = np.nanmedian(arr_3d[:, :, :6], axis=0)
        top = np.nanargmax(med, axis=1)
        return top != par_idx

    fail_all_fix = eval_fail(sh_fix)
    fail_all_rr = eval_fail(sh_rr)
    fail_nomel_fix = eval_fail(sh_fix[~is_mel])
    fail_nomel_rr = eval_fail(sh_rr[~is_mel])

    # Load clean brain S13a (computed by updated v9_brain_dlpfc_source_fidelity.py)
    s13a = pd.read_table(
        T_NM / "Supplementary_Table_S13a_Brain_DLPFC_215Sigs_Shapley_Grades_and_Provenance.tsv"
    )
    br_eval = s13a[s13a["n_genes_in_snRNA"] > 0]
    br_fix_fail = int((br_eval["Brain_Grade"] == "Grade_C").sum())
    br_rr_fail = int((~br_eval["rerank_Shapley_rank1"].astype(bool)).sum())
    n_br = len(br_eval)

    rows = [
        dict(
            Domain="Oncology_46Tumors_All",
            N_Samples=46,
            N_Sigs=n_s,
            Shapley_Definition="Canonical_FixedBackground_Monotonic",
            N_Fail=int(fail_all_fix.sum()),
            Fail_Pct=round(100.0 * fail_all_fix.mean(), 2),
            reference_agreement=100.0,
            Notes="Primary definition (echoaudit.metrics.exact_shapley_shares); includes 22 Pozniak pre-treatment melanoma biopsies",
        ),
        dict(
            Domain="Oncology_46Tumors_All",
            N_Samples=46,
            N_Sigs=n_s,
            Shapley_Definition="FullGenome_Reranking_Clipped",
            N_Fail=int(fail_all_rr.sum()),
            Fail_Pct=round(100.0 * fail_all_rr.mean(), 2),
            reference_agreement=round(100.0 * (fail_all_rr == fail_all_fix).mean(), 2),
            Notes="Coalition full-transcriptome re-ranking sensitivity (negative Shapley clipped to 0)",
        ),
        dict(
            Domain="Oncology_24Primary_ExclMelanoma",
            N_Samples=int((~is_mel).sum()),
            N_Sigs=n_s,
            Shapley_Definition="Canonical_FixedBackground_Monotonic",
            N_Fail=int(fail_nomel_fix.sum()),
            Fail_Pct=round(100.0 * fail_nomel_fix.mean(), 2),
            reference_agreement=round(100.0 * (fail_nomel_fix == fail_all_fix).mean(), 2),
            Notes="primary tumors (CRC 11, NSCLC 5, Bladder 8), excluding 22 Pozniak pre-treatment metastatic/cutaneous/subcutaneous/LN melanoma biopsies",
        ),
        dict(
            Domain="Oncology_24Primary_ExclMelanoma",
            N_Samples=int((~is_mel).sum()),
            N_Sigs=n_s,
            Shapley_Definition="FullGenome_Reranking_Clipped",
            N_Fail=int(fail_nomel_rr.sum()),
            Fail_Pct=round(100.0 * fail_nomel_rr.mean(), 2),
            reference_agreement=round(100.0 * (fail_nomel_rr == fail_all_rr).mean(), 2),
            Notes="Full-genome re-ranking sensitivity on strictly primary 24 tumors",
        ),
        dict(
            Domain="Brain_DLPFC_19Blocks_CleanGerrits",
            N_Samples=19,
            N_Sigs=n_br,
            Shapley_Definition="Canonical_FixedBackground_Monotonic",
            N_Fail=br_fix_fail,
            Fail_Pct=round(100.0 * br_fix_fail / n_br, 2),
            reference_agreement=100.0,
            Notes="Identical canonical fixed-background Shapley as oncology; Gerrits R duplicate suffixes resolved (0 zero-match); R>(1-f)/f PPV = 32/32 (100.0%)",
        ),
        dict(
            Domain="Brain_DLPFC_19Blocks_CleanGerrits",
            N_Samples=19,
            N_Sigs=n_br,
            Shapley_Definition="FullGenome_Reranking_Clipped",
            N_Fail=br_rr_fail,
            Fail_Pct=round(100.0 * br_rr_fail / n_br, 2),
            reference_agreement=round(
                100.0
                * (
                    br_eval["Shapley_rank1"].astype(bool)
                    == br_eval["rerank_Shapley_rank1"].astype(bool)
                ).mean(),
                2,
            ),
            Notes="Coalition full-transcriptome re-ranking sensitivity in DLPFC (Gerrits R duplicate suffixes resolved)",
        ),
    ]
    # Separate comparisons at fixed cohort from comparisons at fixed algorithm.
    if (n_t, int((~is_mel).sum()), n_s) != (46, 24, 460):
        raise ValueError("Unexpected cohort or signature selection in S13d")
    df_out = pd.DataFrame(rows)
    reference = df_out.pop("reference_agreement")
    df_out.insert(
        6,
        "Agreement_vs_fixed_same_samples_pct",
        [
            100.0,
            reference.iloc[1],
            100.0,
            round(100.0 * np.mean(fail_nomel_fix == fail_nomel_rr), 2),
            100.0,
            reference.iloc[5],
        ],
    )
    df_out.insert(
        7,
        "Agreement_vs_46_same_algorithm_pct",
        [100.0, 100.0, reference.iloc[2], reference.iloc[3], np.nan, np.nan],
    )
    for i, j in ((0, 1), (2, 3), (4, 5)):
        upper = 100 * (1 - abs(rows[i]["N_Fail"] - rows[j]["N_Fail"]) / rows[i]["N_Sigs"])
        if df_out.iloc[j, 6] > upper + 0.005:
            raise ValueError("Incompatible agreement and failure counts")
    out_path = T_NM / "Supplementary_Table_S13d_Shapley_Algorithm_and_BiopsySite_Sensitivity.tsv"
    df_out.to_csv(out_path, sep="\t", index=False)
    print(df_out.to_string(index=False))
    print(f"\nSaved {out_path.name} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
