"""Nature Methods Analysis (v1.0) — Step 1 Table Compilation & Audit
Creates standalone `manuscript_NM/tables/` (preserving `manuscript_NC/` 100% untouched):
  - Copies all 110 frozen reference tables from `manuscript_NC/tables/`
  - Adds S14a–S14d (DREAM GSE199324 physical wet-lab 3-task validation + purified sanity check)
  - Computes S14e (Full Grading vs Simple Parent Enrichment R Head-to-Head across Catalog, Held-Out, DREAM, Brain)
  - Computes S14f (Equal-Denominator Three-Task Master Summary across Presence / Parent Abundance / Substate)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

T_NC = ROOT / "manuscript_NC" / "tables"
T_NM = (ROOT / "manuscript_NM" / "tables") if (ROOT / "manuscript_NM").exists() else (ROOT / "manuscript" / "tables")
DREAM = ROOT / "results" / "v10_dream_gse199324"

T_NM.mkdir(parents=True, exist_ok=True)
(T_NM.parent / "figures").mkdir(parents=True, exist_ok=True)
(T_NM.parent / "supplementary_data").mkdir(parents=True, exist_ok=True)


def grade_ord(g: str) -> int:
    s = str(g).upper()
    if "GRADE_A" in s or s == "A":
        return 4
    if "GRADE_B" in s or s == "B":
        return 3
    if "GRADE_C" in s or s == "C":
        return 2
    if "GRADE_D" in s or s == "D":
        return 1
    return 0


def main():
    print("=" * 100)
    print("NM ANALYSIS v1.0 — COMPILING TABLES & FULL GRADING vs SIMPLE R HEAD-TO-HEAD")
    print("=" * 100)

    # 1. Copy frozen baseline tables from manuscript_NC/tables -> manuscript_NM/tables ONLY when
    #    manuscript_NC exists, NEVER overwriting NM v1.2 upgraded tables (S9i signed prolif, S13a-d canonical Brain)!
    nm_upgraded = {
        "Supplementary_Table_S9i_CPTAC_7Cohorts_770Tumors_Proteomics_Audit.tsv",
        "Supplementary_Table_S13a_Brain_DLPFC_215Sigs_Shapley_Grades_and_Provenance.tsv",
        "Supplementary_Table_S13b_Brain_DLPFC_RealBulk_snRNA_and_RNAScope_DonorCV.tsv",
        "Supplementary_Table_S13c_Brain_DLPFC_Summary_and_DonorBootstrap_Stats.tsv",
        "Supplementary_Table_S13d_Shapley_Algorithm_and_BiopsySite_Sensitivity.tsv",
    }
    copied = 0
    if T_NC.exists():
        for src in sorted(T_NC.glob("*.tsv")):
            if src.name in nm_upgraded and (T_NM / src.name).exists():
                continue
            shutil.copy2(src, T_NM / src.name)
            copied += 1
        print(f"Copied {copied} frozen baseline tables from manuscript_NC/tables (preserved NM v1.2 upgraded S9i & S13a–d)")

    # 2. Copy DREAM GSE199324 wet-lab validation tables as Supplementary Tables S14a–S14e
    # Keep raw target mapping manifest (S14a) strictly separate from downstream purified-cell check (S14a2)
    old_merged = T_NM / "Supplementary_Table_S14a_DREAM_GSE199324_PreRegistered_Manifest_and_PurifiedCheck.tsv"
    if old_merged.exists():
        old_merged.unlink()
    dream_copies = [
        ("dream_preregistered_signature_map.tsv", "Supplementary_Table_S14a_DREAM_GSE199324_TargetMapping_Manifest.tsv"),
        ("dream_purified_intra_cd4_sanity.tsv", "Supplementary_Table_S14a2_DREAM_GSE199324_Purified22_SanityCheck.tsv"),
        ("dream_task1_official_ecotyper_69states.tsv", "Supplementary_Table_S14b_DREAM_GSE199324_Task1_OfficialEcoTyper_69States.tsv"),
        ("dream_task2_parent_abundance_390sigs.tsv", "Supplementary_Table_S14c_DREAM_GSE199324_Task2_ParentAbundance_390Sigs.tsv"),
        ("dream_task3a_intra_cd4_substates_31sigs.tsv", "Supplementary_Table_S14d_DREAM_GSE199324_Task3A_IntraCD4_31Sigs.tsv"),
        ("dream_task3b_fine_sublineages_277sigs.tsv", "Supplementary_Table_S14e_DREAM_GSE199324_Task3B_FineSublineages_277Sigs.tsv"),
    ]
    for src_name, dst_name in dream_copies:
        shutil.copy2(DREAM / src_name, T_NM / dst_name)
    print("Saved S14a (raw target mapping), S14a2 (purified check), and S14b–S14e DREAM GSE199324 tables in manuscript_NM/tables/")

    # 3. Compute S14f: Full Grading vs Simple Enrichment R Head-to-Head (exact numbers from T_NM!)
    s6 = pd.read_table(T_NM / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv")
    s9i = pd.read_table(T_NM / "Supplementary_Table_S9i_CPTAC_7Cohorts_770Tumors_Proteomics_Audit.tsv")
    s7i = pd.read_table(T_NM / "Supplementary_Table_S7i_Xenium5K_NonCircular_ZeroOverlap_Audit.tsv")
    s10n = pd.read_table(T_NM / "Supplementary_Table_S10n_Wu2021_Breast24_RealMatchedBulk_Audit.tsv")
    t2_dream = pd.read_table(DREAM / "dream_task2_parent_abundance_390sigs.tsv")

    # Catalog 442 strict non-epithelial signatures
    cat = s6[(s6["strict_cell_type"] == True) & (s6["named_parent"] != "epithelial")].copy()
    cat["g_ord"] = cat["EchoAudit_Grade"].map(grade_ord).astype(int)
    cat["is_ab"] = (cat["g_ord"] >= 3).astype(bool)

    # External readouts for catalog
    cpt6_cat = s9i[~s9i["is_cns"]].groupby("sig_id")["protPar_Raw"].median().rename("cptac6_rho")
    xen_cat = s7i[s7i["config"] == "Orig103_3x_ZeroOverlap"].set_index("sig_id")["Cond_Raw"].rename("xen0_cond")
    wu_cat = s10n.set_index("sig_id")["PF_Raw"].rename("wu24_rho")
    drm_bm = t2_dream[t2_dream["cohort"] == "BM_60_TumorLike"].set_index("sig_id")["rho_Raw"].rename("dream_bm60_rho")
    cat = cat.set_index("sig_id").join([cpt6_cat, xen_cat, wu_cat, drm_bm]).reset_index()

    # Held-out 112 bulk/spatial-projected strict signatures
    s12b = pd.read_table(T_NM / "Supplementary_Table_S12b_HeldOut_140Sigs_Frozen_GradeCard.tsv")
    s12f = pd.read_table(T_NM / "Supplementary_Table_S12f_HeldOut_CPTAC7_Proteomics_ZeroShot.tsv")
    s12g = pd.read_table(T_NM / "Supplementary_Table_S12g_HeldOut_Xenium5K_4Organs_ZeroShot.tsv")
    s12e = pd.read_table(T_NM / "Supplementary_Table_S12e_HeldOut_Wu24_RealBulk_ZeroShot.tsv")

    ho = s12b[(s12b["strict_cell_type"] == True) & (~s12b["projection_status"].astype(str).str.contains("Pure_scRNA|Counterfactual", case=False, na=False))].copy()
    print(f"Held-out projected strict count: {len(ho)} (projection_status values: {s12b['projection_status'].value_counts().to_dict()})")
    ho["g_ord"] = ho["EchoAudit_Grade"].map(grade_ord).astype(int)
    ho["is_ab"] = (ho["g_ord"] >= 3).astype(bool)
    cpt6_ho = s12f[~s12f["is_cns"]].groupby("sig_id")["protPar_Raw"].median().rename("cptac6_rho")
    xen_ho = s12g.groupby("sig_id")["Cond_Raw"].median().rename("xen_cond")
    wu_ho = s12e.set_index("sig_id")["PF_Raw"].rename("wu24_rho")
    ho = ho.set_index("sig_id").join([cpt6_ho, xen_ho, wu_ho]).reset_index()

    rows_comp = []

    def eval_block(df: pd.DataFrame, dataset_name: str, endpoints: list[tuple[str, str]]):
        # Cross-signature Spearman & Matched-within-lineage & R>=2 catch!
        for ep_col, ep_lbl in endpoints:
            sub = df[df[ep_col].notna() & df["med_parent_R"].notna()].copy()
            r_grade = float(spearmanr(sub["g_ord"], sub[ep_col]).statistic)
            r_R = float(spearmanr(sub["med_parent_R"], sub[ep_col]).statistic)
            r_mol = float(spearmanr(sub["med_parent_mol_pct"], sub[ep_col]).statistic)
            r_shap = float(spearmanr(sub["med_parent_shap_pct"], sub[ep_col]).statistic)

            # Within-lineage matched-count A/B vs top-R selection
            ab_vals, topR_vals = [], []
            for par, gp in sub.groupby("named_parent"):
                k = int(gp["is_ab"].sum())
                if k == 0:
                    continue
                ab_vals.extend(gp.loc[gp["is_ab"], ep_col].tolist())
                topR_vals.extend(gp.sort_values("med_parent_R", ascending=False).head(k)[ep_col].tolist())
            mean_ab = float(np.mean(ab_vals)) if ab_vals else np.nan
            mean_topR = float(np.mean(topR_vals)) if topR_vals else np.nan

            # Across-lineage R >= 2.0 catch test: among signatures passing naive R >= 2.0,
            # compare those passing Grade A/B vs those flagged Grade C/D!
            r2 = sub[sub["med_parent_R"] >= 2.0]
            ab_mask = r2["is_ab"].to_numpy(dtype=bool)
            r2_ab = r2.loc[ab_mask, ep_col].dropna()
            r2_cd = r2.loc[~ab_mask, ep_col].dropna()
            mwu_p = float(mannwhitneyu(r2_ab, r2_cd, alternative="greater").pvalue) if (len(r2_ab) >= 3 and len(r2_cd) >= 3) else np.nan

            rows_comp.append(dict(
                Cohort=dataset_name, Endpoint=ep_lbl, N_eval=len(sub),
                Spearman_Grade=r_grade, Spearman_SimpleR=r_R, Spearman_MolShare=r_mol, Spearman_Shapley=r_shap,
                MatchedWithinLineage_Mean_AB=mean_ab, MatchedWithinLineage_Mean_TopR=mean_topR,
                Rge2_Total=len(r2), Rge2_FlaggedCD=len(r2_cd), Rge2_FlaggedCD_Pct=100.0 * len(r2_cd) / max(len(r2), 1),
                Rge2_AB_Median=float(r2_ab.median()) if len(r2_ab) else np.nan,
                Rge2_CD_Median=float(r2_cd.median()) if len(r2_cd) else np.nan,
                Rge2_MWU_P=mwu_p,
            ))

    eval_block(cat, "Catalog_442_NonEpi", [
        ("cptac6_rho", "CPTAC6_Proteomics_rho"),
        ("xen0_cond", "Xenium5K_0pctOverlap_CondPct"),
        ("wu24_rho", "Wu24_RealBulk_rho"),
        ("dream_bm60_rho", "DREAM_BM60_WetLab_rho"),
    ])
    eval_block(ho, "HeldOut_112_Projected", [
        ("cptac6_rho", "CPTAC6_Proteomics_rho"),
        ("xen_cond", "Xenium5K_CondPct"),
        ("wu24_rho", "Wu24_RealBulk_rho"),
    ])

    # Add Brain DLPFC (215 clean signatures under canonical Shapley) Simple R vs E[w] / Brain Grade
    s13a = pd.read_table(T_NM / "Supplementary_Table_S13a_Brain_DLPFC_215Sigs_Shapley_Grades_and_Provenance.tsv")
    s13b = pd.read_table(T_NM / "Supplementary_Table_S13b_Brain_DLPFC_RealBulk_snRNA_and_RNAScope_DonorCV.tsv")
    nuc_if = s13b[s13b["assay_group"] == "Nuclear_RealBulk"].groupby("sig_id")[["RNAScope_Raw", "E_w_Prob2"]].mean()
    sn_pb = s13b[s13b["protocol"] == "snRNA_Pseudobulk"].set_index("sig_id")[["snRNA_nuc_Raw", "snRNA_tx_Raw"]]
    br = s13a.set_index("sig_id").join([nuc_if, sn_pb]).reset_index()
    br["g_ord"] = br["Brain_Grade"].map(grade_ord)
    br["is_ab"] = br["g_ord"] >= 3
    for ep_col, ep_lbl in [("snRNA_nuc_Raw", "DLPFC_snRNA_NucProp_rho"), ("RNAScope_Raw", "DLPFC_NuclearBulk_IF_rho")]:
        sub = br[br[ep_col].notna() & br["med_parent_R"].notna()].copy()
        r2 = sub[sub["med_parent_R"] >= 2.0]
        ab_m = r2["is_ab"].to_numpy(dtype=bool)
        r2_ab = r2.loc[ab_m, ep_col].dropna()
        r2_cd = r2.loc[~ab_m, ep_col].dropna()
        mwu_p = float(mannwhitneyu(r2_ab, r2_cd, alternative="greater").pvalue) if (len(r2_ab) >= 3 and len(r2_cd) >= 3) else np.nan
        rows_comp.append(dict(
            Cohort="Brain_DLPFC_215", Endpoint=ep_lbl, N_eval=len(sub),
            Spearman_Grade=float(spearmanr(sub["g_ord"], sub[ep_col]).statistic),
            Spearman_SimpleR=float(spearmanr(sub["med_parent_R"], sub[ep_col]).statistic),
            Spearman_MolShare=float(spearmanr(sub["med_parent_MolShare"], sub[ep_col]).statistic),
            Spearman_Shapley=float(spearmanr(sub["med_parent_Shapley_pct"], sub[ep_col]).statistic),
            MatchedWithinLineage_Mean_AB=np.nan, MatchedWithinLineage_Mean_TopR=np.nan,
            Rge2_Total=len(r2), Rge2_FlaggedCD=len(r2_cd), Rge2_FlaggedCD_Pct=100.0 * len(r2_cd) / max(len(r2), 1),
            Rge2_AB_Median=float(r2_ab.median()) if len(r2_ab) else np.nan,
            Rge2_CD_Median=float(r2_cd.median()) if len(r2_cd) else np.nan,
            Rge2_MWU_P=mwu_p,
        ))
        # Also print E[w] vs R on Nuclear Bulk IF
        if ep_col == "RNAScope_Raw":
            r_ew = float(spearmanr(sub["E_w_Prob2"], sub[ep_col]).statistic)
            print(f"  [Brain DLPFC Nuclear Bulk IF] Cross-sig Spearman: Simple R={spearmanr(sub['med_parent_R'], sub[ep_col]).statistic:+.3f} vs Grade={spearmanr(sub['g_ord'], sub[ep_col]).statistic:+.3f} vs E[w]={r_ew:+.3f}")

    df_comp = pd.DataFrame(rows_comp)
    df_comp.to_csv(T_NM / "Supplementary_Table_S14f_FullGrading_vs_SimpleR_HeadToHead.tsv", sep="\t", index=False)
    print("\n=== FULL GRADING vs SIMPLE ENRICHMENT R HEAD-TO-HEAD (S14f) ===")
    print(df_comp.to_string(index=False))

    # 4. Build S14g: Equal-Denominator Three-Task Master Summary Table (for Methods/Supplementary reference)
    s14g = pd.DataFrame([
        dict(Task="Task1_Presence", Benchmark="DREAM_GSE199324_60TumorLike_WetLab", Denominator="69 canonical EcoTyper (15 omitted-lineage / 48 represented non-epi)",
             Official_or_Raw="Omitted lineages 10/15 (66.7%); Represented lineages 35/48 (72.9%) [cohort-level recovery Z>1.65]",
             Static_or_Gated="Grade A/B gated: Omitted 2/15 (13.3%), Represented 10/48 (20.8%), Abstained 73-80%",
             Simple_Baseline="Continuous Neutrophil (omitted): med rho +0.276 Myeloid",
             Key_Takeaway="Cohort-level co-expression Z>1.65 does not separate omitted from represented lineages; static gating relies on high abstention and misses coarse-sibling leakage"),
        dict(Task="Task1_Presence", Benchmark="DREAM_GSE199324_All96_WetLab", Denominator="69 canonical EcoTyper (15 omitted-lineage / 48 represented non-epi)",
             Official_or_Raw="Omitted lineages 14/15 (93.3%); Represented lineages 38/48 (79.2%) [cohort-level recovery Z>1.65]",
             Static_or_Gated="Grade A/B gated: Omitted 3/15 (20.0%), Represented 10/48 (20.8%)",
             Simple_Baseline="Continuous Neutrophil (omitted): med rho +0.505 Myeloid (28/52 >0.5)",
             Key_Takeaway="States from three omitted lineages pass cohort-level recovery at 14/15 across all 96 sequenced RNA mixtures"),
        dict(Task="Task1_Presence", Benchmark="ZeroTME_4Controls_Carcinoma", Denominator="63 non-epithelial EcoTyper states (21 testable in gated)",
             Official_or_Raw="Ablated 50/63 (79.4%) > Intact 43/63 (68.3%); PDX 49/63; PDO 27/63; DepMap 60/63",
             Static_or_Gated="Two-stage gated: 0/21 held-out DepMap/PDX/PDO; LOCO ablated 7/18 -> 0/18 after ambient removal; non-monotonic spike-in (10/21 at 0% vs 6/21 at 20%)",
             Simple_Baseline="Gaussian noise 3/69 (4.3%)",
             Key_Takeaway="Gated recovery prevents absent passes only via 42-45/63 abstention and non-monotonic positive recall"),
        dict(Task="Task2_ParentAbundance", Benchmark="DREAM_GSE199324_60TumorLike_and_All96", Denominator="390 represented non-epithelial strict signatures (235 dom, 155 clean; 57-85% tumor RNA in 60 tumor-like)",
             Official_or_Raw="60 tumor-like Raw +0.361 (A +0.589 -> D +0.010); All 96 Raw +0.595 (A +0.771 -> D +0.067)",
             Static_or_Gated="Prob_C6 +0.582 / +0.774 (DOM +0.197->+0.506, P_J10=0.001); Resid composition-dependent (60 tumor-like +0.448 vs All 96 +0.338); Hard drops 30.3%",
             Simple_Baseline="GenericParentMarkers +0.697 (60 tumor-like) / +0.864 (All 96) [highest overall]",
             Key_Takeaway="Simple parent markers track parent abundance best; residualization effect changes with mixture composition"),
        dict(Task="Task2_ParentAbundance", Benchmark="CPTAC_6Carcinomas_and_GBM", Denominator="440 carcinoma / 428 OOD GBM signatures (770 tumors, 0% overlap)",
             Official_or_Raw="Raw: Carc +0.464 (A +0.636 -> D +0.065), GBM +0.596",
             Static_or_Gated="Prob +0.597 / GBM +0.687; Resid degrades (+0.437 / GBM +0.465)",
             Simple_Baseline="GenericParentMarkers +0.706 / GBM +0.700 [highest overall]",
             Key_Takeaway="Weighting restores parent abundance bounded by generic markers; focal CE7 stays null (-0.03 -> +0.03)"),
        dict(Task="Task2_ParentAbundance", Benchmark="Wu24_RealBulk_and_IMvigor_CD8IHC", Denominator="390 Wu24 real bulk / 40 CD8 IMvigor210 IHC (n=150)",
             Official_or_Raw="Wu24 Raw +0.218 (A +0.385 -> D +0.049); IHC Raw 0.884 (DOM 0.761)",
             Static_or_Gated="Wu24 Prob +0.363 (P=0.002), Resid +0.088; IHC Prob 0.911 (DOM 0.879, P=0.002)",
             Simple_Baseline="Wu24 Generic +0.523; IHC Generic 0.916 / CD8A+CD8B 0.911",
             Key_Takeaway="Same parent-abundance ceiling replicated across real-bulk tumors and protein IHC"),
        dict(Task="Task3_ParentConditionedState", Benchmark="DREAM_GSE199324_Task3A_IntraCD4", Denominator="31 mapped Intra-CD4 (12 Clean, 19 Dom; ctrl exact Total_CD4)",
             Official_or_Raw="All 96 Clean Raw +0.214 (60 tumor-like +0.122); DOM Raw +0.026 (-0.076); Treg +0.180/+0.130",
             Static_or_Gated="All 96 Clean Prob_F12 +0.335 (60 tumor-like +0.235, P_samp=0.002 vs Gen); Treg 14/14 lifted to +0.539/+0.493; DOM_19 NS; Naive_CD4 0.238->0.187",
             Simple_Baseline="Generic_CD4 near zero (+0.037 / -0.033 on Clean 12)",
             Key_Takeaway="Generic markers fail intra-CD4 states while clean signatures and Fine-12 weighting improve 14/14 Treg sets"),
        dict(Task="Task3_ParentConditionedState", Benchmark="DREAM_GSE199324_Task3B_FineSub", Denominator="277 fine sublineage signatures (274 matched to 6-gene fine panels; 187 J10 clusters; ctrl exact Broad Parent)",
             Official_or_Raw="All 96 Raw +0.045 (60 tumor-like +0.064); Clean +0.101/+0.139",
             Static_or_Gated="Prob_F12 +0.142/+0.156 beats Prob_C6 +0.091/+0.100 (P_samp=0.008/0.034, P_J10=0.001) & BroadGen (-0.109/-0.145)",
             Simple_Baseline="Granularity-matched 6-gene FineGeneric6 reaches +0.290 (All 96) / +0.284 (60 tumor-like), leading 6/7 fine sublineages",
             Key_Takeaway="Granularity-matched concise fine markers lead fine-sublineage abundance; reserve Fine-12 for rescuing existing signatures & true intra-lineage states (14/14 Treg)"),
        dict(Task="Task3_ParentConditionedState", Benchmark="Bladder_CrossDonor_Titration_S10q", Denominator="157 fine-mapped signatures (58 Dom [57 Grade C, 1 Grade D], 99 Clean; 0% gene overlap, 4->4 donors)",
             Official_or_Raw="DOM Raw +0.119; CLEAN Raw +0.451; ALL +0.301",
             Static_or_Gated="DOM Prob +0.301 beats Raw (Wilcoxon P=0.0305) & GenericParent (-0.002, P=0.000205); vs Resid +0.123 (P=0.90) & Hard +0.235 (P=0.96); CLEAN Resid +0.631 & Raw +0.451 > Prob +0.308",
             Simple_Baseline="GenericParentMarkers collapses (-0.026 overall; -0.002 DOM)",
             Key_Takeaway="Generic markers fail fixed-parent substates; Prob lifts dominated Grade C sets over raw & generic while clean Grade A/B sets stay best unmodified"),
    ])
    s14g.to_csv(T_NM / "Supplementary_Table_S14g_ThreeTask_EqualDenominator_Master_Summary.tsv", sep="\t", index=False)
    print(f"\n[DONE] Saved S14f & S14g. Total TSVs in manuscript_NM/tables: {len(list(T_NM.glob('*.tsv')))}")


if __name__ == "__main__":
    main()
