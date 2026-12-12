"""Update the projected literature series in the cross-signature comparison."""

import pandas as pd
import numpy as np
from scipy.stats import spearmanr, mannwhitneyu
from build_design_class_tables_s15n_s15o import T as T_NM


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
    s12b = pd.read_table(T_NM / "Supplementary_Table_S12b_HeldOut_140Sigs_Frozen_GradeCard.tsv")
    s12f = pd.read_table(T_NM / "Supplementary_Table_S12f_HeldOut_CPTAC7_Proteomics_ZeroShot.tsv")
    s12g = pd.read_table(T_NM / "Supplementary_Table_S12g_HeldOut_Xenium5K_4Organs_ZeroShot.tsv")
    s12e = pd.read_table(T_NM / "Supplementary_Table_S12e_HeldOut_Wu24_RealBulk_ZeroShot.tsv")

    ho = s12b[
        (s12b["strict_cell_type"] == True)
        & (
            ~s12b["projection_status"]
            .astype(str)
            .str.contains("Pure_scRNA|Counterfactual", case=False, na=False)
        )
    ].copy()
    print(
        f"Held-out projected strict count: {len(ho)} (projection_status values: {s12b['projection_status'].value_counts().to_dict()})"
    )
    ho["g_ord"] = ho["EchoAudit_Grade"].map(grade_ord).astype(int)
    ho["is_ab"] = (ho["g_ord"] >= 3).astype(bool)
    cpt6_ho = s12f[~s12f["is_cns"]].groupby("sig_id")["protPar_Raw"].median().rename("cptac6_rho")
    xen_ho = s12g.groupby("sig_id")["Cond_Raw"].median().rename("xen_cond")
    wu_ho = s12e.set_index("sig_id")["PF_Raw"].rename("wu24_rho")
    ho = ho.set_index("sig_id").join([cpt6_ho, xen_ho, wu_ho]).reset_index()

    rows_comp = []

    def eval_block(df: pd.DataFrame, dataset_name: str, endpoints: list[tuple[str, str]]):
        for ep_col, ep_lbl in endpoints:
            sub = df[df[ep_col].notna() & df["med_parent_R"].notna()].copy()
            r_grade = float(spearmanr(sub["g_ord"], sub[ep_col]).statistic)
            r_R = float(spearmanr(sub["med_parent_R"], sub[ep_col]).statistic)
            r_mol = float(spearmanr(sub["med_parent_mol_pct"], sub[ep_col]).statistic)
            r_shap = float(spearmanr(sub["med_parent_shap_pct"], sub[ep_col]).statistic)

            ab_vals, topR_vals = [], []
            for par, gp in sub.groupby("named_parent"):
                k = int(gp["is_ab"].sum())
                if k == 0:
                    continue
                ab_vals.extend(gp.loc[gp["is_ab"], ep_col].tolist())
                topR_vals.extend(
                    gp.sort_values(["med_parent_R", "sig_id"], ascending=[False, True])
                    .head(k)[ep_col]
                    .tolist()
                )
            mean_ab = float(np.mean(ab_vals)) if ab_vals else np.nan
            mean_topR = float(np.mean(topR_vals)) if topR_vals else np.nan

            r2 = sub[sub["med_parent_R"] >= 2.0]
            ab_mask = r2["is_ab"].to_numpy(dtype=bool)
            r2_ab = r2.loc[ab_mask, ep_col].dropna()
            r2_cd = r2.loc[~ab_mask, ep_col].dropna()
            mwu_p = (
                float(mannwhitneyu(r2_ab, r2_cd, alternative="greater").pvalue)
                if (len(r2_ab) >= 3 and len(r2_cd) >= 3)
                else np.nan
            )

            rows_comp.append(
                dict(
                    Cohort=dataset_name,
                    Endpoint=ep_lbl,
                    N_eval=len(sub),
                    Spearman_Grade=r_grade,
                    Spearman_SimpleR=r_R,
                    Spearman_MolShare=r_mol,
                    Spearman_Shapley=r_shap,
                    MatchedWithinLineage_Mean_AB=mean_ab,
                    MatchedWithinLineage_Mean_TopR=mean_topR,
                    Rge2_Total=len(r2),
                    Rge2_FlaggedCD=len(r2_cd),
                    Rge2_FlaggedCD_Pct=100.0 * len(r2_cd) / max(len(r2), 1),
                    Rge2_AB_Median=float(r2_ab.median()) if len(r2_ab) else np.nan,
                    Rge2_CD_Median=float(r2_cd.median()) if len(r2_cd) else np.nan,
                    Rge2_MWU_P=mwu_p,
                )
            )

    eval_block(
        ho,
        "HeldOut_112_Projected",
        [
            ("cptac6_rho", "CPTAC6_Proteomics_rho"),
            ("xen_cond", "Xenium5K_CondPct"),
            ("wu24_rho", "Wu24_RealBulk_rho"),
        ],
    )
    path = next(T_NM.glob("*_S14f_*"))
    comparisons = pd.read_table(path)
    mask = comparisons.Cohort.eq("HeldOut_112_Projected")
    assert list(comparisons.loc[mask, "Endpoint"]) == [row["Endpoint"] for row in rows_comp]
    comparisons.loc[mask, :] = pd.DataFrame(rows_comp).to_numpy()
    comparisons.to_csv(path, sep="\t", index=False)


if __name__ == "__main__":
    main()
