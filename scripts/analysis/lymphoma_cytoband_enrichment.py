"""Screen Lymphoma EcoTyper cell-state signatures for chromosomal cytoband
and sex-chromosome enrichment using HGNC coordinates.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

LYMPH_DIR = ROOT / "data" / "ecotyper_official" / "lymphoma"
HGNC_PATH = ROOT / "data" / "reference" / "hgnc_complete_set.txt"
OUT_DIR = ROOT / "results" / "verifications"


def parse_cytoband(loc_str):
    if not isinstance(loc_str, str) or not loc_str.strip():
        return None, None, None
    s = loc_str.strip().split(" ")[0]
    m = re.match(r"^(\d+|X|Y)([pq])(\d+)", s)
    if not m:
        m2 = re.match(r"^(\d+|X|Y)([pq])", s)
        if m2:
            return f"chr{m2.group(1)}", f"{m2.group(1)}{m2.group(2)}", None
        return None, None, None
    c, arm, band = m.group(1), m.group(2), m.group(3)
    return f"chr{c}", f"{c}{arm}", f"{c}{arm}{band}"


def main():
    hgnc = pd.read_table(HGNC_PATH, low_memory=False)
    hgnc = hgnc[hgnc["status"] == "Approved"].copy()
    parsed = hgnc["location"].apply(parse_cytoband)
    hgnc["chr"] = [p[0] for p in parsed]
    hgnc["arm"] = [p[1] for p in parsed]
    hgnc["band"] = [p[2] for p in parsed]

    sym_map, prev_map, alias_map = {}, {}, {}
    for _, r in hgnc.iterrows():
        if pd.isna(r["chr"]):
            continue
        rec = (r["symbol"], r["chr"], r["arm"], r["band"])
        sym_map[str(r["symbol"])] = rec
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

    pc = hgnc[(hgnc["locus_group"] == "protein-coding gene") & hgnc["band"].notna()]
    bg_band = pc["band"].value_counts().to_dict()
    bg_chr = pc["chr"].value_counts().to_dict()
    N_pc = len(pc)

    ecotypes = pd.read_table(LYMPH_DIR / "ecotypes.txt")
    eco_map = ecotypes.set_index("ID")["Ecotype"].to_dict()

    rows = []
    for f in sorted(LYMPH_DIR.glob("*__gene_info.txt")):
        ct = f.name.split("__")[0]
        df = pd.read_table(f)
        for _, r in df.iterrows():
            g = str(r["Gene"])
            st = str(r["State"])
            sid = f"{ct}_{st}"
            rec = None
            for cand in [g, g.replace(".", "-")]:
                rec = sym_map.get(cand) or prev_map.get(cand) or alias_map.get(cand)
                if rec:
                    break
            rows.append(
                dict(
                    ID=sid,
                    CellType=ct,
                    State=st,
                    Ecotype=eco_map.get(sid, "Unassigned"),
                    Gene=g,
                    chr=rec[1] if rec else None,
                    arm=rec[2] if rec else None,
                    band=rec[3] if rec else None,
                )
            )
    df_g = pd.DataFrame(rows)
    print(
        f"Lymphoma EcoTyper genes mapped: {df_g['band'].notna().sum()}/{len(df_g)} ({100 * df_g['band'].notna().mean():.1f}%)"
    )

    enr = []
    sex = []
    for (sid, ce), grp in df_g.groupby(["ID", "Ecotype"]):
        m = grp[grp["band"].notna()]
        n_st = len(m)
        if n_st < 3:
            continue
        for b, k in m["band"].value_counts().items():
            if k < 3:
                continue
            M = bg_band.get(b, 0)
            if M == 0:
                continue
            M_eff = max(M, int(k))
            N_eff = max(N_pc, M_eff + n_st)
            _, p = fisher_exact(
                [[int(k), int(n_st - k)], [int(M_eff - k), int(N_eff - M_eff - (n_st - k))]],
                alternative="greater",
            )
            enr.append(
                dict(
                    ID=sid,
                    Ecotype=ce,
                    band=b,
                    k=int(k),
                    n=n_st,
                    pct=round(100 * k / n_st, 1),
                    bg=M,
                    FE=round((k / n_st) / (M_eff / N_eff), 2),
                    p=p,
                    genes=", ".join(sorted(m.loc[m["band"] == b, "Gene"].unique())[:10]),
                )
            )
        for sc in ["chrY", "chrX"]:
            k = int((m["chr"] == sc).sum())
            if k >= 2:
                M = bg_chr.get(sc, 0)
                M_eff = max(M, k)
                N_eff = max(N_pc, M_eff + n_st)
                _, p = fisher_exact(
                    [[k, n_st - k], [M_eff - k, N_eff - M_eff - (n_st - k)]], alternative="greater"
                )
                if p < 0.05:
                    sex.append(
                        dict(
                            ID=sid,
                            Ecotype=ce,
                            chr=sc,
                            k=k,
                            n=n_st,
                            pct=round(100 * k / n_st, 1),
                            bg=M,
                            FE=round((k / n_st) / (M_eff / N_eff), 2),
                            p=p,
                            genes=", ".join(sorted(m.loc[m["chr"] == sc, "Gene"].unique())[:12]),
                        )
                    )
    df_e = pd.DataFrame(enr).sort_values("p")
    _, df_e["fdr"], _, _ = multipletests(df_e["p"].to_numpy(), method="fdr_bh")
    df_e.to_csv(OUT_DIR / "v3b_lymphoma_cytoband_enrichment.tsv", sep="\t", index=False)
    df_s = pd.DataFrame(sex).sort_values("p") if sex else pd.DataFrame()
    df_s.to_csv(OUT_DIR / "v3b_lymphoma_sex_chr_enrichment.tsv", sep="\t", index=False)

    pd.set_option("display.width", 240)
    print("\nCytoband enrichments in lymphoma states")
    print(df_e[df_e["fdr"] < 0.05].head(25).to_string(index=False))
    print("\nSex-chromosome enrichment in lymphoma states")
    print(df_s.to_string(index=False) if len(df_s) else "None.")


if __name__ == "__main__":
    main()
