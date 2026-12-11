"""PRE-REGISTRATION STEP (ZERO ACCESS TO GSE199324 EXPRESSION DATA!):
Strictly inspect ONLY catalog metadata (S6 522-signature catalog + S10o Fine-12 mapping + S12b held-out)
to lock exact, unambiguous mappings to the 13 physically pipetted populations in DREAM GSE199324 (S7-S8):
  - Coarse Parents (Task 2): T_NK, myeloid, B, stroma, epithelial (Breast+CRC), plus Neutrophil (physically 0.00% in all 96 mixes!)
  - Intra-CD4 Substates (Task 3A, controlling for Total_CD4 = Naive_CD4 + Memory_CD4 + Tregs):
      Treg, Naive_CD4, Memory_CD4
  - Within-Broad-Compartment Fine Sublineages (Task 3B, controlling for exact Total Parent RNA share):
      CD8_T, CD4_T, NK (ctrl: Total_T_NK)
      Macrophage, Monocyte, DC (ctrl: Total_Myeloid)
      Fibroblast, Endothelial (ctrl: Total_Stroma)

Saves frozen manifest -> results/v10_dream_gse199324/dream_preregistered_signature_map.tsv
"""
from pathlib import Path
import re
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

T = (ROOT / "manuscript_NM" / "tables") if (ROOT / "manuscript_NM" / "tables").exists() else (ROOT / "manuscript" / "tables")
OUT = ROOT / "results" / "v10_dream_gse199324"
OUT.mkdir(parents=True, exist_ok=True)

s6 = pd.read_table(T / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv")
s10o = pd.read_table(T / "Supplementary_Table_S10o_MultiCancer_45Tumors_Hierarchical_Fine12_Audit.tsv")
fine12_map = s10o.groupby("sig_id")["fine_type"].first().to_dict()

strict = s6[s6["strict_cell_type"].astype(bool)].copy()
print(f"Total strict catalog signatures: {len(strict)}")
print("By named_parent:", strict["named_parent"].value_counts().to_dict())

# Deterministic rule-based pre-registration of Intra-CD4 substates (strictly by published signature name!)
def map_intra_cd4(row):
    if row["named_parent"] != "T_NK":
        return None
    sid = str(row["sig_id"])
    sl = sid.lower()
    # 1. Explicit Treg signatures
    if any(k in sl for k in ("treg", "regulatory_t", "regulatory t", "foxp3")):
        return "Treg"
    # 2. Explicit Naive CD4 signatures (must name CD4 AND naive/Tn, excluding CD8!)
    if ("cd4" in sl) and ("cd8" not in sl):
        if re.search(r"\b(naive|naïve|tn)\b", sl):
            return "Naive_CD4"
        if re.search(r"\b(memory|memeory|tm|tcm|tem|temra)\b", sl):
            return "Memory_CD4"
    return None

# Deterministic rule-based pre-registration of Within-Broad-Compartment Fine Sublineages
# Use our ALREADY-FROZEN S10o Fine-12 mapping (from v5/v8!) plus explicit Monocyte naming!
def map_fine_sublineage(row):
    sid = str(row["sig_id"])
    sl = sid.lower()
    par = row["named_parent"]
    f12 = fine12_map.get(sid, None)
    if par == "T_NK":
        if f12 in ("CD8_T", "CD4_T", "NK"):
            return f12
    elif par == "myeloid":
        # Separate Monocyte explicitly where named strictly Monocyte (and not Macrophage)
        if ("monocyte" in sl or "_mono" in sl or "::mono" in sl) and ("macro" not in sl) and ("monocytes.and.macrophages" not in sl):
            return "Monocyte"
        if f12 == "Macrophage":
            # Exclude combined "Monocytes.and.Macrophages" EcoTyper states from pure Macrophage vs Monocyte test
            if "monocytes.and.macrophages" in sl:
                return None
            return "Macrophage"
        if f12 == "DC":
            return "DC"
    elif par == "stroma":
        if f12 in ("Fibroblast", "Endothelial"):
            return f12
    return None

strict["fine12_frozen"] = strict["sig_id"].map(fine12_map)
strict["dream_intra_cd4_target"] = strict.apply(map_intra_cd4, axis=1)
strict["dream_fine_sublineage_target"] = strict.apply(map_fine_sublineage, axis=1)
strict["is_dominated_frozen"] = strict["EchoAudit_Grade"].str.startswith(("GRADE_C", "GRADE_D"))

print("\n=== PRE-REGISTERED INTRA-CD4 SUBSTATES (CONTROLLING FOR EXACT TOTAL CD4 RNA) ===")
cd4_sub = strict[strict["dream_intra_cd4_target"].notna()]
print(cd4_sub.groupby(["dream_intra_cd4_target", "is_dominated_frozen"]).size().unstack(fill_value=0))
print("\nExact pre-locked Intra-CD4 signatures:")
print(cd4_sub[["sig_id", "library", "dream_intra_cd4_target", "EchoAudit_Grade", "fine12_frozen"]].to_string(index=False))

print("\n=== PRE-REGISTERED WITHIN-BROAD FINE SUBLINEAGES (CONTROLLING FOR EXACT BROAD PARENT RNA) ===")
fl_sub = strict[strict["dream_fine_sublineage_target"].notna()]
print(fl_sub.groupby(["named_parent", "dream_fine_sublineage_target", "is_dominated_frozen"]).size().unstack(fill_value=0))

# Also inspect ALL T_NK CD4 signatures we did NOT match to make sure we didn't miss obvious Naive/Memory CD4 sets!
print("\n=== CHECK ALL CD4-NAMED SIGNATURES IN CATALOG (VERIFY ZERO OBVIOUS OMISSIONS) ===")
all_cd4 = strict[(strict["named_parent"] == "T_NK") & (strict["sig_id"].str.lower().str.contains("cd4|treg|th1|th2|th17|tfh"))]
print(all_cd4[["sig_id", "library", "dream_intra_cd4_target", "EchoAudit_Grade"]].to_string(index=False))

strict.to_csv(OUT / "dream_preregistered_signature_map.tsv", sep="\t", index=False)
print(f"\n[LOCKED] Saved pre-registered manifest -> {OUT / 'dream_preregistered_signature_map.tsv'}")
