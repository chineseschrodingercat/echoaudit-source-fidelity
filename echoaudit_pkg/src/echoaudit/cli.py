"""Command-line interface for EchoAudit & EchoPurge."""
from __future__ import annotations

import argparse
import sys
import time

import pandas as pd

from . import __version__
from .auditor import grade_signature_table
from .catalog import DEFAULT_DISPLAY_COLS, catalog_summary, lookup_signature
from .demo_data import run_builtin_demo
from .echopurge import EchoPurgeThresholds, echopurge_signature_catalog
from .io_utils import load_reference_table, load_signatures_tsv
from .probabilistic import (
    FINE12_MULTI_SIBLING,
    compute_hierarchical_fine12_posterior,
    compute_mass_action_posterior,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="echoaudit",
        description="EchoAudit: Source-fidelity auditing, purification, and searchable catalog for bulk and spatial TME signatures",
    )
    p.add_argument("--version", action="version", version=f"echoaudit {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run built-in self-contained verification demo")
    p_demo.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    p_lookup = sub.add_parser("lookup", help="Query the bundled 522-signature EchoAudit graded catalog")
    p_lookup.add_argument("query", nargs="?", default=None, help="Signature name substring (optional)")
    p_lookup.add_argument("--library", default=None, help="Filter by library substring")
    p_lookup.add_argument("--parent", default=None, help="Filter by named parent lineage (e.g., T_NK, myeloid, stroma, B, Neutrophil)")
    p_lookup.add_argument("--grade", default=None, help="Filter by grade (A, B, C, D, EXEMPT, or full grade label)")
    p_lookup.add_argument("--exact", action="store_true", help="Require exact case-insensitive match for query")
    p_lookup.add_argument("--summary", action="store_true", help="Print per-library summary instead of signature rows")
    p_lookup.add_argument("--out", default=None, help="Optional TSV output path for matched records")

    p_grade = sub.add_parser("grade", help="Assign deterministic 4-axis EchoAudit deployment grades to a metrics TSV")
    p_grade.add_argument("--input", required=True, help="Input TSV with signature audit metrics")
    p_grade.add_argument("--out", required=True, help="Output grade card TSV path")

    p_purge = sub.add_parser("purify", aliases=["purge"], help="Purify gene signatures using the EchoAudit cancer-expression and single-cell specificity reference")
    p_purge.add_argument("--signatures", required=True, help="Input long-format TSV (sig_id, gene, named_parent)")
    p_purge.add_argument("--reference", required=True, help="Gene-level reference TSV/TSV.GZ (e.g., echopurge_reference_table_loco.tsv.gz)")
    p_purge.add_argument("--out", required=True, help="Output purified signature report TSV")
    p_purge.add_argument("--depmap-max", type=float, default=1.0, help="Max pure-carcinoma median log2(TPM+1) (default: 1.0)")
    p_purge.add_argument("--use-dna-cn-filter", action="store_true", help="Enable optional cis DNA-CN rho gene filter (default: diagnostic only)")
    p_purge.add_argument("--cn-rho-max", type=float, default=0.35, help="Max cis DNA-CN Spearman rho when --use-dna-cn-filter is set (default: 0.35)")
    p_purge.add_argument("--sc-ratio-min", type=float, default=2.0, help="Min symmetric lineage-vs-max-other ratio (default: 2.0)")
    p_purge.add_argument("--mol-share-min", type=float, default=0.25, help="Min expected bulk molecular share (default: 0.25)")

    p_weight = sub.add_parser("weight", help="Compute mass-action gene weights (Coarse-6 or Hierarchical Fine-12)")
    p_weight.add_argument("--signatures", required=True, help="Input long-format TSV (sig_id, gene, named_parent); named_parent accepts Coarse-6 (T_NK, myeloid, stroma, B, Neutrophil) or Fine-12 (CD8_T, CD4_T, NK, Macrophage, DC, Mast, Fibroblast, Endothelial, B_cell, Plasma)")
    p_weight.add_argument("--reference", required=True, help="Gene-level reference TSV/TSV.GZ (e.g., echopurge_reference_table_loco.tsv.gz)")
    p_weight.add_argument("--out", required=True, help="Output gene-level posterior weights TSV")
    p_weight.add_argument("--gamma", type=float, default=2.0, help="Posterior weighting exponent gamma (default: 2.0)")
    p_weight.add_argument("--depmap-col", default="DepMapTrain_q90_log2TPM", help="DepMap malignant envelope column (default: DepMapTrain_q90_log2TPM)")

    p_test = sub.add_parser("test", help="Test a gene set for presence, abundance and sublineage on physical RNA mixtures with known inputs")
    p_test.add_argument("--genes", default=None, help="Comma-separated gene symbols")
    p_test.add_argument("--genes-file", default=None, help="Text file with one gene symbol per line")
    p_test.add_argument("--parent", required=True, help="Parent lineage: T_NK, myeloid, stroma, B, or Neutrophil, Mast, Plasma (absent from every mixture)")
    p_test.add_argument("--sublineage", default=None, help="Optional sublineage, e.g. Treg, CD8_T, NK, Macrophage, DC, Fibroblast, Endothelial")
    p_test.add_argument("--dream-dir", required=True, help="Folder with GSE199324_symbol_tpm.csv.gz and dream_props_S7_S8_13ct.tsv")
    p_test.add_argument("--out", default=None, help="Optional TSV path for the full result table")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.perf_counter()

    if args.command == "demo":
        res = run_builtin_demo(seed=args.seed)
        print("Source grades for the example panels")
        cols = ["sig_id", "named_parent", "med_parent_shap_pct", "top_med_lineage", "DepMap_899_med_log2TPM", "DepMap_med_cis_DNA_CN_rho", "EchoAudit_Grade"]
        print(res["grade_card"][cols].to_string(index=False))
        print("\nGene retention and estimated parent share")
        print(res["echopurge_summary"][["sig_id", "EchoPurge_status", "n_raw", "n_purified", "post_EchoPurge_parent_shap_pct"]].to_string(index=False))
        print("\nRecovery on simulated data with omitted populations")
        print("Without a signal floor")
        print(res["orig_nmf_qc"].to_string(index=False))
        print("With a signal floor")
        print(res["floor_nmf_qc"].to_string(index=False))
        print(f"\nDemo completed in {time.perf_counter() - t0:.2f}s.")
        return 0

    if args.command == "lookup":
        if args.summary:
            df_out = catalog_summary()
            print(df_out.to_string(index=False))
        else:
            df_out = lookup_signature(
                args.query,
                library=args.library,
                parent=args.parent,
                grade=args.grade,
                exact=bool(args.exact),
            )
            cols = [c for c in DEFAULT_DISPLAY_COLS if c in df_out.columns]
            print(f"Matched {len(df_out)} of 522 signatures:")
            if len(df_out):
                print(df_out[cols].head(50).to_string(index=False))
                if len(df_out) > 50:
                    print(f"... ({len(df_out) - 50} additional rows; pass --out to write full table)")
        if args.out:
            df_out.to_csv(args.out, sep="\t", index=False)
            print(f"Saved -> {args.out}")
        return 0

    if args.command == "grade":
        df = pd.read_table(args.input)
        graded = grade_signature_table(df)
        graded.to_csv(args.out, sep="\t", index=False)
        print(f"Graded {len(graded)} signatures in {time.perf_counter() - t0:.2f}s -> {args.out}")
        print(graded["EchoAudit_Grade"].value_counts().to_string())
        return 0

    if args.command in ("purge", "purify"):
        sig_genes, sig_parents = load_signatures_tsv(args.signatures)
        ref_df = load_reference_table(args.reference)
        thr = EchoPurgeThresholds(
            depmap_med_max=args.depmap_max,
            use_dna_cn_filter=bool(args.use_dna_cn_filter),
            cis_dna_cn_rho_max=args.cn_rho_max,
            sc_sym_ratio_min=args.sc_ratio_min,
            mol_share_min=args.mol_share_min,
        )
        out_df, _, col_df = echopurge_signature_catalog(sig_genes, sig_parents, ref_df, thresholds=thr)
        out_df.to_csv(args.out, sep="\t", index=False)
        counts = out_df["EchoPurge_status"].value_counts().to_dict()
        print(f"EchoPurge processed {len(out_df)} signatures in {time.perf_counter() - t0:.2f}s -> {args.out}")
        print(f"Status summary: {counts}; collapse warnings: {len(col_df)} pairs")
        return 0

    if args.command == "weight":
        import numpy as np
        import warnings

        if not np.isfinite(args.gamma) or args.gamma <= 0:
            raise ValueError("--gamma must be finite and positive")
        sig_genes, sig_parents = load_signatures_tsv(args.signatures)
        ref_df = load_reference_table(args.reference)
        post_cache = {}
        rows = []
        for sid, genes in sig_genes.items():
            par = sig_parents[sid]
            if par not in post_cache:
                if par in FINE12_MULTI_SIBLING:
                    post_cache[par] = compute_hierarchical_fine12_posterior(ref_df, par, depmap_col=args.depmap_col)
                else:
                    post_cache[par] = compute_mass_action_posterior(ref_df, par, depmap_col=args.depmap_col)
            w_ser = post_cache[par]
            w_raw = np.array([float(w_ser.get(g, 0.0)) for g in genes], dtype=np.float64)
            w_pow = np.power(np.clip(w_raw, 0.0, 1.0), float(args.gamma))
            mass = w_pow.sum()
            if not np.isfinite(mass):
                raise ValueError(f"Nonfinite posterior mass for {sid}")
            if mass <= 1e-12:
                warnings.warn(f"{sid} has no usable posterior mass. Using uniform weights.",
                              RuntimeWarning, stacklevel=2)
                w_norm = np.ones_like(w_pow) / len(w_pow)
            else:
                w_norm = w_pow / mass
            for g, wr, wn in zip(genes, w_raw, w_norm):
                rows.append({
                    "sig_id": sid,
                    "named_parent": par,
                    "gene": g,
                    "posterior_weight": wr,
                    "normalized_weight": wn,
                    "gamma": float(args.gamma),
                })
        out_df = pd.DataFrame(rows)
        out_df.to_csv(args.out, sep="\t", index=False)
        print(f"Computed posterior weights for {len(sig_genes)} signatures ({len(out_df)} gene entries) in {time.perf_counter() - t0:.2f}s -> {args.out}")
        return 0

    if args.command == "test":
        from .benchmark import run_three_tests

        if bool(args.genes) == bool(args.genes_file):
            raise SystemExit("give exactly one of --genes and --genes-file")
        if args.genes:
            genes = args.genes.split(",")
        else:
            with open(args.genes_file, encoding="utf-8") as handle:
                genes = [line.split()[0] for line in handle if line.strip() and not line.startswith("#")]
        report = run_three_tests(genes, args.parent, dream_dir=args.dream_dir, sublineage=args.sublineage)
        for line in report.summary():
            print(line)
        if args.out:
            report.to_frame().to_csv(args.out, sep="\t", index=False)
            print(f"Saved -> {args.out}")
        print(f"Three tests completed in {time.perf_counter() - t0:.2f}s.")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
