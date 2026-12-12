"""EchoAudit: Source-fidelity auditing, hierarchical probabilistic weighting, purification, and searchable grading catalog for bulk and spatial TME signatures."""

__version__ = "1.4.0"

from . import benchmark  # three tests on physical RNA mixtures (echoaudit test)
from .metrics import (
    DEFAULT_LINEAGES,
    molecular_majority_threshold,
    mass_action_threshold,
    molecular_ownership_share,
    molecular_majority_margin_log2,
    mass_action_margin_log2,
    exact_shapley_shares,
    audit_signature_on_pseudobulk,
)
from .auditor import (
    EchoAuditThresholds,
    grade_signature_row,
    grade_signature_table,
    cytoband_enrichment_screen,
)
from .catalog import (
    load_catalog,
    lookup_signature,
    catalog_summary,
)
from .echopurge import (
    EchoPurgeThresholds,
    echopurge_signature,
    echopurge_signature_catalog,
    flag_within_lineage_collapse,
    scale_rows_floor_aware,
    nmf_predict_kl,
    floor_aware_nmf_recovery_qc,
    lineage_presence_gate,
    dual_gated_nmf_recovery_qc,
)
from .cox import (
    prepare_strata_index,
    stratified_breslow_cox,
    non_parent_donor_cox_reattribution,
)
from .probabilistic import (
    FINE12_TO_BROAD,
    FINE12_MULTI_SIBLING,
    infer_compartment_fractions,
    compute_mass_action_posterior,
    load_fine12_sibling_posteriors,
    compute_hierarchical_fine12_posterior,
    score_probabilistic_signature,
    score_probabilistic_catalog,
    score_hierarchical_fine12_signature,
)

# Plain-English aliases aligned with single-toolkit EchoAudit API
purify_signature = echopurge_signature
purify_catalog = echopurge_signature_catalog
gated_nmf_recovery = dual_gated_nmf_recovery_qc

__all__ = [
    "__version__",
    "DEFAULT_LINEAGES",
    "molecular_majority_threshold",
    "mass_action_threshold",
    "molecular_ownership_share",
    "molecular_majority_margin_log2",
    "mass_action_margin_log2",
    "exact_shapley_shares",
    "audit_signature_on_pseudobulk",
    "EchoAuditThresholds",
    "grade_signature_row",
    "grade_signature_table",
    "cytoband_enrichment_screen",
    "load_catalog",
    "lookup_signature",
    "catalog_summary",
    "EchoPurgeThresholds",
    "echopurge_signature",
    "echopurge_signature_catalog",
    "purify_signature",
    "purify_catalog",
    "flag_within_lineage_collapse",
    "scale_rows_floor_aware",
    "nmf_predict_kl",
    "floor_aware_nmf_recovery_qc",
    "lineage_presence_gate",
    "dual_gated_nmf_recovery_qc",
    "gated_nmf_recovery",
    "prepare_strata_index",
    "stratified_breslow_cox",
    "non_parent_donor_cox_reattribution",
    "FINE12_TO_BROAD",
    "FINE12_MULTI_SIBLING",
    "infer_compartment_fractions",
    "compute_mass_action_posterior",
    "load_fine12_sibling_posteriors",
    "compute_hierarchical_fine12_posterior",
    "score_probabilistic_signature",
    "score_probabilistic_catalog",
    "score_hierarchical_fine12_signature",
]
