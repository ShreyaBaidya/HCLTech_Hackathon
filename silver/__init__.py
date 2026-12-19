"""
silver/
──────
Silver layer for PolicyFlow.

Responsibilities
────────────────
* Normalize schema-mapped Bronze records (whitespace, missing tokens,
  numeric premium parsing, regional date parsing, policy_type casing).
* Validate business rules from config/validation_rules.json.
* Deduplicate policy records on the configured business key.
* Quarantine invalid records with machine-readable rejection reasons.
* Orchestrate everything in a single, deterministic pipeline.

The package intentionally does NOT contain:
* Gold layer / MySQL loading.
* ML anomaly detection (owned by anomaly_detection.py; the Silver output
  is its designed input).

Public API
──────────
run_silver_pipeline      Core Bronze-mapped -> Silver transformation.
run_silver_from_csv      Bronze ingest + schema mapping + Silver in one call.
run_silver_for_input_dir Convenience runner over data/input/ regional CSVs.
"""

from .pipeline import (
    run_silver_pipeline,
    run_silver_from_csv,
    run_silver_for_input_dir,
    write_silver_outputs,
)

from .normalizer import normalize_dataframe, load_normalization_config
from .validator import validate_dataframe, load_validation_rules
from .deduplicator import deduplicate_dataframe, load_deduplication_config
from .quarantine import build_quarantine, build_rejection_report

__all__ = [
    "run_silver_pipeline",
    "run_silver_from_csv",
    "run_silver_for_input_dir",
    "write_silver_outputs",
    "normalize_dataframe",
    "load_normalization_config",
    "validate_dataframe",
    "load_validation_rules",
    "deduplicate_dataframe",
    "load_deduplication_config",
    "build_quarantine",
    "build_rejection_report",
]
