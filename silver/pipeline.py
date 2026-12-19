"""
silver/pipeline.py
───────────────────
Silver-layer orchestration for PolicyFlow.

Integration path
────────────────
Regional CSV -> bronze.ingest_csv -> schema_mapping.map_schema
            -> silver normalization -> validation -> deduplication
            -> silver_data / quarantine_data / duplicate_data.

Design rules
────────────
* Bronze and schema mapping outputs are reused as-is; files are never
  re-ingested inside the Silver pipeline.
* Region, source file, batch id and csv_line lineage are preserved on
  every output record.
* The module is independent of the Streamlit dashboard, the Gold layer,
  MySQL loading and ML anomaly detection. Its silver_data output is the
  documented integration surface for anomaly_detection.detect_anomalies.
* Processing is deterministic: batch content, dedup retention and reason
  codes depend only on the input data and the JSON configs. Timestamps
  can be injected by callers (tests) for full reproducibility.

Public API
──────────
run_silver_pipeline(batches, ...) -> dict with keys
    silver_data, quarantine_data, duplicate_data, rejected_data,
    silver_metadata, rejection_report
run_silver_from_csv(file_path, region, ...) -> same result dict
run_silver_for_input_dir(input_dir=None) -> same result dict
write_silver_outputs(result, base_dir=None) -> output file paths
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Union

import pandas as pd

from .deduplicator import (
    DISPOSITION_COL,
    deduplicate_dataframe,
    load_deduplication_config,
)
from .normalizer import normalize_dataframe, load_normalization_config
from .quarantine import build_quarantine, build_rejection_report
from .validator import (
    REASON_CODES_COL,
    REASON_MESSAGES_COL,
    validate_dataframe,
    load_validation_rules,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "input"

# Regional files expected by the hackathon dataset (see README).
REGIONAL_FILES = [
    ("England_Policies.csv", "England"),
    ("Scotland_Policies.csv", "Scotland"),
    ("Wales_Policies.csv", "Wales"),
]

Batch = tuple[pd.DataFrame, dict]
Batches = Union[Batch, Iterable[Batch]]


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def run_silver_pipeline(
    batches: Batches,
    *,
    normalization_config_path: Optional[str] = None,
    validation_rules_path: Optional[str] = None,
    deduplication_config_path: Optional[str] = None,
    normalization_config: Optional[dict] = None,
    validation_rules: Optional[dict] = None,
    deduplication_config: Optional[dict] = None,
    processed_at: Optional[datetime] = None,
) -> dict:
    """
    Run the full Silver transformation over one or more mapped batches.

    Parameters
    ----------
    batches : single (mapped_df, metadata) tuple, or an iterable of them
        Each mapped_df is the output of schema_mapping.map_schema and each
        metadata dict the matching bronze.ingest_csv metadata. Multiple
        batches (e.g. the three regions) are combined before validation
        and deduplication so cross-region duplicates are also detected.
    *_config_path / *_config
        Optional overrides for the bundled JSON configs (paths take effect
        only when the corresponding dict override is not supplied).
    processed_at : datetime, optional
        Processing timestamp recorded in silver_metadata and on quarantined
        records. Defaults to now (UTC); inject a fixed value for
        reproducible test runs.

    Returns
    -------
    dict with keys:
        silver_data      Cleaned, normalized, validated, unique records.
        quarantine_data  Invalid records with all rejection reasons.
        duplicate_data   Removed duplicates + retained-record references.
        silver_metadata  Statistics and audit information.
        rejection_report Machine-readable list of rejection entries.
    """
    if processed_at is None:
        processed_at = datetime.now(timezone.utc)

    batch_list = _as_batch_list(batches)
    norm_config = normalization_config or load_normalization_config(
        normalization_config_path
    )
    rules = validation_rules or load_validation_rules(validation_rules_path)
    dedup_config = deduplication_config or load_deduplication_config(
        deduplication_config_path
    )

    combined = pd.concat(
        [frame for frame, _ in batch_list], ignore_index=True
    ) if batch_list else pd.DataFrame()

    # 1. Normalization -------------------------------------------------------
    normalized_df, normalization_report = normalize_dataframe(
        combined, config=norm_config
    )

    # 2. Validation ----------------------------------------------------------
    valid_df, invalid_df, validation_report = validate_dataframe(
        normalized_df, rules=rules, processed_at=processed_at
    )

    # 3. Deduplication (valid records only) ----------------------------------
    silver_df, duplicate_df, dedup_report = deduplicate_dataframe(
        valid_df, config=dedup_config
    )

    # 4. Quarantine -----------------------------------------------------------
    quarantine_df = build_quarantine(invalid_df, processed_at=processed_at)
    rejection_report = build_rejection_report(quarantine_df)

    # 5. Consolidated rejected records ---------------------------------------
    # Benchmark semantics: rejected = quarantined (validation failures) plus
    # duplicate records (reason 'Duplicate policy ID'). Quarantined rows
    # never reach deduplication, so no record is counted twice; retained
    # conflicting business-key collisions stay in silver_data.
    rejected_df = _build_rejected_records(
        quarantine_df, duplicate_df, rules, dedup_config
    )

    # 6. Assemble outputs ----------------------------------------------------
    silver_data = _final_silver_frame(silver_df)
    silver_metadata = _build_metadata(
        batch_list, normalization_report, validation_report, dedup_report,
        quarantine_df, silver_data, processed_at,
        rejected_df=rejected_df,
        duplicate_df=duplicate_df,
        rules=rules,
        config_paths={
            "normalization": str(
                normalization_config_path or PROJECT_ROOT / "config"
                / "silver_normalization.json"
            ),
            "validation_rules": str(
                validation_rules_path or PROJECT_ROOT / "config"
                / "validation_rules.json"
            ),
            "deduplication": str(
                deduplication_config_path or PROJECT_ROOT / "config"
                / "deduplication.json"
            ),
        },
    )

    _log(
        f"Silver pipeline finished | input={silver_metadata['input_record_count']}"
        f" | valid={silver_metadata['valid_record_count']}"
        f" | invalid={silver_metadata['invalid_record_count']}"
        f" | duplicates_removed={silver_metadata['duplicate_record_count']}"
        f" | final_silver={silver_metadata['final_silver_record_count']}"
    )
    return {
        "silver_data": silver_data,
        "quarantine_data": quarantine_df,
        "duplicate_data": duplicate_df,
        "rejected_data": rejected_df,
        "silver_metadata": silver_metadata,
        "rejection_report": rejection_report,
    }


def run_silver_from_csv(
    file_path: str | Path,
    region: str,
    **kwargs: Any,
) -> dict:
    """
    Convenience runner: ingest one regional CSV once, map it once, and run
    the Silver pipeline over the mapped result.

    kwargs are forwarded to run_silver_pipeline (config overrides,
    processed_at, ...). use_semantic defaults to False here because column
    matching quality is unchanged for the regional files (exact aliases)
    while avoiding the optional sentence-transformers model download.
    """
    from bronze import ingest_csv                # lazy: keeps Silver importable
    from schema_mapping import map_schema        # without Bronze deps loaded

    use_semantic = kwargs.pop("use_semantic", False)
    df, metadata = ingest_csv(file_path, region)
    mapped_df, _mapping_report = map_schema(df, metadata,
                                            use_semantic=use_semantic)
    return run_silver_pipeline((mapped_df, metadata), **kwargs)


def run_silver_for_input_dir(
    input_dir: str | Path | None = None,
    **kwargs: Any,
) -> dict:
    """
    Run Bronze -> mapping -> Silver for every regional CSV found in the
    input directory (defaults to data/input/). Missing files are skipped
    with a notice so the function also works in environments without the
    git-ignored datasets.
    """
    directory = Path(input_dir).resolve() if input_dir else DEFAULT_INPUT_DIR
    collected: list[Batch] = []
    for filename, region in REGIONAL_FILES:
        path = directory / filename
        if not path.exists():
            _log(f"Regional file missing, skipping: {path}")
            continue
        from bronze import ingest_csv
        from schema_mapping import map_schema

        use_semantic = kwargs.pop("use_semantic", False)
        df, metadata = ingest_csv(path, region)
        mapped_df, _report = map_schema(df, metadata,
                                        use_semantic=use_semantic)
        collected.append((mapped_df, metadata))
    if not collected:
        raise FileNotFoundError(
            f"No regional CSV files found in '{directory}'. Copy the "
            f"hackathon CSVs there (see README) or call "
            f"run_silver_from_csv directly."
        )
    return run_silver_pipeline(collected, **kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _as_batch_list(batches: Batches) -> list[Batch]:
    """Normalize the accepted batch inputs into a list of (df, metadata)."""
    if batches is None:
        return []
    if isinstance(batches, tuple) and len(batches) == 2 and (
        isinstance(batches[0], pd.DataFrame)
        and isinstance(batches[1], dict)
    ):
        return [batches]
    result: list[Batch] = []
    for item in batches:  # type: ignore[union-attr]
        result.append(_as_batch_list(item)[0])
    return result


def _final_silver_frame(silver_df: pd.DataFrame) -> pd.DataFrame:
    """Drop normalization traceability columns from the clean Silver output."""
    result = silver_df.copy()
    raw_cols = [c for c in result.columns if c.startswith("raw_")]
    if raw_cols:
        result = result.drop(columns=raw_cols)
    return result


def _primary_reason_label(codes_text: Any, rules: dict) -> str:
    """
    Map a '|'-joined machine-readable code list to its benchmark-compatible
    human-readable reason, using the configured label map and precedence.
    """
    labels = rules.get("reason_labels", {})
    precedence = rules.get("reason_precedence", [])
    mapped = [
        labels.get(code, code)
        for code in str(codes_text or "").split("|") if code
    ]
    if not mapped:
        return ""
    for label in precedence:
        if label in mapped:
            return label
    return mapped[0]


def _build_rejected_records(
    quarantine_df: pd.DataFrame,
    duplicate_df: pd.DataFrame,
    rules: dict,
    dedup_config: dict,
) -> pd.DataFrame:
    """
    Consolidated rejected-record output (quarantine + duplicate rejections).

    Each rejected record carries its original columns, lineage, normalized
    premium/date where available, machine-readable reason codes/messages,
    and a single primary 'rejection_reason' label.
    """
    duplicate_label = dedup_config.get(
        "duplicate_reason_label", "Duplicate policy ID"
    )
    parts: list[pd.DataFrame] = []

    if quarantine_df is not None and len(quarantine_df):
        quarantined = quarantine_df.copy()
        codes = quarantined[REASON_CODES_COL] \
            if REASON_CODES_COL in quarantined.columns \
            else pd.Series([""] * len(quarantined), index=quarantined.index)
        quarantined["rejection_reason"] = [
            _primary_reason_label(code, rules) for code in codes
        ]
        parts.append(quarantined)

    removed_duplicates = pd.DataFrame()
    if duplicate_df is not None and len(duplicate_df):
        if DISPOSITION_COL in duplicate_df.columns:
            removed_duplicates = duplicate_df[
                duplicate_df[DISPOSITION_COL] == "removed_duplicate"
            ].copy()
        else:  # annotation columns absent (legacy frames): treat as removed
            removed_duplicates = duplicate_df.copy()
    if len(removed_duplicates):
        duplicates = removed_duplicates.copy()
        for col in (REASON_CODES_COL, REASON_MESSAGES_COL):
            if col not in duplicates.columns:
                duplicates[col] = [""] * len(duplicates)
        duplicates["rejection_reason"] = duplicate_label
        parts.append(duplicates)

    if parts:
        rejected = pd.concat(parts, ignore_index=True)
    else:
        rejected = quarantine_df.iloc[0:0].copy() \
            if quarantine_df is not None else pd.DataFrame()
        rejected["rejection_reason"] = pd.Series(
            index=rejected.index, dtype=object
        )
    if "rejection_reason" not in rejected.columns:
        rejected["rejection_reason"] = [""] * len(rejected)
    return rejected


def _write_frame_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write a Silver output frame with benchmark-formatted values."""
    out = frame.copy()
    if "premium_amount" in out.columns:
        out["premium_amount"] = [
            "" if pd.isna(v) else f"{float(v):.2f}"
            for v in out["premium_amount"]
        ]
    if "start_date" in out.columns:
        out["start_date"] = [
            "" if pd.isna(v) else str(v) for v in out["start_date"]
        ]
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)


def write_silver_outputs(
    result: dict,
    base_dir: str | Path | None = None,
) -> dict:
    """
    Persist the benchmark-facing Silver outputs.

    Files written (all under ``base_dir``, default the repository's data/):
      silver/valid_policies.csv          Final valid Silver records.
      quarantine/invalid_policies.csv    Consolidated rejected records
                                        (validation failures + duplicate
                                        policy ID rejections).
      reports/duplicate_policies.csv    Duplicate audit view.
      reports/processing_summary.json    Statistics and audit metadata.
    """
    import json  # noqa: PLC0415  (kept local; only needed when writing)

    base = Path(base_dir).resolve() if base_dir else PROJECT_ROOT / "data"
    paths = {
        "valid_policies": base / "silver" / "valid_policies.csv",
        "invalid_policies": base / "quarantine" / "invalid_policies.csv",
        "duplicate_policies": base / "reports" / "duplicate_policies.csv",
        "processing_summary": base / "reports" / "processing_summary.json",
    }

    _write_frame_csv(result["silver_data"], paths["valid_policies"])
    _write_frame_csv(result["rejected_data"], paths["invalid_policies"])
    _write_frame_csv(result["duplicate_data"], paths["duplicate_policies"])

    summary = dict(result["silver_metadata"])
    summary["output_files"] = {k: str(v) for k, v in paths.items()}
    paths["processing_summary"].parent.mkdir(
        parents=True, exist_ok=True
    )
    with paths["processing_summary"].open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    return paths


def _build_metadata(
    batch_list: list[Batch],
    normalization_report: dict,
    validation_report: dict,
    dedup_report: dict,
    quarantine_df: pd.DataFrame,
    silver_data: pd.DataFrame,
    processed_at: datetime,
    config_paths: dict,
    *,
    rejected_df: pd.DataFrame | None = None,
    duplicate_df: pd.DataFrame | None = None,
    rules: dict | None = None,
) -> dict:
    input_count = int(sum(meta.get("row_count", len(frame))
                          for frame, meta in batch_list))
    normalized_count = int(normalization_report.get("records_processed", 0))
    valid_count = int(validation_report.get("valid_record_count", 0))
    invalid_count = int(validation_report.get("invalid_record_count", 0))
    duplicate_count = int(dedup_report.get("duplicate_record_count", 0))
    final_count = int(len(silver_data))
    rejected_count = int(len(rejected_df)) if rejected_df is not None \
        else invalid_count + duplicate_count
    _ = rules  # reserved for future label-derived summaries

    reason_distribution = _rejection_reason_distribution(rejected_df)
    region_counts = _region_counts(
        batch_list, silver_data,
        rejected_df if rejected_df is not None
        else quarantine_df.iloc[0:0]
    )

    return {
        "processed_at_utc": processed_at.astimezone(timezone.utc).isoformat(),
        "pipeline_stages": [
            "bronze_ingestion",
            "schema_mapping",
            "silver_normalization",
            "silver_validation",
            "silver_deduplication",
            "silver_quarantine",
            "silver_consolidated_rejection_output",
        ],
        "batches": [
            {
                "batch_id":       meta.get("batch_id", ""),
                "source_region":  meta.get("source_region", ""),
                "source_file":    meta.get("source_file", ""),
                "row_count":      int(meta.get("row_count", len(frame))),
                "file_hash_sha256": meta.get("file_hash_sha256", ""),
                "ingested_at_utc": meta.get("ingested_at_utc", ""),
                "s3_enabled":    meta.get("s3_enabled", None),
                "s3_success":    meta.get("s3_success", None),
            }
            for frame, meta in batch_list
        ],
        "input_record_count": input_count,
        "normalized_record_count": normalized_count,
        "valid_record_count": valid_count,
        "invalid_record_count": invalid_count,
        "duplicate_record_count": duplicate_count,
        "final_silver_record_count": final_count,
        "quarantine_record_count": int(len(quarantine_df)),
        "total_input_record_count": input_count,
        "final_valid_record_count": final_count,
        "total_rejected_record_count": rejected_count,
        "rejected_record_count": rejected_count,
        "rejection_reason_distribution": reason_distribution,
        "region_counts": region_counts,
        "validation_failure_counts_by_reason": validation_report.get(
            "validation_failure_counts_by_reason", {}
        ),
        "duplicate_breakdown": {
            "exact": dedup_report.get("exact_duplicate_count", 0),
            "conflicting": dedup_report.get("conflicting_duplicate_count", 0),
        },
        "duplicate_audit_record_count": dedup_report.get(
            "audit_duplicate_record_count",
            int(len(duplicate_df)) if duplicate_df is not None else 0,
        ),
        "duplicate_rejection_reason": "Duplicate policy ID",
        "deduplication_business_key": dedup_report.get("business_key", []),
        "normalization_report": normalization_report,
        "validation_rules_evaluated": validation_report.get(
            "rules_evaluated", []
        ),
        "config_paths": config_paths,
        "counting_semantics": {
            "records": (
                "normalized == input (Silver never drops rows during "
                "normalization); valid + invalid == normalized; "
                "final_silver == valid - duplicates_removed; "
                "silver + quarantine + duplicates_removed == normalized."
            ),
            "benchmark_totals": (
                "total_input == final_valid + total_rejected; "
                "duplicate rejections are a subset of total_rejected and "
                "each rejected record is counted exactly once (quarantined "
                "rows never enter deduplication; only removed duplicates "
                "enter the consolidated rejected output)."
            ),
            "validation_failure_counts_by_reason": validation_report.get(
                "counting_semantics", ""
            ),
            "duplicates": dedup_report.get("counting_semantics", ""),
        },
    }


def _rejection_reason_distribution(rejected_df: pd.DataFrame | None) -> dict:
    """Count rejected records per benchmark-compatible reason label."""
    if rejected_df is None or rejected_df.empty \
            or "rejection_reason" not in rejected_df.columns:
        return {}
    counts = rejected_df["rejection_reason"].fillna("").value_counts()
    return {str(k): int(v) for k, v in counts.items()}


def _region_counts(
    batch_list: list[Batch],
    silver_df: pd.DataFrame,
    rejected_df: pd.DataFrame,
) -> dict:
    """Per-region input / final-valid / rejected record counts."""
    inputs: dict[str, int] = {}
    for frame, meta in batch_list:
        region = str(meta.get("source_region", "") or "unknown")
        inputs[region] = inputs.get(region, 0) + int(
            meta.get("row_count", len(frame))
        )

    def _count_by_region(frame: pd.DataFrame) -> dict[str, int]:
        if frame is None or frame.empty or "source_region" not in \
                frame.columns:
            return {}
        counts = frame["source_region"].fillna("").astype(str)
        return {str(k): int(v) for k, v in counts.value_counts().items()}

    valid_by_region = _count_by_region(silver_df)
    rejected_by_region = _count_by_region(rejected_df)

    regions = sorted(set(inputs) | set(valid_by_region)
                     | set(rejected_by_region))
    return {
        region: {
            "input_record_count": inputs.get(region, 0),
            "final_valid_record_count": valid_by_region.get(region, 0),
            "rejected_record_count": rejected_by_region.get(region, 0),
        }
        for region in regions
    }


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[silver.pipeline {ts}] {msg}")
