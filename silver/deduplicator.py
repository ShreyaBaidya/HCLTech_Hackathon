"""
silver/deduplicator.py
───────────────────────
Duplicate detection and deterministic retention for the Silver layer.

Design rules
────────────
* The business key is policy_id (the unique policy identifier documented in
  config/column_mapping.json). A policyholder name is NEVER treated as
  identity: legitimate policies routinely share a customer.
* Comparison happens on normalized values (typed premium, ISO dates,
  trimmed text), never on raw strings.
* Retention is deterministic and based on the ORIGINAL SOURCE ORDER:
  records are ordered by (source_file, numeric csv_line, batch_id) and the
  earliest record per business key is retained. Batch ids are random UUIDs
  and are only a final tie-break, never the primary ordering.
* Only full-payload duplicates of the retained record are rejected from
  the Silver output (benchmark reason 'Duplicate policy ID'). A later
  record sharing the business key but differing in payload ('conflicting'
  duplicate) is RETAINED in silver_data - deleting a legitimate policy that
  merely reuses an identifier would lose real business data - and is
  reported in duplicate_data for audit instead.
* Nothing is ever deleted silently: every duplicate (rejected or retained)
  appears in duplicate_data with duplicate_type, record_disposition, the
  retained record's references and machine-readable reason codes.

Public API
──────────
load_deduplication_config(path=None) -> dict
deduplicate_dataframe(df, config=None, config_path=None)
    -> (unique_df, duplicate_df, report)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ── Paths and constants ─────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "deduplication.json"

DUP_TYPE_COL = "duplicate_type"
RETAINED_BATCH_COL = "retained_batch_id"
RETAINED_LINE_COL = "retained_csv_line"
RETAINED_KEY_COL = "retained_policy_id"
DISPOSITION_COL = "record_disposition"
REASON_CODES_COL = "rejection_reason_codes"
REASON_MESSAGES_COL = "rejection_reason_messages"

DISPOSITION_REMOVED = "removed_duplicate"
DISPOSITION_RETAINED_CONFLICT = "retained_conflicting"


# ─────────────────────────────────────────────────────────────────────────────
# Config loading
# ─────────────────────────────────────────────────────────────────────────────

def load_deduplication_config(path: str | None = None) -> dict:
    """Load deduplication settings (defaults to the bundled config)."""
    config_path = Path(path).resolve() if path else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(
            f"Deduplication config not found at {config_path}"
        )
    with config_path.open(encoding="utf-8") as fh:
        config = json.load(fh)
    _apply_defaults(config)
    return config


def _apply_defaults(config: dict) -> None:
    config.setdefault("business_key", ["policy_id"])
    config.setdefault("exact_match_fields", [
        "policy_id", "customer_id", "customer_name", "policy_type",
        "premium_amount", "start_date", "city",
    ])
    config.setdefault("retention_strategy", "retain_earliest_source_record")
    config.setdefault("reject_conflicting_duplicates", False)
    config.setdefault("duplicate_reason_label", "Duplicate policy ID")
    config.setdefault("duplicate_reason_code",
                      "DUPLICATE_POLICY_ID:policy_id")


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def deduplicate_dataframe(
    df: pd.DataFrame,
    config: dict | None = None,
    config_path: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Deduplicate validated Silver records on the configured business key.

    Parameters
    ----------
    df : pd.DataFrame
        Valid records output by silver.validator.validate_dataframe.
    config / config_path
        Loaded config dict or path to config/deduplication.json.

    Returns
    -------
    unique_df : pd.DataFrame
        Retained records: every record minus rejected exact duplicates.
        Conflicting business-key collisions stay included.
    duplicate_df : pd.DataFrame
        Audit view of every detected duplicate (both rejected exact
        duplicates and retained conflicting ones), annotated with
        duplicate_type ('exact' / 'conflicting'), record_disposition
        ('removed_duplicate' / 'retained_conflicting'), retained-record
        references and rejection reason columns.
    report : dict
        Input/retained/removed counts, exact vs conflicting split and the
        configured business key, retention strategy and counting semantics.
    """
    if config is None:
        config = load_deduplication_config(config_path)
    _apply_defaults(config)

    business_key = list(config["business_key"])
    compare_fields = [
        f for f in config["exact_match_fields"] if f in df.columns
    ]
    reject_conflicting = bool(config.get("reject_conflicting_duplicates",
                                         False))
    dup_code = config.get("duplicate_reason_code",
                          "DUPLICATE_POLICY_ID:policy_id")
    dup_label = config.get("duplicate_reason_label", "Duplicate policy ID")

    if df.empty:
        unique_df = df.iloc[0:0].copy()
        duplicate_df = df.iloc[0:0].copy()
        _add_annotation_columns(duplicate_df)
        report = _report(
            input_count=0, retained_count=0, removed_count=0,
            exact_count=0, conflicting_count=0, audit_rows_count=0,
            business_key=business_key, config=config,
        )
        return unique_df, duplicate_df, report

    key_present = [c for c in business_key if c in df.columns]
    if len(key_present) != len(business_key):
        raise KeyError(
            f"Business key columns {business_key} missing from DataFrame; "
            f"found only {key_present}."
        )

    # Deterministic source order: original source file first, then the
    # numeric csv_line inside that file, then batch id as final tie-break.
    ordered = df.copy()
    ordered["_sort_file"] = (
        ordered["source_file"].astype(str)
        if "source_file" in ordered.columns
        else (ordered["source_region"].astype(str)
              if "source_region" in ordered.columns else "")
    )
    ordered["_sort_line"] = (
        pd.to_numeric(ordered["csv_line"], errors="coerce").fillna(np.inf)
        if "csv_line" in ordered.columns
        else pd.Series(np.arange(len(ordered), dtype=float),
                       index=ordered.index)
    )
    ordered["_sort_batch"] = (
        ordered["batch_id"].astype(str)
        if "batch_id" in ordered.columns else ""
    )
    ordered = ordered.sort_values(
        by=["_sort_file", "_sort_line", "_sort_batch"], kind="stable"
    ).reset_index(drop=True)

    # Single pass in source order: the first record per business key is the
    # retained record; later records are exact duplicates (rejected) or
    # conflicting duplicates (retained, audit-reported).
    retained_records: dict[tuple, dict] = {}
    removed_positions: list[int] = []
    audit_rows: list[dict] = []

    for position, record in enumerate(ordered.to_dict("records")):
        key = tuple(_comparable(record.get(c)) for c in business_key)
        retained = retained_records.get(key)
        if retained is None:
            retained_records[key] = record
            continue

        is_exact = all(
            _comparable(record.get(f)) == _comparable(retained.get(f))
            for f in compare_fields if f not in business_key
        )
        disposition = (
            DISPOSITION_REMOVED
            if (is_exact or reject_conflicting)
            else DISPOSITION_RETAINED_CONFLICT
        )
        if disposition == DISPOSITION_REMOVED:
            removed_positions.append(position)
        audit_rows.append({
            "_position": position,
            DUP_TYPE_COL: "exact" if is_exact else "conflicting",
            DISPOSITION_COL: disposition,
            RETAINED_KEY_COL: retained.get("policy_id", ""),
            RETAINED_LINE_COL: retained.get("csv_line", ""),
            RETAINED_BATCH_COL: retained.get("batch_id", ""),
            REASON_CODES_COL: dup_code,
            REASON_MESSAGES_COL: (
                f"{dup_label}: policy_id '{record.get('policy_id', '')}' "
                f"duplicates the retained record from source_file "
                f"'{retained.get('source_file', record.get('source_file', ''))}' "
                f"csv_line '{retained.get('csv_line', '')}'."
            ),
        })

    keep_mask = np.ones(len(ordered), dtype=bool)
    for position in removed_positions:
        keep_mask[position] = False

    drop_sort = ["_sort_file", "_sort_line", "_sort_batch"]
    unique_df = ordered.loc[keep_mask].drop(columns=drop_sort) \
        .reset_index(drop=True).copy()

    duplicate_df = ordered.loc[[row["_position"] for row in audit_rows]] \
        .drop(columns=drop_sort).reset_index(drop=True).copy()
    if audit_rows:
        annotations = pd.DataFrame(audit_rows).drop(columns=["_position"])
        duplicate_df = pd.concat([duplicate_df, annotations], axis=1)
    else:
        _add_annotation_columns(duplicate_df)

    exact_count = int((duplicate_df[DUP_TYPE_COL] == "exact").sum()) \
        if DUP_TYPE_COL in duplicate_df.columns else 0
    conflicting_count = int(
        (duplicate_df[DUP_TYPE_COL] == "conflicting").sum()
    ) if DUP_TYPE_COL in duplicate_df.columns else 0

    report = _report(
        input_count=int(len(df)),
        retained_count=int(len(unique_df)),
        removed_count=len(removed_positions),
        exact_count=exact_count,
        conflicting_count=conflicting_count,
        audit_rows_count=len(audit_rows),
        business_key=business_key,
        config=config,
    )
    return unique_df, duplicate_df, report


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _comparable(value: Any) -> str:
    """
    Normalize any value into a hashable/comparable string form.

    Numeric values (Python or NumPy scalars) are converted through float()
    so that e.g. np.float64(1500.0) and 1500.0 compare equal regardless of
    the scalar type each code path produced (NumPy 2.x reprs differ).
    Missing values (NaN/NaT/None) compare equal to each other.
    """
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:  # NaN
        return ""
    return repr(round(number, 10))


def _add_annotation_columns(df: pd.DataFrame) -> None:
    """Ensure the audit annotation columns exist, even on empty output."""
    n = len(df)
    for col in (DUP_TYPE_COL, RETAINED_BATCH_COL, RETAINED_LINE_COL,
                RETAINED_KEY_COL, DISPOSITION_COL, REASON_CODES_COL,
                REASON_MESSAGES_COL):
        df[col] = [""] * n if n else pd.Series(index=df.index, dtype=object)


def _report(
    *,
    input_count: int,
    retained_count: int,
    removed_count: int,
    exact_count: int,
    conflicting_count: int,
    audit_rows_count: int,
    business_key: list[str],
    config: dict,
) -> dict:
    return {
        "input_record_count": input_count,
        "retained_record_count": retained_count,
        "unique_record_count": retained_count,
        "duplicate_record_count": removed_count,
        "audit_duplicate_record_count": audit_rows_count,
        "exact_duplicate_count": exact_count,
        "conflicting_duplicate_count": conflicting_count,
        "retained_conflicting_record_count": conflicting_count,
        "business_key": business_key,
        "retention_strategy": config.get(
            "retention_strategy", "retain_earliest_source_record"
        ),
        "counting_semantics": (
            "duplicate_record_count counts REJECTED records only (exact "
            "full-payload duplicates of the retained record); conflicting "
            "business-key collisions are retained in the Silver output and "
            "reported separately in duplicate_data. audit_duplicate_record"
            "_count == exact + conflicting audit rows."
        ),
    }
