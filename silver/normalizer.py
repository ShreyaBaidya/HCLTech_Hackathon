"""
silver/normalizer.py
─────────────────────
Data normalization component of the PolicyFlow Silver layer.

Design rules
────────────
* Only transformations supported by repository evidence are applied.
* Values are trimmed, internal whitespace collapsed, and missing tokens
  ("", "n/a", "nan", ...) standardised to missing (NaN).
* premium_amount is parsed to float, accepting the formats documented in
  test_pipeline.py: plain integers/decimals, comma thousand separators and
  a leading GBP symbol. Unparseable premiums become NaN - never a fake
  number - and the original string is preserved in raw_premium_amount.
* start_date is parsed with the documented regional formats (ISO 8601,
  DD/MM/YYYY, DD-MM-YYYY, DD Mon YYYY) and emitted as ISO 8601 strings.
  Unparseable dates become NaN and the original string is preserved in
  raw_start_date.
* policy_type casing is standardised through an explicit, configurable
  value map. Unknown policy types are preserved unchanged (trimmed) and
  reported - never invented.
* Already standardized values pass through unchanged.
* Everything is configurable through config/silver_normalization.json.

Public API
──────────
load_normalization_config(path=None) -> dict
normalize_dataframe(df, config=None, config_path=None)
    -> (normalized_df, normalization_report)
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

# ── Paths and constants ─────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "silver_normalization.json"

# Default text fields (canonical schema fields that stay strings).
DEFAULT_TEXT_FIELDS = ["policy_id", "customer_id", "customer_name",
                       "policy_type", "city"]

# Missing tokens mirror bronze.py's profiling tokens for consistency.
DEFAULT_MISSING_TOKENS = ["", "n/a", "na", "nan", "null", "none", "nil"]

# Columns injected by Bronze / schema mapping: never normalized as data.
INJECTED_COLUMNS = {"csv_line", "batch_id", "source_file", "source_region"}

# Traceability columns created by this module.
RAW_PREMIUM_COL = "raw_premium_amount"
RAW_DATE_COL = "raw_start_date"

_INTERNAL_WS_RE = re.compile(r"\s+")


# ─────────────────────────────────────────────────────────────────────────────
# Config loading
# ─────────────────────────────────────────────────────────────────────────────

def load_normalization_config(path: str | None = None) -> dict:
    """Load normalization settings, falling back to the bundled defaults."""
    config_path = Path(path).resolve() if path else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(
            f"Normalization config not found at {config_path}"
        )
    with config_path.open(encoding="utf-8") as fh:
        config = json.load(fh)
    _apply_config_defaults(config)
    return config


def _apply_config_defaults(config: dict) -> None:
    config.setdefault("missing_tokens", list(DEFAULT_MISSING_TOKENS))
    config.setdefault("text_fields", list(DEFAULT_TEXT_FIELDS))
    config.setdefault("collapse_internal_whitespace", True)
    config.setdefault("premium_amount", {})
    config.setdefault("start_date", {})
    config.setdefault("policy_type", {})
    config["premium_amount"].setdefault("currency_symbols", ["\u00a3"])
    config["premium_amount"].setdefault("thousands_separators", [","])
    config["premium_amount"].setdefault("keep_raw_column", True)
    config["start_date"].setdefault(
        "input_formats",
        ["%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%d %B %Y"],
    )
    config["start_date"].setdefault("output_format", "%Y-%m-%d")
    config["start_date"].setdefault("keep_raw_column", True)
    config["policy_type"].setdefault("value_map", {})
    config["policy_type"].setdefault("case_insensitive", True)


# ─────────────────────────────────────────────────────────────────────────────
# Value-level helpers
# ─────────────────────────────────────────────────────────────────────────────

def is_missing_token(value: Any, tokens: list[str]) -> bool:
    """True when value is NaN/None or a (case-insensitive) missing token."""
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    try:
        text = str(value).strip().lower()
    except Exception:  # noqa: BLE001
        return False
    return text in {t.strip().lower() for t in tokens}


def clean_text(value: Any, *, collapse_whitespace: bool) -> Optional[str]:
    """Trim, and optionally collapse internal whitespace. None when missing."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value)
    if collapse_whitespace:
        text = _INTERNAL_WS_RE.sub(" ", text)
    return text.strip()


def parse_premium(value: Any, spec: dict) -> Optional[float]:
    """
    Parse a premium value to float.

    Handles plain integers/decimals, comma thousand separators, currency
    symbols and surrounding whitespace. Returns None for missing tokens and
    for anything unparseable (e.g. "ABC") - invalid input is never silently
    turned into a number.
    """
    symbols = set(spec.get("currency_symbols", []))
    separators = set(spec.get("thousands_separators", []))

    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value)
    for ch in symbols:
        text = text.replace(ch, "")
    for ch in separators:
        text = text.replace(ch, "")
    text = text.replace(" ", "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_date(value: Any, spec: dict) -> Optional[str]:
    """
    Parse a regional date string into the configured output format.

    Formats are tried in the configured order (day-first interpretation for
    slash/dash dates follows the regional evidence in test_pipeline.py).
    Returns None for missing tokens and for unparseable dates.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, datetime):
        return value.strftime(spec.get("output_format", "%Y-%m-%d"))
    if not isinstance(value, str):
        value = str(value)

    text = _INTERNAL_WS_RE.sub(" ", value).strip()
    if not text:
        return None

    for fmt in spec.get("input_formats", []):
        try:
            parsed = datetime.strptime(text, fmt)
        except ValueError:
            continue
        return parsed.strftime(spec.get("output_format", "%Y-%m-%d"))
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def normalize_dataframe(
    df: pd.DataFrame,
    config: dict | None = None,
    config_path: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Normalize a schema-mapped Bronze DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Output of schema_mapping.map_schema (all values strings).
    config / config_path
        Either an already-loaded config dict or a path to a JSON config.
        When both are None the bundled config/silver_normalization.json is
        used.

    Returns
    -------
    normalized_df : pd.DataFrame
        Copy of the input with normalized values. Numeric premium and ISO
        start_date columns; raw_premium_amount / raw_start_date traceability
        columns added when keep_raw_column is enabled.
    report : dict
        Normalization statistics (see README Silver section).
    """
    if config is None:
        config = load_normalization_config(config_path)
    _apply_config_defaults(config)

    out = df.copy()
    tokens = config["missing_tokens"]
    collapse = bool(config.get("collapse_internal_whitespace", True))

    report: dict[str, Any] = {
        "records_processed": int(len(out)),
        "whitespace_trimmed_cells": 0,
        "missing_values_standardized": {},
        "raw_traceability_columns": [],
        "policy_type_unknown_values": [],
    }

    # ── Text fields ────────────────────────────────────────────────────────
    for field in list(config["text_fields"]):
        if field not in out.columns:
            continue
        cleaned, trimmed, missing = _normalize_text_column(
            out[field], tokens=tokens, collapse=collapse
        )
        out[field] = cleaned
        report["whitespace_trimmed_cells"] += trimmed
        if missing:
            report["missing_values_standardized"][field] = missing

    # ── Unmapped extra source columns: trim only (no semantic change) ───────
    handled = (
        set(config["text_fields"])
        | INJECTED_COLUMNS
        | {"premium_amount", "start_date"}
    )
    for col in out.columns:
        if col in handled or col.startswith("raw_"):
            continue
        cleaned, trimmed, missing = _normalize_text_column(
            out[col], tokens=tokens, collapse=False
        )
        out[col] = cleaned
        report["whitespace_trimmed_cells"] += trimmed

    # ── premium_amount ─────────────────────────────────────────────────────
    premium_spec = config["premium_amount"]
    if "premium_amount" in out.columns:
        raw = out["premium_amount"]
        if premium_spec.get("keep_raw_column", True):
            out[RAW_PREMIUM_COL] = raw
            report["raw_traceability_columns"].append(RAW_PREMIUM_COL)
        parsed = raw.apply(lambda v: parse_premium(v, premium_spec))
        invalid_mask = raw.apply(
            lambda v: not is_missing_token(v, tokens)
        ) & parsed.isna()
        out["premium_amount"] = parsed
        report["premium_amount"] = {
            "parsed_count": int(parsed.notna().sum()),
            "invalid_count": int(invalid_mask.sum()),
        }

    # ── start_date ─────────────────────────────────────────────────────────
    date_spec = config["start_date"]
    if "start_date" in out.columns:
        raw = out["start_date"]
        if date_spec.get("keep_raw_column", True):
            out[RAW_DATE_COL] = raw
            report["raw_traceability_columns"].append(RAW_DATE_COL)
        parsed = raw.apply(lambda v: parse_date(v, date_spec))
        invalid_mask = raw.apply(
            lambda v: not is_missing_token(v, tokens)
        ) & parsed.isna()
        out["start_date"] = parsed
        report["start_date"] = {
            "parsed_count": int(parsed.notna().sum()),
            "invalid_count": int(invalid_mask.sum()),
            "output_format": date_spec.get("output_format", "%Y-%m-%d"),
        }

    # ── policy_type standardisation ─────────────────────────────────────────
    type_spec = config["policy_type"]
    value_map = type_spec.get("value_map", {})
    if "policy_type" in out.columns and value_map:
        lookup = {
            (k.lower() if type_spec.get("case_insensitive", True) else k): v
            for k, v in value_map.items()
        }
        remapped = 0
        unknown: list[str] = []
        unknown_seen: set[str] = set()

        def _standardize(value: Any) -> Any:
            nonlocal remapped
            if value is None or (isinstance(value, float) and np.isnan(value)):
                return np.nan
            key = str(value).strip()
            probe = key.lower() if type_spec.get("case_insensitive", True) else key
            if probe in lookup:
                mapped = lookup[probe]
                if mapped != key:
                    remapped += 1
                return mapped
            if key and key not in unknown_seen:
                unknown_seen.add(key)
                unknown.append(key)
            return key

        out["policy_type"] = out["policy_type"].apply(_standardize)
        report["policy_type"] = {
            "remapped_count": remapped,
            "unknown_values": unknown,
        }
        report["policy_type_unknown_values"] = unknown
    else:
        report["policy_type"] = {"remapped_count": 0, "unknown_values": []}

    return out, report


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_text_column(
    series: pd.Series,
    *,
    tokens: list[str],
    collapse: bool,
) -> tuple[pd.Series, int, int]:
    """Clean one text column; return (cleaned, trimmed_count, missing_count)."""
    trimmed = 0
    missing = 0

    def _clean(value: Any) -> Any:
        nonlocal trimmed, missing
        if is_missing_token(value, tokens):
            missing += 1
            return np.nan
        original = "" if value is None else str(value)
        cleaned = clean_text(value, collapse_whitespace=collapse)
        if cleaned is None:
            missing += 1
            return np.nan
        if cleaned != original:
            trimmed += 1
        return cleaned

    cleaned = series.apply(_clean)
    return cleaned, trimmed, missing
