"""
silver/validator.py
─────────────────────
Business-rule validation engine for the PolicyFlow Silver layer.

Design rules
────────────
* All rules are driven by config/validation_rules.json; the engine itself
  contains no hardcoded business decisions.
* Only rules supported by repository evidence are enabled by default.
  Disabled rules carry an explicit 'assumption' note in the config.
* A record can fail multiple rules; every reason code is retained.
* Reason codes are machine-readable ("CODE:field"); messages are human
  readable and include the offending raw value where available.
* Invalid records are never dropped here - they are returned separately so
  the quarantine stage can preserve them.

Reason codes emitted
───────────────────
REQUIRED_FIELD_MISSING:<field>
VALUE_NOT_NUMERIC:<field>
VALUE_OUT_OF_RANGE:<field>
DATE_INVALID:<field>
DATE_IN_FUTURE:<field>
CATEGORY_NOT_ALLOWED:<field>
FORMAT_INVALID:<field>
LOGICAL_RULE_VIOLATION:<rule_id>

Public API
──────────
load_validation_rules(path=None) -> dict
validate_dataframe(df, rules=None, rules_path=None, processed_at=None)
    -> (valid_df, invalid_df, validation_report)
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from .normalizer import (
    clean_text,
    is_missing_token,
    parse_date,
    parse_premium,
)

# ── Paths and constants ─────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RULES_PATH = PROJECT_ROOT / "config" / "validation_rules.json"

DEFAULT_MISSING_TOKENS = ["", "n/a", "na", "nan", "null", "none", "nil"]

REASON_CODES_COL = "rejection_reason_codes"
REASON_MESSAGES_COL = "rejection_reason_messages"
REASON_SEP = "|"

# Supported logical-rule comparisons (generic mechanism; none shipped
# enabled because the canonical schema currently has no evidenced pair).
_COMPARATORS = {
    "<":  lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">":  lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}


# ─────────────────────────────────────────────────────────────────────────────
# Config loading
# ─────────────────────────────────────────────────────────────────────────────

def load_validation_rules(path: str | None = None) -> dict:
    """Load validation rules from JSON (defaults to the bundled config)."""
    rules_path = Path(path).resolve() if path else DEFAULT_RULES_PATH
    if not rules_path.exists():
        raise FileNotFoundError(f"Validation rules not found at {rules_path}")
    with rules_path.open(encoding="utf-8") as fh:
        rules = json.load(fh)
    _apply_rule_defaults(rules)
    return rules


def _apply_rule_defaults(rules: dict) -> None:
    rules.setdefault("required_fields", [])
    rules.setdefault("optional_fields", [])
    rules.setdefault("numeric_checks", {})
    rules.setdefault("date_checks", {})
    rules.setdefault("categorical_checks", {})
    rules.setdefault("format_checks", {})
    rules.setdefault("logical_rules", [])


# ─────────────────────────────────────────────────────────────────────────────
# Row-level helpers
# ─────────────────────────────────────────────────────────────────────────────

def _raw_value(row: dict, field: str, missing_tokens: list[str]) -> Any:
    """Return the pre-normalization value for a field, when traceable."""
    raw_col = f"raw_{field}"
    candidate = row.get(raw_col, row.get(field))
    if is_missing_token(candidate, missing_tokens):
        return None
    return candidate


def _field_missing(row: dict, field: str, missing_tokens: list[str]) -> bool:
    return is_missing_token(row.get(field), missing_tokens)


def _as_float(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(result):
        return None
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def validate_dataframe(
    df: pd.DataFrame,
    rules: dict | None = None,
    rules_path: str | None = None,
    processed_at: Optional[datetime] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Validate a normalized Silver DataFrame against configurable rules.

    Parameters
    ----------
    df : pd.DataFrame
        Output of silver.normalizer.normalize_dataframe.
    rules / rules_path
        Loaded rules dict or a path to a JSON rules file. When both are None
        the bundled config/validation_rules.json is used.
    processed_at : datetime, optional
        Reference timestamp for date rules (defaults to now, UTC). Tests can
        inject a fixed value for determinism.

    Returns
    -------
    valid_df : pd.DataFrame
        Records that failed no enabled rule.
    invalid_df : pd.DataFrame
        Failed records plus rejection_reason_codes and
        rejection_reason_messages columns ('|'-separated lists).
    report : dict
        valid/invalid counts, per-reason record-level failure counts, the
        list of evaluated rules with enabled flags, and counting semantics.
    """
    if rules is None:
        rules = load_validation_rules(rules_path)
    _apply_rule_defaults(rules)
    if processed_at is None:
        processed_at = datetime.now(timezone.utc)

    tokens = rules.get("missing_tokens", DEFAULT_MISSING_TOKENS)

    failure_counts: dict[str, int] = {}
    row_codes: list[list[str]] = []
    row_messages: list[list[str]] = []

    rows = df.to_dict("records") if len(df) else []

    for row in rows:
        codes: list[str] = []
        messages: list[str] = []

        def fail(code: str, message: str) -> None:
            codes.append(code)
            messages.append(message)

        # 1. Mandatory fields ------------------------------------------------
        for field in rules["required_fields"]:
            if not _field_missing(row, field, tokens):
                continue
            if _raw_value(row, field, tokens) is not None:
                # A raw value exists but could not be normalized (e.g. an
                # unparseable premium or date): the field is present-but-
                # invalid, so the type/date rule reports it precisely
                # instead of also reporting it as missing.
                continue
            fail(
                f"REQUIRED_FIELD_MISSING:{field}",
                f"Mandatory field '{field}' is missing or empty.",
            )

        # 2. Numeric checks --------------------------------------------------
        for field, spec in rules["numeric_checks"].items():
            if not spec.get("enabled", True) or field not in df.columns:
                continue
            value = row.get(field)
            raw = _raw_value(row, field, tokens)
            if is_missing_token(value, tokens):
                if raw is not None:
                    # A raw value existed but normalization could not parse
                    # it: a genuine data defect, never silently repaired.
                    fail(
                        f"VALUE_NOT_NUMERIC:{field}",
                        f"Field '{field}' has a non-numeric value ('{raw}'); "
                        f"expected a number.",
                    )
                continue  # truly missing: required-field rule applies
            number = _as_float(value)
            if number is None:
                fail(
                    f"VALUE_NOT_NUMERIC:{field}",
                    f"Field '{field}' has a non-numeric value "
                    f"('{raw if raw is not None else value}'); "
                    f"expected a number.",
                )
                continue
            min_excl = spec.get("min_exclusive")
            min_incl = spec.get("min")
            max_excl = spec.get("max_exclusive")
            max_incl = spec.get("max")
            problems = []
            if min_excl is not None and not number > float(min_excl):
                problems.append(f"> {min_excl} (exclusive)")
            if min_incl is not None and not number >= float(min_incl):
                problems.append(f">= {min_incl}")
            if max_excl is not None and not number < float(max_excl):
                problems.append(f"< {max_excl} (exclusive)")
            if max_incl is not None and not number <= float(max_incl):
                problems.append(f"<= {max_incl}")
            if problems:
                fail(
                    f"VALUE_OUT_OF_RANGE:{field}",
                    f"Field '{field}' value {number} violates the configured "
                    f"bounds; expected {' and '.join(problems)}.",
                )

        # 3. Date checks -----------------------------------------------------
        for field, spec in rules["date_checks"].items():
            if not spec.get("enabled", True) or field not in df.columns:
                continue
            value = row.get(field)
            raw = _raw_value(row, field, tokens)
            if is_missing_token(value, tokens):
                if raw is None:
                    continue  # missing handled by the required-field rule
                fail(
                    f"DATE_INVALID:{field}",
                    f"Field '{field}' has an unparseable date value "
                    f"('{raw}').",
                )
                continue
            iso = parse_date(value, {"input_formats": ["%Y-%m-%d"],
                                     "output_format": "%Y-%m-%d"})
            if iso is None:
                fail(
                    f"DATE_INVALID:{field}",
                    f"Field '{field}' value '{value}' is not a valid date.",
                )
                continue
            if spec.get("reject_future_dates", False):
                if datetime.fromisoformat(iso).date() > processed_at.date():
                    fail(
                        f"DATE_IN_FUTURE:{field}",
                        f"Field '{field}' value '{iso}' is in the future "
                        f"relative to the processing date "
                        f"({processed_at.date().isoformat()}).",
                    )

        # 4. Categorical checks ----------------------------------------------
        for field, spec in rules["categorical_checks"].items():
            if not spec.get("enabled", False) or field not in df.columns:
                continue
            if _field_missing(row, field, tokens):
                continue  # missing handled by the required-field rule
            value = clean_text(row.get(field), collapse_whitespace=True) or ""
            allowed = list(spec.get("allowed_values", []))
            if spec.get("case_insensitive", True):
                allowed_probes = {str(a).strip().lower() for a in allowed}
                probe = value.strip().lower()
            else:
                allowed_probes = {str(a).strip() for a in allowed}
                probe = value.strip()
            if probe not in allowed_probes:
                fail(
                    f"CATEGORY_NOT_ALLOWED:{field}",
                    f"Field '{field}' value '{value}' is not in the permitted "
                    f"values {allowed}.",
                )

        # 5. Format checks ----------------------------------------------------
        for field, spec in rules["format_checks"].items():
            if not spec.get("enabled", False) or field not in df.columns:
                continue
            if _field_missing(row, field, tokens):
                continue
            value = str(row.get(field)).strip()
            pattern = spec.get("pattern", "")
            try:
                matched = re.fullmatch(pattern, value) is not None
            except re.error:
                matched = True  # broken pattern must not reject records
            if not matched:
                fail(
                    f"FORMAT_INVALID:{field}",
                    f"Field '{field}' value '{value}' does not match the "
                    f"configured pattern '{pattern}'.",
                )

        # 6. Logical (cross-field) rules --------------------------------------
        for spec in rules["logical_rules"]:
            if spec.get("type") != "cross_field_compare":
                continue
            if not spec.get("enabled", False):
                continue
            left_f = spec.get("left_field")
            right_f = spec.get("right_field")
            operator = spec.get("operator", "<=")
            rule_id = spec.get("id", f"{left_f}_{operator}_{right_f}")
            if (left_f not in df.columns) or (right_f not in df.columns):
                continue  # rule not applicable to this schema; skipped
            left_v, right_v = row.get(left_f), row.get(right_f)
            if (is_missing_token(left_v, tokens)
                    or is_missing_token(right_v, tokens)):
                continue
            left_n = _as_float(left_v)
            right_n = _as_float(right_v)
            if left_n is not None and right_n is not None:
                ok = _COMPARATORS.get(operator, lambda a, b: True)(left_n, right_n)
            else:
                left_d = parse_date(left_v, {"input_formats": ["%Y-%m-%d"],
                                             "output_format": "%Y-%m-%d"})
                right_d = parse_date(right_v, {"input_formats": ["%Y-%m-%d"],
                                              "output_format": "%Y-%m-%d"})
                if left_d is None or right_d is None:
                    continue
                ok = _COMPARATORS.get(operator, lambda a, b: True)(
                    left_d, right_d
                )
            if not ok:
                fail(
                    f"LOGICAL_RULE_VIOLATION:{rule_id}",
                    f"Logical rule '{rule_id}' violated: "
                    f"{left_f} ({left_v}) {operator} {right_f} ({right_v}).",
                )

        row_codes.append(codes)
        row_messages.append(messages)
        for code in dict.fromkeys(codes):  # count each code once per record
            failure_counts[code] = failure_counts.get(code, 0) + 1

    valid_mask = [len(c) == 0 for c in row_codes]
    valid_positions = [i for i, ok in enumerate(valid_mask) if ok]
    invalid_positions = [i for i, ok in enumerate(valid_mask) if not ok]

    valid_df = df.iloc[valid_positions].copy() if len(df) else df.copy()
    invalid_df = df.iloc[invalid_positions].copy() if invalid_positions \
        else df.iloc[0:0].copy()

    invalid_df[REASON_CODES_COL] = [
        REASON_SEP.join(row_codes[i]) for i in invalid_positions
    ]
    invalid_df[REASON_MESSAGES_COL] = [
        REASON_SEP.join(row_messages[i]) for i in invalid_positions
    ]

    rules_evaluated = _rules_evaluated_summary(rules)

    report = {
        "valid_record_count": int(len(valid_df)),
        "invalid_record_count": int(len(invalid_df)),
        "validation_failure_counts_by_reason": dict(
            sorted(failure_counts.items())
        ),
        "rules_evaluated": rules_evaluated,
        "counting_semantics": (
            "validation_failure_counts_by_reason counts RECORDS per reason "
            "code: a record failing two rules contributes 1 to each of the "
            "two codes, so the sum over codes is greater than or equal to "
            "the invalid record count."
        ),
    }
    return valid_df, invalid_df, report


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _rules_evaluated_summary(rules: dict) -> list[dict]:
    """Summarize every configured rule with its enabled state and assumption."""
    summary: list[dict] = []
    for field in rules.get("required_fields", []):
        summary.append({"rule": "required_field", "field": field,
                        "enabled": True})
    for field in rules.get("optional_fields", []):
        summary.append({"rule": "optional_field", "field": field,
                        "enabled": False,
                        "assumption": rules.get("assumptions", {}).get(
                            f"{field}_optional", ""
                        )})
    for kind in ("numeric_checks", "date_checks", "categorical_checks",
                 "format_checks"):
        for field, spec in rules.get(kind, {}).items():
            entry = {"rule": kind, "field": field,
                     "enabled": bool(spec.get("enabled", False))}
            if "assumption" in spec:
                entry["assumption"] = spec["assumption"]
            summary.append(entry)
    for spec in rules.get("logical_rules", []):
        summary.append({"rule": "logical_rule",
                        "id": spec.get("id"),
                        "enabled": bool(spec.get("enabled", False))})
    if not rules.get("logical_rules"):
        summary.append({
            "rule": "logical_rule",
            "enabled": False,
            "assumption": rules.get("logical_rules_note", ""),
        })
    return summary
