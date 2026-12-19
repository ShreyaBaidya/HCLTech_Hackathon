"""
test_validator.py
───────────────────
Unit tests for silver/validator.py.

All test data is synthetic. Tests use the bundled config/validation_rules.json
unless a rule override is explicitly exercised (V06, V08, V09, V12).

Test inventory
--------------
V01  Missing mandatory fields rejected with REQUIRED_FIELD_MISSING codes
V02  Optional fields (customer_id, city) may be missing without rejection
V03  Non-numeric premium rejected with VALUE_NOT_NUMERIC
V04  Zero / negative premium rejected with VALUE_OUT_OF_RANGE
V05  Invalid date rejected with DATE_INVALID
V06  Multiple validation errors on one record retained together
V07  Unknown policy_type accepted while the categorical rule is disabled
V08  Enabled categorical rule rejects unlisted values, accepts listed ones
V09  Disabled format rule accepts any policy_id; enabled rule rejects bad IDs
V10  Cross-field logical rule mechanism evaluates when fields exist
V11  Valid records produce an empty invalid branch
V12  reject_future_dates flag rejects future dates against processed_at
V13  Empty DataFrame handled
V14  Failure counts semantics: per-reason record counts >= invalid records
V15  Input DataFrame is not mutated
V16  Non-consecutive DataFrame indices split correctly (row/content/codes
     stay aligned; valid + invalid partitions every input row)
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silver.validator import load_validation_rules, validate_dataframe

_failures: list[str] = []


def _assert(condition: bool, test_id: str, msg: str) -> None:
    label = f"{test_id}: {msg}"
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}")
        _failures.append(label)


def _sep(label: str) -> None:
    print(f"\n{'-' * 60}")
    print(label)
    print("-" * 60)


def _norm_frame(
    policy_id=("P1001", "P1002", "P1003"),
    customer_id=("C1", "C2", "C3"),
    customer_name=("Alice Smith", "Bob Jones", "Carol White"),
    policy_type=("Life", "Motor", "Health"),
    premium=(1500.0, 854.14, 3692.31),
    start_date=("2026-01-01", "2026-11-24", "2026-07-05"),
    raw_premium=("1500", "854.14", "3,692.31"),
    raw_start=("2026-01-01", "24/11/2026", "05 Jul 2026"),
    city=("London", "Edinburgh", "Cardiff"),
) -> pd.DataFrame:
    """Build a normalized-style frame (post-normalizer shape)."""
    n = len(policy_id)
    return pd.DataFrame({
        "policy_id": list(policy_id),
        "customer_id": list(customer_id),
        "customer_name": list(customer_name),
        "policy_type": list(policy_type),
        "premium_amount": list(premium),
        "start_date": list(start_date),
        "city": list(city),
        "source_file": ["England_Policies.csv"] * n,
        "source_region": ["England"] * n,
        "csv_line": [str(i + 2) for i in range(n)],
        "batch_id": ["batch_valtest"] * n,
        "raw_premium_amount": list(raw_premium),
        "raw_start_date": list(raw_start),
    })


def _codes(invalid_df: pd.DataFrame, row: int) -> list[str]:
    joined = invalid_df["rejection_reason_codes"].iloc[row]
    return [c for c in str(joined).split("|") if c]


# ---------------------------------------------------------------------------

def test_v01_missing_mandatory_fields() -> None:
    _sep("V01  Missing mandatory fields rejected")
    nan = float("nan")
    df = _norm_frame(
        policy_id=(nan, "P1002", "P1003"),
        customer_name=("Alice Smith", "", "Carol White"),
        policy_type=("Life", nan, "Health"),
    )
    valid, invalid, report = validate_dataframe(df)
    _assert(len(invalid) == 2, "V01", "the two defective rows rejected")
    _assert(len(valid) == 1, "V01", "the clean row stays valid")
    codes_row0 = _codes(invalid, 0)
    _assert("REQUIRED_FIELD_MISSING:policy_id" in codes_row0, "V01",
            "missing policy_id flagged")
    codes_row1 = _codes(invalid, 1)
    _assert("REQUIRED_FIELD_MISSING:customer_name" in codes_row1
            and "REQUIRED_FIELD_MISSING:policy_type" in codes_row1, "V01",
            "empty customer_name and missing policy_type both flagged "
            "on the same record")


def test_v02_optional_fields_may_be_missing() -> None:
    _sep("V02  Optional customer_id/city may be missing")
    nan = float("nan")
    df = _norm_frame(customer_id=(nan, nan, nan), city=(nan, nan, nan),
                    raw_premium=("1500", "854.14", "3,692.31"))
    valid, invalid, _ = validate_dataframe(df)
    _assert(len(invalid) == 0, "V02", "no rejection for missing optional fields")
    _assert(len(valid) == 3, "V02", "all rows valid")


def test_v03_non_numeric_premium() -> None:
    _sep("V03  Non-numeric premium rejected")
    nan = float("nan")
    df = _norm_frame(premium=(1500.0, nan, 100.0),
                     raw_premium=("1500", "ABC", "100"))
    valid, invalid, _ = validate_dataframe(df)
    _assert(len(invalid) == 1, "V03", "'ABC' premium row rejected")
    _assert(_codes(invalid, 0) == ["VALUE_NOT_NUMERIC:premium_amount"],
            "V03", "reason code is VALUE_NOT_NUMERIC:premium_amount")
    _assert(len(valid) == 2, "V03", "other rows remain valid")


def test_v04_non_positive_premium() -> None:
    _sep("V04  Zero/negative premium rejected")
    df = _norm_frame(premium=(1500.0, 0.0, -5.0),
                     raw_premium=("1500", "0", "-5"))
    valid, invalid, _ = validate_dataframe(df)
    _assert(len(invalid) == 2, "V04", "zero and negative premiums rejected")
    for i in range(2):
        _assert(_codes(invalid, i) == ["VALUE_OUT_OF_RANGE:premium_amount"],
                "V04", f"row {i} carries VALUE_OUT_OF_RANGE code")


def test_v05_invalid_date() -> None:
    _sep("V05  Invalid date rejected")
    nan = float("nan")
    df = _norm_frame(start_date=("2026-01-01", nan, "2026-07-05"),
                     raw_start=("2026-01-01", "99-99-9999", "05 Jul 2026"))
    valid, invalid, _ = validate_dataframe(df)
    _assert(len(invalid) == 1, "V05", "'99-99-9999' row rejected")
    _assert(_codes(invalid, 0) == ["DATE_INVALID:start_date"],
            "V05", "reason code is DATE_INVALID:start_date")
    _assert(len(valid) == 2, "V05", "valid dates remain valid")


def test_v06_multiple_errors_per_record() -> None:
    _sep("V06  Multiple validation errors retained on one record")
    nan = float("nan")
    df = _norm_frame(
        policy_id=(nan, "P1002", "P1003"),
        premium=(0.0, 854.14, 100.0),
        start_date=(nan, "2026-11-24", "2026-07-05"),
        raw_premium=("0", "854.14", "100"),
        raw_start=("99-99-9999", "24/11/2026", "05 Jul 2026"),
    )
    valid, invalid, report = validate_dataframe(df)
    _assert(len(invalid) == 1, "V06", "only the multi-failure row rejected")
    codes = _codes(invalid, 0)
    expected = {"REQUIRED_FIELD_MISSING:policy_id",
                "VALUE_OUT_OF_RANGE:premium_amount",
                "DATE_INVALID:start_date"}
    _assert(set(codes) == expected, "V06",
            f"all three reason codes present (got {codes})")
    for code in expected:
        _assert(report["validation_failure_counts_by_reason"].get(code) == 1,
                "V06", f"count for {code} is 1")


def test_v07_unknown_policy_type_accepted_when_disabled() -> None:
    _sep("V07  Unknown policy_type accepted while rule disabled")
    df = _norm_frame(policy_type=("Pet", "Motor", "Health"))
    valid, invalid, _ = validate_dataframe(df)
    _assert(len(invalid) == 0, "V07",
            "'Pet' not rejected: categorical rule ships disabled (documented "
            "assumption)")
    _assert(len(valid) == 3, "V07", "all rows valid")


def test_v08_enabled_categorical_rule() -> None:
    _sep("V08  Enabled categorical rule rejects unlisted values")
    rules = load_validation_rules()
    rules["categorical_checks"]["policy_type"]["enabled"] = True
    df = _norm_frame(policy_type=("Pet", "Motor", "HEALTH"))
    valid, invalid, _ = validate_dataframe(df, rules=rules)
    _assert(len(invalid) == 1, "V08", "'Pet' rejected once rule enabled")
    _assert(_codes(invalid, 0) == ["CATEGORY_NOT_ALLOWED:policy_type"],
            "V08", "reason code is CATEGORY_NOT_ALLOWED:policy_type")
    _assert(len(valid) == 2, "V08",
            "'Motor' and case-insensitive 'HEALTH' accepted")


def test_v09_format_rule_toggle() -> None:
    _sep("V09  Format rule disabled accepts; enabled rejects")
    df = _norm_frame(policy_id=("WEIRD-ID-1", "P1002", "P1003"))
    _, invalid_disabled, _ = validate_dataframe(df)
    _assert(len(invalid_disabled) == 0, "V09",
            "format rule disabled: odd id accepted")
    rules = load_validation_rules()
    rules["format_checks"]["policy_id"]["enabled"] = True
    valid, invalid_enabled, _ = validate_dataframe(df, rules=rules)
    _assert(len(invalid_enabled) == 1, "V09", "format rule enabled: odd id rejected")
    _assert(_codes(invalid_enabled, 0) == ["FORMAT_INVALID:policy_id"],
            "V09", "reason code is FORMAT_INVALID:policy_id")
    _assert(len(valid) == 2, "V09", "well-formed ids remain valid")


def test_v10_cross_field_logical_rule() -> None:
    _sep("V10  Cross-field logical rule mechanism")
    rules = load_validation_rules()
    rules["logical_rules"] = [{
        "id": "start_before_end",
        "type": "cross_field_compare",
        "left_field": "start_date",
        "operator": "<=",
        "right_field": "end_date",
        "enabled": True,
    }]
    df = _norm_frame()
    df["end_date"] = ["2026-12-31", "2026-01-01", "2027-01-01"]
    valid, invalid, _ = validate_dataframe(df, rules=rules)
    _assert(len(invalid) == 1, "V10",
            "start_date > end_date row rejected by logical rule")
    _assert(_codes(invalid, 0) == ["LOGICAL_RULE_VIOLATION:start_before_end"],
            "V10", "reason code carries the rule id")
    _assert(len(valid) == 2, "V10", "other rows valid")
    # Rule referencing a non-existent column is skipped, never crashes.
    rules["logical_rules"][0]["right_field"] = "does_not_exist"
    _, invalid_skip, _ = validate_dataframe(df, rules=rules)
    _assert(len(invalid_skip) == 0, "V10",
            "logical rule with missing field is skipped safely")


def test_v11_all_valid() -> None:
    _sep("V11  Fully valid input produces empty invalid branch")
    df = _norm_frame()
    valid, invalid, report = validate_dataframe(df)
    _assert(len(valid) == 3 and len(invalid) == 0, "V11", "3 valid, 0 invalid")
    _assert(report["validation_failure_counts_by_reason"] == {}, "V11",
            "no failure counts recorded")
    _assert("rejection_reason_codes" in invalid.columns
            and "rejection_reason_messages" in invalid.columns,
            "V11", "invalid branch still exposes reason columns")


def test_v12_future_date_rule() -> None:
    _sep("V12  reject_future_dates flag rejects future start_date")
    rules = load_validation_rules()
    rules["date_checks"]["start_date"]["reject_future_dates"] = True
    df = _norm_frame(start_date=("2030-01-01", "2020-01-01", "2026-07-05"))
    processed_at = datetime(2026, 12, 19, tzinfo=timezone.utc)
    valid, invalid, _ = validate_dataframe(df, rules=rules,
                                            processed_at=processed_at)
    _assert(len(invalid) == 1, "V12", "future-dated policy rejected")
    _assert(_codes(invalid, 0) == ["DATE_IN_FUTURE:start_date"],
            "V12", "reason code is DATE_IN_FUTURE:start_date")
    _assert(len(valid) == 2, "V12", "past dates remain valid")


def test_v13_empty_dataframe() -> None:
    _sep("V13  Empty DataFrame handled")
    empty = _norm_frame(policy_id=(), customer_id=(), customer_name=(),
                        policy_type=(), premium=(), start_date=(),
                        raw_premium=(), raw_start=(), city=())
    valid, invalid, report = validate_dataframe(empty)
    _assert(len(valid) == 0 and len(invalid) == 0, "V13", "both branches empty")
    _assert(report["valid_record_count"] == 0
            and report["invalid_record_count"] == 0,
            "V13", "report counts zero")


def test_v14_counting_semantics() -> None:
    _sep("V14  Failure counts are per-reason record counts")
    nan = float("nan")
    df = _norm_frame(
        policy_id=(nan, nan, "P1003"),
        premium=(0.0, 0.0, 100.0),
        raw_premium=("0", "0", "100"),
    )
    _, invalid, report = validate_dataframe(df)
    counts = report["validation_failure_counts_by_reason"]
    total = sum(counts.values())
    _assert(len(invalid) == 2, "V14", "two records rejected")
    _assert(total == 4, "V14",
            f"two records x two codes = 4 counts (got {total})")
    _assert(report["invalid_record_count"] == 2, "V14",
            "invalid record count counts records, not reasons")


def test_v15_no_mutation() -> None:
    _sep("V15  Input DataFrame is not mutated")
    df = _norm_frame(policy_type=("Pet", "Motor", "Health"))
    snapshot = df.copy(deep=True)
    validate_dataframe(df)
    pd.testing.assert_frame_equal(df, snapshot)
    _assert(True, "V15", "input frame unchanged after validation")


def test_v16_non_consecutive_indices() -> None:
    _sep("V16  Non-consecutive DataFrame indices handled correctly")
    nan = float("nan")
    df = _norm_frame(
        policy_id=("P1", nan, "P3", "P4", nan),
        customer_id=("C1", "C2", "C3", "C4", "C5"),
        customer_name=("A", "B", "C", "D", "E"),
        policy_type=("Life", "Motor", "Health", "Travel", "Home"),
        premium=(1500.0, nan, 100.0, 0.0, 250.0),
        start_date=("2026-01-01", nan, "2026-02-02", "2026-03-03",
                    "bad-date"),
        raw_premium=("1500", "ABC", "100", "0", "250"),
        raw_start=("2026-01-01", "", "2026-02-02", "2026-03-03",
                   "bad-date"),
        city=("London", "Leeds", "Bristol", "Sheffield", "Liverpool"),
    )
    df.index = [10, 4, 7, 99, 2]  # deliberately non-consecutive/shuffled
    valid, invalid, report = validate_dataframe(df)

    _assert(list(valid.index) == [10, 7], "V16",
            f"valid branch keeps the correct original labels "
            f"(got {list(valid.index)})")
    _assert(list(invalid.index) == [4, 99, 2], "V16",
            f"invalid branch keeps the correct original labels "
            f"(got {list(invalid.index)})")
    _assert(list(invalid["policy_id"]) == [nan, "P4", nan], "V16",
            "invalid rows carry the right record contents despite the "
            "shuffled index")
    _assert(pd.isna(invalid["policy_id"].iloc[0])
            and invalid["policy_id"].iloc[1] == "P4", "V16",
            "positional access on the invalid branch matches its rows")
    codes_row0 = _codes(invalid, 0)
    _assert("REQUIRED_FIELD_MISSING:policy_id" in codes_row0
            and "REQUIRED_FIELD_MISSING:start_date" in codes_row0
            and "VALUE_NOT_NUMERIC:premium_amount" in codes_row0, "V16",
            f"multiple codes stay aligned to their row (got {codes_row0})")
    _assert(_codes(invalid, 1) == ["VALUE_OUT_OF_RANGE:premium_amount"],
            "V16", "row 1 keeps exactly its own single code")
    codes_row2 = _codes(invalid, 2)
    _assert("REQUIRED_FIELD_MISSING:policy_id" in codes_row2
            and "DATE_INVALID:start_date" in codes_row2, "V16",
            f"row 2 keeps both its codes (got {codes_row2})")
    _assert(list(invalid["raw_start_date"].iloc[2:3]) == ["bad-date"],
            "V16", "raw traceability values align with the right row")
    _assert(len(valid) + len(invalid) == len(df), "V16",
            "valid + invalid partitions every input row exactly once")
    _assert(report["valid_record_count"] == 2
            and report["invalid_record_count"] == 3, "V16",
            "report counts match the partition")
    counts = report["validation_failure_counts_by_reason"]
    _assert(counts.get("REQUIRED_FIELD_MISSING:policy_id") == 2, "V16",
            "reason counts unaffected by index layout")


# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("PolicyFlow - Silver Validator Tests")
    print("=" * 60)
    test_v01_missing_mandatory_fields()
    test_v02_optional_fields_may_be_missing()
    test_v03_non_numeric_premium()
    test_v04_non_positive_premium()
    test_v05_invalid_date()
    test_v06_multiple_errors_per_record()
    test_v07_unknown_policy_type_accepted_when_disabled()
    test_v08_enabled_categorical_rule()
    test_v09_format_rule_toggle()
    test_v10_cross_field_logical_rule()
    test_v11_all_valid()
    test_v12_future_date_rule()
    test_v13_empty_dataframe()
    test_v14_counting_semantics()
    test_v15_no_mutation()
    test_v16_non_consecutive_indices()
    print(f"\n{'=' * 60}")
    if _failures:
        print(f"RESULT: {len(_failures)} test(s) FAILED:")
        for f in _failures:
            print(f"  FAIL  {f}")
        sys.exit(1)
    print("RESULT: ALL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
