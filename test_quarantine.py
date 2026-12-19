"""
test_quarantine.py
───────────────────
Unit tests for silver/quarantine.py.

All test data is synthetic.

Test inventory
--------------
Q01  Quarantine preserves the full original rejected record
Q02  All applicable rejection reasons retained per record
Q03  quarantine_id and quarantined_at_utc recorded on every record
Q04  Machine-readable rejection report entries (codes as lists)
Q05  Source region / source file / batch / csv_line lineage preserved
Q06  Empty invalid branch produces empty quarantine and report
Q07  No invalid record is lost (row-for-row preservation)
Q08  Fixed processed_at yields deterministic timestamps and ids
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silver.quarantine import build_quarantine, build_rejection_report
from silver.validator import validate_dataframe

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


FIXED_AT = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)


def _norm_frame() -> pd.DataFrame:
    nan = float("nan")
    return pd.DataFrame({
        "policy_id":     [nan, "P1002", nan],
        "customer_id":   ["C1", "C2", "C3"],
        "customer_name": ["Alice Smith", "", "Carol White"],
        "policy_type":   ["Life", "Motor", "Health"],
        "premium_amount": [1500.0, nan, 0.0],
        "start_date":    ["2026-01-01", nan, "2026-07-05"],
        "city":          ["London", "Edinburgh", "Cardiff"],
        "source_file":   ["England_Policies.csv",
                          "Scotland_Policies.csv",
                          "Wales_Policies.csv"],
        "source_region": ["England", "Scotland", "Wales"],
        "csv_line":      ["2", "3", "4"],
        "batch_id":      ["batch_q1", "batch_q2", "batch_q3"],
        "raw_premium_amount": ["1500", "ABC", "0"],
        "raw_start_date": ["2026-01-01", "", "05 Jul 2026"],
    })


def _quarantined() -> pd.DataFrame:
    df = _norm_frame()
    _, invalid, _ = validate_dataframe(df, processed_at=FIXED_AT)
    return build_quarantine(invalid, processed_at=FIXED_AT)


def _values_equal(left: object, right: object) -> bool:
    """NaN-aware value equality for verbatim-preservation assertions."""
    try:
        if pd.isna(left) and pd.isna(right):
            return True
    except (TypeError, ValueError):
        pass
    return left == right


# ---------------------------------------------------------------------------

def test_q01_original_record_preserved() -> None:
    _sep("Q01  Original rejected record preserved")
    q = _quarantined()
    source = _norm_frame()
    rejected_positions = [0, 1, 2]  # every synthetic row fails something
    _assert(len(q) == len(rejected_positions), "Q01",
            f"all {len(rejected_positions)} invalid rows quarantined")
    for col in ("policy_id", "customer_name", "policy_type", "city",
                "raw_premium_amount", "raw_start_date"):
        _assert(all(_values_equal(a, b) for a, b in
                    zip(list(q[col]), list(source[col]))), "Q01",
                f"column '{col}' preserved verbatim")


def test_q02_all_reasons_retained() -> None:
    _sep("Q02  All rejection reasons retained per record")
    q = _quarantined()
    codes_row2 = [c for c in str(q["rejection_reason_codes"].iloc[2]).split("|")
                  if c]
    _assert("REQUIRED_FIELD_MISSING:policy_id" in codes_row2, "Q02",
            "missing policy_id reason retained")
    _assert("VALUE_OUT_OF_RANGE:premium_amount" in codes_row2, "Q02",
            "zero premium reason retained on same record")
    _assert(len(codes_row2) == 2, "Q02",
            f"both reasons on one record (got {codes_row2})")
    messages = str(q["rejection_reason_messages"].iloc[2]).split("|")
    _assert(len([m for m in messages if m]) == 2, "Q02",
            "human-readable messages also retained")


def test_q03_ids_and_timestamps() -> None:
    _sep("Q03  quarantine_id and quarantined_at_utc recorded")
    q = _quarantined()
    _assert(q["quarantine_id"].tolist()
            == ["q_batch_q1_2", "q_batch_q2_3", "q_batch_q3_4"],
            "Q03", f"stable quarantine ids (got {q['quarantine_id'].tolist()})")
    _assert(all(v == FIXED_AT.isoformat() for v in q["quarantined_at_utc"]),
            "Q03", "injected timestamp recorded on every record")


def test_q04_rejection_report() -> None:
    _sep("Q04  Machine-readable rejection report")
    q = _quarantined()
    report = build_rejection_report(q)
    _assert(len(report) == len(q), "Q04", "one entry per quarantined record")
    entry = report[2]
    _assert(set(entry["reason_codes"]) ==
            {"REQUIRED_FIELD_MISSING:policy_id",
             "VALUE_OUT_OF_RANGE:premium_amount"},
            "Q04", "reason codes are a list of machine-readable codes")
    _assert(isinstance(entry["reason_messages"], list)
            and len(entry["reason_messages"]) == 2, "Q04",
            "reason messages are a list")
    _assert(entry["quarantine_id"] == "q_batch_q3_4", "Q04",
            "entry carries the quarantine id")
    _assert(entry["source_region"] == "Wales", "Q04",
            "entry carries source region")


def test_q05_lineage_preserved() -> None:
    _sep("Q05  Region / file / batch / csv_line lineage preserved")
    q = _quarantined()
    _assert(q["source_region"].tolist() == ["England", "Scotland", "Wales"],
            "Q05", "regions preserved")
    _assert(q["source_file"].tolist()[0] == "England_Policies.csv", "Q05",
            "source file preserved")
    _assert(q["batch_id"].tolist() == ["batch_q1", "batch_q2", "batch_q3"],
            "Q05", "batch ids preserved")
    _assert(q["csv_line"].tolist() == ["2", "3", "4"], "Q05",
            "csv lines preserved")


def test_q06_empty_quarantine() -> None:
    _sep("Q06  Empty invalid branch yields empty quarantine/report")
    clean = _norm_frame()
    nan = float("nan")
    clean["policy_id"] = ["P1", "P2", "P3"]
    clean["customer_name"] = ["Alice Smith", "Bob Jones", "Carol White"]
    clean["policy_type"] = ["Life", "Motor", "Health"]
    clean["premium_amount"] = [1500.0, 100.0, 200.0]
    clean["start_date"] = ["2026-01-01", "2026-02-01", "2026-03-01"]
    clean["raw_premium_amount"] = ["1500", "100", "200"]
    clean["raw_start_date"] = ["2026-01-01", "2026-02-01", "2026-03-01"]
    valid, invalid_clean, _ = validate_dataframe(clean,
                                                  processed_at=FIXED_AT)
    q = build_quarantine(invalid_clean, processed_at=FIXED_AT)
    report = build_rejection_report(q)
    _assert(len(q) == 0, "Q06", "quarantine empty for valid data")
    _assert(report == [], "Q06", "rejection report empty for valid data")
    for col in ("quarantine_id", "quarantined_at_utc",
                "rejection_reason_codes", "rejection_reason_messages"):
        _assert(col in q.columns, "Q06", f"column '{col}' present when empty")
    _assert(len(valid) == 3 and len(invalid_clean) == 0, "Q06",
            "valid branch unaffected")


def test_q07_no_record_lost() -> None:
    _sep("Q07  No invalid record silently lost")
    q = _quarantined()
    source = _norm_frame()
    _assert(len(q) + 0 == len(source), "Q07",
            "row-for-row preservation of rejected records")


def test_q08_deterministic_outputs() -> None:
    _sep("Q08  Fixed processed_at yields deterministic outputs")
    q1 = _quarantined()
    q2 = _quarantined()
    pd.testing.assert_frame_equal(q1.reset_index(drop=True),
                                  q2.reset_index(drop=True))
    _assert(True, "Q08", "repeated runs produce identical quarantine frames")


# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("PolicyFlow - Silver Quarantine Tests")
    print("=" * 60)
    test_q01_original_record_preserved()
    test_q02_all_reasons_retained()
    test_q03_ids_and_timestamps()
    test_q04_rejection_report()
    test_q05_lineage_preserved()
    test_q06_empty_quarantine()
    test_q07_no_record_lost()
    test_q08_deterministic_outputs()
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
