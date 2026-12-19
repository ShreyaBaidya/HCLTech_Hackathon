"""
test_deduplicator.py
─────────────────────
Unit tests for silver/deduplicator.py.

All test data is synthetic.

Test inventory
--------------
D01  Exact duplicates detected and removed; retained record preserved
D02  Retention is deterministic: earliest csv_line wins
D03  Conflicting duplicate (same policy_id, different premium) flagged
D04  Same customer_name with different policy_id is NOT a duplicate
D05  Records sharing city/type/premium but distinct ids all retained
D06  Duplicate annotations reference the retained record
D07  Counts report consistent (input == unique + duplicates)
D08  Empty DataFrame handled
D09  Missing premium (NaN) duplicates compare as exact duplicates
D10  Input DataFrame is not mutated
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silver.deduplicator import deduplicate_dataframe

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


def _valid_frame(rows: list[dict]) -> pd.DataFrame:
    """Build a validated-style Silver frame from row dicts."""
    columns = ["policy_id", "customer_id", "customer_name", "policy_type",
               "premium_amount", "start_date", "city",
               "source_file", "source_region", "csv_line", "batch_id"]
    frame = pd.DataFrame(
        [{c: row.get(c, "") for c in columns} for row in rows],
        columns=columns,
    )
    frame["premium_amount"] = pd.to_numeric(
        frame["premium_amount"], errors="coerce"
    )
    return frame


def _row(policy_id="P1001", name="Alice Smith", ptype="Motor",
         premium=1500.0, date="2026-01-01", city="London",
         csv_line="2", batch="batch_deduptest", region="England",
         file="England_Policies.csv", customer="C1"):
    return {"policy_id": policy_id, "customer_name": name,
            "policy_type": ptype, "premium_amount": premium,
            "start_date": date, "city": city, "csv_line": csv_line,
            "batch_id": batch, "source_region": region,
            "source_file": file, "customer_id": customer}


# ---------------------------------------------------------------------------

def test_d01_exact_duplicates_removed() -> None:
    _sep("D01  Exact duplicates detected and removed")
    rows = [
        _row(policy_id="P1001", csv_line="2"),
        _row(policy_id="P1002", csv_line="3"),
        _row(policy_id="P1001", csv_line="4"),   # exact duplicate of row 1
        _row(policy_id="P1001", csv_line="5"),   # exact duplicate of row 1
    ]
    unique, duplicates, report = deduplicate_dataframe(_valid_frame(rows))
    _assert(len(unique) == 2, "D01",
            f"2 unique records kept (got {len(unique)})")
    _assert(len(duplicates) == 2, "D01",
            f"2 duplicates reported (got {len(duplicates)})")
    _assert(sorted(unique["policy_id"].tolist())
            == ["P1001", "P1002"], "D01", "unique policy ids correct")


def test_d02_deterministic_retention() -> None:
    _sep("D02  Retention deterministic: earliest csv_line wins")
    rows = [
        _row(policy_id="P1001", csv_line="7", city="Later City"),
        _row(policy_id="P1001", csv_line="3", city="Earlier City"),
        _row(policy_id="P1002", csv_line="9"),
    ]
    unique, duplicates, _ = deduplicate_dataframe(_valid_frame(rows))
    retained = unique[unique["policy_id"] == "P1001"]
    _assert(retained["csv_line"].tolist() == ["3", "7"], "D02",
            "records kept in original source order; the conflicting "
            "same-key record stays alongside the earliest one")
    _assert(retained["city"].tolist()
            == ["Earlier City", "Later City"], "D02",
            "both conflicting payloads preserved in the Silver output")
    _assert(duplicates["retained_csv_line"].tolist() == ["3"], "D02",
            "the audit entry names csv_line 3 as the retained record")
    _assert(duplicates["csv_line"].tolist() == ["7"], "D02",
            "the later duplicate is the audited record")
    # Same input, reordered rows: the retained record must not change.
    reordered = _valid_frame(list(reversed(rows)))
    unique2, duplicates2, _ = deduplicate_dataframe(reordered)
    retained2 = unique2[unique2["policy_id"] == "P1001"]
    _assert(retained2["csv_line"].tolist() == ["3", "7"], "D02",
            "row order in the file does not change which records are kept")
    _assert(duplicates2["retained_csv_line"].tolist() == ["3"], "D02",
            "retention reference unchanged under input reordering")


def test_d03_conflicting_duplicate_flagged() -> None:
    _sep("D03  Conflicting duplicate retained in silver, audited, refs kept")
    rows = [
        _row(policy_id="P1001", premium=1500.0, csv_line="2"),
        _row(policy_id="P1001", premium=2000.0, csv_line="6"),
    ]
    unique, duplicates, report = deduplicate_dataframe(_valid_frame(rows))
    _assert(len(unique) == 2, "D03",
            "both records retained: a conflicting business-key collision is "
            "NOT business-invalid and must not delete a legitimate policy")
    _assert(sorted(unique["premium_amount"].tolist()) == [1500.0, 2000.0],
            "D03", "both premium values remain in the Silver output")
    _assert(len(duplicates) == 1, "D03",
            "conflicting duplicate reported once in the audit view")
    _assert(duplicates["duplicate_type"].tolist() == ["conflicting"],
            "D03", "audit entry typed 'conflicting'")
    _assert(duplicates["record_disposition"].tolist()
            == ["retained_conflicting"], "D03",
            "disposition marks the record as retained, not removed")
    _assert(duplicates["retained_csv_line"].tolist() == ["2"], "D03",
            "audit entry references the earliest retained record")
    _assert(duplicates["rejection_reason_codes"].tolist()
            == ["DUPLICATE_POLICY_ID:policy_id"], "D03",
            "audit entry carries the machine-readable duplicate code")
    _assert(report["duplicate_record_count"] == 0
            and report["conflicting_duplicate_count"] == 1
            and report["audit_duplicate_record_count"] == 1, "D03",
            "counts report: zero rejected, one conflicting audit row")


def test_d04_same_name_different_policy() -> None:
    _sep("D04  Shared policyholder name is not a duplicate")
    rows = [
        _row(policy_id="P1001", name="Alice Smith", csv_line="2"),
        _row(policy_id="P1002", name="Alice Smith", csv_line="3"),
        _row(policy_id="P1003", name="Alice Smith", csv_line="4"),
    ]
    unique, duplicates, _ = deduplicate_dataframe(_valid_frame(rows))
    _assert(len(unique) == 3, "D04",
            "all three legitimate policies retained")
    _assert(len(duplicates) == 0, "D04", "no duplicates reported")


def test_d05_similar_records_distinct_ids_kept() -> None:
    _sep("D05  Similar attributes with distinct policy ids all kept")
    rows = [
        _row(policy_id="P1001", city="London", premium=1500.0, csv_line="2"),
        _row(policy_id="P1002", city="London", premium=1500.0, csv_line="3"),
        _row(policy_id="P1003", city="London", premium=1500.0, csv_line="4"),
    ]
    unique, duplicates, _ = deduplicate_dataframe(_valid_frame(rows))
    _assert(len(unique) == 3 and len(duplicates) == 0, "D05",
            "identical attributes but distinct policy ids are all retained")


def test_d06_duplicate_annotations() -> None:
    _sep("D06  Duplicates annotated with retained-record reference")
    rows = [
        _row(policy_id="P1001", csv_line="2", batch="batch_a"),
        _row(policy_id="P1002", csv_line="3", batch="batch_a"),
        _row(policy_id="P1001", csv_line="9", batch="batch_a"),
    ]
    _, duplicates, _ = deduplicate_dataframe(_valid_frame(rows))
    first = duplicates.iloc[0]
    _assert(first["duplicate_type"] == "exact", "D06", "type annotated")
    _assert(first["record_disposition"] == "removed_duplicate", "D06",
            "exact duplicate disposition is 'removed_duplicate'")
    _assert(first["retained_policy_id"] == "P1001", "D06",
            "retained policy id annotated")
    _assert(str(first["retained_csv_line"]) == "2", "D06",
            "retained csv_line annotated")
    _assert(first["retained_batch_id"] == "batch_a", "D06",
            "retained batch annotated")
    _assert(str(first["rejection_reason_codes"]).startswith(
        "DUPLICATE_POLICY_ID"), "D06",
        "rejected duplicate carries the duplicate reason code")


def test_d07_counts_consistent() -> None:
    _sep("D07  Counts report consistent")
    rows = [
        _row(policy_id="P1001", csv_line="2"),
        _row(policy_id="P1001", csv_line="3"),
        _row(policy_id="P1001", premium=2000.0, csv_line="4"),
        _row(policy_id="P1002", csv_line="5"),
    ]
    unique, duplicates, report = deduplicate_dataframe(_valid_frame(rows))
    _assert(report["input_record_count"] == 4, "D07", "input count")
    _assert(report["unique_record_count"] == 3, "D07",
            "retained record count (exact duplicate removed, conflicting "
            "collision kept)")
    _assert(len(unique) == 3, "D07", "retained frame size matches report")
    _assert(report["duplicate_record_count"] == 1, "D07",
            "one duplicate REJECTED (exact only)")
    _assert(report["input_record_count"]
            == report["unique_record_count"]
            + report["duplicate_record_count"], "D07",
            "input == retained + rejected duplicates")
    _assert(report["exact_duplicate_count"] == 1
            and report["conflicting_duplicate_count"] == 1, "D07",
            "audit rows split exact vs conflicting")
    _assert(report["audit_duplicate_record_count"] == 2
            and len(duplicates) == 2, "D07",
            "audit view holds both duplicate rows")
    _assert(report["retained_conflicting_record_count"] == 1, "D07",
            "conflicting record reported as retained")
    _assert(report["business_key"] == ["policy_id"], "D07",
            "business key is policy_id")


def test_d08_empty_dataframe() -> None:
    _sep("D08  Empty DataFrame handled")
    empty = _valid_frame([])
    unique, duplicates, report = deduplicate_dataframe(empty)
    _assert(len(unique) == 0 and len(duplicates) == 0, "D08",
            "empty outputs")
    _assert(report["input_record_count"] == 0
            and report["unique_record_count"] == 0
            and report["duplicate_record_count"] == 0,
            "D08", "zero counts reported")
    _assert("duplicate_type" in duplicates.columns, "D08",
            "annotation columns present on empty output")


def test_d09_missing_premium_duplicates() -> None:
    _sep("D09  NaN premium duplicates compare as exact duplicates")
    rows = [
        _row(policy_id="P1001", premium=np.nan, csv_line="2"),
        _row(policy_id="P1001", premium=np.nan, csv_line="8"),
    ]
    unique, duplicates, report = deduplicate_dataframe(_valid_frame(rows))
    _assert(len(unique) == 1 and len(duplicates) == 1, "D09",
            "NaN == NaN treated as equal for duplicate comparison")
    _assert(duplicates["duplicate_type"].tolist() == ["exact"], "D09",
            "classified as exact duplicate")


def test_d10_no_mutation() -> None:
    _sep("D10  Input DataFrame is not mutated")
    rows = [
        _row(policy_id="P1001", csv_line="2"),
        _row(policy_id="P1001", csv_line="3"),
    ]
    frame = _valid_frame(rows)
    snapshot = frame.copy(deep=True)
    deduplicate_dataframe(frame)
    pd.testing.assert_frame_equal(frame, snapshot)
    _assert(True, "D10", "input frame unchanged after deduplication")


# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("PolicyFlow - Silver Deduplicator Tests")
    print("=" * 60)
    test_d01_exact_duplicates_removed()
    test_d02_deterministic_retention()
    test_d03_conflicting_duplicate_flagged()
    test_d04_same_name_different_policy()
    test_d05_similar_records_distinct_ids_kept()
    test_d06_duplicate_annotations()
    test_d07_counts_consistent()
    test_d08_empty_dataframe()
    test_d09_missing_premium_duplicates()
    test_d10_no_mutation()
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
