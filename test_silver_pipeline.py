"""
test_silver_pipeline.py
────────────────────────
Integration tests for the Silver pipeline (silver/pipeline.py).

The real regional CSVs are git-ignored and may be absent, so the suite
builds synthetic regional CSVs with the SAME header aliases and the SAME
value messiness documented for the real files in test_pipeline.py, runs
the genuine Bronze ingestion + schema mapping over them exactly once per
file, and then runs the Silver pipeline over the combined mapped batches.

When the real files exist under data/input/, an additional real-data pass
is executed (guarded, non-fatal if absent).

Test inventory
--------------
P01  Full Bronze -> mapping -> Silver integration over three regions
P02  Count consistency: silver + quarantine + duplicates == normalized
P03  Silver records are unique on the business key and correctly retained
P04  Quarantine contains exactly the defective rows with correct codes
P05  Multi-failure record retains all reason codes
P06  Duplicate outputs: exact vs conflicting, retained references,
     consolidated rejected output with benchmark reason labels
P07  Normalized values in silver (numeric premium, ISO dates, trimmed text)
P08  Region / source file / batch / csv_line lineage preserved everywhere
P09  Wales missing city/customer_id columns do not reject valid records
P10  silver_data carries no raw_* columns; quarantine keeps them
P11  Determinism: identical inputs produce identical silver/quarantine
P12  Input mapped frames are not mutated by the pipeline
P13  Empty input handled
P14  run_silver_from_csv single-region API works
P15  silver_data is a valid input for anomaly_detection.detect_anomalies
P16  Real regional CSVs (when present) produce consistent counts
"""

from __future__ import annotations

import csv
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bronze import ingest_csv
from schema_mapping import map_schema
from silver.pipeline import (
    run_silver_pipeline,
    run_silver_from_csv,
    run_silver_for_input_dir,
)

_failures: list[str] = []
FIXED_AT = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)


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


# ---------------------------------------------------------------------------
# Synthetic regional CSVs (same aliases and messiness as the real files)
# ---------------------------------------------------------------------------

ENGLAND_ROWS = [
    # policy_id, customer_id, customer_name, policy_type, premium, start, city
    ["P9001", "C001", "  Alice   Smith ", " motor ", "\u00a31,865.92",
     "05 Jul 2026", "  London "],
    ["P9002", "C002", "Bob Jones", "Life", "", "2026-01-01", "Leeds"],
    ["P9003", "C003", "Carol White", "Health", "ABC", "24/11/2026", "Bristol"],
    ["P9004", "C004", "Dave Green", "Home", "1500", "", "Manchester"],
    ["P9005", "C005", "Eve Black", "Travel", "3,692.31", "99-99-9999",
     "Liverpool"],
    ["", "C006", "Fred Grey", "Motor", "0", "10-06-2026", "Sheffield"],
    ["P9001", "C001", "Alice Smith", "Motor", "1,865.92", "2026-07-05",
     "London"],          # exact duplicate of row 1 (post-normalization)
    ["P9001", "C001", "Alice Smith", "Motor", "2000", "2026-07-05",
     "London"],          # conflicting duplicate of row 1
]

SCOTLAND_ROWS = [
    ["P9101", "C101", "Iain McLeod", " property ", "3,692.31", "24/11/2026",
     "Glasgow"],
    ["P9102", "C102", "Fiona Campbell", "Life", "1500", "2026-01-01",
     "Aberdeen"],
    ["P9103", "C103", "Fiona Campbell", "Life", "1500", "2026-01-01",
     "Dundee"],       # same policyholder, different legitimate policies
]

WALES_ROWS = [
    # no customer id, no city columns (mirrors the real Wales file)
    ["P9201", "Cerys Hughes", " travel ", "854.14", "10-06-2026"],
    ["P9202", "Rhys Morgan", "Life", "-5", "2026-02-02"],
    ["P9203", "Elin Evans", " pet ", "999.99", "16 Mar 2026"],
]

EXPECTED_SILVER_IDS = {"P9001", "P9101", "P9102", "P9103", "P9201", "P9203"}
EXPECTED_INVALID_COUNT = 6     # rows 2-6 in England + negative premium Wales
EXPECTED_DUPLICATE_REMOVED = 1   # exact duplicate of P9001 rejected
EXPECTED_DUPLICATE_AUDIT = 2     # exact + conflicting audit rows
EXPECTED_FINAL_SILVER = 7        # 8 valid - 1 rejected exact duplicate


def _write_regional_csvs(base: Path) -> list[tuple[Path, str]]:
    england = base / "England_Policies.csv"
    with england.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["PolicyID", "CustomerID", "CustomerName",
                         "PolicyType", "Premium", "StartDate", "City"])
        writer.writerows(ENGLAND_ROWS)

    scotland = base / "Scotland_Policies.csv"
    with scotland.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Policy_Number", "CustID", "InsuredName",
                         "PolicyCategory", "AnnualPremium",
                         "CommencementDate", "City"])
        writer.writerows(SCOTLAND_ROWS)

    wales = base / "Wales_Policies.csv"
    with wales.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["PolicyNo", "PolicyholderName", "ProductType",
                         "Cost", "EffectiveDate"])
        writer.writerows(WALES_ROWS)

    return [(england, "England"), (scotland, "Scotland"), (wales, "Wales")]


def _build_batches(tmp: Path) -> list[tuple[pd.DataFrame, dict]]:
    """Ingest each synthetic regional CSV once and map it once."""
    batches = []
    for path, region in _write_regional_csvs(tmp):
        df, metadata = ingest_csv(path, region)
        mapped, _report = map_schema(df, metadata, use_semantic=False)
        batches.append((mapped, metadata))
    return batches


def _run(tmp: Path) -> dict:
    batches = _build_batches(tmp)
    return run_silver_pipeline(batches, processed_at=FIXED_AT)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_p01_full_integration() -> None:
    _sep("P01  Full Bronze -> mapping -> Silver integration")
    with tempfile.TemporaryDirectory() as tmp:
        result = _run(Path(tmp))
        meta = result["silver_metadata"]
        _assert(len(result["silver_data"]) == EXPECTED_FINAL_SILVER, "P01",
                f"final silver count {EXPECTED_FINAL_SILVER} "
                f"(got {len(result['silver_data'])})")
        _assert(meta["input_record_count"] == 14, "P01",
                f"input count 14 (got {meta['input_record_count']})")
        _assert(meta["normalized_record_count"] == 14, "P01",
                "normalization preserves every record")
        _assert(meta["valid_record_count"] == 8, "P01",
                f"valid count 8 (got {meta['valid_record_count']})")
        _assert(meta["invalid_record_count"] == EXPECTED_INVALID_COUNT, "P01",
                f"invalid count {EXPECTED_INVALID_COUNT} "
                f"(got {meta['invalid_record_count']})")
        _assert(meta["duplicate_record_count"] == EXPECTED_DUPLICATE_REMOVED,
                "P01",
                f"duplicate rejections {EXPECTED_DUPLICATE_REMOVED} "
                f"(got {meta['duplicate_record_count']})")
        _assert(len(result["quarantine_data"]) == EXPECTED_INVALID_COUNT,
                "P01", "quarantine frame matches invalid count")
        _assert(len(result["duplicate_data"]) == EXPECTED_DUPLICATE_AUDIT,
                "P01", "duplicate audit frame holds both duplicate rows")
        _assert(len(result["rejected_data"])
                == EXPECTED_INVALID_COUNT + EXPECTED_DUPLICATE_REMOVED,
                "P01", "consolidated rejected output = quarantine + "
                       "duplicate rejections")
        _assert(len(result["rejection_report"]) == EXPECTED_INVALID_COUNT,
                "P01", "rejection report has one entry per quarantined "
                       "record")


def test_p02_count_consistency() -> None:
    _sep("P02  Count consistency equations")
    with tempfile.TemporaryDirectory() as tmp:
        result = _run(Path(tmp))
        m = result["silver_metadata"]
        _assert(m["normalized_record_count"] == m["input_record_count"],
                "P02", "normalized == input")
        _assert(m["valid_record_count"] + m["invalid_record_count"]
                == m["normalized_record_count"], "P02", "valid + invalid == normalized")
        _assert(m["final_silver_record_count"] == m["valid_record_count"]
                - m["duplicate_record_count"], "P02",
                "final silver == valid - duplicates removed")
        _assert(len(result["silver_data"]) + len(result["quarantine_data"])
                + len(result["duplicate_data"])
                == m["normalized_record_count"]
                + (len(result["duplicate_data"])
                   - m["duplicate_record_count"]), "P02",
                "silver + quarantine + duplicates_removed == normalized "
                "(duplicate_data additionally holds retained conflicting "
                "audit rows)")
        _assert(m["final_valid_record_count"]
                + m["total_rejected_record_count"]
                == m["total_input_record_count"], "P02",
                "benchmark totals: final valid + total rejected == input")
        _assert(m["total_rejected_record_count"]
                == m["invalid_record_count"]
                + m["duplicate_record_count"], "P02",
                "total rejected == quarantine + duplicate rejections "
                "(no record counted twice)")


def test_p03_silver_uniqueness_and_retention() -> None:
    _sep("P03  Silver retention: exact duplicate rejected, conflict kept")
    with tempfile.TemporaryDirectory() as tmp:
        result = _run(Path(tmp))
        silver = result["silver_data"]
        ids = set(silver["policy_id"])
        _assert(ids == EXPECTED_SILVER_IDS, "P03",
                f"retained ids correct (got {sorted(ids)})")
        p9001_rows = silver[silver["policy_id"] == "P9001"]
        _assert(len(p9001_rows) == 2, "P03",
                "conflicting same-key record retained alongside the "
                "earliest record (legitimate policy not deleted)")
        earliest = p9001_rows[
            p9001_rows["csv_line"].astype(str) == "2"
        ].iloc[0]
        _assert(float(earliest["premium_amount"]) == 1865.92, "P03",
                "earliest P9001 record (premium 1865.92) retained")
        conflict = p9001_rows[
            p9001_rows["csv_line"].astype(str) == "9"
        ].iloc[0]
        _assert(float(conflict["premium_amount"]) == 2000.0, "P03",
                "conflicting P9001 record (premium 2000) also retained")
        exact_dup_rows = silver[
            (silver["policy_id"] == "P9001")
            & (silver["csv_line"].astype(str) == "8")
        ]
        _assert(len(exact_dup_rows) == 0, "P03",
                "exact duplicate row removed from silver")


def test_p04_quarantine_contents() -> None:
    _sep("P04  Quarantine holds exactly the defective rows")
    with tempfile.TemporaryDirectory() as tmp:
        result = _run(Path(tmp))
        q = result["quarantine_data"]
        reasons = {str(row["rejection_reason_codes"]): row["policy_id"]
                   for _, row in q.iterrows()}
        codes = sorted(reasons)
        _assert(any("REQUIRED_FIELD_MISSING:premium_amount" in c for c in codes),
                "P04", "empty premium quarantined")
        _assert(any("VALUE_NOT_NUMERIC:premium_amount" in c for c in codes),
                "P04", "'ABC' premium quarantined")
        _assert(any("REQUIRED_FIELD_MISSING:start_date" in c for c in codes),
                "P04", "empty start_date quarantined")
        _assert(any("DATE_INVALID:start_date" in c for c in codes),
                "P04", "'99-99-9999' date quarantined")
        _assert(any("REQUIRED_FIELD_MISSING:policy_id" in c for c in codes),
                "P04", "missing policy_id quarantined")
        _assert(any("VALUE_OUT_OF_RANGE:premium_amount" in c for c in codes),
                "P04", "zero and negative premiums quarantined")
        _assert(all(row["quarantine_id"] for _, row in q.iterrows()), "P04",
                "every quarantined record has an id")
        _assert(all(row["quarantined_at_utc"] == FIXED_AT.isoformat()
                    for _, row in q.iterrows()), "P04",
                "processing timestamp recorded")


def test_p05_multi_failure_record() -> None:
    _sep("P05  Multi-failure record retains all reasons")
    with tempfile.TemporaryDirectory() as tmp:
        result = _run(Path(tmp))
        q = result["quarantine_data"]
        multi = q[q["raw_start_date"] == "10-06-2026"]
        _assert(len(multi) == 1, "P05", "the multi-failure row is present")
        codes = str(multi.iloc[0]["rejection_reason_codes"]).split("|")
        _assert("REQUIRED_FIELD_MISSING:policy_id" in codes, "P05",
                "missing policy id reason retained")
        _assert("VALUE_OUT_OF_RANGE:premium_amount" in codes, "P05",
                "zero premium reason retained")
        _assert(len(codes) == 2, "P05",
                f"both codes on one record (got {codes})")
        m = result["silver_metadata"]
        counts = m["validation_failure_counts_by_reason"]
        total_counts = sum(counts.values())
        _assert(total_counts >= m["invalid_record_count"], "P05",
                "reason counts (record-level per code) >= invalid records")
        _assert(counts.get("REQUIRED_FIELD_MISSING:policy_id") == 1, "P05",
                "failure counts by reason reported")


def test_p06_duplicate_outputs() -> None:
    _sep("P06  Duplicate outputs: exact vs conflicting + references")
    with tempfile.TemporaryDirectory() as tmp:
        result = _run(Path(tmp))
        dups = result["duplicate_data"]
        types = sorted(dups["duplicate_type"].tolist())
        _assert(types == ["conflicting", "exact"], "P06",
                f"one exact and one conflicting duplicate (got {types})")
        _assert(sorted(dups["record_disposition"].tolist())
                == ["removed_duplicate", "retained_conflicting"], "P06",
                "dispositions mark rejection vs audit-only retention")
        _assert(set(dups["policy_id"]) == {"P9001"}, "P06",
                "duplicates reference the duplicated policy id")
        _assert(all(row["retained_policy_id"] == "P9001"
                    for _, row in dups.iterrows()), "P06",
                "retained policy id annotated")
        _assert(all(str(row["retained_csv_line"]) == "2"
                    for _, row in dups.iterrows()), "P06",
                "retained csv_line annotated")
        m = result["silver_metadata"]
        _assert(m["duplicate_breakdown"] == {"exact": 1, "conflicting": 1},
                "P06", "metadata duplicate breakdown reported")
        _assert(m["duplicate_record_count"] == EXPECTED_DUPLICATE_REMOVED,
                "P06", "only the exact duplicate is counted as rejected")
        _assert(m["duplicate_audit_record_count"]
                == EXPECTED_DUPLICATE_AUDIT, "P06",
                "audit view size reported in metadata")
        rejected = result["rejected_data"]
        _assert(len(rejected) == EXPECTED_INVALID_COUNT
                + EXPECTED_DUPLICATE_REMOVED, "P06",
                "consolidated rejected output holds quarantine rows plus "
                "the rejected duplicate")
        dup_rejected = rejected[
            rejected["rejection_reason"] == "Duplicate policy ID"
        ]
        _assert(len(dup_rejected) == 1
                and dup_rejected["csv_line"].astype(str).tolist() == ["8"],
                "P06",
                "the rejected duplicate appears once with reason "
                "'Duplicate policy ID'")
        _assert(m["rejection_reason_distribution"]
                .get("Duplicate policy ID") == 1, "P06",
                "reason distribution counts duplicate rejections once")


def test_p07_normalized_values_in_silver() -> None:
    _sep("P07  Normalized values in silver output")
    with tempfile.TemporaryDirectory() as tmp:
        result = _run(Path(tmp))
        silver = result["silver_data"]
        _assert(pd.api.types.is_float_dtype(silver["premium_amount"]), "P07",
                "premium column is numeric")
        p9001 = silver[silver["policy_id"] == "P9001"].iloc[0]
        _assert(float(p9001["premium_amount"]) == 1865.92, "P07",
                "'£1,865.92' parsed to 1865.92")
        _assert(p9001["customer_name"] == "Alice Smith", "P07",
                "name whitespace trimmed and collapsed")
        _assert(p9001["policy_type"] == "Motor", "P07",
                "policy_type standardized through the value map")
        _assert(p9001["city"] == "London", "P07", "city trimmed")
        _assert(p9001["start_date"] == "2026-07-05", "P07",
                "'05 Jul 2026' normalized to ISO")
        wales = silver[silver["policy_id"] == "P9201"].iloc[0]
        _assert(wales["start_date"] == "2026-06-10", "P07",
                "'10-06-2026' normalized day-first to ISO")
        _assert(float(wales["premium_amount"]) == 854.14, "P07",
                "'854.14' premium parsed")
        pet = silver[silver["policy_id"] == "P9203"].iloc[0]
        _assert(pet["policy_type"] == "pet", "P07",
                "unknown policy type preserved as its trimmed original "
                "(' pet ' -> 'pet', never invented), still valid")


def test_p08_lineage_preserved() -> None:
    _sep("P08  Region / file / batch / csv_line lineage preserved")
    with tempfile.TemporaryDirectory() as tmp:
        result = _run(Path(tmp))
        silver = result["silver_data"]
        regions = set(silver["source_region"])
        _assert(regions == {"England", "Scotland", "Wales"}, "P08",
                "all three regions present in silver")
        files = set(silver["source_file"])
        _assert(files == {"England_Policies.csv", "Scotland_Policies.csv",
                          "Wales_Policies.csv"}, "P08",
                "canonical source files preserved in silver")
        _assert(silver["batch_id"].notna().all()
                and silver["csv_line"].notna().all(), "P08",
                "batch/csv lineage preserved in silver")
        q = result["quarantine_data"]
        _assert(set(q["source_region"]) == {"England", "Wales"}, "P08",
                "quarantine retains region lineage")
        dups = result["duplicate_data"]
        _assert(set(dups["source_region"]) == {"England"}, "P08",
                "duplicates retain region lineage")
        batches = result["silver_metadata"]["batches"]
        _assert(len(batches) == 3, "P08", "batch audit list has 3 entries")
        _assert(all(b["file_hash_sha256"] for b in batches), "P08",
                "bronze file hashes carried into silver metadata")


def test_p09_wales_optional_fields() -> None:
    _sep("P09  Wales missing city/customer_id does not reject valid records")
    with tempfile.TemporaryDirectory() as tmp:
        result = _run(Path(tmp))
        silver = result["silver_data"]
        wales_ids = set(silver.loc[
            silver["source_region"] == "Wales", "policy_id"])
        _assert(wales_ids == {"P9201", "P9203"}, "P09",
                "valid Wales records in silver despite missing optional columns")
        wales_row = silver[silver["policy_id"] == "P9201"].iloc[0]
        import pandas as pd2  # noqa: PLC0415
        _assert(pd2.isna(wales_row["city"])
                and pd2.isna(wales_row["customer_id"]), "P09",
                "absent optional columns stay missing (never fabricated)")


def test_p10_raw_columns_placement() -> None:
    _sep("P10  silver_data clean; quarantine keeps raw traceability")
    with tempfile.TemporaryDirectory() as tmp:
        result = _run(Path(tmp))
        silver_cols = list(result["silver_data"].columns)
        _assert(not any(c.startswith("raw_") for c in silver_cols), "P10",
                "no raw_* columns in the clean silver output")
        q_cols = list(result["quarantine_data"].columns)
        _assert("raw_premium_amount" in q_cols
                and "raw_start_date" in q_cols, "P10",
                "quarantine retains raw traceability columns")


def test_p11_determinism() -> None:
    _sep("P11  Identical inputs produce identical outputs")
    with tempfile.TemporaryDirectory() as tmp1, \
            tempfile.TemporaryDirectory() as tmp2:
        batches1 = _build_batches(Path(tmp1))
        result1 = run_silver_pipeline(batches1, processed_at=FIXED_AT)
        batches2 = _build_batches(Path(tmp2))
        result2 = run_silver_pipeline(batches2, processed_at=FIXED_AT)
        s1 = result1["silver_data"].sort_values("policy_id").reset_index(
            drop=True)
        s2 = result2["silver_data"].sort_values("policy_id").reset_index(
            drop=True)
        compare_cols = [c for c in s1.columns
                        if c not in ("batch_id",)]
        pd.testing.assert_frame_equal(s1[compare_cols], s2[compare_cols])
        _assert(True, "P11", "silver content identical across runs")
        q1 = sorted(result1["quarantine_data"]["rejection_reason_codes"])
        q2 = sorted(result2["quarantine_data"]["rejection_reason_codes"])
        _assert(q1 == q2, "P11", "quarantine reason codes identical")
        _assert(result1["silver_metadata"]["final_silver_record_count"]
                == result2["silver_metadata"]["final_silver_record_count"],
                "P11", "metadata counts identical")


def test_p12_inputs_not_mutated() -> None:
    _sep("P12  Pipeline does not mutate the mapped input frames")
    with tempfile.TemporaryDirectory() as tmp:
        batches = _build_batches(Path(tmp))
        snapshots = [frame.copy(deep=True) for frame, _ in batches]
        run_silver_pipeline(batches, processed_at=FIXED_AT)
        for (frame, _), snapshot in zip(batches, snapshots):
            pd.testing.assert_frame_equal(frame, snapshot)
        _assert(True, "P12", "all mapped frames unchanged")


def test_p13_empty_input() -> None:
    _sep("P13  Empty input handled")
    empty = pd.DataFrame(columns=[
        "policy_id", "customer_id", "customer_name", "policy_type",
        "premium_amount", "start_date", "city",
        "source_file", "source_region", "csv_line", "batch_id",
    ])
    meta = {"batch_id": "batch_empty", "source_region": "England",
            "source_file": "empty.csv", "row_count": 0}
    result = run_silver_pipeline([(empty, meta)], processed_at=FIXED_AT)
    m = result["silver_metadata"]
    _assert(len(result["silver_data"]) == 0
            and len(result["quarantine_data"]) == 0
            and len(result["duplicate_data"]) == 0, "P13",
            "all outputs empty")
    _assert(m["input_record_count"] == 0
            and m["final_silver_record_count"] == 0, "P13",
            "metadata counts zero")
    _assert(result["rejection_report"] == [], "P13", "rejection report empty")


def test_p14_single_region_api() -> None:
    _sep("P14  run_silver_from_csv single-region API")
    with tempfile.TemporaryDirectory() as tmp:
        paths = _write_regional_csvs(Path(tmp))
        wales_path = next(p for p, r in paths if r == "Wales")
        result = run_silver_from_csv(wales_path, "Wales",
                                     processed_at=FIXED_AT)
        m = result["silver_metadata"]
        _assert(len(result["silver_data"]) == 2, "P14",
                "two valid Wales records in silver")
        _assert(m["input_record_count"] == 3, "P14", "three input rows")
        _assert(m["invalid_record_count"] == 1, "P14",
                "negative premium quarantined")
        _assert(m["batches"][0]["source_region"] == "Wales", "P14",
                "single batch audit entry present")


def test_p15_anomaly_detection_interface() -> None:
    _sep("P15  silver_data feeds anomaly_detection.detect_anomalies")
    try:
        from anomaly_detection import detect_anomalies
    except Exception as exc:  # noqa: BLE001
        print(f"  SKIP  P15: anomaly_detection unavailable ({exc})")
        return
    with tempfile.TemporaryDirectory() as tmp:
        result = _run(Path(tmp))
        silver = result["silver_data"]
        enriched = detect_anomalies(silver, contamination=0.05)
        _assert(len(enriched) == len(silver), "P15",
                "anomaly detection preserves every silver record")
        _assert("anomaly_flag" in enriched.columns
                and "anomaly_score" in enriched.columns, "P15",
                "anomaly columns added")
        _assert(set(enriched["anomaly_flag"]).issubset({-1, 0, 1}), "P15",
                "flag values valid")


def test_p16_real_regional_files() -> None:
    _sep("P16  Real regional CSVs (executed only when present)")
    input_dir = PROJECT_ROOT / "data" / "input"
    present = [name for name, _ in
               [("England_Policies.csv", 0), ("Scotland_Policies.csv", 0),
                ("Wales_Policies.csv", 0)]
               if (input_dir / name).exists()]
    if len(present) < 3:
        print(f"  SKIP  P16: found {len(present)}/3 regional files "
              f"in {input_dir}")
        return
    result = run_silver_for_input_dir(input_dir, processed_at=FIXED_AT)
    m = result["silver_metadata"]
    _assert(m["input_record_count"] == 3000, "P16",
            f"3000 input records (got {m['input_record_count']})")
    _assert(m["normalized_record_count"] == 3000, "P16",
            "no record lost during normalization")
    _assert(m["final_silver_record_count"] == 2700, "P16",
            f"2700 final valid records "
            f"(got {m['final_silver_record_count']})")
    _assert(m["total_rejected_record_count"] == 300, "P16",
            f"300 total rejected records "
            f"(got {m['total_rejected_record_count']})")
    _assert(m["final_valid_record_count"] + m["total_rejected_record_count"]
            == 3000, "P16", "final valid + total rejected == 3000")
    _assert(m["duplicate_record_count"] == 28, "P16",
            f"28 duplicate rejections (got {m['duplicate_record_count']})")
    _assert(m["invalid_record_count"] == 272, "P16",
            f"272 validation-failure rejections "
            f"(got {m['invalid_record_count']})")
    _assert(len(result["silver_data"]) + len(result["quarantine_data"])
            + m["duplicate_record_count"] == 3000, "P16",
            "silver + quarantine + rejected duplicates == 3000")
    _assert(result["silver_data"]["policy_id"].is_unique, "P16",
            "policy_id unique in real silver output")
    for region, counts in sorted(m["region_counts"].items()):
        _assert(counts["input_record_count"] == 1000
                and counts["final_valid_record_count"] == 900
                and counts["rejected_record_count"] == 100, "P16",
                f"{region}: 1000 input / 900 valid / 100 rejected "
                f"(got {counts})")
    distribution = m["rejection_reason_distribution"]
    _assert(sum(distribution.values()) == 300, "P16",
            "reason distribution sums to the rejected record count")
    _assert(distribution.get("Duplicate policy ID") == 28, "P16",
            "duplicate rejections carry the benchmark reason label")


# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("PolicyFlow - Silver Pipeline Integration Tests")
    print("=" * 60)
    test_p01_full_integration()
    test_p02_count_consistency()
    test_p03_silver_uniqueness_and_retention()
    test_p04_quarantine_contents()
    test_p05_multi_failure_record()
    test_p06_duplicate_outputs()
    test_p07_normalized_values_in_silver()
    test_p08_lineage_preserved()
    test_p09_wales_optional_fields()
    test_p10_raw_columns_placement()
    test_p11_determinism()
    test_p12_inputs_not_mutated()
    test_p13_empty_input()
    test_p14_single_region_api()
    test_p15_anomaly_detection_interface()
    test_p16_real_regional_files()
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
