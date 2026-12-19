"""
test_reconciliation.py
───────────────────────
Row-level reconciliation of the real-data Silver outputs against the
official benchmark data/reference/Expected_Results.csv.

Scope and rules
───────────────
* Uses the genuine regional CSVs from data/input/ (never synthetic data)
  and the existing Bronze ingestion + schema mapping + Silver pipeline.
* The benchmark file is used HERE ONLY, as acceptance-test evidence.
  Production processing logic (silver/ package) never reads it.
* Reconciliation key: (source_file, csv_line) composite.
* Compared per record: policy_id, expected_status vs actual status,
  reason (benchmark-compatible label), normalized_premium_gbp and
  normalized_start_date wherever the benchmark provides them.
* Mismatch categories reported: missing records, extra records,
  incorrect validation status, incorrect rejection reasons, incorrect
  normalized premiums, incorrect normalized dates, duplicate keys.
* Writes data/reports/reconciliation_report.csv with one row per input
  record and 'mismatch_codes' empty for fully reconciled rows.

Test inventory
───────────────
R01  Benchmark file present and structurally valid (3000 rows, unique keys)
R02  Output files written with expected row counts (STEP 7 deliverables)
R03  Benchmark totals: 3000 input = 2700 valid + 300 rejected
R04  Region-wise totals: 1000/900/100 for each region
R05  Duplicate handling: 28 'Duplicate policy ID' rejections that are a
     subset of rejected records and present in the duplicate audit view
R06  Rejection reason distribution equals the acceptance-criteria counts
R07  Full row-level reconciliation: zero missing, extra, status, reason,
     policy_id, premium or date mismatches across all 3000 records
R08  Output value formats: premiums two-decimal, dates ISO where present
R09  Determinism: repeated pipeline runs reproduce identical silver and
     rejected-reason content
"""

from __future__ import annotations

import json
import sys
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
    write_silver_outputs,
)

_failures: list[str] = []
FIXED_AT = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)

INPUT_DIR = PROJECT_ROOT / "data" / "input"
EXPECTED_PATH = PROJECT_ROOT / "data" / "reference" / "Expected_Results.csv"
REPORT_PATH = PROJECT_ROOT / "data" / "reports" / "reconciliation_report.csv"

REGIONAL_FILES = [
    ("England_Policies.csv", "England"),
    ("Scotland_Policies.csv", "Scotland"),
    ("Wales_Policies.csv", "Wales"),
]

# Acceptance criteria (test-side constants only; production code never
# sees these numbers).
EXPECTED_REASON_TOTALS = {
    "Premium must be positive": 61,
    "Non-numeric premium": 31,
    "Missing premium": 30,
    "Missing policy type": 30,
    "Invalid start date": 30,
    "Missing start date": 30,
    "Missing policy ID": 30,
    "Missing customer name": 30,
    "Duplicate policy ID": 28,
}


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
# Helpers
# ---------------------------------------------------------------------------

def _text(value) -> str:
    """Missing-safe string rendering shared by actual/expected sides."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _premium(value) -> str:
    if not _text(value):
        return ""
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return _text(value)


def _load_expected() -> pd.DataFrame:
    if not EXPECTED_PATH.exists():
        raise FileNotFoundError(
            f"Benchmark file missing: {EXPECTED_PATH}. Restore "
            f"data/reference/Expected_Results.csv before reconciling."
        )
    return pd.read_csv(EXPECTED_PATH, dtype=str, keep_default_na=False)


def _build_batches() -> list[tuple[pd.DataFrame, dict]]:
    if not all((INPUT_DIR / name).exists() for name, _ in REGIONAL_FILES):
        missing = [name for name, _ in REGIONAL_FILES
                   if not (INPUT_DIR / name).exists()]
        raise FileNotFoundError(
            f"Regional CSVs missing in {INPUT_DIR}: {missing}"
        )
    batches = []
    for name, region in REGIONAL_FILES:
        df, metadata = ingest_csv(INPUT_DIR / name, region)
        mapped, _report = map_schema(df, metadata, use_semantic=False)
        batches.append((mapped, metadata))
    return batches


def _run_pipeline(batches) -> dict:
    return run_silver_pipeline(batches, processed_at=FIXED_AT)


def _actual_records(result: dict) -> dict[tuple, dict]:
    """Actual outcome per (source_file, csv_line) key."""
    records: dict[tuple, dict] = {}

    def _key(row) -> tuple:
        return (_text(row.get("source_file")), _text(row.get("csv_line")))

    for _, row in result["silver_data"].iterrows():
        records[_key(row)] = {
            "status": "Valid",
            "reason": "",
            "policy_id": _text(row.get("policy_id")),
            "premium": _premium(row.get("premium_amount")),
            "date": _text(row.get("start_date")),
        }
    for _, row in result["rejected_data"].iterrows():
        records[_key(row)] = {
            "status": "Invalid",
            "reason": _text(row.get("rejection_reason")),
            "policy_id": _text(row.get("policy_id")),
            "premium": _premium(row.get("premium_amount")),
            "date": _text(row.get("start_date")),
        }
    return records


def _expected_records(expected: pd.DataFrame) -> dict[tuple, dict]:
    records: dict[tuple, dict] = {}
    for _, row in expected.iterrows():
        key = (_text(row["source_file"]), _text(row["csv_line"]))
        records[key] = {
            "status": _text(row["expected_status"]),
            "reason": _text(row["reason"]),
            "policy_id": _text(row["policy_id"]),
            "premium": _text(row["normalized_premium_gbp"]),
            "date": _text(row["normalized_start_date"]),
        }
    return records


def _reconcile(actual: dict, expected: dict) -> tuple[pd.DataFrame, dict]:
    """Per-record comparison; returns (report_frame, mismatch counters)."""
    counters = {
        "missing_in_actual": 0,
        "extra_in_actual": 0,
        "status_mismatch": 0,
        "reason_mismatch": 0,
        "policy_id_mismatch": 0,
        "premium_mismatch": 0,
        "start_date_mismatch": 0,
        "duplicate_keys_actual": 0,
        "duplicate_keys_expected": 0,
    }
    rows = []
    for key in sorted(set(expected) | set(actual)):
        exp = expected.get(key)
        act = actual.get(key)
        codes: list[str] = []
        if exp is None:
            codes.append("EXTRA_IN_ACTUAL")
            counters["extra_in_actual"] += 1
        elif act is None:
            codes.append("MISSING_IN_ACTUAL")
            counters["missing_in_actual"] += 1
        else:
            if exp["status"] != act["status"]:
                codes.append("STATUS")
                counters["status_mismatch"] += 1
            if exp["reason"] != act["reason"]:
                codes.append("REASON")
                counters["reason_mismatch"] += 1
            if exp["policy_id"] != act["policy_id"]:
                codes.append("POLICY_ID")
                counters["policy_id_mismatch"] += 1
            if exp["premium"] and exp["premium"] != act["premium"]:
                codes.append("PREMIUM")
                counters["premium_mismatch"] += 1
            if exp["date"] and exp["date"] != act["date"]:
                codes.append("START_DATE")
                counters["start_date_mismatch"] += 1
        rows.append({
            "source_file": key[0],
            "csv_line": key[1],
            "expected_status": exp["status"] if exp else "",
            "actual_status": act["status"] if act else "",
            "expected_reason": exp["reason"] if exp else "",
            "actual_reason": act["reason"] if act else "",
            "expected_policy_id": exp["policy_id"] if exp else "",
            "actual_policy_id": act["policy_id"] if act else "",
            "expected_premium": exp["premium"] if exp else "",
            "actual_premium": act["premium"] if act else "",
            "expected_start_date": exp["date"] if exp else "",
            "actual_start_date": act["date"] if act else "",
            "mismatch_codes": ";".join(codes),
        })
    report = pd.DataFrame(rows, columns=[
        "source_file", "csv_line", "expected_status", "actual_status",
        "expected_reason", "actual_reason", "expected_policy_id",
        "actual_policy_id", "expected_premium", "actual_premium",
        "expected_start_date", "actual_start_date", "mismatch_codes",
    ])
    return report, counters


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_r01_benchmark_structure() -> None:
    _sep("R01  Benchmark file present and structurally valid")
    expected = _load_expected()
    _assert(len(expected) == 3000, "R01",
            f"3000 benchmark rows (got {len(expected)})")
    keys = list(zip(expected["source_file"], expected["csv_line"]))
    _assert(len(keys) == len(set(keys)), "R01",
            "benchmark reconciliation keys unique")
    _assert(set(expected["expected_status"]) == {"Valid", "Invalid"}, "R01",
            "benchmark statuses limited to Valid/Invalid")


def test_r02_output_files() -> None:
    _sep("R02  STEP 7 output files written with expected row counts")
    result = _run_and_write()
    paths, meta = result["paths"], result["metadata"]
    for name, path in paths.items():
        _assert(Path(path).exists(), "R02", f"file written: {path}")
    valid_csv = pd.read_csv(paths["valid_policies"], dtype=str,
                            keep_default_na=False)
    invalid_csv = pd.read_csv(paths["invalid_policies"], dtype=str,
                             keep_default_na=False)
    dup_csv = pd.read_csv(paths["duplicate_policies"], dtype=str,
                          keep_default_na=False)
    _assert(len(valid_csv) == meta["final_silver_record_count"], "R02",
            f"valid_policies.csv rows == final silver count "
            f"({meta['final_silver_record_count']})")
    _assert(len(invalid_csv) == meta["total_rejected_record_count"], "R02",
            f"invalid_policies.csv rows == total rejected "
            f"({meta['total_rejected_record_count']})")
    _assert(len(dup_csv) == meta["duplicate_audit_record_count"], "R02",
            f"duplicate_policies.csv rows == duplicate audit rows "
            f"({meta['duplicate_audit_record_count']})")
    with open(paths["processing_summary"], encoding="utf-8") as fh:
        summary = json.load(fh)
    _assert(summary["input_record_count"] == 3000, "R02",
            "processing_summary.json reports 3000 input records")
    _assert(summary["total_rejected_record_count"]
            == summary["invalid_record_count"]
            + summary["duplicate_record_count"], "R02",
            "processing_summary.json rejected totals consistent")


def test_r03_benchmark_totals() -> None:
    _sep("R03  Benchmark totals: 3000 = 2700 valid + 300 rejected")
    result = _run_and_write()
    m = result["metadata"]
    _assert(m["input_record_count"] == 3000, "R03", "3000 input records")
    _assert(m["final_silver_record_count"] == 2700, "R03",
            f"2700 final valid records "
            f"(got {m['final_silver_record_count']})")
    _assert(m["total_rejected_record_count"] == 300, "R03",
            f"300 rejected records "
            f"(got {m['total_rejected_record_count']})")
    _assert(m["final_silver_record_count"]
            + m["total_rejected_record_count"]
            == m["input_record_count"], "R03",
            "final valid + total rejected == total input")


def test_r04_region_totals() -> None:
    _sep("R04  Region-wise totals: 1000 input / 900 valid / 100 rejected")
    result = _run_and_write()
    counts = result["metadata"]["region_counts"]
    _assert(sorted(counts) == ["England", "Scotland", "Wales"], "R04",
            "all three regions reported")
    for region, entry in sorted(counts.items()):
        _assert(entry["input_record_count"] == 1000
                and entry["final_valid_record_count"] == 900
                and entry["rejected_record_count"] == 100, "R04",
                f"{region}: {entry}")


def test_r05_duplicate_handling() -> None:
    _sep("R05  Duplicate rejections: subset of rejected, audit-viewed")
    result = _run_and_write()
    meta = result["metadata"]
    rejected = result["result"]["rejected_data"]
    duplicates = result["result"]["duplicate_data"]
    dup_rejected = rejected[
        rejected["rejection_reason"] == "Duplicate policy ID"
    ]
    _assert(len(dup_rejected) == 28, "R05",
            f"28 duplicate rejections (got {len(dup_rejected)})")
    _assert(len(dup_rejected) == meta["duplicate_record_count"], "R05",
            "duplicate rejections counted once (never double counted)")
    rejected_keys = {
        (_text(r.get("source_file")), _text(r.get("csv_line")))
        for _, r in dup_rejected.iterrows()
    }
    dup_audit_keys = {
        (_text(r.get("source_file")), _text(r.get("csv_line")))
        for _, r in duplicates.iterrows()
    }
    _assert(rejected_keys.issubset(dup_audit_keys), "R05",
            "duplicate rejections are a subset of the duplicate audit view")
    _assert(duplicates["record_disposition"].eq("removed_duplicate").all(),
            "R05", "every audited duplicate on this dataset is a rejected "
                   "exact duplicate (no conflicting collisions present)")
    retained_lines = duplicates["retained_csv_line"].astype(str).tolist()
    dup_lines = duplicates["csv_line"].astype(str).tolist()
    _assert(all(int(r) < int(d) for r, d in zip(retained_lines, dup_lines)),
            "R05",
            "retention is deterministic: every rejected duplicate points "
            "to an earlier source line")


def test_r06_reason_distribution() -> None:
    _sep("R06  Rejection reason distribution matches acceptance criteria")
    result = _run_and_write()
    distribution = result["metadata"]["rejection_reason_distribution"]
    _assert(distribution == EXPECTED_REASON_TOTALS, "R06",
            f"reason distribution equals the benchmark totals "
            f"(got {distribution})")
    _assert(sum(distribution.values()) == 300, "R06",
            "distribution sums to the 300 rejected records")


def test_r07_row_level_reconciliation() -> None:
    _sep("R07  Row-level reconciliation across all 3000 records")
    result = _run_and_write()
    expected = _expected_records(_load_expected())
    actual = _actual_records(result["result"])
    actual_keys = list(actual)
    expected_keys = list(expected)
    counters = {
        "duplicate_keys_actual":
            len(actual_keys) - len(set(actual_keys)),
        "duplicate_keys_expected":
            len(expected_keys) - len(set(expected_keys)),
    }
    report, mismatches = _reconcile(actual, expected)
    counters.update(mismatches)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(REPORT_PATH, index=False)
    print(f"  ->  Saved: {REPORT_PATH}")

    for name, count in counters.items():
        _assert(count == 0, "R07", f"{name} == 0 (got {count})")
    reconciled = int((report["mismatch_codes"] == "").sum())
    _assert(reconciled == 3000, "R07",
            f"all 3000 records reconciled (got {reconciled})")
    mismatched = int((report["mismatch_codes"] != "").sum())
    _assert(mismatched == 0, "R07",
            f"zero mismatched records (got {mismatched})")
    print("  NOTE  reconciliation_report.csv holds one row per input "
          "record with empty mismatch_codes for reconciled rows")


def test_r08_output_formats() -> None:
    _sep("R08  Output premium/date formats benchmark-compatible")
    result = _run_and_write()
    valid_csv = pd.read_csv(result["paths"]["valid_policies"], dtype=str,
                            keep_default_na=False)
    invalid_csv = pd.read_csv(result["paths"]["invalid_policies"], dtype=str,
                              keep_default_na=False)
    import re  # noqa: PLC0415
    premium_re = re.compile(r"^-?\d+\.\d{2}$")
    date_re = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    for label, frame in (("valid", valid_csv), ("invalid", invalid_csv)):
        premiums = [v for v in frame["premium_amount"] if v.strip()]
        dates = [v for v in frame["start_date"] if v.strip()]
        _assert(all(premium_re.match(v) for v in premiums), "R08",
                f"{label} premiums formatted to two decimals "
                f"({len(premiums)} values)")
        _assert(all(date_re.match(v) for v in dates), "R08",
                f"{label} dates formatted as ISO 8601 ({len(dates)} values)")
    rejected_reason_rows = invalid_csv[
        invalid_csv["rejection_reason"].str.strip() != ""
    ]
    _assert(len(rejected_reason_rows) == len(invalid_csv), "R08",
            "every rejected row carries a benchmark reason label")


def test_r09_determinism() -> None:
    _sep("R09  Determinism of real-data Silver outputs")
    batches = _build_batches()
    first = _run_pipeline(batches)
    second = _run_pipeline(_build_batches())
    s1 = first["silver_data"].sort_values(
        ["source_file", "csv_line"]).reset_index(drop=True)
    s2 = second["silver_data"].sort_values(
        ["source_file", "csv_line"]).reset_index(drop=True)
    compare_cols = [c for c in s1.columns if c != "batch_id"]
    pd.testing.assert_frame_equal(s1[compare_cols], s2[compare_cols])
    _assert(True, "R09", "silver content identical across repeated runs")
    _assert(first["silver_metadata"]["rejection_reason_distribution"]
            == second["silver_metadata"]["rejection_reason_distribution"],
            "R09", "rejection reason distribution identical across runs")


# ---------------------------------------------------------------------------
# Shared runner (caches the pipeline result for the file-writing tests)
# ---------------------------------------------------------------------------

_CACHE: dict = {}


def _run_and_write() -> dict:
    if "result" not in _CACHE:
        batches = _build_batches()
        _CACHE["result"] = _run_pipeline(batches)
        _CACHE["paths"] = write_silver_outputs(_CACHE["result"])
        _CACHE["metadata"] = _CACHE["result"]["silver_metadata"]
    return _CACHE


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("PolicyFlow - Silver Real-Data Benchmark Reconciliation")
    print("=" * 60)
    test_r01_benchmark_structure()
    result = None
    try:
        result = _run_and_write()
    except FileNotFoundError as exc:
        print(f"\nRESULT: SKIPPED - {exc}")
        sys.exit(2)
    test_r02_output_files()
    test_r03_benchmark_totals()
    test_r04_region_totals()
    test_r05_duplicate_handling()
    test_r06_reason_distribution()
    test_r07_row_level_reconciliation()
    test_r08_output_formats()
    test_r09_determinism()

    m = result["metadata"]
    print(f"\n{'=' * 60}")
    print("Final report")
    print(f"  Total processed records : {m['input_record_count']}")
    for region, counts in sorted(m["region_counts"].items()):
        print(f"  {counts['input_record_count']:>4} input | "
              f"{counts['final_valid_record_count']:>4} valid | "
              f"{counts['rejected_record_count']:>4} rejected "
              f"| {region}")
    print(f"  Total duplicate records  : {m['duplicate_record_count']} "
          f"(audit rows: {m['duplicate_audit_record_count']})")
    print("  Rejection reason distribution:")
    for reason, count in sorted(
            m["rejection_reason_distribution"].items()):
        print(f"    {count:>4}  {reason}")
    print(f"\n{'=' * 60}")
    if _failures:
        print(f"RESULT: {len(_failures)} test(s) FAILED:")
        for f in _failures:
            print(f"  FAIL  {f}")
        sys.exit(1)
    print("RESULT: ALL 3000 RECORDS RECONCILED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
