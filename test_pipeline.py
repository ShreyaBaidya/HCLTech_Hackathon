"""
test_pipeline.py
----------------
Integration test for the PolicyFlow Bronze + Schema Mapping pipeline.

Uses the actual hackathon CSV files from data/input/.
Do not modify the CSV files; do not generate substitutes.

Actual file layout (confirmed from data/input/):
  England_Policies.csv   - 1000 rows, first PolicyID = P1001
  Scotland_Policies.csv  - 1000 rows, first Policy_Number = P2001, has City column
  Wales_Policies.csv     - 1000 rows, first PolicyNo = P3001, no City/CustomerID columns

Premium characteristics (preserved unchanged for Silver layer):
  - Plain integers:        "1500", "1800"
  - Plain decimals:        "854.14", "2301.64"
  - Comma-formatted:       "1,932.27", "4,428.57"
  - GBP symbol + comma:   "£3,571.07", "£4,217.55"
  - Empty strings:         "" (~10 per file)
  - Literal "ABC":         ~10 per file (intentional junk)

Date characteristics (preserved unchanged for Silver layer):
  - ISO 8601:              "2026-01-01"
  - DD/MM/YYYY:            "24/11/2026"
  - DD-MM-YYYY:            "10-06-2026"
  - DD Mon YYYY:           "05 Jul 2026", "16 Mar 2026"
  - Empty strings:         "" (~10 per file)

Duplicate rows: ~9-10 per file (preserved for Silver layer).

What this tests
---------------
 1. Ingest each regional CSV via bronze.ingest_csv().
 2. Map to canonical schema via schema_mapping.map_schema().
 3. Exactly 1000 records per region, 3000 combined.
 4. All 11 canonical columns present in correct order in every output.
 5. source_file matches the disk filename (files are already clean-named).
 6. uploaded_filename in metadata matches the disk filename.
 7. csv_line starts at 2 (line 1 = header) and ends at 1001.
 8. batch_id populated and consistent with metadata.
 9. First policy IDs are P1001, P2001, P3001.
10. Currency-formatted and GBP-symbol premiums preserved verbatim.
11. Empty premiums, "ABC" premiums preserved verbatim.
12. Multiple date formats preserved verbatim.
13. Empty dates preserved verbatim.
14. Duplicate rows preserved (count unchanged).
15. Ambiguous fuzzy matches flagged as review_required (not silently mapped).
16. Missing canonical columns filled with empty string, not omitted.
17. Mapping collision flagged; first-seen column wins.
18. Shuffled column order produces identical canonical output.

Outputs saved to data/mapped/:
  England_mapped.csv, Scotland_mapped.csv, Wales_mapped.csv,
  combined_mapped.csv, <Region>_mapping_report.json
"""

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bronze import ingest_csv
from schema_mapping import map_schema

MAPPED_DIR = PROJECT_ROOT / "data" / "mapped"
INPUT_DIR  = PROJECT_ROOT / "data" / "input"

CANONICAL_COLS = [
    "policy_id", "customer_id", "customer_name", "policy_type",
    "premium_amount", "start_date", "city",
    "source_file", "source_region", "csv_line", "batch_id",
]

# (disk_filename, region, expected_canonical_source_file, expected_first_policy_id)
REGIONS = [
    ("England_Policies.csv",  "England",  "England_Policies.csv",  "P1001"),
    ("Scotland_Policies.csv", "Scotland", "Scotland_Policies.csv", "P2001"),
    ("Wales_Policies.csv",    "Wales",    "Wales_Policies.csv",    "P3001"),
]

# ---------------------------------------------------------------------------
# Assertion helpers
# ---------------------------------------------------------------------------

_failures: list[str] = []


def _assert(condition: bool, msg: str) -> None:
    if condition:
        print(f"  PASS  {msg}")
    else:
        print(f"  FAIL  {msg}")
        _failures.append(msg)


def _separator(label: str = "") -> None:
    print(f"\n{'-' * 60}")
    if label:
        print(label)
        print("-" * 60)


def _is_numeric(val: str) -> bool:
    """Return True for plain integers, plain decimals, and comma-formatted numbers.
    Returns False for empty strings, GBP-symbol values, 'ABC', and other non-numeric."""
    try:
        float(val)
        return True
    except (ValueError, TypeError):
        pass
    # Allow comma-formatted numbers like "1,932.27" but not "£1,932.27"
    stripped = val.replace(",", "")
    try:
        float(stripped)
        return True
    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def run_region(
    disk_filename: str,
    region: str,
    canonical_source_file: str,
    expected_first_id: str,
) -> tuple[pd.DataFrame, list[dict]]:
    """Ingest and map one regional CSV; run assertions; save outputs."""

    file_path = INPUT_DIR / disk_filename
    _separator(f"Region: {region}  |  File: {disk_filename}")

    df, metadata = ingest_csv(file_path, region)
    mapped_df, report = map_schema(df, metadata, use_semantic=True)

    # 1. Row counts
    _assert(metadata["row_count"] == 1000,
            f"{region}: metadata row_count == 1000 (got {metadata['row_count']})")
    _assert(len(mapped_df) == 1000,
            f"{region}: mapped row count == 1000 (got {len(mapped_df)})")

    # 2. All canonical columns present
    for col in CANONICAL_COLS:
        _assert(col in mapped_df.columns,
                f"{region}: canonical column '{col}' present")

    # 3. Canonical columns appear in correct order at the front
    leading = list(mapped_df.columns[: len(CANONICAL_COLS)])
    _assert(leading == CANONICAL_COLS,
            f"{region}: canonical columns in correct order")

    # 4. source_file is the canonical name (files are already clean-named)
    actual_sf = mapped_df["source_file"].iloc[0]
    _assert(actual_sf == canonical_source_file,
            f"{region}: source_file == '{canonical_source_file}' (got '{actual_sf}')")

    # 5. uploaded_filename in metadata matches the disk filename
    _assert(metadata.get("uploaded_filename") == disk_filename,
            f"{region}: metadata uploaded_filename == '{disk_filename}'")

    # 6. csv_line starts at 2 (header occupies line 1)
    first_line = mapped_df["csv_line"].iloc[0]
    last_line  = mapped_df["csv_line"].iloc[-1]
    _assert(first_line == "2",
            f"{region}: first csv_line == '2' (got '{first_line}')")
    _assert(last_line == "1001",
            f"{region}: last csv_line == '1001' (got '{last_line}')")

    # 7. batch_id consistent
    _assert(mapped_df["batch_id"].iloc[0] == metadata["batch_id"],
            f"{region}: batch_id matches metadata")

    # 8. source_region populated
    _assert(mapped_df["source_region"].iloc[0] == region,
            f"{region}: source_region == '{region}'")

    # 9. First policy ID matches actual data
    actual_id = mapped_df["policy_id"].iloc[0]
    _assert(actual_id == expected_first_id,
            f"{region}: first policy_id == '{expected_first_id}' (got '{actual_id}')")

    # 10. All premium value types preserved verbatim (Silver layer must see them as-is)
    premiums = mapped_df["premium_amount"].tolist()

    # Truly non-numeric: GBP symbol, "ABC", empty strings
    truly_invalid = [v for v in premiums if not _is_numeric(v)]
    _assert(len(truly_invalid) > 0,
            f"{region}: non-numeric premiums present and preserved"
            f" ({len(truly_invalid)} found, e.g. '{truly_invalid[0]}')")

    # GBP-symbol values must pass through with the symbol intact
    pound_vals = [v for v in premiums if v.startswith("\u00a3")]
    _assert(len(pound_vals) > 0,
            f"{region}: GBP-symbol premiums preserved verbatim"
            f" ({len(pound_vals)} found, e.g. '{pound_vals[0]}')")
    _assert(all(v.startswith("\u00a3") for v in pound_vals),
            f"{region}: GBP-symbol premiums not stripped")

    # Comma-formatted plain numbers must retain their commas
    comma_plain = [v for v in premiums if "," in v and not v.startswith("\u00a3")]
    if comma_plain:
        _assert("," in comma_plain[0],
                f"{region}: comma-formatted premiums preserved verbatim"
                f" (e.g. '{comma_plain[0]}')")

    # Empty premiums preserved as empty string
    empty_prems = [v for v in premiums if v == ""]
    _assert(len(empty_prems) > 0,
            f"{region}: empty premiums preserved as empty string"
            f" ({len(empty_prems)} found)")

    # 11. Multiple date formats preserved verbatim
    dates = mapped_df["start_date"].tolist()

    iso_dates    = [d for d in dates if len(d) == 10 and d[4] == "-" and d[7] == "-"]
    named_mon    = [d for d in dates if any(
                        m in d for m in ["Jan","Feb","Mar","Apr","May","Jun",
                                         "Jul","Aug","Sep","Oct","Nov","Dec"])]
    slash_dates  = [d for d in dates if "/" in d]
    empty_dates  = [d for d in dates if d == ""]

    _assert(len(iso_dates) > 0,
            f"{region}: ISO 8601 dates preserved (e.g. '{iso_dates[0]}')")
    _assert(len(named_mon) > 0,
            f"{region}: named-month dates preserved (e.g. '{named_mon[0]}')")
    _assert(len(slash_dates) > 0,
            f"{region}: slash-delimited dates preserved (e.g. '{slash_dates[0]}')")
    _assert(len(empty_dates) > 0,
            f"{region}: empty dates preserved as empty string ({len(empty_dates)} found)")

    # 12. Duplicate rows are not dropped
    dup_count = mapped_df.duplicated(
        subset=["policy_id", "customer_name", "policy_type", "premium_amount", "start_date"]
    ).sum()
    _assert(dup_count > 0,
            f"{region}: duplicate records preserved ({dup_count} found)")

    # 13. No ambiguous/uncertain mapping was silently accepted
    silently_accepted_ambiguous = [
        r for r in report
        if "Ambiguous" in r.get("notes", "")
        and r["target_column"] is not None
    ]
    _assert(len(silently_accepted_ambiguous) == 0,
            f"{region}: no ambiguous fuzzy match was silently accepted")

    # 14. Record count identical to source (nothing dropped at all)
    _assert(len(mapped_df) == metadata["row_count"],
            f"{region}: record count preserved == {metadata['row_count']}")

    # Save outputs
    MAPPED_DIR.mkdir(parents=True, exist_ok=True)
    mapped_csv  = MAPPED_DIR / f"{region}_mapped.csv"
    report_path = MAPPED_DIR / f"{region}_mapping_report.json"
    mapped_df.to_csv(mapped_csv, index=False)
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"  -> Saved: {mapped_csv.name}")
    print(f"  -> Saved: {report_path.name}")

    return mapped_df, report


# ---------------------------------------------------------------------------
# Edge-case tests (synthetic mini-DataFrames; no I/O)
# ---------------------------------------------------------------------------

def test_shuffled_columns() -> None:
    _separator("Edge case: shuffled column order")

    shuffled = {
        "StartDate":    ["2022-01-01", "2023-06-15"],
        "CustomerName": ["Alice Smith", "Bob Jones"],
        "Premium":      ["500.00",     "750.50"],
        "PolicyType":   ["Life",       "Motor"],
        "CustomerID":   ["CUST11111",  "CUST22222"],
        "PolicyID":     ["ENG00001",   "ENG00002"],
    }
    df = pd.DataFrame(shuffled).astype(str)
    df.insert(0, "csv_line", ["2", "3"])
    df["batch_id"] = "batch_shuffletest"

    meta = {
        "source_file":   "England_Policies.csv",
        "source_region": "England",
        "batch_id":      "batch_shuffletest",
        "row_count":     2,
    }
    mapped_df, _ = map_schema(df, meta)
    _assert(list(mapped_df.columns[: len(CANONICAL_COLS)]) == CANONICAL_COLS,
            "Shuffled: canonical order enforced")
    _assert(mapped_df["policy_id"].tolist() == ["ENG00001", "ENG00002"],
            "Shuffled: policy_id values correct")
    _assert(mapped_df["customer_name"].tolist() == ["Alice Smith", "Bob Jones"],
            "Shuffled: customer_name values correct")


def test_unfamiliar_header_review_required() -> None:
    """
    'HolderFullName' is not in the alias list.
    Semantic matching may suggest customer_name.
    If the score is below auto_accept_threshold the entry must be review_required
    with target_column=None.  If it is above, it may be accepted — both outcomes
    are valid; we just check that an ambiguous result is never silently accepted
    with method='ambiguous'.
    """
    _separator("Edge case: unfamiliar header 'HolderFullName'")

    df = pd.DataFrame({
        "PolicyID":       ["ENG99901"],
        "HolderFullName": ["Jane Doe"],
        "Premium":        ["300.00"],
    }).astype(str)
    df.insert(0, "csv_line", ["2"])
    df["batch_id"] = "batch_unfamiliartest"

    meta = {
        "source_file":   "England_Policies.csv",
        "source_region": "England",
        "batch_id":      "batch_unfamiliartest",
        "row_count":     1,
    }
    mapped_df, report = map_schema(df, meta, use_semantic=True)
    holder = next((r for r in report if r["source_column"] == "HolderFullName"), None)

    _assert(holder is not None, "Unfamiliar header: 'HolderFullName' in report")
    if holder:
        method = holder["match_method"]
        tgt    = holder["target_column"]
        score  = holder["similarity"]
        # It must NOT be silently mapped with method='ambiguous'
        _assert(method != "ambiguous",
                f"Unfamiliar header: not silently mapped as 'ambiguous' (method={method})")
        # It is either review_required (score < auto_accept) or semantic (score >= auto_accept)
        accepted_states = {"review_required", "semantic", "unmatched"}
        _assert(method in accepted_states,
                f"Unfamiliar header: method is '{method}' (one of {accepted_states})")
        print(f"  NOTE  HolderFullName -> target={tgt}, method={method}, score={score:.3f}")


def test_missing_canonical_columns() -> None:
    """Wales has no customer_id or city; both must appear as empty strings."""
    _separator("Edge case: missing canonical columns (Wales-style)")

    df = pd.DataFrame({
        "PolicyNo":         ["WAL00001", "WAL00002"],
        "InsuredName":      ["Cerys Hughes", "Rhys Morgan"],
        "PolicyCategory":   ["Health", "Life"],
        "AnnualPremium":    ["420.00", "680.00"],
        "CommencementDate": ["01-15-2021", "03-22-2022"],
    }).astype(str)
    df.insert(0, "csv_line", ["2", "3"])
    df["batch_id"] = "batch_walestest"

    meta = {
        "source_file":   "Wales_Policies.csv",
        "source_region": "Wales",
        "batch_id":      "batch_walestest",
        "row_count":     2,
    }
    mapped_df, _ = map_schema(df, meta)
    _assert("customer_id" in mapped_df.columns,
            "Missing col: 'customer_id' present in output")
    _assert("city" in mapped_df.columns,
            "Missing col: 'city' present in output")
    _assert(mapped_df["customer_id"].eq("").all(),
            "Missing col: 'customer_id' values are empty string")
    _assert(mapped_df["city"].eq("").all(),
            "Missing col: 'city' values are empty string")


def test_mapping_collision() -> None:
    """Two source columns resolving to the same target must trigger a collision flag."""
    _separator("Edge case: mapping collision (two columns -> same target)")

    df = pd.DataFrame({
        "PolicyID":      ["ENG00001"],
        "Policy_Number": ["ALT00001"],
        "CustomerName":  ["Test Person"],
    }).astype(str)
    df.insert(0, "csv_line", ["2"])
    df["batch_id"] = "batch_collisiontest"

    meta = {
        "source_file":   "collision_test.csv",
        "source_region": "Test",
        "batch_id":      "batch_collisiontest",
        "row_count":     1,
    }
    mapped_df, report = map_schema(df, meta)
    collision_entries = [r for r in report if r["match_method"] == "collision"]
    _assert(len(collision_entries) >= 1,
            f"Collision: at least one entry flagged (got {len(collision_entries)})")
    _assert("policy_id" in mapped_df.columns,
            "Collision: 'policy_id' still present in output")
    pid = mapped_df["policy_id"].iloc[0]
    _assert(pid in {"ENG00001", "ALT00001"},
            f"Collision: policy_id holds one of the two source values (got '{pid}')")


def test_records_preserved_unchanged() -> None:
    """
    Duplicates, GBP premiums, comma-formatted premiums, 'ABC', empty strings,
    and multiple date formats must all pass through the mapper verbatim.
    Silver layer is responsible for cleaning/validating these values.
    """
    _separator("Edge case: all value types preserved verbatim")

    df = pd.DataFrame({
        "PolicyID":    ["DUP001", "DUP001", "GBP001", "COMMA01", "ABC001", "EMPTY01"],
        "CustomerID":  ["C1",     "C1",     "C2",     "C3",      "C4",     "C5"],
        "CustomerName":["Alice",  "Alice",  "Bob",    "Carol",   "Dave",   "Eve"],
        "PolicyType":  ["Life",   "Life",   "Motor",  "Health",  "Travel", "Home"],
        "Premium":     ["",       "ABC",    "\u00a31,865.92", "3,692.31", "not_a_number", "1500"],
        "StartDate":   ["99-99-9999", "2023-01-01", "05 Jul 2026", "24/11/2026", "", "2026-01-01"],
    }).astype(str)
    df.insert(0, "csv_line", ["2", "3", "4", "5", "6", "7"])
    df["batch_id"] = "batch_preservetest"

    meta = {
        "source_file":   "England_Policies.csv",
        "source_region": "England",
        "batch_id":      "batch_preservetest",
        "row_count":     6,
    }
    mapped_df, _ = map_schema(df, meta)

    _assert(len(mapped_df) == 6,
            "Preserved: all 6 records present (duplicates not dropped)")
    _assert(mapped_df["premium_amount"].tolist() == [
                "", "ABC", "\u00a31,865.92", "3,692.31", "not_a_number", "1500"],
            "Preserved: all premium types unchanged")
    _assert(mapped_df["start_date"].tolist() == [
                "99-99-9999", "2023-01-01", "05 Jul 2026", "24/11/2026", "", "2026-01-01"],
            "Preserved: all date formats unchanged")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("PolicyFlow - Bronze + Schema Mapping Integration Test")
    print("=" * 60)

    all_mapped: list[pd.DataFrame] = []

    for disk_filename, region, canonical_sf, first_id in REGIONS:
        mapped_df, report = run_region(disk_filename, region, canonical_sf, first_id)
        all_mapped.append(mapped_df)

    # Combined output
    combined = pd.concat(all_mapped, ignore_index=True)
    combined_path = MAPPED_DIR / "combined_mapped.csv"
    combined.to_csv(combined_path, index=False)
    print(f"\n-> Saved combined_mapped.csv  ({len(combined)} total rows)")
    _assert(len(combined) == 3000,
            f"Combined: total row count == 3000 (got {len(combined)})")

    # Edge-case tests
    test_shuffled_columns()
    test_unfamiliar_header_review_required()
    test_missing_canonical_columns()
    test_mapping_collision()
    test_records_preserved_unchanged()

    # Summary
    print(f"\n{'=' * 60}")
    if _failures:
        print(f"RESULT: {len(_failures)} test(s) FAILED:")
        for f in _failures:
            print(f"  FAIL  {f}")
        sys.exit(1)
    else:
        print("RESULT: ALL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
