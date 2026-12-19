"""
test_normalizer.py
───────────────────
Unit tests for silver/normalizer.py.

All test data is synthetic. No files from data/input, data/bronze or
data/mapped are used; the bundled config/silver_normalization.json is
used exactly as shipped.

Test inventory
--------------
N01  Leading/trailing whitespace trimmed; internal whitespace collapsed
N02  Missing tokens standardised to missing for text fields
N03  Premium formats parsed to float (int, decimal, comma, GBP, padded)
N04  Invalid premium ("ABC") becomes NaN, original preserved in raw column
N05  Empty premium becomes NaN (missing), raw preserved
N06  Regional date formats normalised to ISO 8601
N07  Invalid/empty dates become NaN, original preserved in raw column
N08  policy_type standardised via configured map; unknown values preserved
N09  Already standardized values pass through unchanged
N10  Raw traceability columns present
N11  Unmapped extra source columns are trimmed only
N12  Missing optional canonical columns (city/customer_id) do not crash
N13  Empty DataFrame handled without error
N14  Input DataFrame is not mutated
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silver.normalizer import normalize_dataframe, load_normalization_config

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


def _mapped_frame(**overrides) -> pd.DataFrame:
    """Build a minimal schema-mapped style frame (all values strings)."""
    data = {
        "policy_id":     ["P1001", "P1002", "P1003"],
        "customer_id":   ["C1", "C2", "C3"],
        "customer_name": ["Alice Smith", "Bob Jones", "Carol White"],
        "policy_type":   ["Life", "Motor", "Health"],
        "premium_amount": ["1500", "854.14", "3,692.31"],
        "start_date":    ["2026-01-01", "24/11/2026", "05 Jul 2026"],
        "city":          ["London", "Edinburgh", "Cardiff"],
        "source_file":   ["England_Policies.csv"] * 3,
        "source_region": ["England"] * 3,
        "csv_line":      ["2", "3", "4"],
        "batch_id":      ["batch_normtest"] * 3,
    }
    data.update(overrides)
    lengths = {len(v) for v in data.values()}
    if len(lengths) == 1:
        return pd.DataFrame(data)
    return pd.DataFrame(data)


def _empty_mapped_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "policy_id": pd.Series(dtype=object), "customer_id": pd.Series(dtype=object),
        "customer_name": pd.Series(dtype=object), "policy_type": pd.Series(dtype=object),
        "premium_amount": pd.Series(dtype=object), "start_date": pd.Series(dtype=object),
        "city": pd.Series(dtype=object), "source_file": pd.Series(dtype=object),
        "source_region": pd.Series(dtype=object), "csv_line": pd.Series(dtype=object),
        "batch_id": pd.Series(dtype=object),
    })


# ---------------------------------------------------------------------------

def test_n01_whitespace() -> None:
    _sep("N01  Whitespace trimmed and collapsed")
    df = _mapped_frame(
        customer_name=["  Alice   Smith ", "\tBob\tJones\t", " Carol  White "],
        city=["  London ", " Edinburgh  ", " Cardiff "],
        policy_id=[" P1001 ", "P1002", "  P1003"],
    )
    out, report = normalize_dataframe(df)
    _assert(out["customer_name"].tolist()
            == ["Alice Smith", "Bob Jones", "Carol White"],
            "N01", "names trimmed and internal whitespace collapsed")
    _assert(out["city"].tolist() == ["London", "Edinburgh", "Cardiff"],
            "N01", "cities trimmed")
    _assert(out["policy_id"].tolist() == ["P1001", "P1002", "P1003"],
            "N01", "policy ids trimmed")
    _assert(report["whitespace_trimmed_cells"] > 0,
            "N01", "trimming counted in report")


def test_n02_missing_tokens() -> None:
    _sep("N02  Missing tokens standardised for text fields")
    df = _mapped_frame(
        customer_name=["N/A", "null", "Alice Smith"],
        city=["", "  ", "Cardiff"],
        policy_id=["P1001", "nan", "P1003"],
    )
    out, _ = normalize_dataframe(df)
    _assert(pd.isna(out["customer_name"].iloc[0])
            and pd.isna(out["customer_name"].iloc[1]),
            "N02", "'N/A'/'null' names become missing")
    _assert(pd.isna(out["city"].iloc[0]) and pd.isna(out["city"].iloc[1]),
            "N02", "empty/whitespace-only cities become missing")
    _assert(pd.isna(out["policy_id"].iloc[1]),
            "N02", "'nan' policy id becomes missing")


def test_n03_premium_parsing() -> None:
    _sep("N03  Premium formats parsed to float")
    df = _mapped_frame(
        premium_amount=["1500", "854.14", "\u00a33,571.07"],
    )
    out, report = normalize_dataframe(df)
    values = out["premium_amount"].tolist()
    _assert(values[0] == 1500.0, "N03", f"'1500' -> 1500.0 (got {values[0]})")
    _assert(abs(values[1] - 854.14) < 1e-9, "N03", "'854.14' parsed")
    _assert(abs(values[2] - 3571.07) < 1e-9, "N03",
            "'£3,571.07' parsed (got " + str(values[2]) + ")")
    df2 = _mapped_frame(premium_amount=["1,932.27", " 999.99 ", "0"])
    out2, _ = normalize_dataframe(df2)
    vals2 = out2["premium_amount"].tolist()
    _assert(abs(vals2[0] - 1932.27) < 1e-9, "N03", "'1,932.27' parsed")
    _assert(abs(vals2[1] - 999.99) < 1e-9, "N03", "padded '999.99' parsed")
    _assert(vals2[2] == 0.0, "N03", "'0' parsed to 0.0 (not silently dropped)")
    _assert(pd.api.types.is_float_dtype(out["premium_amount"]),
            "N03", "premium column is numeric")
    _assert(report["premium_amount"]["parsed_count"] == 3, "N03",
            "parsed count reported")


def test_n04_invalid_premium() -> None:
    _sep("N04  Invalid premium becomes NaN with raw preserved")
    df = _mapped_frame(premium_amount=["ABC", "1500", "not_a_number"])
    out, report = normalize_dataframe(df)
    vals = out["premium_amount"].tolist()
    _assert(pd.isna(vals[0]) and pd.isna(vals[2]),
            "N04", "'ABC'/'not_a_number' -> NaN (no silent repair)")
    _assert("raw_premium_amount" in out.columns, "N04", "raw premium column added")
    _assert(out["raw_premium_amount"].tolist()
            == ["ABC", "1500", "not_a_number"],
            "N04", "original premium strings preserved verbatim")
    _assert(report["premium_amount"]["invalid_count"] == 2, "N04",
            "invalid premium count reported")


def test_n05_empty_premium() -> None:
    _sep("N05  Empty premium becomes missing")
    df = _mapped_frame(premium_amount=["", "1500", "   "])
    out, _ = normalize_dataframe(df)
    vals = out["premium_amount"].tolist()
    _assert(pd.isna(vals[0]) and pd.isna(vals[2]), "N05",
            "empty/whitespace premiums -> NaN")
    _assert(out["raw_premium_amount"].tolist() == ["", "1500", "   "],
            "N05", "raw empty strings preserved")


def test_n06_date_formats() -> None:
    _sep("N06  Regional date formats normalised to ISO")
    df = _mapped_frame(
        start_date=["2026-01-01", "24/11/2026", "10-06-2026"],
    )
    out, _ = normalize_dataframe(df)
    _assert(out["start_date"].tolist()
            == ["2026-01-01", "2026-11-24", "2026-06-10"],
            "N06", "ISO/DD-MM-YYYY/DD Mon YYYY -> ISO day-first")
    df2 = _mapped_frame(start_date=["05 Jul 2026", "16 Mar 2026", "2026-12-31"])
    out2, _ = normalize_dataframe(df2)
    _assert(out2["start_date"].tolist()
            == ["2026-07-05", "2026-03-16", "2026-12-31"],
            "N06", "named-month dates parsed")


def test_n07_invalid_and_empty_dates() -> None:
    _sep("N07  Invalid/empty dates become NaN with raw preserved")
    df = _mapped_frame(start_date=["99-99-9999", "2026-01-01", ""])
    out, report = normalize_dataframe(df)
    vals = out["start_date"].tolist()
    _assert(pd.isna(vals[0]) and pd.isna(vals[2]), "N07",
            "'99-99-9999' and '' -> NaN")
    _assert("raw_start_date" in out.columns, "N07", "raw date column added")
    _assert(out["raw_start_date"].tolist() == ["99-99-9999", "2026-01-01", ""],
            "N07", "original date strings preserved verbatim")
    _assert(report["start_date"]["invalid_count"] == 1, "N07",
            "invalid date count reported")


def test_n08_policy_type_map() -> None:
    _sep("N08  policy_type standardised; unknown preserved")
    df = _mapped_frame(policy_type=[" motor ", "LIFE", "Pet"])
    out, report = normalize_dataframe(df)
    _assert(out["policy_type"].tolist() == ["Motor", "Life", "Pet"],
            "N08", "mapped casings standardised, unknown 'Pet' preserved")
    _assert(report["policy_type"]["unknown_values"] == ["Pet"], "N08",
            "unknown values reported")
    _assert(report["policy_type"]["remapped_count"] == 2, "N08",
            "remapped count reported")


def test_n09_already_clean_values_unchanged() -> None:
    _sep("N09  Already standardized values pass through unchanged")
    df = _mapped_frame()
    out, _ = normalize_dataframe(df)
    _assert(out["policy_id"].tolist() == ["P1001", "P1002", "P1003"],
            "N09", "clean policy ids unchanged")
    _assert(out["customer_name"].tolist()
            == ["Alice Smith", "Bob Jones", "Carol White"],
            "N09", "clean names unchanged")
    _assert(out["policy_type"].tolist() == ["Life", "Motor", "Health"],
            "N09", "clean policy types unchanged")
    _assert(out["start_date"].tolist()[0] == "2026-01-01",
            "N09", "ISO date unchanged")
    _assert(out["premium_amount"].tolist()[1] == 854.14,
            "N09", "clean numeric premium unchanged in value")


def test_n10_raw_columns_present() -> None:
    _sep("N10  Raw traceability columns present")
    out, report = normalize_dataframe(_mapped_frame())
    _assert("raw_premium_amount" in out.columns
            and "raw_start_date" in out.columns,
            "N10", "raw premium and raw date columns exist")
    _assert(set(report["raw_traceability_columns"])
            == {"raw_premium_amount", "raw_start_date"},
            "N10", "traceability columns reported")


def test_n11_extra_columns_trimmed_only() -> None:
    _sep("N11  Unmapped extra columns trimmed only")
    df = _mapped_frame()
    df["BrokerNote"] = ["  note one ", "note two  ", "note three"]
    out, _ = normalize_dataframe(df)
    _assert(out["BrokerNote"].tolist()
            == ["note one", "note two", "note three"],
            "N11", "extra column values trimmed")


def test_n12_missing_optional_columns() -> None:
    _sep("N12  Missing optional canonical columns tolerated (Wales-style)")
    df = _mapped_frame().drop(columns=["city", "customer_id"])
    out, _ = normalize_dataframe(df)
    _assert("city" not in out.columns and "customer_id" not in out.columns,
            "N12", "absent optional columns simply absent")
    _assert(len(out) == 3, "N12", "rows preserved")


def test_n13_empty_dataframe() -> None:
    _sep("N13  Empty DataFrame handled")
    out, report = normalize_dataframe(_empty_mapped_frame())
    _assert(len(out) == 0, "N13", "output empty")
    _assert(report["records_processed"] == 0, "N13", "zero records reported")
    _assert("raw_premium_amount" in out.columns
            and "raw_start_date" in out.columns,
            "N13", "raw columns present even when empty")


def test_n14_no_mutation() -> None:
    _sep("N14  Input DataFrame is not mutated")
    df = _mapped_frame(customer_name=["  Padded  Name ", "Bob Jones", "C W"])
    snapshot = df.copy(deep=True)
    normalize_dataframe(df)
    pd.testing.assert_frame_equal(df, snapshot)
    _assert(True, "N14", "input frame unchanged after normalization")


# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("PolicyFlow - Silver Normalizer Tests")
    print("=" * 60)
    test_n01_whitespace()
    test_n02_missing_tokens()
    test_n03_premium_parsing()
    test_n04_invalid_premium()
    test_n05_empty_premium()
    test_n06_date_formats()
    test_n07_invalid_and_empty_dates()
    test_n08_policy_type_map()
    test_n09_already_clean_values_unchanged()
    test_n10_raw_columns_present()
    test_n11_extra_columns_trimmed_only()
    test_n12_missing_optional_columns()
    test_n13_empty_dataframe()
    test_n14_no_mutation()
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
