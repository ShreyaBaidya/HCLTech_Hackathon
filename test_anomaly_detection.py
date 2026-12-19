"""
test_anomaly_detection.py
-------------------------
Independent tests for anomaly_detection.py.

All test data is synthetic and clearly labelled.
No files from data/input, data/bronze, or data/mapped are used.
No existing modules (bronze.py, schema_mapping.py, etc.) are imported.

Test inventory
--------------
T01  Normal premiums within one group -- no anomalies expected
T02  Obvious outlier injected into a group -- must be flagged
T03  Multiple policy_type groups scored independently
T04  GBP and comma-formatted premium strings parsed correctly
T05  Empty-string premiums skipped (anomaly_flag = -1)
T06  "ABC" premiums skipped (anomaly_flag = -1)
T07  Zero and negative premiums excluded from model fitting
T08  Group below min_group_size not scored (anomaly_flag = -1)
T09  Empty DataFrame returns empty DataFrame with the two new columns
T10  Original DataFrame is not mutated
T11  anomaly_flag is always in {-1, 0, 1}
T12  anomaly_score is NaN for every unscored row
T13  Configurable contamination affects the number of anomalies flagged
T14  Missing policy_type column falls back to global scoring
T15  Duplicate rows are preserved (row count unchanged)
T16  Combined dataset: 3000 synthetic records, two types, verifies counts
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure repo root is on sys.path so the import works from any working directory
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anomaly_detection import detect_anomalies, _parse_premium

# ---------------------------------------------------------------------------
# Assertion helpers
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Synthetic data builders
# ---------------------------------------------------------------------------

def _make_df(
    premiums: list,
    policy_types: list | None = None,
    n_rows: int | None = None,
) -> pd.DataFrame:
    """
    Build a minimal synthetic DataFrame with canonical column names.

    premiums     : list of premium_amount strings (or the full list if n_rows given)
    policy_types : list of policy_type strings; defaults to 'Motor' for all rows
    n_rows       : if set, repeat/cycle the premium list to reach this length
    """
    if n_rows is not None:
        import itertools
        premiums = list(itertools.islice(itertools.cycle(premiums), n_rows))
    n = len(premiums)
    if policy_types is None:
        policy_types = ["Motor"] * n
    elif len(policy_types) != n:
        raise ValueError("premiums and policy_types must have the same length")

    return pd.DataFrame({
        "policy_id":      [f"P{i:04d}" for i in range(1, n + 1)],
        "customer_name":  [f"Customer {i}" for i in range(1, n + 1)],
        "policy_type":    policy_types,
        "premium_amount": [str(p) for p in premiums],
        "start_date":     ["2026-01-01"] * n,
        "source_region":  ["TestRegion"] * n,
        "csv_line":       [str(i + 1) for i in range(n)],
        "batch_id":       ["batch_test"] * n,
        "source_file":    ["synthetic.csv"] * n,
    })


def _normal_premiums(n: int, seed: int = 0) -> list[str]:
    """Return n normally-distributed premium strings centred around £1500."""
    rng = np.random.default_rng(seed)
    values = rng.normal(loc=1500, scale=200, size=n)
    return [f"{max(100.0, v):.2f}" for v in values]


# ---------------------------------------------------------------------------
# T01  Normal premiums -- no anomalies expected
# ---------------------------------------------------------------------------

def test_t01_no_anomalies_in_normal_data() -> None:
    _sep("T01  Normal premiums (no anomalies expected)")

    # 200 normally-distributed premiums, tight spread => IsolationForest should
    # flag very few (contamination=0.01 => ~2 max).
    premiums = _normal_premiums(200, seed=1)
    df = _make_df(premiums)
    out = detect_anomalies(df, contamination=0.01)

    scored = out[out["anomaly_flag"] != -1]
    n_anomalies = (out["anomaly_flag"] == 1).sum()

    _assert(len(out) == 200, "T01", "row count unchanged")
    _assert(len(scored) == 200, "T01", "all rows scored (all numeric, positive)")
    # With contamination=0.01 on tight normal data, at most 1% flagged
    _assert(n_anomalies <= 4, "T01", f"few anomalies in tight normal data (got {n_anomalies})")


# ---------------------------------------------------------------------------
# T02  Obvious outlier must be flagged
# ---------------------------------------------------------------------------

def test_t02_outlier_flagged() -> None:
    _sep("T02  Obvious outlier injected -- must be flagged")

    # 95 normal premiums around 1500 + 5 extreme outliers (50 000)
    normal   = _normal_premiums(95, seed=2)
    outliers = ["50000.00"] * 5
    premiums = normal + outliers
    types    = ["Motor"] * 100

    df  = _make_df(premiums, policy_types=types)
    out = detect_anomalies(df, contamination=0.05)

    outlier_rows = out.iloc[95:]  # last 5 rows
    normal_rows  = out.iloc[:95]

    _assert(len(out) == 100, "T02", "row count unchanged")
    _assert(
        (outlier_rows["anomaly_flag"] == 1).all(),
        "T02",
        f"all 5 outlier rows flagged (flags={outlier_rows['anomaly_flag'].tolist()})",
    )
    _assert(
        outlier_rows["anomaly_score"].notna().all(),
        "T02",
        "outlier rows have a score",
    )
    # Outlier scores must be more negative than the median normal score
    median_normal_score = normal_rows["anomaly_score"].median()
    max_outlier_score   = outlier_rows["anomaly_score"].max()
    _assert(
        max_outlier_score < median_normal_score,
        "T02",
        f"outlier scores < median normal score "
        f"({max_outlier_score:.4f} < {median_normal_score:.4f})",
    )


# ---------------------------------------------------------------------------
# T03  Multiple policy_type groups scored independently
# ---------------------------------------------------------------------------

def test_t03_independent_group_scoring() -> None:
    _sep("T03  Multiple policy_type groups scored independently")

    # Motor: 80 normal records + 5 outliers
    motor_normal   = _normal_premiums(80, seed=3)
    motor_outliers = ["75000.00"] * 5

    # Property: 60 normal records (no outliers)
    property_normal = _normal_premiums(60, seed=4)

    premiums = motor_normal + motor_outliers + property_normal
    types    = ["Motor"] * 85 + ["Property"] * 60

    df  = _make_df(premiums, policy_types=types)
    out = detect_anomalies(df, contamination=0.06)

    motor_out    = out[out["policy_type"] == "Motor"]
    property_out = out[out["policy_type"] == "Property"]

    _assert(len(out) == 145, "T03", "row count unchanged")
    _assert(len(motor_out) == 85,    "T03", "Motor group size correct")
    _assert(len(property_out) == 60, "T03", "Property group size correct")

    motor_anomalies    = (motor_out["anomaly_flag"] == 1).sum()
    property_anomalies = (property_out["anomaly_flag"] == 1).sum()

    # The 5 extreme Motor outliers must be caught
    _assert(
        (out.iloc[80:85]["anomaly_flag"] == 1).all(),
        "T03",
        f"all 5 Motor outliers flagged ({out.iloc[80:85]['anomaly_flag'].tolist()})",
    )
    # Property group has no outliers -- anomaly count should be very small
    _assert(
        property_anomalies <= 4,
        "T03",
        f"few Property anomalies in clean data (got {property_anomalies})",
    )
    # Groups were scored independently: Property scores must exist
    _assert(
        property_out["anomaly_score"].notna().all(),
        "T03",
        "Property group has scores",
    )


# ---------------------------------------------------------------------------
# T04  Currency string parsing
# ---------------------------------------------------------------------------

def test_t04_currency_string_parsing() -> None:
    _sep("T04  GBP and comma-formatted strings parsed correctly")

    cases = [
        # (input_string, expected_float_or_None)
        ("1500",            1500.0),
        ("1500.00",         1500.0),
        ("1,500.00",        1500.0),
        ("\u00a31,500.00",  1500.0),  # £1,500.00
        ("\u00a3603.49",    603.49),   # £603.49
        ("3,135.20",        3135.20),
        ("\u00a34,217.55",  4217.55),
        ("",                None),
        ("ABC",             None),
        ("0",               None),    # zero excluded
        ("-100",            None),    # negative excluded
        (" 999.99 ",        999.99),  # whitespace trimmed
    ]

    for raw, expected in cases:
        result = _parse_premium(raw)
        if expected is None:
            _assert(
                result is None,
                "T04",
                f"_parse_premium({raw!r}) == None (got {result})",
            )
        else:
            _assert(
                result is not None and abs(result - expected) < 0.001,
                "T04",
                f"_parse_premium({raw!r}) == {expected} (got {result})",
            )


# ---------------------------------------------------------------------------
# T05  Empty-string premiums skipped
# ---------------------------------------------------------------------------

def test_t05_empty_premiums_not_scored() -> None:
    _sep("T05  Empty-string premiums get anomaly_flag = -1")

    premiums = _normal_premiums(50, seed=5) + [""] * 10
    df = _make_df(premiums)
    out = detect_anomalies(df)

    empty_flags = out[out["premium_amount"] == ""]["anomaly_flag"].tolist()
    _assert(len(out) == 60, "T05", "row count unchanged (60)")
    _assert(
        all(f == -1 for f in empty_flags),
        "T05",
        f"all empty-premium rows have flag -1 (got {set(empty_flags)})",
    )
    empty_scores = out[out["premium_amount"] == ""]["anomaly_score"]
    _assert(
        empty_scores.isna().all(),
        "T05",
        "all empty-premium rows have NaN score",
    )


# ---------------------------------------------------------------------------
# T06  "ABC" premiums skipped
# ---------------------------------------------------------------------------

def test_t06_abc_premiums_not_scored() -> None:
    _sep("T06  'ABC' premiums get anomaly_flag = -1")

    premiums = _normal_premiums(50, seed=6) + ["ABC"] * 8
    df = _make_df(premiums)
    out = detect_anomalies(df)

    abc_flags = out[out["premium_amount"] == "ABC"]["anomaly_flag"].tolist()
    _assert(
        all(f == -1 for f in abc_flags),
        "T06",
        f"all 'ABC' rows have flag -1 (got {set(abc_flags)})",
    )


# ---------------------------------------------------------------------------
# T07  Zero and negative premiums excluded from fitting
# ---------------------------------------------------------------------------

def test_t07_zero_negative_premiums_excluded() -> None:
    _sep("T07  Zero and negative premiums excluded from model fitting")

    premiums = _normal_premiums(50, seed=7) + ["0", "-500", "0.00"]
    df = _make_df(premiums)
    out = detect_anomalies(df)

    for bad_val in ["0", "-500", "0.00"]:
        rows = out[out["premium_amount"] == bad_val]
        if not rows.empty:
            flags = rows["anomaly_flag"].tolist()
            _assert(
                all(f == -1 for f in flags),
                "T07",
                f"premium '{bad_val}' rows have flag -1 (got {set(flags)})",
            )

    _assert(len(out) == 53, "T07", "row count unchanged (53)")


# ---------------------------------------------------------------------------
# T08  Group below min_group_size not scored
# ---------------------------------------------------------------------------

def test_t08_small_group_not_scored() -> None:
    _sep("T08  Group below min_group_size gets anomaly_flag = -1")

    # 5 Boat records -- below the default min_group_size=10
    boat_premiums = ["999.00"] * 5
    # 50 Motor records -- above threshold
    motor_premiums = _normal_premiums(50, seed=8)

    premiums = boat_premiums + motor_premiums
    types    = ["Boat"] * 5 + ["Motor"] * 50

    df  = _make_df(premiums, policy_types=types)
    out = detect_anomalies(df, min_group_size=10)

    boat_flags  = out[out["policy_type"] == "Boat"]["anomaly_flag"].tolist()
    motor_flags = out[out["policy_type"] == "Motor"]["anomaly_flag"].tolist()

    _assert(
        all(f == -1 for f in boat_flags),
        "T08",
        f"all Boat rows (group size 5 < 10) have flag -1 (got {set(boat_flags)})",
    )
    _assert(
        all(f in (0, 1) for f in motor_flags),
        "T08",
        f"all Motor rows scored (flags only 0 or 1) (unique={set(motor_flags)})",
    )


# ---------------------------------------------------------------------------
# T09  Empty DataFrame
# ---------------------------------------------------------------------------

def test_t09_empty_dataframe() -> None:
    _sep("T09  Empty DataFrame returns empty DataFrame with new columns")

    df  = pd.DataFrame(columns=["policy_id", "policy_type", "premium_amount"])
    out = detect_anomalies(df)

    _assert(len(out) == 0, "T09", "output is empty")
    _assert("anomaly_flag"  in out.columns, "T09", "anomaly_flag column present")
    _assert("anomaly_score" in out.columns, "T09", "anomaly_score column present")


# ---------------------------------------------------------------------------
# T10  Original DataFrame is not mutated
# ---------------------------------------------------------------------------

def test_t10_no_mutation() -> None:
    _sep("T10  Original DataFrame is not mutated")

    df = _make_df(_normal_premiums(50, seed=10))
    cols_before = list(df.columns)
    _ = detect_anomalies(df)

    _assert(list(df.columns) == cols_before, "T10", "original column list unchanged")
    _assert(
        "anomaly_flag"  not in df.columns,
        "T10",
        "anomaly_flag not added to original",
    )
    _assert(
        "anomaly_score" not in df.columns,
        "T10",
        "anomaly_score not added to original",
    )


# ---------------------------------------------------------------------------
# T11  anomaly_flag values are always in {-1, 0, 1}
# ---------------------------------------------------------------------------

def test_t11_flag_values() -> None:
    _sep("T11  anomaly_flag is always in {-1, 0, 1}")

    premiums = _normal_premiums(80, seed=11) + ["", "ABC", "0"]
    types    = ["Motor"] * 83
    df = _make_df(premiums, policy_types=types)
    out = detect_anomalies(df)

    unique_flags = set(out["anomaly_flag"].unique())
    _assert(
        unique_flags.issubset({-1, 0, 1}),
        "T11",
        f"all flag values in {{-1, 0, 1}} (got {unique_flags})",
    )


# ---------------------------------------------------------------------------
# T12  anomaly_score is NaN for every unscored row
# ---------------------------------------------------------------------------

def test_t12_score_nan_for_unscored() -> None:
    _sep("T12  anomaly_score is NaN for every unscored row")

    premiums = _normal_premiums(50, seed=12) + ["", "ABC"]
    df = _make_df(premiums)
    out = detect_anomalies(df)

    unscored = out[out["anomaly_flag"] == -1]
    scored   = out[out["anomaly_flag"] != -1]

    _assert(
        unscored["anomaly_score"].isna().all(),
        "T12",
        f"all unscored rows have NaN score ({len(unscored)} unscored rows)",
    )
    _assert(
        scored["anomaly_score"].notna().all(),
        "T12",
        f"all scored rows have a numeric score ({len(scored)} scored rows)",
    )


# ---------------------------------------------------------------------------
# T13  Configurable contamination affects anomaly count
# ---------------------------------------------------------------------------

def test_t13_contamination_configurable() -> None:
    _sep("T13  Higher contamination flags more records")

    premiums = _normal_premiums(100, seed=13)
    df = _make_df(premiums)

    out_low  = detect_anomalies(df, contamination=0.02)
    out_high = detect_anomalies(df, contamination=0.15)

    n_low  = (out_low["anomaly_flag"]  == 1).sum()
    n_high = (out_high["anomaly_flag"] == 1).sum()

    _assert(
        n_high >= n_low,
        "T13",
        f"higher contamination flags >= records: low={n_low}, high={n_high}",
    )
    _assert(len(out_low) == 100,  "T13", "row count unchanged (low contamination)")
    _assert(len(out_high) == 100, "T13", "row count unchanged (high contamination)")


# ---------------------------------------------------------------------------
# T14  Missing policy_type column falls back to global scoring
# ---------------------------------------------------------------------------

def test_t14_no_policy_type_column() -> None:
    _sep("T14  No policy_type column => global scoring fallback")

    premiums = _normal_premiums(50, seed=14) + ["50000.00"] * 5
    df = pd.DataFrame({
        "policy_id":      [f"P{i}" for i in range(55)],
        "premium_amount": [str(p) for p in premiums],
    })
    # Deliberately omit policy_type column
    out = detect_anomalies(df, contamination=0.08)

    _assert(len(out) == 55, "T14", "row count unchanged")
    _assert(
        "anomaly_flag" in out.columns,
        "T14",
        "anomaly_flag column present even without policy_type",
    )
    outlier_flags = out.iloc[50:]["anomaly_flag"].tolist()
    _assert(
        any(f == 1 for f in outlier_flags),
        "T14",
        f"at least one outlier flagged in global scoring (flags={outlier_flags})",
    )


# ---------------------------------------------------------------------------
# T15  Duplicate rows preserved
# ---------------------------------------------------------------------------

def test_t15_duplicates_preserved() -> None:
    _sep("T15  Duplicate rows are preserved (count unchanged)")

    # Rows 0 and 1 are identical
    premiums = ["1500.00", "1500.00"] + _normal_premiums(48, seed=15)
    df = _make_df(premiums)
    out = detect_anomalies(df)

    _assert(len(out) == 50, "T15", "row count unchanged with duplicates (50)")
    _assert(
        out.iloc[0]["premium_amount"] == out.iloc[1]["premium_amount"],
        "T15",
        "duplicate rows both present in output",
    )


# ---------------------------------------------------------------------------
# T16  Combined 3000-record synthetic dataset (mirrors actual hackathon scale)
# ---------------------------------------------------------------------------

def test_t16_large_combined_dataset() -> None:
    _sep("T16  Large combined dataset (3000 synthetic records)")

    rng = np.random.default_rng(16)

    # Motor:    1476 normal + 12 extreme outliers  = 1488
    motor_n = [f"{max(100.0, v):.2f}" for v in rng.normal(1500, 200, 1476)]
    motor_outliers = ["75000.00"] * 12

    # Property: 1476 normal + 12 extreme outliers  = 1488
    prop_n  = [f"{max(100.0, v):.2f}" for v in rng.normal(2000, 300, 1476)]
    prop_outliers = ["1.00"] * 12   # suspiciously low

    # 24 unscoreable records (mixed bad values)  = 24
    bad = ["", "ABC", "0", "-1", "\u00a30", "N/A"] * 4   # 24 total

    # Total: 1488 + 1488 + 24 = 3000
    premiums = motor_n + motor_outliers + prop_n + prop_outliers + bad
    types    = (
        ["Motor"]    * 1488 +
        ["Property"] * 1488 +
        [""]         * 24
    )
    assert len(premiums) == 3000, f"premiums length={len(premiums)}"
    assert len(types)    == 3000, f"types length={len(types)}"

    df  = _make_df(premiums, policy_types=types)
    out = detect_anomalies(df, contamination=0.01)

    _assert(len(out) == 3000, "T16", "row count == 3000")
    _assert("anomaly_flag"  in out.columns, "T16", "anomaly_flag column present")
    _assert("anomaly_score" in out.columns, "T16", "anomaly_score column present")

    scored   = out[out["anomaly_flag"] != -1]
    unscored = out[out["anomaly_flag"] == -1]

    _assert(len(scored) + len(unscored) == 3000, "T16", "scored + unscored == 3000")
    _assert(
        unscored["anomaly_score"].isna().all(),
        "T16",
        "all unscored rows have NaN score",
    )
    _assert(
        out["anomaly_flag"].isin([-1, 0, 1]).all(),
        "T16",
        "all flag values in {-1, 0, 1}",
    )

    # Motor outliers: indices 1476..1487 (12 records at £75 000)
    motor_outlier_rows = out.iloc[1476:1488]
    n_motor_flagged = (motor_outlier_rows["anomaly_flag"] == 1).sum()
    _assert(
        n_motor_flagged >= 8,
        "T16",
        f"most Motor extreme outliers flagged ({n_motor_flagged}/12)",
    )

    # Property outliers: indices 2964..2975 (12 records at £1.00)
    prop_outlier_rows = out.iloc[2964:2976]
    n_prop_flagged = (prop_outlier_rows["anomaly_flag"] == 1).sum()
    _assert(
        n_prop_flagged >= 8,
        "T16",
        f"most Property extreme outliers flagged ({n_prop_flagged}/12)",
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("PolicyFlow - Premium Anomaly Detection Tests")
    print("=" * 60)

    test_t01_no_anomalies_in_normal_data()
    test_t02_outlier_flagged()
    test_t03_independent_group_scoring()
    test_t04_currency_string_parsing()
    test_t05_empty_premiums_not_scored()
    test_t06_abc_premiums_not_scored()
    test_t07_zero_negative_premiums_excluded()
    test_t08_small_group_not_scored()
    test_t09_empty_dataframe()
    test_t10_no_mutation()
    test_t11_flag_values()
    test_t12_score_nan_for_unscored()
    test_t13_contamination_configurable()
    test_t14_no_policy_type_column()
    test_t15_duplicates_preserved()
    test_t16_large_combined_dataset()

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
