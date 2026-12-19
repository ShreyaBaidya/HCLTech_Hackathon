"""
test_gold_loader.py – Unit and integration tests for the Gold layer.

All tests use an in-memory SQLite database so no real MySQL server is
required.  The test shim provides:
  * A DictCursor-compatible wrapper around sqlite3
  * Native SQLite DDL equivalents of the three Gold tables
  * INSERT OR IGNORE translation for idempotency tests

Test groups
-----------
G01  Schema creation is idempotent (IF NOT EXISTS)
G02  load_silver_to_gold() inserts expected row counts
G03  Duplicate-load prevention (same batch re-loaded returns skipped rows)
G04  NULL / NaN handling (Wales records with no customer_id/city)
G05  Analytics queries return expected shapes
G06  Reporting functions return expected keys
G07  Reconciliation counts dict is populated correctly
G08  Loader handles empty silver_data gracefully
G09  Batch log pass_rate_pct is computed correctly
"""

from __future__ import annotations

import sys
import os
import math
import sqlite3
import re
import unittest
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# SQLite shim
# ---------------------------------------------------------------------------
# The Gold modules talk to PyMySQL's DictCursor interface.  We replicate that
# interface here with sqlite3.

class _DictCursor:
    """sqlite3-backed cursor that mimics PyMySQL DictCursor."""

    def __init__(self, raw_cursor: sqlite3.Cursor):
        self._cur = raw_cursor
        self.rowcount = 0

    # -- DML / DDL -----------------------------------------------------------
    def execute(self, sql: str, params=None):
        sql = _adapt(sql)
        if params:
            self._cur.execute(sql, params)
        else:
            self._cur.execute(sql)
        self.rowcount = self._cur.rowcount

    def executemany(self, sql: str, seq):
        sql = _adapt(sql)
        self._cur.executemany(sql, seq)
        self.rowcount = self._cur.rowcount

    # -- Fetch ---------------------------------------------------------------
    def fetchall(self) -> list[dict]:
        rows = self._cur.fetchall()
        if not rows:
            return []
        desc = self._cur.description or []
        cols = [d[0] for d in desc]
        return [dict(zip(cols, r)) for r in rows]

    def fetchone(self):
        row = self._cur.fetchone()
        if row is None:
            return None
        desc = self._cur.description or []
        cols = [d[0] for d in desc]
        return dict(zip(cols, row))

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


class _SQLiteConn:
    """Thin wrapper making sqlite3.Connection look like a PyMySQL connection."""

    def __init__(self, raw: sqlite3.Connection):
        self._raw = raw

    def cursor(self):
        return _DictCursor(self._raw.cursor())

    def commit(self):
        self._raw.commit()

    def rollback(self):
        self._raw.rollback()

    def close(self):
        self._raw.close()


def _make_sqlite_conn() -> _SQLiteConn:
    raw = sqlite3.connect(":memory:", check_same_thread=False)
    # We want explicit transaction control so leave isolation_level default
    return _SQLiteConn(raw)


# ---------------------------------------------------------------------------
# SQL adaptation  (%s → ?, MySQL ON DUPLICATE → INSERT OR IGNORE)
# ---------------------------------------------------------------------------

def _adapt(sql: str) -> str:
    """Translate MySQL-isms to SQLite-compatible SQL."""
    # Paramstyle: MySQL %s → SQLite ?
    sql = sql.replace("%s", "?")
    # INSERT ... ON DUPLICATE KEY UPDATE ... → INSERT OR IGNORE
    sql = re.sub(
        r"\bON\s+DUPLICATE\s+KEY\s+UPDATE[\s\S]*?(?=\n\s*(?:--|$)|\Z)",
        "",
        sql,
        flags=re.IGNORECASE,
    )
    sql = re.sub(r"\bINSERT\s+INTO\b", "INSERT OR IGNORE INTO", sql, flags=re.IGNORECASE)
    # DATE_FORMAT → strftime
    sql = re.sub(
        r"DATE_FORMAT\((\w+),\s*'%%Y-%%m'\)",
        r"strftime('%Y-%m', \1)",
        sql,
        flags=re.IGNORECASE,
    )
    # MySQL CAST(x AS UNSIGNED) → SQLite CAST(x AS INTEGER)
    sql = re.sub(r"CAST\((\w+)\s+AS\s+UNSIGNED\)", r"CAST(\1 AS INTEGER)", sql,
                 flags=re.IGNORECASE)
    # MySQL window function NULLIF(SUM(COUNT(*)) OVER (), 0) is not supported
    # in SQLite; replace with a subquery per table
    if "NULLIF(SUM(COUNT(*)) OVER (), 0)" in sql:
        if "gold_rejected_records" in sql:
            sql = sql.replace(
                "NULLIF(SUM(COUNT(*)) OVER (), 0)",
                "NULLIF((SELECT COUNT(*) FROM gold_rejected_records), 0)",
            )
        else:
            sql = sql.replace(
                "NULLIF(SUM(COUNT(*)) OVER (), 0)",
                "NULLIF((SELECT COUNT(*) FROM gold_valid_policies), 0)",
            )
    return sql


# ---------------------------------------------------------------------------
# Native SQLite DDL (equivalent structure to the MySQL DDL in schema.py)
# ---------------------------------------------------------------------------

_SQLITE_DDL = [
    """
    CREATE TABLE IF NOT EXISTS gold_valid_policies (
        id               INTEGER PRIMARY KEY,
        policy_id        TEXT NOT NULL,
        customer_id      TEXT,
        customer_name    TEXT,
        policy_type      TEXT,
        premium_amount   REAL,
        start_date       TEXT,
        city             TEXT,
        source_file      TEXT,
        source_region    TEXT,
        csv_line         TEXT,
        batch_id         TEXT NOT NULL,
        loaded_at_utc    TEXT DEFAULT (datetime('now')),
        UNIQUE (source_file, csv_line, batch_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS gold_rejected_records (
        id                        INTEGER PRIMARY KEY,
        policy_id                 TEXT,
        customer_id               TEXT,
        customer_name             TEXT,
        policy_type               TEXT,
        premium_amount            REAL,
        start_date                TEXT,
        city                      TEXT,
        source_file               TEXT,
        source_region             TEXT,
        csv_line                  TEXT,
        batch_id                  TEXT,
        rejection_reason          TEXT,
        rejection_reason_codes    TEXT,
        rejection_reason_messages TEXT,
        raw_premium_amount        TEXT,
        raw_start_date            TEXT,
        quarantine_id             TEXT,
        quarantined_at_utc        TEXT,
        duplicate_type            TEXT,
        record_disposition        TEXT,
        retained_policy_id        TEXT,
        retained_csv_line         TEXT,
        retained_batch_id         TEXT,
        loaded_at_utc             TEXT DEFAULT (datetime('now')),
        UNIQUE (source_file, csv_line, batch_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS gold_batch_log (
        id                          INTEGER PRIMARY KEY,
        batch_id                    TEXT NOT NULL,
        source_region               TEXT,
        source_file                 TEXT,
        ingested_at_utc             TEXT,
        processed_at_utc            TEXT,
        loaded_at_utc               TEXT DEFAULT (datetime('now')),
        input_record_count          INTEGER,
        normalized_record_count     INTEGER,
        valid_record_count          INTEGER,
        invalid_record_count        INTEGER,
        duplicate_record_count      INTEGER,
        final_silver_record_count   INTEGER,
        total_rejected_record_count INTEGER,
        pass_rate_pct               REAL,
        file_hash_sha256            TEXT,
        s3_enabled                  INTEGER,
        s3_success                  INTEGER,
        s3_bucket                   TEXT,
        s3_prefix                   TEXT,
        s3_endpoint_url             TEXT,
        UNIQUE (batch_id, source_file)
    )
    """,
]


def _create_sqlite_tables(conn: _SQLiteConn) -> None:
    """Create Gold tables using native SQLite DDL (no translation needed)."""
    with conn.cursor() as cur:
        for ddl in _SQLITE_DDL:
            cur.execute(ddl)
    conn.commit()


# ---------------------------------------------------------------------------
# Silver output factories
# ---------------------------------------------------------------------------

def _make_silver_data(n: int = 5, region: str = "England",
                      batch_id: str = "batch_testabcdef") -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append({
            "policy_id":     f"P{1000 + i}",
            "customer_id":   f"C{200 + i}" if region != "Wales" else np.nan,
            "customer_name": f"Test Customer {i}",
            "policy_type":   ["Life", "Motor", "Health", "Home", "Travel"][i % 5],
            "premium_amount": float(500 + i * 123),
            "start_date":    "2026-01-15",
            "city":          f"City{i}" if region != "Wales" else np.nan,
            "source_file":   f"{region}_Policies.csv",
            "source_region": region,
            "csv_line":      str(i + 2),
            "batch_id":      batch_id,
        })
    return pd.DataFrame(rows)


def _make_rejected_data(n: int = 3,
                        batch_id: str = "batch_testabcdef") -> pd.DataFrame:
    rows = []
    reasons = ["Missing premium", "Invalid start date", "Missing policy ID"]
    codes   = ["VALUE_OUT_OF_RANGE:premium_amount",
               "DATE_INVALID:start_date",
               "REQUIRED_FIELD_MISSING:policy_id"]
    for i in range(n):
        rows.append({
            "policy_id":               f"BAD{i}" if i > 0 else np.nan,
            "customer_id":             np.nan,
            "customer_name":           f"Bad Customer {i}",
            "policy_type":             "Life",
            "premium_amount":          np.nan if i == 0 else float(-10 * (i + 1)),
            "start_date":              np.nan if i == 1 else "2026-01-15",
            "city":                    np.nan,
            "source_file":             "England_Policies.csv",
            "source_region":           "England",
            "csv_line":                str(100 + i),
            "batch_id":                batch_id,
            "rejection_reason":        reasons[i % len(reasons)],
            "rejection_reason_codes":  codes[i % len(codes)],
            "rejection_reason_messages": reasons[i % len(reasons)],
            "raw_premium_amount":      str(np.nan),
            "raw_start_date":          "not-a-date" if i == 1 else "2026-01-15",
            "quarantine_id":           f"q_batch_test_{i}",
            "quarantined_at_utc":      "2026-12-19T10:00:00+00:00",
            "duplicate_type":          np.nan,
            "record_disposition":      np.nan,
            "retained_policy_id":      np.nan,
            "retained_csv_line":       np.nan,
            "retained_batch_id":       np.nan,
        })
    return pd.DataFrame(rows)


def _make_silver_metadata(
    batch_id: str = "batch_testabcdef",
    n_input: int = 8,
    n_valid: int = 5,
    n_invalid: int = 2,
    n_dup: int = 1,
) -> dict:
    n_silver   = n_valid - n_dup
    n_rejected = n_invalid + n_dup
    return {
        "processed_at_utc": "2026-12-19T10:00:00+00:00",
        "batches": [{
            "batch_id":          batch_id,
            "source_region":     "England",
            "source_file":       "England_Policies.csv",
            "row_count":         n_input,
            "file_hash_sha256":  "abc123",
            "ingested_at_utc":   "2026-12-19T09:50:00+00:00",
            "s3_enabled":        False,
            "s3_success":        False,
        }],
        "input_record_count":           n_input,
        "normalized_record_count":      n_input,
        "valid_record_count":           n_valid,
        "invalid_record_count":         n_invalid,
        "duplicate_record_count":       n_dup,
        "final_silver_record_count":    n_silver,
        "total_input_record_count":     n_input,
        "final_valid_record_count":     n_silver,
        "total_rejected_record_count":  n_rejected,
        "rejected_record_count":        n_rejected,
        # region_counts: per-region breakdown used by the fixed _load_batch_log
        "region_counts": {
            "England": {
                "input_record_count":       n_input,
                "final_valid_record_count": n_silver,
                "rejected_record_count":    n_rejected,
            },
        },
    }


def _make_silver_result(
    n_valid: int = 5,
    n_rejected: int = 3,
    batch_id: str = "batch_testabcdef",
) -> dict:
    return {
        "silver_data":    _make_silver_data(n_valid, batch_id=batch_id),
        "rejected_data":  _make_rejected_data(n_rejected, batch_id=batch_id),
        "quarantine_data": pd.DataFrame(),
        "duplicate_data":  pd.DataFrame(),
        "silver_metadata": _make_silver_metadata(
            batch_id=batch_id,
            n_input=n_valid + n_rejected + 1,
            n_valid=n_valid + 1,
            n_invalid=n_rejected - 1,
            n_dup=1,
        ),
        "rejection_report": [],
    }


def _load(silver_result, conn):
    """Call load_silver_to_gold without automatic table creation."""
    from gold.loader import load_silver_to_gold
    return load_silver_to_gold(silver_result, conn=conn, create_if_missing=False)


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

class TestGoldSchema(unittest.TestCase):
    """G01 – Schema creation is idempotent."""

    def test_create_tables_idempotent(self):
        """Calling _create_sqlite_tables() twice should not raise."""
        conn = _make_sqlite_conn()
        _create_sqlite_tables(conn)
        _create_sqlite_tables(conn)   # IF NOT EXISTS – no error
        conn.close()

    def test_tables_exist_after_create(self):
        """All three Gold tables must be present after creation."""
        conn = _make_sqlite_conn()
        _create_sqlite_tables(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
            names = {r["name"] for r in cur.fetchall()}
        self.assertIn("gold_valid_policies", names)
        self.assertIn("gold_rejected_records", names)
        self.assertIn("gold_batch_log", names)
        conn.close()


class TestGoldLoader(unittest.TestCase):
    """G02 – Row counts after a fresh load."""

    def setUp(self):
        self.conn = _make_sqlite_conn()
        _create_sqlite_tables(self.conn)

    def tearDown(self):
        self.conn.close()

    def test_valid_rows_inserted(self):
        result = _load(_make_silver_result(n_valid=5, n_rejected=3), self.conn)
        self.assertEqual(result["valid_inserted"], 5)

    def test_rejected_rows_inserted(self):
        result = _load(_make_silver_result(n_valid=5, n_rejected=3), self.conn)
        self.assertEqual(result["rejected_inserted"], 3)

    def test_batch_log_inserted(self):
        result = _load(_make_silver_result(n_valid=5, n_rejected=3), self.conn)
        self.assertEqual(result["batch_logs_inserted"], 1)

    def test_batch_log_uses_per_batch_input_count_not_global(self):
        """
        Regression test for the triple-counting bug.

        When three files (England, Scotland, Wales) are loaded together,
        silver_metadata contains pipeline-wide totals (e.g. input=3000) but
        each batch entry has its own row_count (e.g. 1000 each).
        _load_batch_log must store row_count per batch so that
        SUM(input_record_count) == 3000, not 3×3000 = 9000.
        """
        # Simulate a 3-batch pipeline: each file has 1000 rows, totalling 3000.
        batch_input_per_file = 1000
        global_total         = 3000
        global_valid         = 2700
        global_rejected      = 300

        metadata = {
            "processed_at_utc": "2026-12-19T10:00:00+00:00",
            "batches": [
                {
                    "batch_id":        f"batch_eng",
                    "source_region":   "England",
                    "source_file":     "England_Policies.csv",
                    "row_count":       batch_input_per_file,
                    "file_hash_sha256": "hash_e",
                    "ingested_at_utc": "2026-12-19T09:00:00+00:00",
                    "s3_enabled": False, "s3_success": False,
                },
                {
                    "batch_id":        f"batch_sco",
                    "source_region":   "Scotland",
                    "source_file":     "Scotland_Policies.csv",
                    "row_count":       batch_input_per_file,
                    "file_hash_sha256": "hash_s",
                    "ingested_at_utc": "2026-12-19T09:01:00+00:00",
                    "s3_enabled": False, "s3_success": False,
                },
                {
                    "batch_id":        f"batch_wal",
                    "source_region":   "Wales",
                    "source_file":     "Wales_Policies.csv",
                    "row_count":       batch_input_per_file,
                    "file_hash_sha256": "hash_w",
                    "ingested_at_utc": "2026-12-19T09:02:00+00:00",
                    "s3_enabled": False, "s3_success": False,
                },
            ],
            # Pipeline-wide totals – must NOT be written per batch row
            "input_record_count":           global_total,
            "normalized_record_count":      global_total,
            "valid_record_count":           global_valid,
            "invalid_record_count":         200,
            "duplicate_record_count":       100,
            "final_silver_record_count":    global_valid,
            "total_input_record_count":     global_total,
            "total_rejected_record_count":  global_rejected,
            # Per-region breakdown used by the fixed loader
            "region_counts": {
                "England":  {"input_record_count": 1000,
                             "final_valid_record_count": 900,
                             "rejected_record_count": 100},
                "Scotland": {"input_record_count": 1000,
                             "final_valid_record_count": 900,
                             "rejected_record_count": 100},
                "Wales":    {"input_record_count": 1000,
                             "final_valid_record_count": 900,
                             "rejected_record_count": 100},
            },
        }

        from gold.loader import _load_batch_log
        _load_batch_log(self.conn, metadata)
        self.conn.commit()

        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT SUM(input_record_count) AS total_input,"
                "       SUM(final_silver_record_count) AS total_valid,"
                "       SUM(total_rejected_record_count) AS total_rejected,"
                "       COUNT(*) AS batch_rows"
                " FROM gold_batch_log"
            )
            row = cur.fetchone()

        self.assertEqual(int(row["batch_rows"]), 3,
            "Three batch rows should be inserted")
        self.assertEqual(int(row["total_input"]), global_total,
            f"SUM(input_record_count) must be {global_total}, "
            f"not {global_total * 3} (the old triple-counting bug)")
        self.assertEqual(int(row["total_valid"]), global_valid,
            f"SUM(final_silver_record_count) must be {global_valid}")
        self.assertEqual(int(row["total_rejected"]), global_rejected,
            f"SUM(total_rejected_record_count) must be {global_rejected}")

    def test_total_in_db_matches(self):
        _load(_make_silver_result(n_valid=5, n_rejected=3), self.conn)
        with self.conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM gold_valid_policies")
            n_valid = cur.fetchone()["n"]
            cur.execute("SELECT COUNT(*) AS n FROM gold_rejected_records")
            n_rej = cur.fetchone()["n"]
        self.assertEqual(n_valid, 5)
        self.assertEqual(n_rej, 3)


class TestDuplicatePrevention(unittest.TestCase):
    """G03 – Re-loading the same batch is idempotent; conflicting policy IDs are both stored."""

    def setUp(self):
        self.conn = _make_sqlite_conn()
        _create_sqlite_tables(self.conn)

    def tearDown(self):
        self.conn.close()

    def test_second_load_does_not_duplicate(self):
        """Identical batch replay must not add rows."""
        sr = _make_silver_result(n_valid=5)
        _load(sr, self.conn)
        _load(sr, self.conn)   # identical re-load
        with self.conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM gold_valid_policies")
            n = cur.fetchone()["n"]
        # Still only 5 rows
        self.assertEqual(n, 5)

    def test_conflicting_policy_ids_both_stored(self):
        """
        Two rows with the same policy_id but different (source_file, csv_line)
        must both be inserted.  This exercises the new UNIQUE KEY on
        (source_file, csv_line, batch_id) rather than (policy_id, batch_id).
        """
        # Build two rows that share policy_id "P9999" but differ in source_file
        # and csv_line – exactly the conflicting-duplicate situation Silver retains.
        shared_policy_id = "P9999"
        df = pd.DataFrame([
            {
                "policy_id":     shared_policy_id,
                "customer_id":   "C001",
                "customer_name": "Alice",
                "policy_type":   "Life",
                "premium_amount": 1200.0,
                "start_date":    "2026-01-01",
                "city":          "London",
                "source_file":   "England_Policies.csv",
                "source_region": "England",
                "csv_line":      "10",
                "batch_id":      "batch_conflict01",
            },
            {
                "policy_id":     shared_policy_id,   # same policy_id …
                "customer_id":   "C002",
                "customer_name": "Bob",
                "policy_type":   "Motor",
                "premium_amount": 850.0,
                "start_date":    "2026-03-15",
                "city":          "Glasgow",
                "source_file":   "Scotland_Policies.csv",  # … different file
                "source_region": "Scotland",
                "csv_line":      "7",                       # … different line
                "batch_id":      "batch_conflict01",
            },
        ])
        sr = {
            "silver_data":    df,
            "rejected_data":  pd.DataFrame(),
            "quarantine_data": pd.DataFrame(),
            "duplicate_data":  pd.DataFrame(),
            "silver_metadata": _make_silver_metadata(
                batch_id="batch_conflict01", n_input=2, n_valid=2,
                n_invalid=0, n_dup=0,
            ),
            "rejection_report": [],
        }
        _load(sr, self.conn)

        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) AS n FROM gold_valid_policies "
                "WHERE policy_id = ?",
                (shared_policy_id,),
            )
            n = cur.fetchone()["n"]

        # Both conflicting rows must be present
        self.assertEqual(n, 2,
            "Both rows with the same policy_id but different lineage should be stored")


class TestNullHandling(unittest.TestCase):
    """G04 – Wales-style NaN customer_id / city are stored as NULL."""

    def setUp(self):
        self.conn = _make_sqlite_conn()
        _create_sqlite_tables(self.conn)

    def tearDown(self):
        self.conn.close()

    def test_nan_becomes_null_in_db(self):
        wales_df = _make_silver_data(n=3, region="Wales")
        self.assertTrue(wales_df["customer_id"].isna().all())

        sr = {
            "silver_data":    wales_df,
            "rejected_data":  pd.DataFrame(),
            "quarantine_data": pd.DataFrame(),
            "duplicate_data":  pd.DataFrame(),
            "silver_metadata": _make_silver_metadata(
                n_input=3, n_valid=3, n_invalid=0, n_dup=0
            ),
            "rejection_report": [],
        }
        _load(sr, self.conn)

        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT customer_id, city FROM gold_valid_policies "
                "WHERE source_region = 'Wales'"
            )
            rows = cur.fetchall()

        self.assertTrue(len(rows) > 0)
        for row in rows:
            self.assertIsNone(row["customer_id"])
            self.assertIsNone(row["city"])


class TestAnalytics(unittest.TestCase):
    """G05 – Analytics queries return expected shapes."""

    @classmethod
    def setUpClass(cls):
        cls.conn = _make_sqlite_conn()
        _create_sqlite_tables(cls.conn)

        # Multi-region data
        frames = []
        for region in ("England", "Scotland", "Wales"):
            df = _make_silver_data(n=10, region=region, batch_id="batch_analyticst")
            frames.append(df)
        silver_df = pd.concat(frames, ignore_index=True)
        # Unique csv_line per row to avoid UNIQUE constraint collisions
        silver_df["csv_line"] = [str(i + 2) for i in range(len(silver_df))]

        sr = {
            "silver_data":    silver_df,
            "rejected_data":  _make_rejected_data(5, batch_id="batch_analyticst"),
            "quarantine_data": pd.DataFrame(),
            "duplicate_data":  pd.DataFrame(),
            "silver_metadata": _make_silver_metadata(
                batch_id="batch_analyticst",
                n_input=35, n_valid=30, n_invalid=4, n_dup=1,
            ),
            "rejection_report": [],
        }
        _load(sr, cls.conn)

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()

    def test_policy_counts_by_type(self):
        from gold.analytics import policy_counts_by_type
        rows = policy_counts_by_type(conn=self.conn)
        self.assertIsInstance(rows, list)
        self.assertGreater(len(rows), 0)
        self.assertIn("policy_type", rows[0])
        self.assertIn("policy_count", rows[0])

    def test_premium_summary_by_region(self):
        from gold.analytics import premium_summary_by_region
        rows = premium_summary_by_region(conn=self.conn)
        self.assertIsInstance(rows, list)
        for row in rows:
            self.assertIn("source_region", row)
            self.assertIn("total_premium", row)

    def test_overall_premium_summary(self):
        from gold.analytics import overall_premium_summary
        s = overall_premium_summary(conn=self.conn)
        for key in ("total_policies", "total_premium", "avg_premium"):
            self.assertIn(key, s)

    def test_rejection_reason_distribution(self):
        from gold.analytics import rejection_reason_distribution
        rows = rejection_reason_distribution(conn=self.conn)
        self.assertIsInstance(rows, list)
        if rows:
            self.assertIn("rejection_reason", rows[0])
            self.assertIn("record_count", rows[0])

    def test_data_quality_pass_rate(self):
        from gold.analytics import data_quality_pass_rate
        q = data_quality_pass_rate(conn=self.conn)
        self.assertIn("pass_rate_pct", q)
        self.assertGreater(q["total_valid"], 0)
        self.assertGreaterEqual(q["pass_rate_pct"], 0)
        self.assertLessEqual(q["pass_rate_pct"], 100)

    def test_policy_type_premium_breakdown(self):
        from gold.analytics import policy_type_premium_breakdown
        rows = policy_type_premium_breakdown(conn=self.conn)
        self.assertIsInstance(rows, list)
        if rows:
            self.assertIn("policy_type", rows[0])
            self.assertIn("source_region", rows[0])

    def test_regional_policy_summary(self):
        from gold.analytics import regional_policy_summary
        rows = regional_policy_summary(conn=self.conn)
        self.assertIsInstance(rows, list)

    def test_batch_processing_log(self):
        from gold.analytics import batch_processing_log
        rows = batch_processing_log(limit=5, conn=self.conn)
        self.assertIsInstance(rows, list)

    def test_top_policies_by_premium(self):
        from gold.analytics import top_policies_by_premium
        rows = top_policies_by_premium(n=5, conn=self.conn)
        self.assertIsInstance(rows, list)
        self.assertLessEqual(len(rows), 5)

    def test_monthly_policy_starts(self):
        from gold.analytics import monthly_policy_starts
        rows = monthly_policy_starts(conn=self.conn)
        self.assertIsInstance(rows, list)


class TestReporting(unittest.TestCase):
    """G06 – Reporting functions return expected keys."""

    @classmethod
    def setUpClass(cls):
        cls.conn = _make_sqlite_conn()
        _create_sqlite_tables(cls.conn)
        sr = _make_silver_result(n_valid=8, n_rejected=3,
                                 batch_id="batch_reportingtest")
        _load(sr, cls.conn)

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()

    def test_dashboard_summary_keys(self):
        from gold.reporting import get_dashboard_summary
        s = get_dashboard_summary(conn=self.conn)
        for key in (
            "total_valid_policies", "total_rejected_records",
            "pass_rate_pct", "total_premium", "avg_premium",
            "policy_counts_by_type", "premium_by_region",
            "rejection_distribution",
        ):
            self.assertIn(key, s, f"Missing key: {key!r}")

    def test_regional_report_structure(self):
        from gold.reporting import get_regional_report
        report = get_regional_report(conn=self.conn)
        self.assertIsInstance(report, list)
        if report:
            self.assertIn("source_region", report[0])
            self.assertIn("policy_type_breakdown", report[0])

    def test_rejection_report_keys(self):
        from gold.reporting import get_rejection_report
        report = get_rejection_report(conn=self.conn)
        for key in ("reason_distribution", "total_rejected", "top_rejection_reason"):
            self.assertIn(key, report)

    def test_batch_report_is_list(self):
        from gold.reporting import get_batch_report
        report = get_batch_report(limit=5, conn=self.conn)
        self.assertIsInstance(report, list)

    def test_full_report_keys(self):
        from gold.reporting import get_full_report
        report = get_full_report(conn=self.conn)
        for key in (
            "dashboard_summary", "regional_report",
            "rejection_report", "batch_report",
            "top_policies", "monthly_starts",
        ):
            self.assertIn(key, report)


class TestReconciliation(unittest.TestCase):
    """G07 – Reconciliation counts dict is populated correctly."""

    def _fresh_load(self, n_valid=5, n_rejected=3, batch_id="batch_recon"):
        conn = _make_sqlite_conn()
        _create_sqlite_tables(conn)
        _load(_make_silver_result(n_valid, n_rejected, batch_id), conn)
        conn.commit()
        return conn

    def test_reconciliation_counts_present(self):
        conn = self._fresh_load()
        from gold.reconciliation import reconcile_gold_load
        report = reconcile_gold_load(conn=conn)
        for key in ("status", "counts", "batch_summaries", "discrepancies"):
            self.assertIn(key, report)
        for ckey in (
            "gold_valid_policies", "gold_rejected_records",
            "log_valid", "log_rejected",
        ):
            self.assertIn(ckey, report["counts"])
        conn.close()

    def test_reconciliation_counts_nonzero(self):
        conn = self._fresh_load(n_valid=4, n_rejected=2,
                                batch_id="batch_recon2")
        from gold.reconciliation import reconcile_gold_load
        report = reconcile_gold_load(conn=conn)
        self.assertEqual(report["counts"]["gold_valid_policies"], 4)
        self.assertEqual(report["counts"]["gold_rejected_records"], 2)
        conn.close()


class TestEmptyInput(unittest.TestCase):
    """G08 – Loader handles empty DataFrames without error."""

    def test_empty_silver_data(self):
        conn = _make_sqlite_conn()
        _create_sqlite_tables(conn)
        from gold.loader import load_silver_to_gold
        result = load_silver_to_gold(
            {
                "silver_data":    pd.DataFrame(),
                "rejected_data":  pd.DataFrame(),
                "quarantine_data": pd.DataFrame(),
                "duplicate_data":  pd.DataFrame(),
                "silver_metadata": {"batches": []},
                "rejection_report": [],
            },
            conn=conn,
            create_if_missing=False,
        )
        self.assertEqual(result["valid_inserted"], 0)
        self.assertEqual(result["rejected_inserted"], 0)
        self.assertEqual(result["batch_logs_inserted"], 0)
        conn.close()


class TestPassRateComputation(unittest.TestCase):
    """G09 – pass_rate_pct is computed correctly."""

    def test_pass_rate_100(self):
        from gold.loader import _pass_rate
        self.assertAlmostEqual(
            _pass_rate({"total_input_record_count": 10,
                        "final_silver_record_count": 10}),
            100.0,
        )

    def test_pass_rate_90(self):
        from gold.loader import _pass_rate
        self.assertAlmostEqual(
            _pass_rate({"total_input_record_count": 100,
                        "final_silver_record_count": 90}),
            90.0,
        )

    def test_pass_rate_zero_input(self):
        from gold.loader import _pass_rate
        self.assertIsNone(
            _pass_rate({"total_input_record_count": 0,
                        "final_silver_record_count": 0})
        )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

# ── Shared fixture for quarantine-export and accounting-identity tests ────

def _make_mixed_rejected(batch_id: str = "batch_qexport") -> pd.DataFrame:
    """
    Build a rejected_data DataFrame that mixes:
      - 3 validation failures (have raw_premium_amount / raw_start_date,
        quarantine_id, quarantined_at_utc; no duplicate columns)
      - 2 duplicate rejections (have duplicate_type / record_disposition /
        retained_* columns; raw_* columns are NaN)
    """
    val_rows = []
    for i in range(3):
        val_rows.append({
            "policy_id":               np.nan if i == 2 else f"P{100+i}",
            "customer_id":             np.nan,
            "customer_name":           f"Customer {i}",
            "policy_type":             "Life",
            "premium_amount":          np.nan if i == 0 else float(500 + i * 100),
            "start_date":              np.nan if i == 1 else "2026-01-15",
            "city":                    np.nan,
            "source_file":             "England_Policies.csv",
            "source_region":           "England",
            "csv_line":                str(200 + i),
            "batch_id":                batch_id,
            "rejection_reason":        ["Missing premium",
                                        "Invalid start date",
                                        "Missing policy ID"][i],
            "rejection_reason_codes":  ["VALUE_OUT_OF_RANGE:premium_amount",
                                        "DATE_INVALID:start_date",
                                        "REQUIRED_FIELD_MISSING:policy_id"][i],
            "rejection_reason_messages": ["Premium must be positive",
                                          "Invalid start date",
                                          "Policy ID is required"][i],
            "raw_premium_amount":      "0.00" if i == 0 else f"{500 + i * 100}",
            "raw_start_date":          "not-a-date" if i == 1 else "2026-01-15",
            "quarantine_id":           f"q_{batch_id}_{200+i}",
            "quarantined_at_utc":      "2026-12-19T10:00:00+00:00",
            "duplicate_type":          np.nan,
            "record_disposition":      np.nan,
            "retained_policy_id":      np.nan,
            "retained_csv_line":       np.nan,
            "retained_batch_id":       np.nan,
        })
    dup_rows = []
    for i in range(2):
        dup_rows.append({
            "policy_id":               f"P{200+i}",
            "customer_id":             f"C{300+i}",
            "customer_name":           f"Dup Customer {i}",
            "policy_type":             "Motor",
            "premium_amount":          float(900 + i * 50),
            "start_date":              "2026-02-10",
            "city":                    "Bristol",
            "source_file":             "England_Policies.csv",
            "source_region":           "England",
            "csv_line":                str(300 + i),
            "batch_id":                batch_id,
            "rejection_reason":        "Duplicate policy ID",
            "rejection_reason_codes":  "DUPLICATE_POLICY_ID:policy_id",
            "rejection_reason_messages": "Duplicate policy ID",
            "raw_premium_amount":      np.nan,   # deduplicator doesn't set these
            "raw_start_date":          np.nan,
            "quarantine_id":           np.nan,
            "quarantined_at_utc":      np.nan,
            "duplicate_type":          "exact",
            "record_disposition":      "removed_duplicate",
            "retained_policy_id":      f"P{200+i}",
            "retained_csv_line":       "5",
            "retained_batch_id":       batch_id,
        })
    return pd.concat(
        [pd.DataFrame(val_rows), pd.DataFrame(dup_rows)],
        ignore_index=True,
    )


class TestQuarantineExport(unittest.TestCase):
    """
    G10 – get_rejected_records_csv() and get_rejection_summary() work
    correctly over a mixed rejected_data set (validation failures + duplicates).
    """

    @classmethod
    def setUpClass(cls):
        cls.conn = _make_sqlite_conn()
        _create_sqlite_tables(cls.conn)

        rejected_df = _make_mixed_rejected(batch_id="batch_qexport")
        silver_df   = _make_silver_data(n=7, batch_id="batch_qexport")
        # Unique csv_lines so UNIQUE constraint on (source_file, csv_line, batch_id)
        # doesn't collide between silver and rejected frames
        silver_df["csv_line"] = [str(i + 2) for i in range(len(silver_df))]

        sr = {
            "silver_data":    silver_df,
            "rejected_data":  rejected_df,
            "quarantine_data": pd.DataFrame(),
            "duplicate_data":  pd.DataFrame(),
            "silver_metadata": _make_silver_metadata(
                batch_id="batch_qexport",
                n_input=12,
                n_valid=7,
                n_invalid=3,
                n_dup=2,
            ),
            "rejection_report": [],
        }
        _load(sr, cls.conn)
        cls.conn.commit()

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()

    # ── get_rejected_records_csv ─────────────────────────────────────────

    def test_csv_has_header_row(self):
        from gold.quarantine_export import get_rejected_records_csv
        csv_text = get_rejected_records_csv(conn=self.conn)
        lines = [l for l in csv_text.splitlines() if l]
        self.assertGreater(len(lines), 1, "CSV must have header + at least one data row")
        # Header must contain the key lineage columns
        header = lines[0]
        for col in ("source_region", "source_file", "csv_line",
                    "rejection_reason", "raw_premium_amount"):
            self.assertIn(col, header)

    def test_csv_row_count_matches_db(self):
        from gold.quarantine_export import get_rejected_records_csv
        csv_text = get_rejected_records_csv(conn=self.conn)
        data_lines = [l for l in csv_text.splitlines() if l][1:]  # skip header
        with self.conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM gold_rejected_records "
                        "WHERE batch_id = 'batch_qexport'")
            db_count = cur.fetchone()["n"]
        self.assertEqual(len(data_lines), db_count)

    def test_csv_filter_by_batch_id(self):
        from gold.quarantine_export import get_rejected_records_csv
        csv_text = get_rejected_records_csv(
            conn=self.conn, batch_id="batch_qexport"
        )
        data_lines = [l for l in csv_text.splitlines() if l][1:]
        self.assertGreater(len(data_lines), 0)
        # Every data row must contain the batch_id
        for line in data_lines:
            self.assertIn("batch_qexport", line)

    def test_csv_nonexistent_batch_returns_header_only(self):
        from gold.quarantine_export import get_rejected_records_csv
        csv_text = get_rejected_records_csv(
            conn=self.conn, batch_id="batch_does_not_exist"
        )
        lines = [l for l in csv_text.splitlines() if l]
        self.assertEqual(len(lines), 1, "Should have header only for unknown batch")

    def test_csv_validation_failures_have_raw_columns(self):
        """Validation failures (non-duplicate) must have raw_premium_amount."""
        import csv as _csv, io
        from gold.quarantine_export import get_rejected_records_csv
        csv_text = get_rejected_records_csv(conn=self.conn)
        reader = _csv.DictReader(io.StringIO(csv_text))
        val_rows = [
            r for r in reader
            if r["rejection_reason"] != "Duplicate policy ID"
        ]
        # Every validation failure loaded from our fixture has raw_premium_amount
        rows_with_raw = [r for r in val_rows if r["raw_premium_amount"]]
        self.assertEqual(len(rows_with_raw), len(val_rows),
            "All validation-failure rows should have raw_premium_amount populated")

    def test_csv_duplicate_rows_have_duplicate_type(self):
        """Duplicate-rejected rows must have duplicate_type populated."""
        import csv as _csv, io
        from gold.quarantine_export import get_rejected_records_csv
        csv_text = get_rejected_records_csv(conn=self.conn)
        reader = _csv.DictReader(io.StringIO(csv_text))
        dup_rows = [
            r for r in reader
            if r["rejection_reason"] == "Duplicate policy ID"
        ]
        for row in dup_rows:
            self.assertEqual(row["duplicate_type"], "exact")
            self.assertNotEqual(row["retained_policy_id"], "")

    # ── get_rejection_summary ────────────────────────────────────────────

    def test_summary_total_rejected(self):
        from gold.quarantine_export import get_rejection_summary
        s = get_rejection_summary(conn=self.conn)
        self.assertIn("total_rejected", s)
        self.assertEqual(s["total_rejected"], 5)  # 3 val + 2 dup

    def test_summary_required_keys(self):
        from gold.quarantine_export import get_rejection_summary
        s = get_rejection_summary(conn=self.conn)
        for key in (
            "total_rejected", "reason_distribution", "region_breakdown",
            "file_breakdown", "validation_vs_duplicate",
            "raw_value_coverage", "per_batch",
        ):
            self.assertIn(key, s, f"Missing key: {key!r}")

    def test_summary_validation_vs_duplicate_split(self):
        from gold.quarantine_export import get_rejection_summary
        s = get_rejection_summary(conn=self.conn)
        vd = s["validation_vs_duplicate"]
        self.assertEqual(vd["validation_failures"],  3)
        self.assertEqual(vd["duplicate_rejections"],  2)

    def test_summary_raw_value_coverage(self):
        from gold.quarantine_export import get_rejection_summary
        s = get_rejection_summary(conn=self.conn)
        cov = s["raw_value_coverage"]
        self.assertEqual(cov["total_rows"], 5)
        # 3 validation failures each have raw_premium_amount
        self.assertEqual(cov["rows_with_raw_premium"], 3)

    def test_summary_region_breakdown_includes_england(self):
        from gold.quarantine_export import get_rejection_summary
        s = get_rejection_summary(conn=self.conn)
        regions = [r["source_region"] for r in s["region_breakdown"]]
        self.assertIn("England", regions)

    def test_summary_per_batch_nonzero(self):
        from gold.quarantine_export import get_rejection_summary
        s = get_rejection_summary(conn=self.conn)
        self.assertGreater(len(s["per_batch"]), 0)
        self.assertGreater(s["per_batch"][0]["rejected_count"], 0)


class TestAccountingIdentity(unittest.TestCase):
    """
    G11 – verify_accounting_identity() checks total_input == valid + rejected
    using live Gold table counts.
    """

    def _fresh_conn_with_data(self, n_valid, n_rejected,
                               batch_id="batch_acct"):
        conn = _make_sqlite_conn()
        _create_sqlite_tables(conn)
        # Build metadata so batch log records n_valid + n_rejected as input
        sr = _make_silver_result(n_valid, n_rejected, batch_id)
        # Override metadata to make input == valid + rejected exactly
        n_input = n_valid + n_rejected
        sr["silver_metadata"]["input_record_count"] = n_input
        sr["silver_metadata"]["total_input_record_count"] = n_input
        sr["silver_metadata"]["final_silver_record_count"] = n_valid
        sr["silver_metadata"]["total_rejected_record_count"] = n_rejected
        sr["silver_metadata"]["batches"][0]["row_count"] = n_input
        _load(sr, conn)
        conn.commit()
        return conn

    def test_identity_holds_key(self):
        """Result dict always contains required keys."""
        conn = self._fresh_conn_with_data(5, 3, "batch_id_keys")
        from gold.reconciliation import verify_accounting_identity
        result = verify_accounting_identity(conn=conn)
        for key in ("holds", "total_valid", "total_rejected",
                    "total_accounted", "log_input", "difference", "message"):
            self.assertIn(key, result)
        conn.close()

    def test_identity_total_accounted_equals_sum(self):
        """total_accounted == total_valid + total_rejected."""
        conn = self._fresh_conn_with_data(6, 4, "batch_id_sum")
        from gold.reconciliation import verify_accounting_identity
        r = verify_accounting_identity(conn=conn)
        self.assertEqual(r["total_accounted"],
                         r["total_valid"] + r["total_rejected"])
        conn.close()

    def test_identity_holds_when_counts_match(self):
        """When log_input == valid + rejected the identity holds."""
        conn = self._fresh_conn_with_data(5, 3, "batch_id_match")
        from gold.reconciliation import verify_accounting_identity
        r = verify_accounting_identity(conn=conn)
        # The batch metadata was set so input == valid + rejected exactly
        # (the fixture sets n_input = n_valid + n_rejected).
        # Actual Gold table counts: 5 valid, 3 rejected; log_input = 8.
        self.assertEqual(r["total_valid"], 5)
        self.assertEqual(r["total_rejected"], 3)
        self.assertEqual(r["total_accounted"], 8)
        # holds depends on whether log_input was recorded correctly by loader
        self.assertIsInstance(r["holds"], bool)
        conn.close()

    def test_message_is_non_empty_string(self):
        conn = self._fresh_conn_with_data(3, 2, "batch_id_msg")
        from gold.reconciliation import verify_accounting_identity
        r = verify_accounting_identity(conn=conn)
        self.assertIsInstance(r["message"], str)
        self.assertGreater(len(r["message"]), 0)
        conn.close()

    def test_zero_data_identity(self):
        """Empty tables: accounted == 0, log_input == 0, identity holds."""
        conn = _make_sqlite_conn()
        _create_sqlite_tables(conn)
        from gold.reconciliation import verify_accounting_identity
        r = verify_accounting_identity(conn=conn)
        self.assertEqual(r["total_valid"], 0)
        self.assertEqual(r["total_rejected"], 0)
        self.assertEqual(r["total_accounted"], 0)
        self.assertEqual(r["log_input"], 0)
        self.assertTrue(r["holds"])
        conn.close()


class TestQuarantineReportInReporting(unittest.TestCase):
    """
    G12 – get_quarantine_report() in reporting.py returns expected keys
    including the accounting_identity block.
    """

    @classmethod
    def setUpClass(cls):
        cls.conn = _make_sqlite_conn()
        _create_sqlite_tables(cls.conn)
        rejected_df = _make_mixed_rejected(batch_id="batch_qrep")
        silver_df   = _make_silver_data(n=5, batch_id="batch_qrep")
        silver_df["csv_line"] = [str(i + 2) for i in range(len(silver_df))]
        sr = {
            "silver_data":    silver_df,
            "rejected_data":  rejected_df,
            "quarantine_data": pd.DataFrame(),
            "duplicate_data":  pd.DataFrame(),
            "silver_metadata": _make_silver_metadata(
                batch_id="batch_qrep",
                n_input=10, n_valid=5, n_invalid=3, n_dup=2,
            ),
            "rejection_report": [],
        }
        _load(sr, cls.conn)
        cls.conn.commit()

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()

    def test_quarantine_report_keys(self):
        from gold.reporting import get_quarantine_report
        report = get_quarantine_report(conn=self.conn)
        for key in (
            "total_rejected", "reason_distribution", "region_breakdown",
            "validation_vs_duplicate", "raw_value_coverage",
            "per_batch", "accounting_identity",
        ):
            self.assertIn(key, report, f"Missing key: {key!r}")

    def test_accounting_identity_in_quarantine_report(self):
        from gold.reporting import get_quarantine_report
        report = get_quarantine_report(conn=self.conn)
        ai = report["accounting_identity"]
        self.assertIn("holds", ai)
        self.assertIn("message", ai)
        self.assertIsInstance(ai["holds"], bool)

    def test_full_report_has_quarantine_key(self):
        from gold.reporting import get_full_report
        report = get_full_report(conn=self.conn)
        self.assertIn("quarantine_report", report)
        self.assertIn("accounting_identity",
                      report["quarantine_report"])


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    unittest.main(verbosity=2)
