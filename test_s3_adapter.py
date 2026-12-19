"""
test_s3_adapter.py
------------------
Tests for s3_adapter.py and the S3 integration path in bronze.py.

Design principles
-----------------
* No real AWS credentials required -- all S3 calls are intercepted with
  unittest.mock so the suite passes in any environment.
* The existing test_pipeline.py and test_anomaly_detection.py are NOT imported
  or modified.
* boto3 is imported only inside the functions that need it, so a missing
  install would only fail those tests (not the whole module).

Test inventory
--------------
S01  upload_batch skips silently when AWS_S3_BUCKET is unset
S02  upload_batch skips silently when AWS_REGION is unset
S03  upload_batch returns s3_enabled=False when both vars are unset
S04  upload_batch calls client.upload_file for each file in batch_dir
S05  upload_batch builds the correct S3 key prefix
S06  upload_batch returns s3_success=True after all files upload
S07  upload_batch handles NoCredentialsError gracefully (no crash)
S08  upload_batch handles ClientError gracefully (no crash)
S09  upload_batch handles boto3 ImportError gracefully (no crash)
S10  _safe_path_component normalises region strings correctly
S11  ingest_csv (via bronze.py) includes S3 keys in returned metadata
S12  ingest_csv continues and returns valid DataFrame when S3 is disabled
S13  ingest_csv continues and returns valid DataFrame when S3 raises
S14  metadata.json on disk contains the s3_* keys after ingest_csv
S15  Existing test_pipeline assertions still pass with S3 disabled
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch, call

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from s3_adapter import upload_batch, _safe_path_component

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
# Helpers -- build a temporary batch directory with realistic files
# ---------------------------------------------------------------------------

def _make_batch_dir(tmp: Path) -> Path:
    """Create a minimal batch directory matching what bronze.py produces."""
    batch_dir = tmp / "batch_testabcdef"
    batch_dir.mkdir(parents=True)
    (batch_dir / "England_Policies.csv").write_text("PolicyID,Premium\nP1001,1500\n")
    (batch_dir / "metadata.json").write_text(json.dumps({
        "batch_id":     "batch_testabcdef",
        "source_file":  "England_Policies.csv",
        "source_region": "England",
        "row_count":    1,
    }))
    return batch_dir


def _clear_aws_env() -> dict:
    """Remove AWS env vars; return a dict of originals for restoration."""
    saved = {}
    for key in ("AWS_S3_BUCKET", "AWS_REGION",
                "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                "AWS_SESSION_TOKEN", "S3_ENDPOINT_URL"):
        saved[key] = os.environ.pop(key, None)
    return saved


def _restore_aws_env(saved: dict) -> None:
    for key, val in saved.items():
        if val is not None:
            os.environ[key] = val
        else:
            os.environ.pop(key, None)


# ---------------------------------------------------------------------------
# S01  upload_batch skips when AWS_S3_BUCKET is unset
# ---------------------------------------------------------------------------

def test_s01_no_bucket_env_var() -> None:
    _sep("S01  upload_batch skips when AWS_S3_BUCKET is unset")
    saved = _clear_aws_env()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            batch_dir = _make_batch_dir(Path(tmp))
            result = upload_batch(batch_dir, "England", "batch_testabcdef")

        _assert(result["s3_enabled"] is False, "S01", "s3_enabled is False")
        _assert(result["s3_success"] is False, "S01", "s3_success is False")
        _assert(result["s3_bucket"] == "",     "S01", "s3_bucket is empty string")
        _assert(result["s3_error"]  == "",     "S01", "s3_error is empty string")
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S02  upload_batch skips when AWS_REGION is unset
# ---------------------------------------------------------------------------

def test_s02_no_region_env_var() -> None:
    _sep("S02  upload_batch skips when AWS_REGION is unset")
    saved = _clear_aws_env()
    try:
        os.environ["AWS_S3_BUCKET"] = "my-test-bucket"
        # AWS_REGION deliberately not set
        with tempfile.TemporaryDirectory() as tmp:
            batch_dir = _make_batch_dir(Path(tmp))
            result = upload_batch(batch_dir, "England", "batch_testabcdef")

        _assert(result["s3_enabled"] is False, "S02", "s3_enabled is False")
        _assert(result["s3_success"] is False, "S02", "s3_success is False")
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S03  upload_batch returns s3_enabled=False when both vars are absent
# ---------------------------------------------------------------------------

def test_s03_both_vars_absent() -> None:
    _sep("S03  s3_enabled=False when both env vars absent")
    saved = _clear_aws_env()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            batch_dir = _make_batch_dir(Path(tmp))
            result = upload_batch(batch_dir, "Scotland", "batch_xyz")

        expected_keys = {"s3_enabled", "s3_success", "s3_bucket",
                         "s3_prefix", "s3_files", "s3_error", "s3_endpoint_url"}
        _assert(expected_keys.issubset(result.keys()), "S03",
                f"all expected keys present (got {set(result.keys())})")
        _assert(result["s3_enabled"] is False, "S03", "s3_enabled is False")
        _assert(result["s3_files"]   == [],    "S03", "s3_files is empty list")
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S04  upload_batch calls client.upload_file for each file in batch_dir
# ---------------------------------------------------------------------------

def test_s04_upload_file_called_per_file() -> None:
    _sep("S04  client.upload_file called once per file in batch_dir")
    saved = _clear_aws_env()
    try:
        os.environ["AWS_S3_BUCKET"] = "policyflow-bronze"
        os.environ["AWS_REGION"]    = "eu-west-2"

        with tempfile.TemporaryDirectory() as tmp:
            batch_dir = _make_batch_dir(Path(tmp))
            files_in_dir = sorted(f.name for f in batch_dir.iterdir() if f.is_file())

            mock_client = MagicMock()
            mock_client.upload_file.return_value = None  # success

            with patch("boto3.client", return_value=mock_client):
                result = upload_batch(batch_dir, "England", "batch_testabcdef")

        _assert(
            mock_client.upload_file.call_count == len(files_in_dir),
            "S04",
            f"upload_file called {len(files_in_dir)} time(s) "
            f"(one per file; got {mock_client.upload_file.call_count})",
        )
        _assert(result["s3_success"] is True, "S04", "s3_success is True")
        _assert(len(result["s3_files"]) == len(files_in_dir), "S04",
                f"s3_files contains {len(files_in_dir)} key(s)")
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S05  upload_batch builds the correct S3 key prefix
# ---------------------------------------------------------------------------

def test_s05_correct_s3_prefix() -> None:
    _sep("S05  S3 key prefix follows bronze/<region>/<batch_id>/")
    saved = _clear_aws_env()
    try:
        os.environ["AWS_S3_BUCKET"] = "policyflow-bronze"
        os.environ["AWS_REGION"]    = "eu-west-2"

        with tempfile.TemporaryDirectory() as tmp:
            batch_dir = _make_batch_dir(Path(tmp))
            mock_client = MagicMock()
            mock_client.upload_file.return_value = None

            with patch("boto3.client", return_value=mock_client):
                result = upload_batch(batch_dir, "Scotland", "batch_abc123")

        expected_prefix = "bronze/Scotland/batch_abc123/"
        _assert(result["s3_prefix"] == expected_prefix, "S05",
                f"s3_prefix == '{expected_prefix}' (got '{result['s3_prefix']}')")

        # Verify each key starts with the prefix
        for key in result["s3_files"]:
            _assert(key.startswith(expected_prefix), "S05",
                    f"s3 key '{key}' starts with prefix")
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S06  upload_batch returns s3_success=True after all files upload
# ---------------------------------------------------------------------------

def test_s06_success_true_on_clean_upload() -> None:
    _sep("S06  s3_success=True when all uploads complete without error")
    saved = _clear_aws_env()
    try:
        os.environ["AWS_S3_BUCKET"] = "policyflow-bronze"
        os.environ["AWS_REGION"]    = "eu-west-2"

        with tempfile.TemporaryDirectory() as tmp:
            batch_dir = _make_batch_dir(Path(tmp))
            mock_client = MagicMock()
            mock_client.upload_file.return_value = None

            with patch("boto3.client", return_value=mock_client):
                result = upload_batch(batch_dir, "Wales", "batch_def456")

        _assert(result["s3_success"] is True,  "S06", "s3_success is True")
        _assert(result["s3_enabled"] is True,  "S06", "s3_enabled is True")
        _assert(result["s3_error"]   == "",     "S06", "s3_error is empty")
        _assert(result["s3_bucket"]  == "policyflow-bronze", "S06",
                "s3_bucket matches env var")
        _assert(result["s3_endpoint_url"] == "", "S06",
                "s3_endpoint_url is empty string when S3_ENDPOINT_URL not set (native AWS)")
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S07  upload_batch handles NoCredentialsError gracefully
# ---------------------------------------------------------------------------

def test_s07_no_credentials_error() -> None:
    _sep("S07  NoCredentialsError is caught; s3_success=False, no crash")
    saved = _clear_aws_env()
    try:
        os.environ["AWS_S3_BUCKET"] = "policyflow-bronze"
        os.environ["AWS_REGION"]    = "eu-west-2"

        from botocore.exceptions import NoCredentialsError

        mock_client = MagicMock()
        mock_client.upload_file.side_effect = NoCredentialsError()

        with tempfile.TemporaryDirectory() as tmp:
            batch_dir = _make_batch_dir(Path(tmp))
            with patch("boto3.client", return_value=mock_client):
                result = upload_batch(batch_dir, "England", "batch_nocreds")

        _assert(result["s3_success"] is False, "S07", "s3_success is False")
        _assert(result["s3_enabled"] is True,  "S07", "s3_enabled is True (was attempted)")
        _assert(result["s3_error"] != "",       "S07", "s3_error contains a message")
        _assert("credential" in result["s3_error"].lower(), "S07",
                f"s3_error mentions credentials (got: {result['s3_error'][:80]})")
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S08  upload_batch handles ClientError gracefully
# ---------------------------------------------------------------------------

def test_s08_client_error() -> None:
    _sep("S08  ClientError (e.g. bucket not found) is caught; no crash")
    saved = _clear_aws_env()
    try:
        os.environ["AWS_S3_BUCKET"] = "nonexistent-bucket-xyz"
        os.environ["AWS_REGION"]    = "eu-west-2"

        from botocore.exceptions import ClientError

        mock_client = MagicMock()
        mock_client.upload_file.side_effect = ClientError(
            error_response={"Error": {"Code": "NoSuchBucket", "Message": "The bucket does not exist"}},
            operation_name="PutObject",
        )

        with tempfile.TemporaryDirectory() as tmp:
            batch_dir = _make_batch_dir(Path(tmp))
            with patch("boto3.client", return_value=mock_client):
                result = upload_batch(batch_dir, "England", "batch_clienterr")

        _assert(result["s3_success"] is False, "S08", "s3_success is False")
        _assert(result["s3_error"] != "",       "S08", "s3_error contains a message")
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S09  upload_batch handles missing boto3 gracefully
# ---------------------------------------------------------------------------

def test_s09_boto3_not_installed() -> None:
    _sep("S09  Missing boto3 is caught; returns local-only result")
    saved = _clear_aws_env()
    try:
        os.environ["AWS_S3_BUCKET"] = "policyflow-bronze"
        os.environ["AWS_REGION"]    = "eu-west-2"

        # Simulate boto3 not being installed by blocking its import
        with patch.dict("sys.modules", {"boto3": None}):
            with tempfile.TemporaryDirectory() as tmp:
                batch_dir = _make_batch_dir(Path(tmp))
                result = upload_batch(batch_dir, "England", "batch_noboto3")

        _assert(result["s3_success"] is False, "S09", "s3_success is False")
        _assert(result["s3_enabled"] is True,  "S09",
                "s3_enabled is True (env vars present, boto3 just missing)")
        _assert("boto3" in result["s3_error"].lower(), "S09",
                f"s3_error mentions boto3 (got: {result['s3_error'][:80]})")
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S10  _safe_path_component normalises region strings
# ---------------------------------------------------------------------------

def test_s10_safe_path_component() -> None:
    _sep("S10  _safe_path_component normalises region strings")

    cases = [
        ("England",         "England"),
        ("Scotland",        "Scotland"),
        ("Wales",           "Wales"),
        ("North West",      "North_West"),
        ("uk/south-east",   "uk_south-east"),
        ("Région Île",      "R_gion__le"),    # non-ASCII replaced
        ("",                "unknown"),        # empty -> fallback
        ("   ",             "unknown"),        # whitespace-only -> fallback
    ]
    for inp, expected in cases:
        result = _safe_path_component(inp)
        _assert(result == expected, "S10",
                f"_safe_path_component({inp!r}) == {expected!r} (got {result!r})")


# ---------------------------------------------------------------------------
# S11  ingest_csv metadata contains s3_* keys
# ---------------------------------------------------------------------------

def test_s11_ingest_csv_metadata_has_s3_keys() -> None:
    _sep("S11  ingest_csv metadata dict contains s3_* keys (S3 disabled)")
    saved = _clear_aws_env()
    try:
        # No env vars => S3 disabled; metadata must still contain s3_* keys
        from bronze import ingest_csv

        csv_path = PROJECT_ROOT / "data" / "input" / "England_Policies.csv"
        if not csv_path.exists():
            print("  SKIP  S11: data/input/England_Policies.csv not present")
            return

        _, metadata = ingest_csv(csv_path, "England")

        for key in ("s3_enabled", "s3_success", "s3_bucket",
                    "s3_prefix", "s3_files", "s3_error", "s3_endpoint_url"):
            _assert(key in metadata, "S11", f"metadata contains '{key}'")

        _assert(metadata["s3_enabled"] is False, "S11",
                "s3_enabled is False (no env vars)")
        _assert(metadata["s3_success"] is False, "S11",
                "s3_success is False")
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S12  ingest_csv returns valid DataFrame when S3 is disabled
# ---------------------------------------------------------------------------

def test_s12_ingest_csv_works_without_s3() -> None:
    _sep("S12  ingest_csv returns valid DataFrame when S3 disabled")
    saved = _clear_aws_env()
    try:
        from bronze import ingest_csv

        csv_path = PROJECT_ROOT / "data" / "input" / "England_Policies.csv"
        if not csv_path.exists():
            print("  SKIP  S12: data/input/England_Policies.csv not present")
            return

        df, metadata = ingest_csv(csv_path, "England")

        _assert(len(df) == 1000,              "S12", "DataFrame has 1000 rows")
        _assert("policy_id" not in df.columns, "S12",
                "Bronze-layer df has original column names (not yet mapped)")
        _assert(df["csv_line"].iloc[0] == "2", "S12", "csv_line starts at 2")
        _assert(metadata["row_count"] == 1000, "S12", "metadata row_count == 1000")
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S13  ingest_csv continues if s3_adapter raises unexpectedly
# ---------------------------------------------------------------------------

def test_s13_ingest_csv_survives_s3_adapter_exception() -> None:
    _sep("S13  ingest_csv continues when s3_adapter raises unexpectedly")
    saved = _clear_aws_env()
    try:
        os.environ["AWS_S3_BUCKET"] = "policyflow-bronze"
        os.environ["AWS_REGION"]    = "eu-west-2"

        csv_path = PROJECT_ROOT / "data" / "input" / "England_Policies.csv"
        if not csv_path.exists():
            print("  SKIP  S13: data/input/England_Policies.csv not present")
            return

        # Simulate s3_adapter.upload_batch raising an unexpected RuntimeError
        with patch("s3_adapter.upload_batch", side_effect=RuntimeError("boom")):
            from bronze import ingest_csv
            df, metadata = ingest_csv(csv_path, "England")

        _assert(len(df) == 1000,              "S13", "DataFrame intact after S3 error")
        _assert(metadata["row_count"] == 1000, "S13", "metadata intact after S3 error")
        _assert("s3_enabled" in metadata,      "S13", "s3_* keys still in metadata")
        _assert(metadata["s3_success"] is False, "S13",
                "s3_success is False after exception")
        _assert("boom" in metadata.get("s3_error", ""), "S13",
                "s3_error contains the exception message")
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S14  metadata.json on disk contains the s3_* keys
# ---------------------------------------------------------------------------

def test_s14_metadata_json_on_disk_has_s3_keys() -> None:
    _sep("S14  metadata.json written to disk contains s3_* keys")
    saved = _clear_aws_env()
    try:
        csv_path = PROJECT_ROOT / "data" / "input" / "Scotland_Policies.csv"
        if not csv_path.exists():
            print("  SKIP  S14: data/input/Scotland_Policies.csv not present")
            return

        from bronze import ingest_csv, BRONZE_DIR
        _, metadata = ingest_csv(csv_path, "Scotland")

        batch_id      = metadata["batch_id"]
        metadata_file = BRONZE_DIR / batch_id / "metadata.json"

        _assert(metadata_file.exists(), "S14",
                f"metadata.json exists at {metadata_file}")

        if metadata_file.exists():
            with metadata_file.open(encoding="utf-8") as fh:
                on_disk = json.load(fh)
            for key in ("s3_enabled", "s3_success", "s3_bucket",
                        "s3_prefix", "s3_files", "s3_error", "s3_endpoint_url"):
                _assert(key in on_disk, "S14",
                        f"metadata.json contains '{key}'")
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S15  Existing pipeline assertions pass with S3 disabled
# ---------------------------------------------------------------------------

def test_s15_pipeline_passes_with_s3_disabled() -> None:
    _sep("S15  Core pipeline assertions pass when S3 is disabled")
    saved = _clear_aws_env()
    try:
        csv_path = PROJECT_ROOT / "data" / "input" / "Wales_Policies.csv"
        if not csv_path.exists():
            print("  SKIP  S15: data/input/Wales_Policies.csv not present")
            return

        from bronze import ingest_csv
        from schema_mapping import map_schema

        df, metadata = ingest_csv(csv_path, "Wales")
        mapped_df, report = map_schema(df, metadata)

        canonical_cols = [
            "policy_id", "customer_id", "customer_name", "policy_type",
            "premium_amount", "start_date", "city",
            "source_file", "source_region", "csv_line", "batch_id",
        ]

        _assert(len(mapped_df) == 1000, "S15", "1000 rows mapped")
        _assert(list(mapped_df.columns[:len(canonical_cols)]) == canonical_cols,
                "S15", "canonical column order correct")
        _assert(mapped_df["policy_id"].iloc[0] == "P3001",
                "S15", f"first policy_id == 'P3001' (got '{mapped_df['policy_id'].iloc[0]}')")
        _assert(mapped_df["csv_line"].iloc[0] == "2",
                "S15", "csv_line starts at 2")
        _assert(mapped_df["source_region"].iloc[0] == "Wales",
                "S15", "source_region == 'Wales'")
        _assert(mapped_df["source_file"].iloc[0] == "Wales_Policies.csv",
                "S15", "source_file == 'Wales_Policies.csv'")
        # S3 keys present in metadata but do not break downstream
        _assert("s3_enabled" in metadata, "S15",
                "s3_enabled key in metadata does not break map_schema")
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# S16  S3_ENDPOINT_URL is recorded in result when set
# ---------------------------------------------------------------------------

def test_s16_endpoint_url_recorded_in_result() -> None:
    _sep("S16  S3_ENDPOINT_URL is recorded in result dict")
    saved = _clear_aws_env()
    try:
        b2_endpoint = "https://s3.us-west-004.backblazeb2.com"
        os.environ["AWS_S3_BUCKET"]   = "policyflow-b2-bucket"
        os.environ["AWS_REGION"]      = "us-west-004"
        os.environ["S3_ENDPOINT_URL"] = b2_endpoint

        with tempfile.TemporaryDirectory() as tmp:
            batch_dir   = _make_batch_dir(Path(tmp))
            mock_client = MagicMock()
            mock_client.upload_file.return_value = None
            with patch("boto3.client", return_value=mock_client):
                result = upload_batch(batch_dir, "England", "batch_b2test")

        _assert(result["s3_endpoint_url"] == b2_endpoint, "S16",
                f"s3_endpoint_url == '{b2_endpoint}' (got '{result['s3_endpoint_url']}')")
        _assert(result["s3_success"] is True, "S16", "s3_success is True")
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S17  boto3.client receives endpoint_url when S3_ENDPOINT_URL is set
# ---------------------------------------------------------------------------

def test_s17_endpoint_url_passed_to_boto3_client() -> None:
    _sep("S17  boto3.client is called with the custom endpoint_url")
    saved = _clear_aws_env()
    try:
        b2_endpoint = "https://s3.eu-central-003.backblazeb2.com"
        os.environ["AWS_S3_BUCKET"]   = "policyflow-b2-bucket"
        os.environ["AWS_REGION"]      = "eu-central-003"
        os.environ["S3_ENDPOINT_URL"] = b2_endpoint

        with tempfile.TemporaryDirectory() as tmp:
            batch_dir   = _make_batch_dir(Path(tmp))
            mock_client = MagicMock()
            mock_client.upload_file.return_value = None

            with patch("boto3.client", return_value=mock_client) as mock_boto3_client:
                upload_batch(batch_dir, "Scotland", "batch_b2ep")

        kw_endpoint = mock_boto3_client.call_args.kwargs.get("endpoint_url", "__NOT_PRESENT__")
        _assert(
            kw_endpoint == b2_endpoint,
            "S17",
            f"boto3.client called with endpoint_url='{b2_endpoint}' "
            f"(got endpoint_url='{kw_endpoint}')",
        )
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S18  boto3.client receives endpoint_url=None when S3_ENDPOINT_URL is unset
# ---------------------------------------------------------------------------

def test_s18_no_endpoint_url_passes_none_to_boto3() -> None:
    _sep("S18  boto3.client receives endpoint_url=None when var unset (native AWS)")
    saved = _clear_aws_env()
    try:
        os.environ["AWS_S3_BUCKET"] = "policyflow-aws-bucket"
        os.environ["AWS_REGION"]    = "eu-west-2"
        # S3_ENDPOINT_URL deliberately not set

        with tempfile.TemporaryDirectory() as tmp:
            batch_dir   = _make_batch_dir(Path(tmp))
            mock_client = MagicMock()
            mock_client.upload_file.return_value = None

            with patch("boto3.client", return_value=mock_client) as mock_boto3_client:
                upload_batch(batch_dir, "Wales", "batch_awsonly")

        kw_endpoint = mock_boto3_client.call_args.kwargs.get("endpoint_url", "__NOT_PRESENT__")
        _assert(
            kw_endpoint is None,
            "S18",
            f"boto3.client called with endpoint_url=None when var unset "
            f"(got {kw_endpoint!r})",
        )
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S19  Empty / whitespace S3_ENDPOINT_URL treated as unset (native AWS)
# ---------------------------------------------------------------------------

def test_s19_empty_endpoint_url_treated_as_unset() -> None:
    _sep("S19  Empty S3_ENDPOINT_URL is treated as unset (native AWS)")
    saved = _clear_aws_env()
    try:
        os.environ["AWS_S3_BUCKET"]   = "policyflow-aws-bucket"
        os.environ["AWS_REGION"]      = "eu-west-2"
        os.environ["S3_ENDPOINT_URL"] = "   "   # whitespace only

        with tempfile.TemporaryDirectory() as tmp:
            batch_dir   = _make_batch_dir(Path(tmp))
            mock_client = MagicMock()
            mock_client.upload_file.return_value = None

            with patch("boto3.client", return_value=mock_client) as mock_boto3_client:
                result = upload_batch(batch_dir, "England", "batch_emptyep")

        kw_endpoint = mock_boto3_client.call_args.kwargs.get("endpoint_url", "__NOT_PRESENT__")
        _assert(
            kw_endpoint is None,
            "S19",
            f"whitespace-only endpoint treated as None (got {kw_endpoint!r})",
        )
        _assert(
            result["s3_endpoint_url"] == "",
            "S19",
            f"s3_endpoint_url in result is empty string (got '{result['s3_endpoint_url']}')",
        )
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S20  B2 key prefix is identical to AWS key prefix (same layout)
# ---------------------------------------------------------------------------

def test_s20_b2_key_prefix_same_as_aws() -> None:
    _sep("S20  B2 and AWS produce identical S3 key prefixes and file keys")
    saved = _clear_aws_env()
    try:
        # AWS run (no endpoint)
        os.environ["AWS_S3_BUCKET"] = "my-bucket"
        os.environ["AWS_REGION"]    = "eu-west-2"

        with tempfile.TemporaryDirectory() as tmp:
            batch_dir   = _make_batch_dir(Path(tmp))
            mock_client = MagicMock()
            mock_client.upload_file.return_value = None
            with patch("boto3.client", return_value=mock_client):
                aws_result = upload_batch(batch_dir, "England", "batch_cmp123")

        # B2 run (same bucket, same batch_id, different region/endpoint)
        os.environ["S3_ENDPOINT_URL"] = "https://s3.us-west-004.backblazeb2.com"
        os.environ["AWS_REGION"]      = "us-west-004"

        with tempfile.TemporaryDirectory() as tmp:
            batch_dir   = _make_batch_dir(Path(tmp))
            mock_client = MagicMock()
            mock_client.upload_file.return_value = None
            with patch("boto3.client", return_value=mock_client):
                b2_result = upload_batch(batch_dir, "England", "batch_cmp123")

        _assert(
            aws_result["s3_prefix"] == b2_result["s3_prefix"],
            "S20",
            f"key prefix identical: '{aws_result['s3_prefix']}'",
        )
        _assert(
            aws_result["s3_files"] == b2_result["s3_files"],
            "S20",
            "uploaded file keys are identical for AWS and B2",
        )
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S21  B2 ClientError is caught and reported cleanly
# ---------------------------------------------------------------------------

def test_s21_b2_client_error_handled() -> None:
    _sep("S21  B2 ClientError (e.g. wrong bucket) is caught; no crash")
    saved = _clear_aws_env()
    try:
        b2_ep = "https://s3.us-west-004.backblazeb2.com"
        os.environ["AWS_S3_BUCKET"]   = "wrong-b2-bucket"
        os.environ["AWS_REGION"]      = "us-west-004"
        os.environ["S3_ENDPOINT_URL"] = b2_ep

        from botocore.exceptions import ClientError
        mock_client = MagicMock()
        mock_client.upload_file.side_effect = ClientError(
            error_response={"Error": {"Code": "NoSuchBucket",
                                      "Message": "The specified bucket does not exist"}},
            operation_name="PutObject",
        )

        with tempfile.TemporaryDirectory() as tmp:
            batch_dir = _make_batch_dir(Path(tmp))
            with patch("boto3.client", return_value=mock_client):
                result = upload_batch(batch_dir, "Scotland", "batch_b2err")

        _assert(result["s3_success"] is False, "S21", "s3_success is False")
        _assert(result["s3_enabled"] is True,  "S21", "s3_enabled is True")
        _assert(result["s3_error"] != "",       "S21", "s3_error contains a message")
        _assert(result["s3_endpoint_url"] == b2_ep, "S21",
                "s3_endpoint_url preserved in error result")
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# S22  ingest_csv metadata.json preserves s3_endpoint_url for B2 upload
# ---------------------------------------------------------------------------

def test_s22_b2_endpoint_url_in_metadata_json() -> None:
    _sep("S22  metadata.json on disk contains s3_endpoint_url for B2 upload")
    saved = _clear_aws_env()
    try:
        b2_endpoint = "https://s3.us-west-004.backblazeb2.com"
        os.environ["AWS_S3_BUCKET"]   = "policyflow-b2-bucket"
        os.environ["AWS_REGION"]      = "us-west-004"
        os.environ["S3_ENDPOINT_URL"] = b2_endpoint

        csv_path = PROJECT_ROOT / "data" / "input" / "England_Policies.csv"
        if not csv_path.exists():
            print("  SKIP  S22: data/input/England_Policies.csv not present")
            return

        from bronze import ingest_csv, BRONZE_DIR

        mock_client = MagicMock()
        mock_client.upload_file.return_value = None

        with patch("boto3.client", return_value=mock_client):
            _, metadata = ingest_csv(csv_path, "England")

        _assert(metadata["s3_endpoint_url"] == b2_endpoint, "S22",
                "in-memory metadata has correct s3_endpoint_url")

        batch_id      = metadata["batch_id"]
        metadata_file = BRONZE_DIR / batch_id / "metadata.json"
        _assert(metadata_file.exists(), "S22", "metadata.json written to disk")

        if metadata_file.exists():
            with metadata_file.open(encoding="utf-8") as fh:
                on_disk = json.load(fh)
            _assert(on_disk.get("s3_endpoint_url") == b2_endpoint, "S22",
                    "on-disk metadata.json has correct s3_endpoint_url")
            _assert(on_disk.get("s3_success") is True, "S22",
                    "s3_success is True in on-disk metadata (mock succeeded)")
    finally:
        _restore_aws_env(saved)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("PolicyFlow - S3 Adapter Tests")
    print("=" * 60)

    test_s01_no_bucket_env_var()
    test_s02_no_region_env_var()
    test_s03_both_vars_absent()
    test_s04_upload_file_called_per_file()
    test_s05_correct_s3_prefix()
    test_s06_success_true_on_clean_upload()
    test_s07_no_credentials_error()
    test_s08_client_error()
    test_s09_boto3_not_installed()
    test_s10_safe_path_component()
    test_s11_ingest_csv_metadata_has_s3_keys()
    test_s12_ingest_csv_works_without_s3()
    test_s13_ingest_csv_survives_s3_adapter_exception()
    test_s14_metadata_json_on_disk_has_s3_keys()
    test_s15_pipeline_passes_with_s3_disabled()
    test_s16_endpoint_url_recorded_in_result()
    test_s17_endpoint_url_passed_to_boto3_client()
    test_s18_no_endpoint_url_passes_none_to_boto3()
    test_s19_empty_endpoint_url_treated_as_unset()
    test_s20_b2_key_prefix_same_as_aws()
    test_s21_b2_client_error_handled()
    test_s22_b2_endpoint_url_in_metadata_json()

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
