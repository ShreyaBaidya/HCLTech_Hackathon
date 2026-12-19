"""
s3_adapter.py
-------------
S3-compatible upload adapter for the PolicyFlow Bronze ingestion layer.

Supports both native AWS S3 and any S3-compatible endpoint (Backblaze B2,
MinIO, Wasabi, etc.) through a single optional environment variable.

Responsibilities
----------------
* Read AWS_S3_BUCKET, AWS_REGION, and optionally S3_ENDPOINT_URL from the
  environment.  Credentials are never hardcoded.
* Use boto3's default credential provider chain (environment variables,
  ~/.aws/credentials, IAM role, etc.).
* Upload a batch directory (CSV + metadata.json) to the configured storage
  under the key prefix  bronze/<source_region>/<batch_id>/
* Return a result dict that bronze.py merges into its metadata.
* When required env vars are absent, or when any error occurs, log a clear
  message and return a result indicating local-only storage -- the pipeline
  continues without interruption.

Environment variables
---------------------
AWS_S3_BUCKET       Name of the target bucket (required for upload).
AWS_REGION          AWS/B2 region string, e.g. "eu-west-2" or "us-west-004"
                    (required for upload).
S3_ENDPOINT_URL     Custom S3-compatible endpoint URL.  Optional.
                    Leave unset for native AWS S3.
                    Set to the Backblaze B2 S3-compatible endpoint for B2:
                      https://s3.<region>.backblazeb2.com
                    Example: https://s3.us-west-004.backblazeb2.com

Credentials
-----------
AWS S3
  AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_SESSION_TOKEN
  (or ~/.aws/credentials, or an IAM role)

Backblaze B2
  Set AWS_ACCESS_KEY_ID to your B2 keyID.
  Set AWS_SECRET_ACCESS_KEY to your B2 applicationKey.
  boto3 picks these up through its standard credential provider chain --
  no B2-specific SDK is required.

S3 key layout
-------------
bronze/<source_region>/<batch_id>/England_Policies.csv
bronze/<source_region>/<batch_id>/metadata.json
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def upload_batch(
    batch_dir: Path,
    source_region: str,
    batch_id: str,
) -> dict:
    """
    Upload all files in ``batch_dir`` to S3 under
    ``bronze/<source_region>/<batch_id>/``.

    Parameters
    ----------
    batch_dir : Path
        Local directory created by bronze.py containing the archived CSV and
        metadata.json.  Every regular file inside it is uploaded.
    source_region : str
        Region label (e.g. "England").  Used as a path component in S3.
    batch_id : str
        Unique batch identifier from bronze.py (e.g. "batch_abc123").

    Returns
    -------
    dict with keys:
        s3_enabled     bool   True if upload was attempted.
        s3_success     bool   True if every file was uploaded without error.
        s3_bucket      str    Bucket name, or "" when disabled.
        s3_prefix      str    S3 key prefix used, or "" when disabled.
        s3_files       list   S3 keys of successfully uploaded files.
        s3_error       str    Error message on failure, or "".
    """
    result: dict = {
        "s3_enabled":       False,
        "s3_success":       False,
        "s3_bucket":        "",
        "s3_prefix":        "",
        "s3_files":         [],
        "s3_error":         "",
        "s3_endpoint_url":  "",   # "" means native AWS; non-empty means custom endpoint
    }

    # ------------------------------------------------------------------
    # 1. Read configuration from environment -- no crash if absent
    # ------------------------------------------------------------------
    bucket       = os.environ.get("AWS_S3_BUCKET",    "").strip()
    region       = os.environ.get("AWS_REGION",        "").strip()
    endpoint_url = os.environ.get("S3_ENDPOINT_URL",  "").strip() or None

    if not bucket:
        _log("AWS_S3_BUCKET not set -- skipping S3 upload, using local storage only.")
        return result

    if not region:
        _log("AWS_REGION not set -- skipping S3 upload, using local storage only.")
        return result

    result["s3_enabled"]      = True
    result["s3_bucket"]       = bucket
    result["s3_endpoint_url"] = endpoint_url or ""

    # ------------------------------------------------------------------
    # 2. Build the S3 key prefix
    # ------------------------------------------------------------------
    # Normalise region label: lowercase, spaces to underscores, strip
    # characters that are invalid in S3 key path components.
    safe_region = _safe_path_component(source_region)
    prefix      = f"bronze/{safe_region}/{batch_id}/"
    result["s3_prefix"] = prefix

    # ------------------------------------------------------------------
    # 3. Attempt upload -- every error is caught and reported cleanly
    # ------------------------------------------------------------------
    try:
        import boto3
        from botocore.exceptions import (
            ClientError,
            EndpointResolutionError,
            NoCredentialsError,
            PartialCredentialsError,
        )
    except ImportError:
        msg = (
            "boto3 is not installed. "
            "Run: pip install boto3   (see requirements.txt). "
            "Falling back to local storage."
        )
        _log(f"WARNING: {msg}")
        result["s3_error"] = msg
        return result

    try:
        # endpoint_url=None is a no-op for native AWS; set it to a custom URL
        # for Backblaze B2 or any other S3-compatible service.
        client = boto3.client("s3", region_name=region, endpoint_url=endpoint_url)
    except Exception as exc:  # noqa: BLE001
        msg = f"Failed to create boto3 S3 client: {exc}"
        _log(f"ERROR: {msg}")
        result["s3_error"] = msg
        return result

    files_to_upload = sorted(batch_dir.glob("*"))
    uploaded: list[str] = []

    for local_file in files_to_upload:
        if not local_file.is_file():
            continue
        s3_key = prefix + local_file.name
        try:
            client.upload_file(
                Filename=str(local_file),
                Bucket=bucket,
                Key=s3_key,
            )
            uploaded.append(s3_key)
            endpoint_label = endpoint_url or "https://s3.amazonaws.com"
            _log(f"Uploaded {endpoint_label}/{bucket}/{s3_key}")
        except (NoCredentialsError, PartialCredentialsError) as exc:
            msg = (
                f"AWS credentials not found or incomplete: {exc}. "
                "Configure via environment variables, ~/.aws/credentials, "
                "or an IAM role.  Falling back to local storage."
            )
            _log(f"ERROR: {msg}")
            result["s3_error"] = msg
            result["s3_files"] = uploaded  # record any that succeeded before failure
            return result
        except (ClientError, EndpointResolutionError) as exc:
            msg = f"S3 upload failed for '{local_file.name}': {exc}"
            _log(f"ERROR: {msg}")
            result["s3_error"] = msg
            result["s3_files"] = uploaded
            return result
        except Exception as exc:  # noqa: BLE001
            msg = f"Unexpected error uploading '{local_file.name}': {exc}"
            _log(f"ERROR: {msg}")
            result["s3_error"] = msg
            result["s3_files"] = uploaded
            return result

    result["s3_files"]   = uploaded
    result["s3_success"] = True
    endpoint_label = endpoint_url or "https://s3.amazonaws.com"
    _log(
        f"S3 upload complete: {len(uploaded)} file(s) -> "
        f"{endpoint_label}/{bucket}/{prefix}"
    )
    return result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _safe_path_component(value: str) -> str:
    """
    Return a string safe for use as an S3 key path component.
    Keeps alphanumerics, hyphens, and underscores; replaces everything
    else with an underscore; strips leading/trailing underscores.
    """
    import re
    cleaned = re.sub(r"[^A-Za-z0-9\-_]", "_", value.strip())
    return cleaned.strip("_") or "unknown"


def _log(msg: str) -> None:
    from datetime import datetime, timezone
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[s3_adapter {ts}] {msg}")
