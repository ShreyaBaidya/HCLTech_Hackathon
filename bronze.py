"""
bronze.py
─────────
Bronze ingestion layer for PolicyFlow.

Responsibilities
────────────────
* Read a regional CSV file without assuming column order.
* Preserve original CSV bytes in data/bronze/<batch_id>/.
* Generate a unique batch ID, SHA-256 file hash, and UTC ingestion timestamp.
* Profile column names, row/column counts, and missing-value counts.
* Preserve original values using Pandas string (object) dtypes.
* Write profiling and ingestion metadata as metadata.json beside the archived copy.
* Return a raw DataFrame and a metadata dictionary.

Nothing here deletes duplicates or performs business validation – that belongs
to the Silver layer.
"""

import hashlib
import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# s3_adapter is imported lazily inside ingest_csv so that the module can be
# imported and tested without boto3 being installed.


# ── Project root is the directory that contains this file ────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
BRONZE_DIR   = PROJECT_ROOT / "data" / "bronze"


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def ingest_csv(file_path: str | os.PathLike, region: str) -> tuple[pd.DataFrame, dict]:
    """
    Ingest a single regional CSV file into the Bronze layer.

    Parameters
    ----------
    file_path : path-like
        Absolute or relative path to the source CSV.
    region : str
        Human-readable region label, e.g. "England".

    Returns
    -------
    df : pd.DataFrame
        Raw DataFrame with all values stored as strings (dtype=object).
        Two extra columns are added: ``csv_line`` (1-based data-row number)
        and ``batch_id``.
    metadata : dict
        Ingestion metadata including batch_id, file hash, timestamps,
        row/column profile, and missing-value counts.

    Raises
    ------
    FileNotFoundError
        When the source CSV does not exist.
    ValueError
        When the file is empty or has no parsable columns.
    RuntimeError
        For unexpected I/O or parsing failures.
    """
    file_path = Path(file_path).resolve()
    _assert_file_readable(file_path)

    batch_id        = _new_batch_id()
    ingested_at_utc = datetime.now(timezone.utc).isoformat()
    file_hash       = _sha256(file_path)

    # Derive the canonical source_file name: strip " - Copy" suffixes so the
    # output matches the official expected-results benchmark, while keeping the
    # original uploaded filename in metadata for traceability.
    canonical_source_file = _canonical_filename(file_path.name)

    # ── Read CSV, keeping every value as a string ─────────────────────────
    try:
        df = pd.read_csv(
            file_path,
            dtype=str,          # preserves leading zeros, spaces, odd dates
            keep_default_na=False,  # don't silently convert "N/A" to NaN yet
        )
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV file is empty or has no columns: {file_path}") from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to parse CSV '{file_path}': {exc}") from exc

    if df.empty and len(df.columns) == 0:
        raise ValueError(f"No columns found in '{file_path}'.")

    original_columns = list(df.columns)
    n_rows, n_cols   = df.shape

    # csv_line reflects the actual line number in the source file.
    # Line 1 is always the header row, so data rows start at line 2.
    df.insert(0, "csv_line", [str(i) for i in range(2, n_rows + 2)])
    df["batch_id"] = batch_id

    # ── Archive original bytes ─────────────────────────────────────────────
    archive_dir = BRONZE_DIR / batch_id
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_dest = archive_dir / file_path.name
    shutil.copy2(file_path, archive_dest)

    # ── Build missing-value profile ────────────────────────────────────────
    # Treat empty strings and literal "N/A" / "nan" / "null" as missing for
    # profiling purposes only – the raw data is not changed.
    _MISSING_TOKENS = {"", "n/a", "na", "nan", "null", "none", "nil"}
    missing_counts: dict[str, int] = {}
    for col in original_columns:
        missing_counts[col] = int(
            df[col].apply(lambda v: v.strip().lower() in _MISSING_TOKENS).sum()
        )

    metadata = {
        "batch_id":               batch_id,
        "source_file":            canonical_source_file,
        "uploaded_filename":      file_path.name,
        "source_region":          region,
        "source_path":            str(file_path),
        "archive_path":           str(archive_dest),
        "ingested_at_utc":        ingested_at_utc,
        "file_hash_sha256":       file_hash,
        "row_count":              n_rows,
        "column_count":           n_cols,
        "original_columns":       original_columns,
        "missing_value_counts":   missing_counts,
    }

    # ── Persist metadata.json beside the archived CSV ─────────────────────
    metadata_path = archive_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    # ── Attempt S3 upload (non-fatal if unavailable or unconfigured) ───────
    try:
        from s3_adapter import upload_batch  # lazy import keeps boto3 optional
        s3_result = upload_batch(
            batch_dir=archive_dir,
            source_region=region,
            batch_id=batch_id,
        )
    except Exception as exc:  # noqa: BLE001
        _log(f"s3_adapter import or call failed unexpectedly: {exc}. Continuing with local storage.")
        s3_result = {
            "s3_enabled": False,
            "s3_success": False,
            "s3_bucket":  "",
            "s3_prefix":  "",
            "s3_files":   [],
            "s3_error":   str(exc),
        }

    # Merge S3 results into metadata and re-write so the JSON on disk is complete
    metadata.update(s3_result)
    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    _log(
        f"Ingested '{file_path.name}' (canonical: '{canonical_source_file}') "
        f"| region={region} | rows={n_rows} | cols={n_cols} | batch_id={batch_id} "
        f"| s3={'OK' if s3_result.get('s3_success') else 'local-only'}"
    )
    return df, metadata


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _canonical_filename(uploaded_name: str) -> str:
    """
    Map an uploaded filename to its official benchmark name.

    The regional CSVs were uploaded with " - Copy" suffixes but the
    Expected_Results benchmark and downstream teammates reference clean names:
      "Scotland_Policies - Copy.csv"  ->  "Scotland_Policies.csv"
      "Wales_Policies - Copy.csv"     ->  "Wales_Policies.csv"
    Any other filename is returned unchanged.
    """
    # Remove " - Copy" (case-insensitive, with optional surrounding spaces)
    import re as _re
    stem, _, ext = uploaded_name.rpartition(".")
    stem_clean   = _re.sub(r"\s*-\s*copy\s*", "", stem, flags=_re.IGNORECASE).strip()
    return f"{stem_clean}.{ext}" if ext else stem_clean


def _new_batch_id() -> str:
    """Return a short, unique batch identifier."""
    return f"batch_{uuid.uuid4().hex[:12]}"


def _sha256(path: Path) -> str:
    """Return hex-encoded SHA-256 digest of a file."""
    h = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65_536), b""):
                h.update(chunk)
    except OSError as exc:
        raise RuntimeError(f"Cannot read '{path}' for hashing: {exc}") from exc
    return h.hexdigest()


def _assert_file_readable(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Path is not a regular file: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Input file is empty: {path}")


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[bronze {ts}] {msg}")


# ─────────────────────────────────────────────────────────────────────────────
# Quick smoke-test when run directly
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = PROJECT_ROOT / "data" / "input" / "England_Policies.csv"
    df, meta = ingest_csv(sample, "England")
    print(f"\nDataFrame shape : {df.shape}")
    print(f"Columns         : {list(df.columns)}")
    print(f"Batch ID        : {meta['batch_id']}")
    print(f"File hash       : {meta['file_hash_sha256'][:16]}...")
    print(f"Missing values  : {meta['missing_value_counts']}")
