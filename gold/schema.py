"""
gold.schema – DDL for the PolicyFlow Gold layer MySQL database.

Three tables:
  gold_valid_policies   Clean, validated, deduplicated policy records
                        (Silver silver_data output).
  gold_rejected_records Invalid and duplicate records with rejection reasons
                        (Silver rejected_data output).
  gold_batch_log        One row per Silver pipeline run, keyed by batch_id,
                        storing processing statistics and audit metadata.

Design principles
-----------------
* Columns are derived strictly from the existing Silver output – nothing
  invented.
* policy_id is NOT used as the idempotency key in gold_valid_policies.
  Silver deliberately retains conflicting records (same policy_id, different
  payload) in silver_data as legitimate policies.  Using policy_id in the
  UNIQUE constraint would silently drop those records on the second load.
  Instead the constraint is on (source_file, csv_line, batch_id) – the
  immutable physical lineage triple that uniquely identifies every row in
  the original source CSV.  Re-loading the same batch replay is therefore
  idempotent, while two genuinely distinct rows that happen to share a
  policy_id are both preserved.
* All text fields use VARCHAR with generous but bounded lengths; premium_amount
  is DECIMAL(12,2) to match the Silver float; start_date is DATE.
* The rejected-records table mirrors the Silver rejected_data columns
  (including raw traceability strings) so the full audit chain is preserved.
* Parameterized queries are used everywhere – no string interpolation.
"""

from __future__ import annotations

import logging
from gold.connection import get_connection

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# DDL statements
# ---------------------------------------------------------------------------

_CREATE_VALID_POLICIES = """
CREATE TABLE IF NOT EXISTS gold_valid_policies (
    id                  BIGINT       NOT NULL AUTO_INCREMENT,
    -- Business columns (derived from Silver silver_data)
    policy_id           VARCHAR(100) NOT NULL,
    customer_id         VARCHAR(100)     NULL,
    customer_name       VARCHAR(255)     NULL,
    policy_type         VARCHAR(100)     NULL,
    premium_amount      DECIMAL(12, 2)   NULL,
    start_date          DATE             NULL,
    city                VARCHAR(100)     NULL,
    -- Lineage columns
    source_file         VARCHAR(255)     NULL,
    source_region       VARCHAR(100)     NULL,
    csv_line            VARCHAR(20)      NULL,
    batch_id            VARCHAR(50)  NOT NULL,
    -- Gold layer metadata
    loaded_at_utc       DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (id),
    -- Idempotency key: the physical lineage triple (source_file, csv_line,
    -- batch_id) uniquely identifies every row in the source CSV.  Using this
    -- instead of (policy_id, batch_id) means conflicting duplicates – same
    -- policy_id, different payload – are both stored, matching Silver's
    -- deliberate retention of such records.  Re-loading the same batch is
    -- still idempotent because source_file + csv_line + batch_id are fixed.
    UNIQUE KEY uq_valid_lineage (source_file, csv_line, batch_id),
    -- Common analytics access patterns
    INDEX idx_policy_id      (policy_id),
    INDEX idx_source_region  (source_region),
    INDEX idx_policy_type    (policy_type),
    INDEX idx_start_date     (start_date),
    INDEX idx_batch_id       (batch_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
"""

_CREATE_REJECTED_RECORDS = """
CREATE TABLE IF NOT EXISTS gold_rejected_records (
    id                      BIGINT       NOT NULL AUTO_INCREMENT,
    -- Business columns (may be NULL/empty for the rejection type that caused them)
    policy_id               VARCHAR(100)     NULL,
    customer_id             VARCHAR(100)     NULL,
    customer_name           VARCHAR(255)     NULL,
    policy_type             VARCHAR(100)     NULL,
    premium_amount          DECIMAL(12, 2)   NULL,
    start_date              DATE             NULL,
    city                    VARCHAR(100)     NULL,
    -- Lineage columns
    source_file             VARCHAR(255)     NULL,
    source_region           VARCHAR(100)     NULL,
    csv_line                VARCHAR(20)      NULL,
    batch_id                VARCHAR(50)      NULL,
    -- Rejection audit columns (from Silver rejected_data)
    rejection_reason        VARCHAR(255)     NULL,
    rejection_reason_codes  TEXT             NULL,
    rejection_reason_messages TEXT           NULL,
    -- Raw traceability (from Silver quarantine_data, may be NULL for dup rejections)
    raw_premium_amount      VARCHAR(100)     NULL,
    raw_start_date          VARCHAR(100)     NULL,
    -- Quarantine-specific columns (NULL for duplicate rejections)
    quarantine_id           VARCHAR(100)     NULL,
    quarantined_at_utc      VARCHAR(50)      NULL,
    -- Duplicate-specific columns (NULL for validation failures)
    duplicate_type          VARCHAR(50)      NULL,
    record_disposition      VARCHAR(50)      NULL,
    retained_policy_id      VARCHAR(100)     NULL,
    retained_csv_line       VARCHAR(20)      NULL,
    retained_batch_id       VARCHAR(50)      NULL,
    -- Gold layer metadata
    loaded_at_utc           DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (id),
    -- Prevent double-loading: same csv_line, source_file, batch_id combination
    UNIQUE KEY uq_rejected_lineage (source_file, csv_line, batch_id),
    INDEX idx_rejection_reason  (rejection_reason),
    INDEX idx_source_region     (source_region),
    INDEX idx_batch_id          (batch_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
"""

_CREATE_BATCH_LOG = """
CREATE TABLE IF NOT EXISTS gold_batch_log (
    id                          BIGINT       NOT NULL AUTO_INCREMENT,
    -- Batch identity (matches Bronze metadata batch_id)
    batch_id                    VARCHAR(50)  NOT NULL,
    source_region               VARCHAR(100)     NULL,
    source_file                 VARCHAR(255)     NULL,
    -- Processing timestamps
    ingested_at_utc             VARCHAR(50)      NULL,
    processed_at_utc            VARCHAR(50)      NULL,
    loaded_at_utc               DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    -- Pipeline counts (from silver_metadata)
    input_record_count          INT              NULL,
    normalized_record_count     INT              NULL,
    valid_record_count          INT              NULL,
    invalid_record_count        INT              NULL,
    duplicate_record_count      INT              NULL,
    final_silver_record_count   INT              NULL,
    total_rejected_record_count INT              NULL,
    -- Quality ratio
    pass_rate_pct               DECIMAL(6, 3)    NULL,
    -- File integrity
    file_hash_sha256            VARCHAR(64)      NULL,
    -- S3 / B2 archive status
    s3_enabled                  TINYINT(1)       NULL,
    s3_success                  TINYINT(1)       NULL,
    s3_bucket                   VARCHAR(255)     NULL,
    s3_prefix                   VARCHAR(500)     NULL,
    s3_endpoint_url             VARCHAR(500)     NULL,

    PRIMARY KEY (id),
    -- One log row per batch per source_file load
    UNIQUE KEY uq_batch_source (batch_id, source_file),
    INDEX idx_source_region (source_region),
    INDEX idx_loaded_at     (loaded_at_utc)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
"""

_DROP_TABLES = [
    "DROP TABLE IF EXISTS gold_valid_policies;",
    "DROP TABLE IF EXISTS gold_rejected_records;",
    "DROP TABLE IF EXISTS gold_batch_log;",
]


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def create_tables(conn=None) -> None:
    """
    Create all Gold layer tables if they do not already exist.

    Parameters
    ----------
    conn : PyMySQL connection, optional
        When supplied, the caller manages the connection lifecycle.
        When None, a new connection is opened and closed inside this call.
    """
    _owned = conn is None
    if _owned:
        conn = get_connection(autocommit=True)
    try:
        with conn.cursor() as cur:
            for ddl in [_CREATE_VALID_POLICIES, _CREATE_REJECTED_RECORDS, _CREATE_BATCH_LOG]:
                cur.execute(ddl)
        logger.info("Gold layer tables created (or already exist).")
    finally:
        if _owned:
            conn.close()


def drop_tables(conn=None) -> None:
    """
    Drop all Gold layer tables.  Intended for test teardown only.

    Parameters
    ----------
    conn : PyMySQL connection, optional
        See create_tables().
    """
    _owned = conn is None
    if _owned:
        conn = get_connection(autocommit=True)
    try:
        with conn.cursor() as cur:
            for ddl in _DROP_TABLES:
                cur.execute(ddl)
        logger.info("Gold layer tables dropped.")
    finally:
        if _owned:
            conn.close()
