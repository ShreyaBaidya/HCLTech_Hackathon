# PolicyFlow – HCLTech Hackathon

Insurance policy data standardisation pipeline with Bronze ingestion,
schema mapping, a Silver cleaning/validation layer, anomaly detection, and
optional AWS S3 archiving.

---

## Repository layout

```
bronze.py               Bronze ingestion layer (ingest_csv)
schema_mapping.py       Canonical schema mapping (map_schema)
semantic_mapping.py     Optional AI column-name matching
silver/                 Silver layer package
  normalizer.py         Value normalization (normalize_dataframe)
  validator.py          Config-driven business rules (validate_dataframe)
  deduplicator.py       Business-key deduplication (deduplicate_dataframe)
  quarantine.py         Invalid-record quarantine (build_quarantine)
  pipeline.py            Orchestration (run_silver_pipeline)
gold/                   Gold layer package
  __init__.py           Package entry point
  connection.py         MySQL connectivity (env-var credentials)
  schema.py             DDL – create_tables() / drop_tables()
  loader.py             load_silver_to_gold() – idempotent Silver → MySQL
  analytics.py          SQL analytics functions
  reporting.py          Streamlit-ready reporting dict builders
  pipeline.py           End-to-end orchestration: Bronze → Silver → Gold
  reconciliation.py     Batch reconciliation (Gold table counts vs log)
anomaly_detection.py    Premium anomaly detection (detect_anomalies)
s3_adapter.py           AWS S3 upload adapter (upload_batch)
config/
  column_mapping.json        Canonical schema and alias definitions
  silver_normalization.json  Silver normalization settings
  validation_rules.json     Silver business-rule configuration
  deduplication.json         Silver business key and retention strategy
docs/config/
  validation_rules.md   Silver configuration reference
data/
  input/                Original regional CSVs (git-ignored)
  reference/            Benchmark Expected_Results.csv (git-ignored)
  bronze/               Local bronze archives (git-ignored)
  mapped/               Mapped output CSVs (git-ignored)
  silver/               Valid Silver records CSV (git-ignored)
  quarantine/           Consolidated rejected records CSV (git-ignored)
  reports/              Duplicate audit, processing summary, reconciliation
                        report (git-ignored)
.env.example            Safe credentials template (never commit .env)
test_pipeline.py        Integration tests for Bronze + schema mapping
test_normalizer.py      Silver normalization tests
test_validator.py       Silver validation tests
test_deduplicator.py    Silver deduplication tests
test_quarantine.py      Silver quarantine tests
test_silver_pipeline.py Bronze-to-Silver integration tests
test_reconciliation.py  Real-data benchmark reconciliation (Expected_Results)
test_gold_loader.py     Gold layer unit + integration tests (SQLite, no MySQL)
IMPLEMENTATION_STATUS.md Component ownership and progress tracker
requirements.txt        Python dependencies
```

---

## Setup

### 1 – Install dependencies

```bash
pip install -r requirements.txt
```

`sentence-transformers` downloads a ~90 MB model on first use. If you do not
need AI-assisted column matching, the core pipeline works without it.

### 2 – Place input files

Copy the three regional CSV files into `data/input/`:

```
data/input/England_Policies.csv
data/input/Scotland_Policies.csv
data/input/Wales_Policies.csv
```

These files are git-ignored and must never be committed.

### 3 – Run the pipeline

```bash
python test_pipeline.py
```

### 4 – Run the Silver layer

```bash
# Unit suites (normalization, validation, deduplication, quarantine)
python test_normalizer.py
python test_validator.py
python test_deduplicator.py
python test_quarantine.py

# Bronze -> mapping -> Silver integration suite (synthetic regional CSVs;
# also runs a real-data pass automatically when data/input/ is populated)
python test_silver_pipeline.py

# Real-data benchmark reconciliation against data/reference/
# Expected_Results.csv; writes data/silver/, data/quarantine/ and
# data/reports/ outputs (see below)
python test_reconciliation.py

# Or run everything under pytest
python -m pytest test_normalizer.py test_validator.py test_deduplicator.py \
    test_quarantine.py test_silver_pipeline.py test_reconciliation.py \
    test_anomaly_detection.py test_s3_adapter.py test_pipeline.py -q

# Transform the real regional files end to end once they are in data/input/
python -c "from silver.pipeline import run_silver_for_input_dir as r; \
    print(r()['silver_metadata'])"
```

### 5 – Run anomaly detection tests

```bash
python test_anomaly_detection.py
```

---

## Silver layer

The Silver layer consumes the outputs of Bronze ingestion and schema
mapping and produces an analysable, deduplicated policy dataset together
with full audit trails. It is deliberately independent of the Streamlit
dashboard, the Gold layer/MySQL loading and the ML anomaly detection.

### Stages

1. **Normalization** (`silver/normalizer.py`) — trims and collapses
   whitespace; standardizes missing tokens (`n/a`, `null`, …) to missing;
   parses premiums (`1500`, `1,932.27`, `£3,571.07`) to float; parses the
   documented regional date formats (ISO, `DD/MM/YYYY`, `DD-MM-YYYY`,
   `DD Mon YYYY`) to ISO-8601; standardizes `policy_type` casing through a
   configurable map (unknown values are preserved, never invented). The
   original premium and date strings are retained in
   `raw_premium_amount` / `raw_start_date` for auditing, and invalid
   values become NaN rather than being silently repaired.
2. **Validation** (`silver/validator.py`) — config-driven rules from
   `config/validation_rules.json`: mandatory fields, numeric bounds
   (premium must be strictly positive), date validity, optional
   categorical/format checks and a cross-field rule mechanism. Every rule
   failure emits a machine-readable reason code plus a human-readable
   message; a record can carry several codes at once.
3. **Deduplication** (`silver/deduplicator.py`) — records are compared on
   normalized values using the business key `policy_id`. Retention is
   deterministic and based on the original source order
   (`source_file`, then numeric `csv_line`, batch id only as final
   tie-break). Exact full-payload duplicates of the retained record are
   rejected with the benchmark reason `Duplicate policy ID`; a later
   record that reuses the key with a different payload is RETAINED in the
   Silver output (it is not business-invalid) and reported in
   `duplicate_data` as a `conflicting` audit entry.
4. **Quarantine** (`silver/quarantine.py`) — invalid records keep their
   full original content and lineage, receive a stable `quarantine_id` and
   a processing timestamp, and are exported both as a DataFrame and as a
   machine-readable rejection report.

The pipeline additionally builds `rejected_data`, the consolidated
rejected-record output required by the benchmark: quarantined validation
failures plus the rejected duplicates, each carrying a benchmark-compatible
`rejection_reason` label (machine-readable codes stay in
`rejection_reason_codes` / `rejection_reason_messages`). Quarantined rows
never enter deduplication, so no record is counted twice and
`total input == final valid + total rejected`.

### Outputs

| Key | Content |
|---|---|
| `silver_data` | Cleaned, normalized, validated, unique records. |
| `quarantine_data` | Validation-failed records with all rejection reasons. |
| `duplicate_data` | Duplicate audit view with retained-record references. |
| `rejected_data` | Consolidated rejected records (validation failures + `Duplicate policy ID` rejections) with benchmark reason labels. |
| `silver_metadata` | Statistics and audit information. |
| `rejection_report` | Machine-readable rejection entries. |

`write_silver_outputs(result)` persists the benchmark-facing files
(all under `data/`, git-ignored): `silver/valid_policies.csv`,
`quarantine/invalid_policies.csv`, `reports/duplicate_policies.csv` and
`reports/processing_summary.json`. `test_reconciliation.py` additionally
writes `reports/reconciliation_report.csv` — one row per input record
keyed by `(source_file, csv_line)` with empty `mismatch_codes` for fully
reconciled rows — after comparing status, reason, policy id and normalized
premium/date values against `data/reference/Expected_Results.csv`.

`silver_metadata` reports input, normalized, valid, invalid, duplicate and
final Silver counts, the consolidated totals (`total_input == final_valid +
total_rejected`, duplicates being a subset of rejected records), region-wise
input/valid/rejected counts, the benchmark-compatible rejection reason
distribution, validation failures by reason code, the duplicate breakdown,
normalization statistics and per-batch audit entries (batch id, region,
source file, row count, file hash). Failure counts by reason are
record-level per code (a record failing two rules counts once under each
code), so those counts can exceed the invalid record count.

### Configuration and assumptions

All normalization, validation and deduplication behaviour is configured
under `config/` and documented in
[`docs/config/validation_rules.md`](docs/config/validation_rules.md).
Only rules supported by repository evidence are enabled by default; rules
whose evidence is incomplete (the `policy_type` allow-list, the `policy_id`
pattern, future-date rejection) ship disabled with explicit assumption
notes. `customer_id` and `city` are optional because the Wales file has
neither column.

### Downstream integration

The Silver output is the designed input for the separately owned anomaly
detection component:

```python
from anomaly_detection import detect_anomalies
enriched = detect_anomalies(result["silver_data"], contamination=0.05)
```

---

## Gold layer

The Gold layer writes the final, analysis-ready dataset into MySQL and
exposes analytics and reporting functions that the Streamlit dashboard can
consume directly.

### Repository layout (Gold additions)

```
gold/
  __init__.py       Package entry point – re-exports all public symbols
  connection.py     MySQL connectivity (env-var credentials, PyMySQL + SQLAlchemy)
  schema.py         DDL: create_tables() / drop_tables()
  loader.py         load_silver_to_gold() – idempotent Silver → MySQL transfer
  analytics.py      SQL analytics functions (counts, premiums, quality rates, …)
  reporting.py      High-level reporting dict builders for the Streamlit frontend
  pipeline.py       End-to-end orchestration: Bronze → Silver → Gold
  reconciliation.py Batch reconciliation: verifies Gold table counts vs batch log
.env.example        Safe credentials template (never commit .env)
test_gold_loader.py Unit and integration tests (SQLite in-memory, no MySQL needed)
```

### MySQL setup

#### 1 – Install MySQL (once)

```bash
# Ubuntu / Debian
sudo apt install mysql-server

# macOS (Homebrew)
brew install mysql

# Windows – download the MySQL Installer from mysql.com
```

#### 2 – Create database and user

```sql
-- Run as the MySQL root user
CREATE DATABASE policyflow_gold CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER 'policyflow_user'@'localhost' IDENTIFIED BY 'your_secure_password';
GRANT ALL PRIVILEGES ON policyflow_gold.* TO 'policyflow_user'@'localhost';
FLUSH PRIVILEGES;
```

#### 3 – Install Python dependencies

```bash
pip install -r requirements.txt
```

The three new dependencies are `pymysql>=1.1`, `sqlalchemy>=2.0`, and
`python-dotenv>=1.0`.

#### 4 – Configure credentials

```bash
cp .env.example .env
# Edit .env and fill in GOLD_DB_HOST, GOLD_DB_USER, GOLD_DB_PASSWORD, GOLD_DB_NAME
```

Load the variables before running the pipeline:

```bash
# Linux / macOS
source .env

# Windows PowerShell
Get-Content .env | ForEach-Object {
    $k,$v = $_.Split('=',2)
    if ($k -and -not $k.StartsWith('#')) { Set-Item "env:$k" $v }
}
```

#### 5 – Create Gold tables

```python
from gold.schema import create_tables
create_tables()          # Safe to run repeatedly (IF NOT EXISTS)
```

Or via the pipeline (tables are created automatically on first run):

```python
from gold.pipeline import run_gold_pipeline
result = run_gold_pipeline()   # requires data/input/ to be populated
```

#### 6 – Run the full pipeline

```bash
python -c "
from gold.pipeline import run_gold_pipeline
r = run_gold_pipeline()
m = r['silver_result']['silver_metadata']
g = r['gold_load']
print(f'Input: {m[\"input_record_count\"]}')
print(f'Valid: {m[\"final_silver_record_count\"]}  Rejected: {m[\"total_rejected_record_count\"]}')
print(f'Gold valid inserted: {g[\"valid_inserted\"]}  rejected: {g[\"rejected_inserted\"]}')
"
```

#### 7 – Run Gold tests (no MySQL required)

The tests use SQLite in-memory and do not need any server or credentials:

```bash
python test_gold_loader.py
# or
python -m pytest test_gold_loader.py -v
```

### Gold tables

| Table | Content |
|---|---|
| `gold_valid_policies` | Clean, normalized, validated, deduplicated policy records from Silver `silver_data`. |
| `gold_rejected_records` | Invalid and duplicate records from Silver `rejected_data`, with full rejection audit columns. |
| `gold_batch_log` | One row per Silver pipeline batch: processing counts, quality metrics, file hash, S3 status. |

### Duplicate prevention

`gold_valid_policies` has a `UNIQUE KEY (source_file, csv_line, batch_id)`.
This key is the immutable physical lineage triple that identifies every row in
the original source CSV.  Its properties are:

- **Idempotent batch replay** — re-loading the same batch skips rows whose
  `(source_file, csv_line, batch_id)` already exists, so the pipeline can be
  replayed without double-counting.
- **Conflicting duplicates preserved** — Silver deliberately retains records
  that share a `policy_id` but differ in payload (e.g. the same policy number
  appearing in both the England and Scotland files).  Because the UNIQUE key
  is on lineage rather than `policy_id`, both rows are stored in Gold and both
  are available for analytics.

The old `(policy_id, batch_id)` key would have silently dropped one of those
conflicting rows on the second load, losing valid data.

### Integration function signatures

```python
# Full end-to-end pipeline (Bronze → Silver → Gold)
from gold.pipeline import run_gold_pipeline
result = run_gold_pipeline(input_dir="data/input")
result["gold_load"]["valid_inserted"]    # int
result["gold_load"]["rejected_inserted"] # int

# Load an already-computed Silver result into Gold
from gold.pipeline import run_gold_from_silver_result
gold_load = run_gold_from_silver_result(silver_result)

# Create tables
from gold.schema import create_tables
create_tables()

# Analytics (all return list[dict] or dict, Streamlit-ready)
from gold.analytics import (
    policy_counts_by_type,       # list[dict]: policy_type, policy_count, pct_of_total
    premium_summary_by_region,   # list[dict]: source_region, total_premium, avg_premium, …
    overall_premium_summary,     # dict: total_policies, total_premium, avg_premium, …
    rejection_reason_distribution, # list[dict]: rejection_reason, record_count, pct_of_rejected
    data_quality_pass_rate,      # dict: total_input, total_valid, pass_rate_pct, …
    batch_processing_log,        # list[dict]: batch_id, source_region, counts, …
    policy_type_premium_breakdown, # list[dict]: policy_type × region cross-tab
    regional_policy_summary,     # list[dict]: per-region quality + premium KPIs
)

# Reporting (pre-assembled dicts for Streamlit widgets)
from gold.reporting import (
    get_dashboard_summary,  # all KPIs + chart data for the top-level dashboard
    get_regional_report,    # per-region summary with policy_type breakdown
    get_rejection_report,   # rejection reason distribution + totals
    get_batch_report,       # recent batch history
    get_full_report,        # all of the above in one call
)

summary = get_dashboard_summary()
# summary["total_valid_policies"]   int
# summary["pass_rate_pct"]          float
# summary["total_premium"]          float
# summary["policy_counts_by_type"]  list[dict]  → st.dataframe(pd.DataFrame(...))
# summary["premium_by_region"]      list[dict]  → st.bar_chart(...)
# summary["rejection_distribution"] list[dict]  → st.bar_chart(...)

# Reconciliation
from gold.reconciliation import reconcile_gold_load
report = reconcile_gold_load()
# report["status"]          "PASS" or "FAIL"
# report["discrepancies"]   list[str]  – empty on PASS
# report["counts"]          dict       – raw row counts for debugging
```

---

## AWS S3 integration

The Bronze layer will upload each batch's CSV and `metadata.json` to S3
immediately after writing them locally.  Local storage is **always** written
first; S3 is an additional archive.  If S3 is unavailable or unconfigured the
pipeline continues without interruption.

### Required environment variables

| Variable | Description | Example |
|---|---|---|
| `AWS_S3_BUCKET` | Target bucket name | `policyflow-bronze-dev` |
| `AWS_REGION` | AWS region of the bucket | `eu-west-2` |

Both variables must be set for any upload to be attempted.  If either is
absent the adapter logs a single notice and returns immediately.

### Optional environment variable

| Variable | Description | Example |
|---|---|---|
| `S3_ENDPOINT_URL` | Custom S3-compatible endpoint URL | `https://s3.us-west-004.backblazeb2.com` |

Leave `S3_ENDPOINT_URL` unset for native AWS S3.  Set it to a Backblaze B2
(or MinIO, Wasabi, etc.) endpoint to use an alternative storage backend with
the same boto3 SDK and credential chain — no extra libraries required.

### Authentication

The adapter uses **boto3's default credential provider chain** in this order:

1. `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_SESSION_TOKEN`
   environment variables
2. `~/.aws/credentials` / `~/.aws/config` profile files
3. AWS IAM role attached to the EC2 instance, ECS task, or Lambda function

**Never hardcode credentials in source code.**  Use environment variables or
an IAM role.

### Setting credentials for local development

```bash
# Option A – environment variables (temporary, current shell only)
export AWS_S3_BUCKET=policyflow-bronze-dev
export AWS_REGION=eu-west-2
export AWS_ACCESS_KEY_ID=AKIA...
export AWS_SECRET_ACCESS_KEY=...

# Option B – AWS CLI profile (persistent)
aws configure
# then set only the bucket and region vars:
export AWS_S3_BUCKET=policyflow-bronze-dev
export AWS_REGION=eu-west-2
```

On Windows (PowerShell):

```powershell
$env:AWS_S3_BUCKET = "policyflow-bronze-dev"
$env:AWS_REGION    = "eu-west-2"
$env:AWS_ACCESS_KEY_ID     = "AKIA..."
$env:AWS_SECRET_ACCESS_KEY = "..."
```

### S3 object layout

Each ingested batch is uploaded under:

```
bronze/<source_region>/<batch_id>/England_Policies.csv
bronze/<source_region>/<batch_id>/metadata.json
```

Example:

```
bronze/England/batch_abc123def456/England_Policies.csv
bronze/England/batch_abc123def456/metadata.json
```

This layout is **identical** for AWS S3 and Backblaze B2.

### Verifying an upload

```bash
# AWS S3
aws s3 ls s3://policyflow-bronze-dev/bronze/ --recursive

# Backblaze B2 (using the AWS CLI with endpoint override)
aws s3 ls s3://policyflow-b2-bucket/bronze/ --recursive \
  --endpoint-url https://s3.us-west-004.backblazeb2.com
```

### Bucket prerequisites

The bucket must already exist before running the pipeline.  The adapter
**does not create buckets automatically**.  Recommended settings for both
AWS and B2:

- Versioning: enabled (AWS) / file versions on (B2)
- Server-side encryption: SSE-S3 or SSE-KMS (AWS); B2 encrypts at rest by default
- Block public access: all options enabled
- Access policy: restrict to the IAM user/role or B2 application key

---

## Backblaze B2 integration

Backblaze B2 provides an [S3-Compatible API](https://www.backblaze.com/docs/cloud-storage-s3-compatible-api).
The adapter uses it through boto3 with no additional dependencies.

### Quick-start

1. **Create a B2 bucket** in the Backblaze web console.
   Note the bucket name and the **endpoint** shown on the bucket's
   "Endpoint" tab (format: `s3.<region>.backblazeb2.com`).

2. **Create an application key** with `readFiles` and `writeFiles`
   permissions scoped to that bucket.
   Note the **keyID** (plays the role of `AWS_ACCESS_KEY_ID`) and the
   **applicationKey** (plays the role of `AWS_SECRET_ACCESS_KEY`).

3. **Set environment variables**:

```bash
export AWS_S3_BUCKET=your-b2-bucket-name
export AWS_REGION=us-west-004          # the B2 region from the endpoint
export S3_ENDPOINT_URL=https://s3.us-west-004.backblazeb2.com
export AWS_ACCESS_KEY_ID=your_b2_keyID
export AWS_SECRET_ACCESS_KEY=your_b2_applicationKey
```

On Windows (PowerShell):

```powershell
$env:AWS_S3_BUCKET       = "your-b2-bucket-name"
$env:AWS_REGION          = "us-west-004"
$env:S3_ENDPOINT_URL     = "https://s3.us-west-004.backblazeb2.com"
$env:AWS_ACCESS_KEY_ID   = "your_b2_keyID"
$env:AWS_SECRET_ACCESS_KEY = "your_b2_applicationKey"
```

4. **Run the pipeline normally** — no code changes are needed:

```bash
python test_pipeline.py
```

### B2 endpoint format

| B2 region | Endpoint URL |
|---|---|
| us-west-004 | `https://s3.us-west-004.backblazeb2.com` |
| eu-central-003 | `https://s3.eu-central-003.backblazeb2.com` |
| us-east-005 | `https://s3.us-east-005.backblazeb2.com` |

Find the correct endpoint for your bucket under **Buckets → (your bucket) →
Endpoint** in the Backblaze web console.

### What is stored in metadata.json

When B2 is configured the `metadata.json` written alongside each archived
batch includes:

```json
{
  "s3_enabled":      true,
  "s3_success":      true,
  "s3_bucket":       "your-b2-bucket-name",
  "s3_prefix":       "bronze/England/batch_abc123/",
  "s3_files":        ["bronze/England/batch_abc123/England_Policies.csv",
                      "bronze/England/batch_abc123/metadata.json"],
  "s3_error":        "",
  "s3_endpoint_url": "https://s3.us-west-004.backblazeb2.com"
}
```

`s3_endpoint_url` is `""` for native AWS and the full B2 endpoint URL when
B2 is configured — downstream teammates can use this to identify where each
batch was archived.

---

## Running tests without AWS credentials

The S3 adapter tests use `unittest.mock` to intercept all boto3 calls.
No real AWS or B2 credentials or network access are required:

```bash
python test_s3_adapter.py
```

---

## Integration function signatures

```python
# Bronze ingestion
from bronze import ingest_csv
df, metadata = ingest_csv(file_path, region)
# metadata keys include:
#   s3_enabled, s3_success, s3_bucket, s3_prefix,
#   s3_files, s3_error, s3_endpoint_url

# Schema mapping
from schema_mapping import map_schema
mapped_df, report = map_schema(df, metadata, use_semantic=True)

# Silver layer (normalization -> validation -> dedup -> quarantine)
from silver.pipeline import (
    run_silver_pipeline,       # from mapped batches
    run_silver_from_csv,       # single regional CSV, end to end
    run_silver_for_input_dir,  # every regional CSV found in data/input/
    write_silver_outputs,      # persist benchmark-facing output files
)
result = run_silver_pipeline((mapped_df, metadata))
result["silver_data"]        # clean, validated, unique records
result["quarantine_data"]   # validation-failed records + all reasons
result["duplicate_data"]    # duplicate audit view + retained references
result["rejected_data"]     # consolidated rejected records (validation
                            # failures + 'Duplicate policy ID' rejections)
result["silver_metadata"]   # statistics and audit information
result["rejection_report"]  # machine-readable rejection entries
write_silver_outputs(result)  # writes data/silver/, data/quarantine/,
                              # data/reports/ output files

# Anomaly detection (consumes the Silver output)
from anomaly_detection import detect_anomalies
enriched_df = detect_anomalies(result["silver_data"], contamination=0.05)

# S3 / B2 upload (called automatically by ingest_csv; also available standalone)
from s3_adapter import upload_batch
result_s3 = upload_batch(batch_dir, source_region, batch_id)
# result_s3 keys: s3_enabled, s3_success, s3_bucket, s3_prefix,
#                 s3_files, s3_error, s3_endpoint_url
```

---

## Security notes

- Credentials must never appear in source code, committed files, or logs.
- `.env` files and `aws_credentials` are listed in `.gitignore`.
- The `s3_adapter.py` log lines show bucket names and object keys but
  never access keys, secret keys, or session tokens.
- The `data/` directory is fully git-ignored; raw datasets and generated
  outputs are never committed.
