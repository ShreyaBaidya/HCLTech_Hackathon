# PolicyFlow – HCLTech Hackathon

Insurance policy data standardisation pipeline with Bronze ingestion,
schema mapping, anomaly detection, and optional AWS S3 archiving.

---

## Repository layout

```
bronze.py               Bronze ingestion layer (ingest_csv)
schema_mapping.py       Canonical schema mapping (map_schema)
semantic_mapping.py     Optional AI column-name matching
anomaly_detection.py    Premium anomaly detection (detect_anomalies)
s3_adapter.py           AWS S3 upload adapter (upload_batch)
config/
  column_mapping.json   Canonical schema and alias definitions
data/
  input/                Original regional CSVs (git-ignored)
  bronze/               Local bronze archives (git-ignored)
  mapped/               Mapped output CSVs (git-ignored)
test_pipeline.py        Integration tests for Bronze + schema mapping
test_anomaly_detection.py  Tests for anomaly detection
test_s3_adapter.py      Tests for S3 adapter and bronze S3 integration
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

### 4 – Run anomaly detection tests

```bash
python test_anomaly_detection.py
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
| `AWS_S3_BUCKET` | Target S3 bucket name | `policyflow-bronze-dev` |
| `AWS_REGION` | AWS region of the bucket | `eu-west-2` |

Both variables must be set for S3 upload to be attempted.  If either is
absent the adapter logs a single notice and returns immediately.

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

### Verifying an upload

```bash
aws s3 ls s3://policyflow-bronze-dev/bronze/ --recursive
```

### Bucket prerequisites

The S3 bucket must already exist.  The adapter **does not create AWS
resources automatically**.  Recommended bucket settings:

- Versioning: enabled
- Server-side encryption: SSE-S3 or SSE-KMS
- Block public access: all options enabled
- Bucket policy: restrict to the IAM role or user running the pipeline

---

## Running tests without AWS credentials

The S3 adapter tests use `unittest.mock` to intercept all boto3 calls.
No real AWS credentials or network access are required:

```bash
python test_s3_adapter.py
```

---

## Integration function signatures

```python
# Bronze ingestion
from bronze import ingest_csv
df, metadata = ingest_csv(file_path, region)
# metadata now includes s3_enabled, s3_success, s3_bucket,
# s3_prefix, s3_files, s3_error keys.

# Schema mapping
from schema_mapping import map_schema
mapped_df, report = map_schema(df, metadata, use_semantic=True)

# Anomaly detection
from anomaly_detection import detect_anomalies
enriched_df = detect_anomalies(mapped_df, contamination=0.05)

# S3 upload (called automatically by ingest_csv; also available standalone)
from s3_adapter import upload_batch
result = upload_batch(batch_dir, source_region, batch_id)
```

---

## Security notes

- Credentials must never appear in source code, committed files, or logs.
- `.env` files and `aws_credentials` are listed in `.gitignore`.
- The `data/` directory is fully git-ignored; raw datasets and generated
  outputs are never committed.
