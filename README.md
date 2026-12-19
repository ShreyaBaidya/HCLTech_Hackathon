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

# Anomaly detection
from anomaly_detection import detect_anomalies
enriched_df = detect_anomalies(mapped_df, contamination=0.05)

# S3 / B2 upload (called automatically by ingest_csv; also available standalone)
from s3_adapter import upload_batch
result = upload_batch(batch_dir, source_region, batch_id)
# result keys: s3_enabled, s3_success, s3_bucket, s3_prefix,
#              s3_files, s3_error, s3_endpoint_url
```

---

## Security notes

- Credentials must never appear in source code, committed files, or logs.
- `.env` files and `aws_credentials` are listed in `.gitignore`.
- The `s3_adapter.py` log lines show bucket names and object keys but
  never access keys, secret keys, or session tokens.
- The `data/` directory is fully git-ignored; raw datasets and generated
  outputs are never committed.
