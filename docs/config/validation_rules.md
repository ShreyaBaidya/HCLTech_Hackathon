# Silver Layer Configuration Reference

The Silver layer is fully config-driven. Three JSON files live under
`config/`; every rule or transformation they express is documented here.
The Silver code contains **no hardcoded business decisions**: changing
behaviour means changing one of these files (or passing an equivalent dict
override to the pipeline).

| File | Consumed by | Purpose |
|---|---|---|
| `config/silver_normalization.json` | `silver/normalizer.py` | Text/numeric/date normalization settings |
| `config/validation_rules.json` | `silver/validator.py` | Business-rule validation rules |
| `config/deduplication.json` | `silver/deduplicator.py` | Business key and duplicate-retention strategy |

---

## 1. `config/silver_normalization.json`

| Key | Meaning |
|---|---|
| `missing_tokens` | Values treated as missing (mirrors `bronze.py` profiling tokens): `""`, `n/a`, `na`, `nan`, `null`, `none`, `nil`. Matched case-insensitively after trimming; standardized to NaN. |
| `text_fields` | Canonical fields kept as (cleaned) text: `policy_id`, `customer_id`, `customer_name`, `policy_type`, `city`. Leading/trailing whitespace is trimmed; internal whitespace is collapsed to single spaces when `collapse_internal_whitespace` is true. |
| `premium_amount.currency_symbols` | Characters stripped before float parsing (default `£`, `$`, `€`). |
| `premium_amount.thousands_separators` | Characters stripped before float parsing (default `,`, `_`). |
| `premium_amount.keep_raw_column` | When true the original string is preserved in `raw_premium_amount` for auditing. |
| `start_date.input_formats` | strptime formats tried **in order** (day-first slash/dash interpretation follows the regional evidence documented in `test_pipeline.py`). Defaults: `%Y-%m-%d`, `%d/%m/%Y`, `%d-%m-%Y`, `%d %b %Y`, `%d %B %Y`. |
| `start_date.output_format` | Output format for normalized dates (default ISO-8601 `%Y-%m-%d`). |
| `start_date.keep_raw_column` | When true the original string is preserved in `raw_start_date`. |
| `policy_type.value_map` | Lowercase probe → canonical casing (e.g. `"motor"` → `"Motor"`). Only values evidenced in repository tests are listed; unknown values are preserved as their trimmed originals and reported in the normalization report — never invented. |

Normalization never fabricates data: unparseable premiums and dates become
NaN and are rejected downstream with the raw value retained.

## 2. `config/validation_rules.json`

### Enabled rules (repository evidence supports them)

| Rule | Reason code(s) | Evidence |
|---|---|---|
| `required_fields` — `policy_id`, `customer_name`, `policy_type`, `premium_amount`, `start_date` | `REQUIRED_FIELD_MISSING:<field>` | These columns exist in all three regional files (Wales lacks only `customer_id` and `city`, which are therefore optional — see `assumptions` in the JSON). |
| `numeric_checks.premium_amount` (`min_exclusive: 0`) | `VALUE_NOT_NUMERIC:premium_amount`, `VALUE_OUT_OF_RANGE:premium_amount` | `anomaly_detection._parse_premium` treats zero, negative and unparseable premiums as invalid/missing. |
| `date_checks.start_date` (validity) | `DATE_INVALID:start_date` | Regional date formats are documented; junk such as `99-99-9999` must be rejected, not coerced. |

A field that is present but unparseable (raw value exists) is reported by
its type/date rule only; it is not double-reported as missing.

### Disabled rules shipped with explicit assumptions

Enable these only after confirming them against the real regional data in
`data/input/`:

| Rule | Reason code | Why disabled by default |
|---|---|---|
| `categorical_checks.policy_type` (`allowed_values`) | `CATEGORY_NOT_ALLOWED:policy_type` | The real CSVs are not available in this environment; the shipped allow-list contains only policy types evidenced in repository tests. |
| `format_checks.policy_id` (`pattern: ^P[0-9]+$`) | `FORMAT_INVALID:policy_id` | Only three sample IDs (`P1001`, `P2001`, `P3001`) are evidenced. |
| `date_checks.start_date.reject_future_dates` | `DATE_IN_FUTURE:start_date` | No project document states that future-dated policies are invalid. |

### Logical (cross-field) rules

`logical_rules` accepts entries of the form:

```json
{
  "id": "start_before_end",
  "type": "cross_field_compare",
  "left_field": "start_date",
  "operator": "<=",
  "right_field": "end_date",
  "enabled": true
}
```

The engine evaluates every enabled rule automatically whenever **both**
referenced columns exist and both values are present (numeric or ISO date
comparison); otherwise the rule is skipped safely. The list ships empty
because the canonical schema currently has only one date field and no
documented cross-field relationship — the mechanism exists so the business
can add rules without code changes.

### Counting semantics

`validation_failure_counts_by_reason` counts **records** per reason code:
a record failing two rules contributes 1 to each of the two codes, so the
sum over codes is greater than or equal to the invalid record count.

### Benchmark-compatible reason labels and precedence

`reason_labels` maps every machine-readable code to a benchmark-compatible
human-readable reason (e.g. `VALUE_OUT_OF_RANGE:premium_amount` →
`Premium must be positive`, `DATE_INVALID:start_date` →
`Invalid start date`). `reason_precedence` fixes the deterministic order in
which one label is chosen as the primary `rejection_reason` when a record
carries several codes. Labels are presentation-only configuration; the
machine-readable codes remain on every rejected record, and production
logic never reads the benchmark file. The duplicate rejection label
(`Duplicate policy ID`, code `DUPLICATE_POLICY_ID:policy_id`) is configured
in `config/deduplication.json`.

## 3. `config/deduplication.json`

| Key | Meaning |
|---|---|
| `business_key` | `["policy_id"]` — `column_mapping.json` describes policy_id as the unique identifier for the policy. A policyholder name is never part of the key. |
| `exact_match_fields` | Fields compared (on normalized values) to classify a duplicate as `exact` (full payload equal to the retained record) versus `conflicting` (same key, differing payload). NaN compares equal to NaN. |
| `retention_strategy` | `retain_earliest_source_record`: records are ordered by `(source_file, numeric csv_line, batch_id)` — the original source ordering; batch ids are random UUIDs and act only as a final tie-break — and the earliest record per business key is retained. |
| `reject_conflicting_duplicates` | `false` by default: only exact full-payload duplicates are rejected (reason `Duplicate policy ID`). Conflicting key collisions are retained in `silver_data` and audited, so legitimate policies sharing an identifier are never deleted. |

Removed duplicates are never lost: each appears in `duplicate_data`
annotated with `duplicate_type`, `record_disposition`
(`removed_duplicate` / `retained_conflicting`), `retained_batch_id`,
`retained_csv_line`, `retained_policy_id` and the machine-readable
duplicate reason columns. The pipeline consolidates quarantined rows plus
`removed_duplicate` rows into `rejected_data`, so duplicates are a subset
of total rejected records and no record is counted twice.

## 4. Passing overrides from code

Every Silver entry point accepts either a path or an already-loaded dict:

```python
from silver.pipeline import run_silver_pipeline, write_silver_outputs
result = run_silver_pipeline(
    (mapped_df, bronze_metadata),
    validation_rules_path="config/validation_rules.json",  # or rules=<dict>
    processed_at=fixed_datetime,                           # reproducibility
)
write_silver_outputs(result)  # data/silver/, data/quarantine/, data/reports/
```
