# PolicyFlow — Implementation Status

Branch: `silver-layer` (all Silver work lives on this branch only; nothing
is committed or pushed automatically).

## Completed components

### Bronze layer — done
* `bronze.py` — regional CSV ingestion, immutable local archive,
  SHA-256 hashing, batch ids, row/column/missing profiling, metadata.json.
* `s3_adapter.py` — optional S3 archive upload with local-first fallback
  and graceful failure handling.
* `semantic_mapping.py` — optional AI column suggestions.
* `schema_mapping.py` — alias/fuzzy/collision-aware mapping to the
  canonical schema with review-required safeguards.
* `config/column_mapping.json` — canonical schema and aliases.
* `anomaly_detection.py` — premium anomaly detection (separately owned);
  its input contract is the Silver output.

### Silver layer — done and benchmark-reconciled on real data
* `silver/normalizer.py` — whitespace trimming/collapse, missing-token
  standardization, premium parsing (int/decimal/comma/£; zero and
  negative values parse numerically and are rejected by validation rather
  than silently altered), regional date parsing to ISO-8601 (strict —
  `31/02/2026` fails parsing and is rejected), configurable policy_type
  casing map, raw traceability columns.
* `silver/validator.py` — config-driven rule engine (mandatory fields,
  strictly positive numeric premium, date validity, optional
  categorical/format/future-date/cross-field rules) with multiple
  machine-readable reason codes per record and record-level failure counts.
* `silver/deduplicator.py` — business key `policy_id`; deterministic
  retention in original source order (`source_file`, numeric `csv_line`,
  batch id only as final tie-break); exact full-payload duplicates are
  rejected with reason `Duplicate policy ID`; conflicting key collisions
  are retained in `silver_data` and audited in `duplicate_data` with
  retained-record references and dispositions.
* `silver/quarantine.py` — quarantine frames with stable ids, processing
  timestamps, full lineage and a machine-readable rejection report.
* `silver/pipeline.py` — stage orchestration, consolidated
  `rejected_data` output (quarantine + duplicate rejections, benchmark
  reason labels, no double counting), region-wise and reason-distribution
  statistics, batch audit entries, single-CSV and whole-input-dir runners,
  and `write_silver_outputs` for the benchmark-facing files.
* Configs: `config/silver_normalization.json`,
  `config/validation_rules.json` (incl. benchmark-compatible
  `reason_labels` + `reason_precedence`), `config/deduplication.json`
  (incl. duplicate reason code/label and conflict-retention policy).
  Reference documentation: `docs/config/validation_rules.md`.
* Tests: `test_normalizer.py`, `test_validator.py`,
  `test_deduplicator.py`, `test_quarantine.py`,
  `test_silver_pipeline.py` and `test_reconciliation.py` (real-data
  benchmark reconciliation). Every suite runs as a script or under pytest.

## Verified real-data results (data/input + data/reference present)

The original regional CSVs and `Expected_Results.csv` were located on the
user's Desktop (outside the repository) and copied byte-for-byte into
`data/input/` and `data/reference/` (SHA-256 verified identical; originals
untouched). All numbers below were produced by the actual pipeline and,
where stated, reconciled row-by-row against the benchmark.

* Total processed records: **3000** (England 1000, Scotland 1000,
  Wales 1000).
* Region-wise outcomes: **900 valid / 100 rejected per region**;
  overall **2700 final valid records** and **300 total rejected records**
  (`3000 == 2700 + 300`).
* Duplicate records: **28 rejected exact duplicates** (England 10,
  Scotland 9, Wales 9), all present in the 28-row `duplicate_data` audit
  view and each referencing an earlier retained source line; no
  conflicting key collisions exist in this dataset.
* Rejection reason distribution (matches the acceptance criteria exactly):
  Premium must be positive **61**, Non-numeric premium **31**,
  Missing premium **30**, Missing policy type **30**,
  Invalid start date **30**, Missing start date **30**,
  Missing policy ID **30**, Missing customer name **30**,
  Duplicate policy ID **28** (sums to 300).
* Row-level reconciliation (`test_reconciliation.py` R07, key
  `(source_file, csv_line)`): **3000 of 3000 records reconciled**, with
  zero missing records, zero extra records, zero status mismatches, zero
  reason mismatches, zero policy-id mismatches, zero normalized-premium
  mismatches and zero normalized-date mismatches; zero duplicate
  reconciliation keys on either side.
* Generated outputs (all git-ignored): `data/silver/valid_policies.csv`
  (2700 rows), `data/quarantine/invalid_policies.csv` (300 rows),
  `data/reports/duplicate_policies.csv` (28 rows),
  `data/reports/processing_summary.json`,
  `data/reports/reconciliation_report.csv` (3000 rows, empty
  `mismatch_codes` everywhere).

### Test results at the time of writing
* `python test_pipeline.py` — ALL TESTS PASSED (real regional CSVs).
* `python test_silver_pipeline.py` — ALL TESTS PASSED; the real-data pass
  **P16 executed (not skipped)** and verified 3000 input / 2700 final
  valid / 300 total rejected / 28 duplicate rejections and 900-100 splits
  per region.
* `python test_reconciliation.py` — ALL TESTS PASSED, finishing with
  “ALL 3000 RECORDS RECONCILED SUCCESSFULLY”.
* `python test_normalizer.py`, `test_validator.py`,
  `test_deduplicator.py`, `test_quarantine.py`,
  `test_anomaly_detection.py`, `test_s3_adapter.py` — all passed.
* `python -m pytest -q` — **109 passed**, zero failures.

### Discrepancies found and fixed during reconciliation
1. Duplicate semantics: the benchmark rejects only full-payload duplicates
   (`Duplicate policy ID`, 28 records). The previous implementation also
   removed conflicting same-key records from the Silver output. Fixed
   generally in `silver/deduplicator.py`: exact duplicates are rejected;
   conflicting collisions are retained in `silver_data` and audited
   (`record_disposition`, retained-record references), with
   `reject_conflicting_duplicates` available in config should the business
   ever want the stricter behaviour.
2. Retention ordering previously sorted primarily by the randomly generated
   batch UUID; retention is now driven by the original source ordering
   (`source_file`, numeric `csv_line`) with batch id as a final tie-break.
3. Consolidated rejection output did not previously exist; duplicates were
   reported only as a separate audit view. Added `rejected_data` plus
   benchmark-compatible `rejection_reason` labels (config-driven
   `reason_labels` / `reason_precedence`; machine-readable codes retained),
   region-wise counts, reason distribution and `write_silver_outputs`.
4. Test-side correction (not production): the reconciliation format check
   initially rejected legitimately negative normalized premiums such as
   `-500.00`; the regex now allows a leading minus, consistent with the
   benchmark's own values. No benchmark counts or IDs are hardcoded in
   production logic; acceptance numbers appear only in tests.

## Silver output contract (final)

| Output | Content |
|---|---|
| `silver_data` | Final valid records: normalized, validated, unique-on-business-key content with lineage columns (`source_file`, `source_region`, `csv_line`, `batch_id`). |
| `quarantine_data` | Validation-failed records with all reason codes/messages, `quarantine_id`, `quarantined_at_utc`, raw traceability columns. |
| `duplicate_data` | Duplicate audit view: every detected duplicate with `duplicate_type`, `record_disposition`, retained-record references and duplicate reason code. |
| `rejected_data` | Consolidated rejected records (quarantine + duplicate rejections) with benchmark `rejection_reason` labels. |
| `silver_metadata` | Totals (`total_input == final_valid + total_rejected`), region-wise counts, rejection reason distribution, validation failure counts by code, duplicate breakdown/audit counts, normalization statistics, batch audit entries, counting semantics. |
| `rejection_report` | Machine-readable per-record rejection entries. |

## Silver function signatures (team integration)

```python
from silver.pipeline import (
    run_silver_pipeline,       # (batches, *, config paths/dicts, processed_at) -> result dict
    run_silver_from_csv,      # (file_path, region, **kwargs) -> result dict
    run_silver_for_input_dir, # (input_dir=None, **kwargs) -> result dict
    write_silver_outputs,     # (result, base_dir=None) -> {output file paths}
)
from silver.normalizer import normalize_dataframe        # (df, config=None, config_path=None) -> (df, report)
from silver.validator import validate_dataframe           # (df, rules=None, rules_path=None, processed_at=None) -> (valid, invalid, report)
from silver.deduplicator import deduplicate_dataframe     # (df, config=None, config_path=None) -> (unique, duplicates, report)
from silver.quarantine import build_quarantine            # (invalid_df, processed_at=None) -> df
from silver.quarantine import build_rejection_report     # (quarantine_df) -> list[dict]

# Anomaly detection integration (separately owned component):
from anomaly_detection import detect_anomalies
enriched = detect_anomalies(result["silver_data"], contamination=0.05)
```

## Pending

* **Live AWS integration** — S3 upload path implemented and mocked-tested;
  running against a real bucket with real credentials remains pending.
* **Gold layer / MySQL loading** — not implemented (separate workstream;
  `silver_data` / `silver_metadata` are its designed inputs).
* **ML anomaly detection** — separately owned; integration surface
  verified (consumes `silver_data`, returns every record with
  `anomaly_flag` / `anomaly_score`).
* Optional: enable the disabled `policy_type` categorical /
  `policy_id` format rules now that real domains can be confirmed
  (Life/Motor/Property observed; ids match `^P[0-9]+$`); they remained
  disabled because reconciliation passed without them and enabling rules
  without an explicit business sign-off would change rejection counts.

## Documented assumptions (Silver)

* `customer_id` and `city` are optional because the Wales regional file
  ships neither column.
* `policy_id` is the deduplication business key; repeated ids with
  differing payloads are retained and audited rather than rejected.
* Day-first interpretation of `DD/MM/YYYY` / `DD-MM-YYYY` dates follows the
  regional evidence in `test_pipeline.py`.
* Benchmark reason strings live only in configuration (`reason_labels`,
  `reason_precedence`, duplicate label) and in acceptance tests; production
  logic never reads `Expected_Results.csv`.
