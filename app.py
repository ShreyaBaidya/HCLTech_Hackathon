import hashlib
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure project root is on Python path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load .env credentials if present (for MySQL / Backblaze B2 / S3)
try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
except Exception:
    pass

from bronze import ingest_csv
from schema_mapping import map_schema
from silver.pipeline import run_silver_pipeline

try:
    from anomaly_detection import detect_anomalies
    HAS_ANOMALY_MODEL = True
except Exception:
    HAS_ANOMALY_MODEL = False

try:
    from gold.connection import test_connection
    from gold.schema import create_tables
    from gold.pipeline import run_gold_from_silver_result
    from gold.reconciliation import verify_accounting_identity
    from gold.analytics import (
        premium_summary_by_region,
        policy_type_premium_breakdown,
        top_policies_by_premium,
        monthly_policy_starts,
    )
    HAS_GOLD_LAYER = True
except Exception as gold_import_err:
    HAS_GOLD_LAYER = False
    GOLD_IMPORT_ERROR = str(gold_import_err)

# ==========================================
# PAGE SETUP & CONSTANTS
# ==========================================
st.set_page_config(page_title="PolicyFlow AI", layout="wide")
st.title("PolicyFlow — Policy Data Standardization & Validation")
st.caption("Bronze Ingestion -> Dynamic Schema Mapping -> Silver Validation & Anomaly Detection -> Gold MySQL Analytics")

STANDARD_DATA_COLS = [
    "policy_id",
    "customer_id",
    "customer_name",
    "policy_type",
    "premium_amount",
    "start_date",
    "city",
]
DROPDOWN_OPTIONS = STANDARD_DATA_COLS + ["Extra / Ignore"]

# ==========================================
# SESSION STATE (PERSISTS ACROSS UPLOADS)
# ==========================================
defaults = {
    "uploaded_hashes": {},
    "staged_upload": None,
    "approved_batches": [],
    "batch_timestamps": {},
    "silver_df": pd.DataFrame(),
    "quarantine_df": pd.DataFrame(),
    "duplicate_df": pd.DataFrame(),
    "rejected_df": pd.DataFrame(),
    "silver_metadata": {},
    "last_silver_result": None,
    "gold_load_status": None,
    "auto_sync_gold": False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ==========================================
# HELPER FUNCTIONS
# ==========================================
def get_anomaly_mask(df: pd.DataFrame) -> pd.Series:
    """Return True for rows flagged as anomalies (handles bool, -1/1, and 1/0 flags)."""
    if df.empty or "anomaly_flag" not in df.columns:
        return pd.Series(False, index=df.index)
    col = df["anomaly_flag"]
    if pd.api.types.is_bool_dtype(col):
        return col.fillna(False)
    numeric = pd.to_numeric(col, errors="coerce")
    unique_vals = set(numeric.dropna().unique())
    if -1 in unique_vals:
        return numeric == -1
    return numeric == 1


def apply_user_mapping_overrides(
    raw_ingested_df: pd.DataFrame,
    auto_mapped_df: pd.DataFrame,
    original_mapping_df: pd.DataFrame,
    edited_mapping_df: pd.DataFrame,
) -> pd.DataFrame:
    """Use Member 1's mapped_df directly unless the user edited a target column in the UI."""
    if edited_mapping_df["target_column"].tolist() == original_mapping_df["target_column"].tolist():
        return auto_mapped_df

    updated = auto_mapped_df.copy()
    for col in STANDARD_DATA_COLS:
        updated[col] = ""

    assigned_targets = set()
    for _, row in edited_mapping_df.iterrows():
        src = row["source_column"]
        tgt = row["target_column"]
        if tgt in STANDARD_DATA_COLS and src in raw_ingested_df.columns and tgt not in assigned_targets:
            updated[tgt] = raw_ingested_df[src].astype(str)
            assigned_targets.add(tgt)

    return updated


def build_batch_audit_df() -> pd.DataFrame:
    """Create a batch-level summary table from all approved batches."""
    if not st.session_state.approved_batches:
        return pd.DataFrame()

    silver_df = st.session_state.silver_df
    rejected_df = st.session_state.rejected_df
    rows = []

    for _, meta in st.session_state.approved_batches:
        bid = meta["batch_id"]
        total_rows = int(meta.get("row_count", 0))
        valid_rows = int((silver_df["batch_id"] == bid).sum()) if not silver_df.empty else 0
        rej_rows = int((rejected_df["batch_id"] == bid).sum()) if not rejected_df.empty else 0
        pass_rate = round((valid_rows / total_rows * 100), 1) if total_rows > 0 else 0.0

        rows.append({
            "batch_id": bid,
            "timestamp": st.session_state.batch_timestamps.get(bid, ""),
            "source_region": meta.get("source_region", ""),
            "filename": meta.get("uploaded_filename", meta.get("source_file", "")),
            "file_hash": str(meta.get("file_hash_sha256", ""))[:12],
            "total_rows": total_rows,
            "valid_rows": valid_rows,
            "rejected_rows": rej_rows,
            "pass_rate_%": pass_rate,
        })

    return pd.DataFrame(rows)


def apply_filters(df: pd.DataFrame, regions: list[str], batches: list[str]) -> pd.DataFrame:
    if df.empty:
        return df
    mask = pd.Series(True, index=df.index)
    if "source_region" in df.columns:
        mask &= df["source_region"].isin(regions)
    if "batch_id" in df.columns:
        mask &= df["batch_id"].isin(batches)
    return df[mask]


def sync_silver_to_gold(silver_result: dict) -> tuple[bool, dict | str]:
    """Safely create Gold tables (if needed) and load Silver results into MySQL."""
    if not HAS_GOLD_LAYER:
        return False, f"Gold layer import unavailable: {GOLD_IMPORT_ERROR}"
    try:
        create_tables()
        load_stats = run_gold_from_silver_result(silver_result)
        return True, load_stats
    except Exception as exc:
        return False, str(exc)


# ==========================================
# SIDEBAR FILTERS & GOLD SYNC CONTROLS
# ==========================================
st.sidebar.header("Dashboard Filters")
audit_df = build_batch_audit_df()

if audit_df.empty:
    st.sidebar.info("Upload and process at least one CSV to enable filters.")
    selected_regions = []
    selected_batches = []
else:
    all_regions = sorted(audit_df["source_region"].unique().tolist())
    all_batches = audit_df["batch_id"].tolist()

    selected_regions = st.sidebar.multiselect("Filter by Region", all_regions, default=all_regions)
    selected_batches = st.sidebar.multiselect("Filter by Batch ID", all_batches, default=all_batches)

    st.sidebar.divider()
    if st.sidebar.button("Reset Demo Data"):
        for k, v in defaults.items():
            st.session_state[k] = v.copy() if isinstance(v, (dict, list)) else (pd.DataFrame() if isinstance(v, pd.DataFrame) else v)
        st.rerun()

st.sidebar.divider()
st.sidebar.subheader("Gold Layer (MySQL)")
st.session_state.auto_sync_gold = st.sidebar.checkbox(
    "Auto-sync to Gold MySQL on Run",
    value=st.session_state.auto_sync_gold,
    help="Enable once your MySQL database credentials are configured in .env",
)
if st.sidebar.button("Test MySQL Connection"):
    if not HAS_GOLD_LAYER:
        st.sidebar.error(f"Gold module missing dependency: {GOLD_IMPORT_ERROR}")
    else:
        try:
            conn_info = test_connection()
            if conn_info.get("connected") or conn_info.get("status") == "ok" or conn_info.get("ok"):
                st.sidebar.success("MySQL connected!")
            else:
                st.sidebar.info(f"Connection response: {conn_info}")
        except Exception as exc:
            st.sidebar.error(f"MySQL offline: {exc}")

filtered_silver = apply_filters(st.session_state.silver_df, selected_regions, selected_batches)
filtered_quarantine = apply_filters(st.session_state.quarantine_df, selected_regions, selected_batches)
filtered_duplicates = apply_filters(st.session_state.duplicate_df, selected_regions, selected_batches)
filtered_rejected = apply_filters(st.session_state.rejected_df, selected_regions, selected_batches)
filtered_audit = apply_filters(audit_df, selected_regions, selected_batches)

# ==========================================
# MAIN 5 TABS
# ==========================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Upload & Map (Bronze)",
    "2. KPIs & Audit History",
    "3. Valid Policies & Anomalies",
    "4. Quarantine & Downloads",
    "5. Gold Analytics (MySQL)",
])

# ==========================================
# TAB 1: BRONZE INGESTION & SCHEMA MAPPING
# ==========================================
with tab1:
    st.subheader("Upload Regional Policy CSV")
    col_reg, col_sem = st.columns([2, 1])
    with col_reg:
        region = st.selectbox("Select Region", ["England", "Scotland", "Wales", "Other"])
    with col_sem:
        use_semantic = st.checkbox(
            "Use Semantic AI Mapping",
            value=True,
            help="Automatically falls back to fuzzy matching if sentence-transformers is not installed.",
        )

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_hash = hashlib.sha256(file_bytes).hexdigest()
        stage_key = (file_hash, region, uploaded_file.name, use_semantic)

        if st.session_state.staged_upload is None or st.session_state.staged_upload["key"] != stage_key:
            with st.spinner("Running Bronze ingestion and Schema Mapping..."):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    temp_csv = Path(tmp_dir) / uploaded_file.name
                    temp_csv.write_bytes(file_bytes)
                    ingested_df, metadata = ingest_csv(temp_csv, region)
                    mapped_df, mapping_report = map_schema(ingested_df, metadata, use_semantic=use_semantic)

                report_rows = []
                for entry in mapping_report:
                    tgt = entry.get("target_column")
                    if tgt not in STANDARD_DATA_COLS:
                        tgt = "Extra / Ignore"
                    report_rows.append({
                        "source_column": entry.get("source_column", ""),
                        "target_column": tgt,
                        "match_method": entry.get("match_method", ""),
                        "similarity": float(entry.get("similarity", 0.0)),
                        "notes": entry.get("notes", ""),
                    })

                st.session_state.staged_upload = {
                    "key": stage_key,
                    "file_hash": file_hash,
                    "ingested_df": ingested_df,
                    "metadata": metadata,
                    "mapped_df": mapped_df,
                    "mapping_df": pd.DataFrame(report_rows),
                }

        staged = st.session_state.staged_upload
        metadata = staged["metadata"]
        ingested_df = staged["ingested_df"]
        mapping_df = staged["mapping_df"]

        st.write(
            f"**File:** `{uploaded_file.name}` | **Rows:** {metadata['row_count']} | "
            f"**Bronze Batch ID:** `{metadata['batch_id']}`"
        )
        st.caption(f"SHA-256 Fingerprint: `{file_hash[:20]}...`")

        is_duplicate_file = file_hash in st.session_state.uploaded_hashes
        if is_duplicate_file:
            old_batch = st.session_state.uploaded_hashes[file_hash]
            st.error(
                f"Replay Protection Triggered: This exact file was already processed in **{old_batch}**. "
                "Duplicate ingestion is blocked."
            )

        st.write("**Raw Bronze Preview (First 5 Rows)**")
        st.dataframe(ingested_df.head())

        st.subheader("Review & Approve Column Mapping")
        needs_review = mapping_df["match_method"].isin(["review_required", "collision", "unmatched"]).any()
        if needs_review:
            st.warning("One or more columns need manual review (unmatched, collision, or low confidence). Check the dropdowns below.")

        edited_mapping = st.data_editor(
            mapping_df,
            num_rows="fixed",
            column_config={
                "source_column": st.column_config.TextColumn("Source Column", disabled=True),
                "target_column": st.column_config.SelectboxColumn(
                    "Standard Target Column",
                    options=DROPDOWN_OPTIONS,
                    required=True,
                ),
                "match_method": st.column_config.TextColumn("Match Method", disabled=True),
                "similarity": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0),
                "notes": st.column_config.TextColumn("Notes", disabled=True),
            },
        )

        if st.button("Approve Mapping & Run Pipeline", type="primary", disabled=is_duplicate_file):
            with st.spinner("Running Silver normalization, validation, deduplication, and anomaly detection..."):
                final_mapped_df = apply_user_mapping_overrides(
                    ingested_df, staged["mapped_df"], mapping_df, edited_mapping
                )

                st.session_state.approved_batches.append((final_mapped_df, metadata))
                st.session_state.uploaded_hashes[file_hash] = metadata["batch_id"]
                st.session_state.batch_timestamps[metadata["batch_id"]] = datetime.now().strftime("%H:%M:%S")

                result = run_silver_pipeline(st.session_state.approved_batches)
                st.session_state.last_silver_result = result

                silver_df = result["silver_data"].copy()
                if HAS_ANOMALY_MODEL and len(silver_df) >= 5:
                    try:
                        silver_df = detect_anomalies(silver_df, contamination=0.05)
                    except Exception as exc:
                        st.warning(f"Anomaly detection skipped: {exc}")

                st.session_state.silver_df = silver_df
                st.session_state.quarantine_df = result["quarantine_data"]
                st.session_state.duplicate_df = result["duplicate_data"]
                st.session_state.rejected_df = result["rejected_data"]
                st.session_state.silver_metadata = result["silver_metadata"]

                # Optional Auto-Sync into Gold MySQL
                if st.session_state.auto_sync_gold:
                    ok, payload = sync_silver_to_gold(result)
                    st.session_state.gold_load_status = {"ok": ok, "payload": payload}

            st.success(f"Batch **{metadata['batch_id']}** ({region}) processed! Check Tabs 2–5.")
            st.rerun()
    else:
        st.info("Upload `England_Policies.csv`, `Scotland_Policies.csv`, or `Wales_Policies.csv` above to start.")

# ==========================================
# TAB 2: EXECUTIVE KPIs & BATCH AUDIT HISTORY
# ==========================================
with tab2:
    st.subheader("Executive KPIs & Reconciliation")

    if filtered_audit.empty:
        st.warning("No data processed yet. Upload a CSV and click 'Approve Mapping & Run Pipeline' in Tab 1.")
    else:
        total_rows = int(filtered_audit["total_rows"].sum())
        valid_count = len(filtered_silver)
        rejected_count = len(filtered_rejected)
        pass_rate = (valid_count / total_rows * 100) if total_rows > 0 else 0.0
        anomaly_count = int(get_anomaly_mask(filtered_silver).sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Input Rows", f"{total_rows:,}")
        c2.metric("Valid Policies (Silver)", f"{valid_count:,}")
        c3.metric("Total Rejected", f"{rejected_count:,}")
        c4.metric("Pass Rate", f"{pass_rate:.1f}%", delta=f"{anomaly_count} ML anomalies")

        st.divider()
        st.write("**Batch Audit History**")
        st.dataframe(filtered_audit)

        st.divider()
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.write("**Valid vs. Rejected by Region**")
            region_summary = filtered_audit.groupby("source_region")[["valid_rows", "rejected_rows"]].sum()
            st.bar_chart(region_summary)

        with chart_col2:
            st.write("**Rejection Breakdown by Reason**")
            if not filtered_rejected.empty and "rejection_reason" in filtered_rejected.columns:
                st.bar_chart(filtered_rejected["rejection_reason"].value_counts())
            elif not filtered_quarantine.empty and "rejection_reason_codes" in filtered_quarantine.columns:
                st.bar_chart(filtered_quarantine["rejection_reason_codes"].value_counts())
            else:
                st.success("Zero rejections in the selected batches!")

# ==========================================
# TAB 3: VALID POLICIES (SILVER) & ANOMALIES
# ==========================================
with tab3:
    st.subheader("Clean Standardized Policies & ML Anomaly Review")

    if filtered_silver.empty:
        st.warning("No valid policies match the current filters.")
    else:
        anom_mask = get_anomaly_mask(filtered_silver)
        only_anomalies = st.checkbox(f"Show only ML-flagged premium anomalies ({int(anom_mask.sum())} found)")
        display_df = filtered_silver[anom_mask] if only_anomalies else filtered_silver
        st.dataframe(display_df)

# ==========================================
# TAB 4: QUARANTINE, DUPLICATES & DOWNLOADS
# ==========================================
with tab4:
    st.subheader("Quarantine, Duplicates & Report Downloads")

    if filtered_audit.empty:
        st.warning("Run at least one batch in Tab 1 first.")
    else:
        view_mode = st.radio(
            "Select Exception View",
            [
                f"All Rejected Records ({len(filtered_rejected)})",
                f"Validation Quarantine Only ({len(filtered_quarantine)})",
                f"Duplicate Audit Log ({len(filtered_duplicates)})",
            ],
            horizontal=True,
        )

        if view_mode.startswith("All Rejected"):
            st.dataframe(filtered_rejected)
        elif view_mode.startswith("Validation Quarantine"):
            st.dataframe(filtered_quarantine)
        else:
            st.dataframe(filtered_duplicates)

        st.divider()
        st.write("**Download Reports**")
        d1, d2, d3 = st.columns(3)

        with d1:
            st.download_button(
                label="Download Valid Policies (CSV)",
                data=filtered_silver.to_csv(index=False),
                file_name="valid_policies_silver.csv",
                mime="text/csv",
            )
        with d2:
            st.download_button(
                label="Download Rejected Records (CSV)",
                data=filtered_rejected.to_csv(index=False),
                file_name="rejected_policies.csv",
                mime="text/csv",
            )
        with d3:
            st.download_button(
                label="Download Batch Audit Summary (CSV)",
                data=filtered_audit.to_csv(index=False),
                file_name="batch_audit_summary.csv",
                mime="text/csv",
            )

# ==========================================
# TAB 5: GOLD LAYER (MYSQL) ANALYTICS
# ==========================================
with tab5:
    st.subheader("Gold Layer — MySQL Persistence & Executive Analytics")

    col_sync, col_refresh = st.columns([1, 1])
    with col_sync:
        if st.button(
            "Push Current Silver Batches to Gold (MySQL)",
            type="primary",
            disabled=(st.session_state.last_silver_result is None or not HAS_GOLD_LAYER),
        ):
            with st.spinner("Writing Gold policies, quarantine records, and batch logs to MySQL..."):
                ok, payload = sync_silver_to_gold(st.session_state.last_silver_result)
                st.session_state.gold_load_status = {"ok": ok, "payload": payload}

    if st.session_state.gold_load_status:
        status = st.session_state.gold_load_status
        if status["ok"]:
            p = status["payload"]
            st.success(
                f"Synced to Gold MySQL! Valid inserted: **{p.get('valid_inserted', 0)}** | "
                f"Rejected inserted: **{p.get('rejected_inserted', 0)}** | "
                f"Batch logs: **{p.get('batch_logs_inserted', 0)}**"
            )
        else:
            st.error(f"Gold MySQL sync failed: {status['payload']}")

    st.divider()

    # Try querying live Gold MySQL analytics; fall back cleanly to Silver DataFrame preview if MySQL is offline
    mysql_live = False
    if HAS_GOLD_LAYER:
        try:
            reg_rows = premium_summary_by_region()
            type_rows = policy_type_premium_breakdown()
            top_rows = top_policies_by_premium(n=10)
            monthly_rows = monthly_policy_starts()
            recon = verify_accounting_identity()
            mysql_live = True
        except Exception as exc:
            st.info(
                "MySQL Gold database is not connected yet (showing local Silver analytics preview below). "
                f"Configure `.env` with your team's MySQL credentials to enable live SQL queries. Details: `{exc}`"
            )

    if mysql_live:
        st.success("Connected to live Gold MySQL Warehouse")
        if isinstance(recon, dict):
            st.write("**Gold Reconciliation Check**")
            st.json(recon)

        g1, g2 = st.columns(2)
        with g1:
            st.write("**Premium Summary by Region (MySQL)**")
            st.dataframe(pd.DataFrame(reg_rows))
        with g2:
            st.write("**Policy Type Premium Breakdown (MySQL)**")
            st.dataframe(pd.DataFrame(type_rows))

        g3, g4 = st.columns(2)
        with g3:
            st.write("**Top 10 Policies by Premium (MySQL)**")
            st.dataframe(pd.DataFrame(top_rows))
        with g4:
            st.write("**Monthly Policy Starts (MySQL)**")
            st.dataframe(pd.DataFrame(monthly_rows))
    elif not filtered_silver.empty:
        st.write("**Local Analytics Preview (Ready to Persist to Gold MySQL)**")
        p1, p2 = st.columns(2)
        with p1:
            st.write("**Premium Summary by Region**")
            reg_preview = (
                filtered_silver.groupby("source_region")["premium_amount"]
                .agg(["count", "sum", "mean", "max"])
                .round(2)
                .reset_index()
            )
            st.dataframe(reg_preview)
        with p2:
            st.write("**Policy Type Breakdown**")
            type_preview = (
                filtered_silver.groupby("policy_type")["premium_amount"]
                .agg(["count", "sum", "mean"])
                .round(2)
                .reset_index()
            )
            st.dataframe(type_preview)

        st.write("**Top 10 Policies by Premium**")
        top_cols = [c for c in ["policy_id", "customer_name", "source_region", "policy_type", "premium_amount", "start_date"] if c in filtered_silver.columns]
        st.dataframe(filtered_silver.sort_values("premium_amount", ascending=False)[top_cols].head(10))
    else:
        st.warning("Process at least one CSV in Tab 1 (or connect MySQL in `.env`) to view Gold Analytics.")
