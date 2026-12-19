"""
gold.pipeline – End-to-end Gold layer orchestration.

Ties Bronze ingestion → Silver cleaning → Gold MySQL loading into one
callable so the entire pipeline can be run from a single entry point.

Usage (from the repo root):

    python -c "
    from gold.pipeline import run_gold_pipeline
    run_gold_pipeline()
    "

Or from a Streamlit page:

    from gold.pipeline import run_gold_pipeline
    result = run_gold_pipeline(input_dir='data/input')
    st.json(result['gold_load'])

This module does NOT start any servers or block; it runs synchronously and
returns when all data has been committed to MySQL.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Default regional file mapping (mirrors silver/pipeline.py constants)
_REGIONAL_FILES = [
    ("England_Policies.csv", "England"),
    ("Scotland_Policies.csv", "Scotland"),
    ("Wales_Policies.csv", "Wales"),
]

_DEFAULT_INPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "input"


def run_gold_pipeline(
    input_dir: str | Path | None = None,
    use_semantic: bool = False,
    conn=None,
) -> dict:
    """
    Run Bronze → Silver → Gold for every regional CSV in *input_dir*.

    Parameters
    ----------
    input_dir : path-like, optional
        Directory containing the regional CSV files.
        Defaults to ``data/input/`` relative to the repository root.
    use_semantic : bool
        Pass to schema_mapping.map_schema's ``use_semantic`` flag.
        Requires sentence-transformers; defaults to False.
    conn : PyMySQL connection, optional
        When None a fresh connection is opened.

    Returns
    -------
    dict with keys:
        silver_result   dict  – the full run_silver_pipeline() return dict
        gold_load       dict  – the load_silver_to_gold() return dict
        input_files     list  – paths of CSV files actually processed
        skipped_files   list  – paths of CSV files that were not found
    """
    from bronze import ingest_csv
    from schema_mapping import map_schema
    from silver.pipeline import run_silver_pipeline
    from gold.loader import load_silver_to_gold

    directory = Path(input_dir).resolve() if input_dir else _DEFAULT_INPUT_DIR

    collected_batches = []
    input_files: list[str] = []
    skipped_files: list[str] = []

    for filename, region in _REGIONAL_FILES:
        path = directory / filename
        if not path.exists():
            logger.warning("Regional CSV not found, skipping: %s", path)
            skipped_files.append(str(path))
            continue

        logger.info("Bronze ingestion: %s (%s)", filename, region)
        df, metadata = ingest_csv(path, region)
        mapped_df, _report = map_schema(df, metadata, use_semantic=use_semantic)
        collected_batches.append((mapped_df, metadata))
        input_files.append(str(path))

    if not collected_batches:
        logger.warning(
            "No regional CSVs found in %s. "
            "Place England_Policies.csv, Scotland_Policies.csv, "
            "Wales_Policies.csv there and re-run.",
            directory,
        )
        return {
            "silver_result": {},
            "gold_load": {},
            "input_files": input_files,
            "skipped_files": skipped_files,
        }

    logger.info("Running Silver pipeline over %d batch(es)…", len(collected_batches))
    silver_result = run_silver_pipeline(collected_batches)

    meta = silver_result["silver_metadata"]
    logger.info(
        "Silver complete | input=%d valid=%d rejected=%d",
        meta.get("input_record_count", 0),
        meta.get("final_silver_record_count", 0),
        meta.get("total_rejected_record_count", 0),
    )

    logger.info("Loading into Gold (MySQL)…")
    gold_load = load_silver_to_gold(silver_result, conn=conn)
    logger.info(
        "Gold load complete | valid_inserted=%d rejected_inserted=%d batch_logs=%d",
        gold_load["valid_inserted"],
        gold_load["rejected_inserted"],
        gold_load["batch_logs_inserted"],
    )

    return {
        "silver_result": silver_result,
        "gold_load": gold_load,
        "input_files": input_files,
        "skipped_files": skipped_files,
    }


def run_gold_from_silver_result(silver_result: dict, conn=None) -> dict:
    """
    Load an already-computed Silver result into Gold.

    Use this when you have called ``run_silver_pipeline()`` yourself and
    want to push the result to MySQL without re-running the Silver pipeline.

    Parameters
    ----------
    silver_result : dict
        Return value of ``silver.pipeline.run_silver_pipeline()``.
    conn : PyMySQL connection, optional

    Returns
    -------
    dict  – the load_silver_to_gold() return dict.
    """
    from gold.loader import load_silver_to_gold
    return load_silver_to_gold(silver_result, conn=conn)
