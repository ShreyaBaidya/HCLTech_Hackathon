"""
schema_mapping.py
─────────────────
Schema mapping layer for PolicyFlow.

Responsibilities
────────────────
* Load canonical attributes and known aliases from config/column_mapping.json.
* Normalise headers (strip whitespace, punctuation, lowercase).
* Exact alias matching first; fall back to difflib fuzzy matching.
* Detect ambiguous mappings (two candidates within ambiguity_threshold of each other).
* Prevent silent many-to-one collisions (two source columns → same target).
* Reconstruct records in canonical column order.
* Add empty columns for any missing canonical fields (no data fabrication).
* Preserve and report unmapped source columns.
* Attach source_file, source_region, csv_line, and batch_id from metadata.
* Produce a per-column mapping report (source, target, method, similarity).
* Optionally call semantic_mapping.py when fuzzy matching is insufficient.

Returns the mapped DataFrame and the mapping report list.
"""

import json
import re
import string
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

import pandas as pd

PROJECT_ROOT   = Path(__file__).resolve().parent
CONFIG_PATH    = PROJECT_ROOT / "config" / "column_mapping.json"

# Columns added by the Bronze layer or by the mapper – not sourced from the CSV
_INJECTED_COLS = {"csv_line", "batch_id", "source_file", "source_region"}


# ─────────────────────────────────────────────────────────────────────────────
# Config loading
# ─────────────────────────────────────────────────────────────────────────────

def _load_config() -> dict:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"column_mapping.json not found at {CONFIG_PATH}")
    with CONFIG_PATH.open(encoding="utf-8") as fh:
        return json.load(fh)


# ─────────────────────────────────────────────────────────────────────────────
# Header normalisation
# ─────────────────────────────────────────────────────────────────────────────

_PUNCT_RE = re.compile(r"[^a-z0-9]")

def _normalise(name: str) -> str:
    """Lowercase, remove all non-alphanumeric characters."""
    return _PUNCT_RE.sub("", name.strip().lower())


# ─────────────────────────────────────────────────────────────────────────────
# Build lookup tables from config
# ─────────────────────────────────────────────────────────────────────────────

def _build_alias_index(config: dict) -> dict[str, str]:
    """
    Return {normalised_alias: canonical_target} for every alias in config.
    """
    index: dict[str, str] = {}
    for target, spec in config["mappings"].items():
        for alias in spec.get("aliases", []):
            norm = _normalise(alias)
            if norm in index and index[norm] != target:
                # Config conflict – last writer wins; flag in log
                print(f"[schema_mapping] WARNING: alias '{alias}' maps to both "
                      f"'{index[norm]}' and '{target}' in config. Using '{target}'.")
            index[norm] = target
    return index


def _build_description_index(config: dict) -> dict[str, str]:
    """Return {canonical_target: description} for semantic matching."""
    return {
        target: spec.get("description", target)
        for target, spec in config["mappings"].items()
    }


# ─────────────────────────────────────────────────────────────────────────────
# Fuzzy matching (difflib)
# ─────────────────────────────────────────────────────────────────────────────

def _fuzzy_ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def _fuzzy_match(
    norm_source: str,
    alias_index: dict[str, str],
    threshold: float,
    ambiguity_gap: float,
) -> tuple[Optional[str], float, str]:
    """
    Find the best alias match using difflib.

    Returns (target, score, status) where status is one of:
      "fuzzy_match", "ambiguous", "no_match".
    """
    scores: list[tuple[float, str]] = []  # (score, alias)
    for alias_norm in alias_index:
        score = _fuzzy_ratio(norm_source, alias_norm)
        scores.append((score, alias_norm))

    scores.sort(reverse=True)
    best_score, best_alias = scores[0]

    if best_score < threshold:
        return None, best_score, "no_match"

    # Ambiguity check: is the second-best candidate almost as good?
    if len(scores) > 1:
        second_score = scores[1][0]
        if second_score >= threshold and (best_score - second_score) <= ambiguity_gap:
            # Both candidates plausible – report ambiguity, still use best
            return alias_index[best_alias], best_score, "ambiguous"

    return alias_index[best_alias], best_score, "fuzzy_match"


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def map_schema(
    df: pd.DataFrame,
    metadata: dict,
    *,
    use_semantic: bool = True,
) -> tuple[pd.DataFrame, list[dict]]:
    """
    Map a Bronze-layer DataFrame to the canonical PolicyFlow schema.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame from ``bronze.ingest_csv``.  Must contain ``csv_line``
        and ``batch_id`` columns added by the Bronze layer.
    metadata : dict
        Metadata dict returned by ``bronze.ingest_csv``.
    use_semantic : bool
        When True, attempt semantic matching via ``semantic_mapping.py`` for
        columns that could not be matched by exact or fuzzy methods.
        Falls back gracefully if the library is unavailable.

    Returns
    -------
    mapped_df : pd.DataFrame
        Records in canonical column order.
    mapping_report : list[dict]
        One entry per source column describing how it was mapped.
    """
    config         = _load_config()
    canonical_cols = config["canonical_columns"]
    alias_index    = _build_alias_index(config)
    desc_index     = _build_description_index(config)

    fuzzy_threshold  = config["fuzzy_matching"]["threshold"]
    ambiguity_gap    = config["fuzzy_matching"]["ambiguity_threshold"]

    source_file   = metadata.get("source_file", "")
    source_region = metadata.get("source_region", "")
    batch_id      = metadata.get("batch_id", "")

    # Source columns excluding the ones we injected ourselves
    source_cols = [c for c in df.columns if c not in _INJECTED_COLS]

    mapping_report: list[dict] = []
    rename_map:     dict[str, str] = {}  # source_col → canonical_col
    target_claimed: dict[str, str] = {}  # canonical_col → first source_col that claimed it

    for src_col in source_cols:
        norm_src = _normalise(src_col)
        entry = {
            "source_column":  src_col,
            "target_column":  None,
            "match_method":   "unmatched",
            "similarity":     0.0,
            "conflict":       None,
            "notes":          "",
        }

        # 1. Exact alias match
        if norm_src in alias_index:
            target = alias_index[norm_src]
            entry.update(target_column=target, match_method="exact", similarity=1.0)

        else:
            # 2. Fuzzy match
            target, score, status = _fuzzy_match(
                norm_src, alias_index, fuzzy_threshold, ambiguity_gap
            )
            if target and status == "fuzzy_match":
                # Unambiguous fuzzy hit – accept it.
                entry.update(
                    target_column=target,
                    match_method="fuzzy_match",
                    similarity=round(score, 4),
                )
            elif target and status == "ambiguous":
                # Two candidates are too close to call automatically.
                # Flag for human review; do NOT map the column.
                entry.update(
                    target_column=None,
                    match_method="review_required",
                    similarity=round(score, 4),
                    notes=(
                        f"Ambiguous fuzzy match: best score={score:.4f} but gap to "
                        f"second candidate is <= {ambiguity_gap}. Manual review required."
                    ),
                )
            else:
                # 3. Semantic match (optional) – suggestions only.
                if use_semantic:
                    sem_target, sem_score, sem_auto = _try_semantic(
                        src_col, desc_index, config
                    )
                    if sem_target and sem_auto:
                        # Score is above auto_accept_threshold – accept.
                        entry.update(
                            target_column=sem_target,
                            match_method="semantic",
                            similarity=round(sem_score, 4),
                        )
                    elif sem_target:
                        # Score is above detection threshold but below auto-accept.
                        # Return as review_required; do NOT map the column.
                        entry.update(
                            target_column=None,
                            match_method="review_required",
                            similarity=round(sem_score, 4),
                            notes=(
                                f"Semantic suggestion: '{sem_target}' "
                                f"(score={sem_score:.4f}) is below auto-accept "
                                f"threshold. Manual review required."
                            ),
                        )

        # Collision guard: prevent two source columns from silently targeting
        # the same canonical field.
        if entry["target_column"]:
            tgt = entry["target_column"]
            if tgt in target_claimed:
                entry["conflict"] = (
                    f"Collision: '{target_claimed[tgt]}' already maps to '{tgt}'. "
                    f"'{src_col}' will be kept as unmapped to avoid overwrite."
                )
                entry["target_column"] = None
                entry["match_method"]  = "collision"
                _log(f"COLLISION: '{src_col}' and '{target_claimed[tgt]}' "
                     f"both map to '{tgt}'. Keeping original mapping.")
            else:
                target_claimed[tgt] = src_col
                rename_map[src_col] = tgt

        mapping_report.append(entry)

    # ── Build the mapped DataFrame ─────────────────────────────────────────
    working = df.copy()

    # Rename matched columns
    working = working.rename(columns=rename_map)

    # Identify unmapped source columns (not renamed, not injected)
    renamed_sources = set(rename_map.keys())
    unmapped_sources = [
        c for c in source_cols
        if c not in renamed_sources
    ]
    if unmapped_sources:
        _log(f"Unmapped columns (preserved as-is): {unmapped_sources}")

    # Add any missing canonical columns with empty strings
    for col in canonical_cols:
        if col not in working.columns:
            working[col] = ""

    # Fill injected metadata columns
    working["source_file"]   = source_file
    working["source_region"] = source_region
    # csv_line and batch_id are already present from Bronze layer

    # Reorder: canonical columns first, then any unmapped source columns
    ordered_cols = canonical_cols + [
        c for c in unmapped_sources if c in working.columns
    ]
    mapped_df = working[ordered_cols]

    _log(
        f"Mapped '{source_file}' | matched={len(rename_map)} "
        f"| unmapped={len(unmapped_sources)} | rows={len(mapped_df)}"
    )
    return mapped_df, mapping_report


# ─────────────────────────────────────────────────────────────────────────────
# Semantic matching shim (lazy import)
# ─────────────────────────────────────────────────────────────────────────────

def _try_semantic(
    src_col: str,
    desc_index: dict[str, str],
    config: dict,
) -> tuple[Optional[str], float, bool]:
    """
    Attempt a semantic match using semantic_mapping.py.
    Returns (target, score, auto_accept) or (None, 0.0, False) on any failure.
    auto_accept is True only when the score >= auto_accept_threshold from config.
    """
    try:
        from semantic_mapping import suggest_mapping  # noqa: PLC0415
        threshold = config["semantic_matching"]["threshold"]
        result    = suggest_mapping(src_col, desc_index, threshold=threshold)
        if result:
            return result["target"], result["score"], result["auto_accept"]
    except Exception as exc:  # noqa: BLE001
        _log(f"Semantic matching unavailable for '{src_col}': {exc}")
    return None, 0.0, False


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _log(msg: str) -> None:
    from datetime import datetime, timezone
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[schema_mapping {ts}] {msg}")


# ─────────────────────────────────────────────────────────────────────────────
# Quick smoke-test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from bronze import ingest_csv

    sample = PROJECT_ROOT / "data" / "input" / "Scotland_Policies - Copy.csv"
    df, meta = ingest_csv(sample, "Scotland")
    mapped, report = map_schema(df, meta)

    print(f"\nMapped columns : {list(mapped.columns)}")
    print(f"\nMapping report:")
    for row in report:
        print(f"  {row['source_column']:25s} -> {str(row['target_column']):20s} "
              f"[{row['match_method']}  {row['similarity']:.2f}]")
