"""
anomaly_detection.py
--------------------
Standalone premium anomaly detection for the PolicyFlow project.

Algorithm
---------
Uses scikit-learn's IsolationForest, an unsupervised tree-based algorithm that
isolates observations by randomly selecting a feature and then randomly selecting
a split value between the max and min of that feature.  Anomalies are isolated in
fewer splits on average, so they receive lower anomaly scores.

Per-policy-type grouping
------------------------
Insurance premiums vary significantly by product line (Motor vs Property etc.).
Running a single global model would flag all Motor premiums as anomalies because
they differ from Property premiums -- not because they are individually suspicious.
The function therefore fits a separate IsolationForest for each policy_type group
(case-insensitive) that has at least `min_group_size` valid numeric premiums.
Records that belong to a group too small to model, or that have unparseable
premiums, are still returned with an informative flag value instead of being
dropped.

Output columns added
--------------------
anomaly_flag  : int   1 = anomalous, 0 = normal, -1 = not scored (bad/missing data)
anomaly_score : float raw IsolationForest decision_function score for scored rows,
                      NaN for unscored rows.
                      More negative == more anomalous. Scores near +0.5 are normal.

Nothing is deleted or modified.  The Silver-layer teammate receives every original
record plus two new columns.

Dependencies
------------
Python standard library, pandas, numpy, scikit-learn.
No LLM, no external API, no paid subscription.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_anomalies(
    df: pd.DataFrame,
    *,
    contamination: float = 0.05,
    min_group_size: int = 10,
    random_state: int = 42,
    policy_type_col: str = "policy_type",
    premium_col: str = "premium_amount",
) -> pd.DataFrame:
    """
    Detect premium anomalies in a mapped PolicyFlow DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        A DataFrame in the canonical PolicyFlow schema (output of map_schema or
        any downstream layer).  Values in ``premium_col`` may be raw strings
        from the Bronze/Silver layer; this function parses them internally.
    contamination : float, default 0.05
        Expected proportion of anomalies in the data (0.0 < contamination < 0.5).
        Passed directly to IsolationForest.  Increase for noisier datasets.
    min_group_size : int, default 10
        Minimum number of valid numeric records a policy_type group must have
        before an IsolationForest model is fitted for it.  Groups below this
        threshold are marked anomaly_flag = -1 (not scored).
    random_state : int, default 42
        Seed for IsolationForest reproducibility.
    policy_type_col : str, default "policy_type"
        Name of the policy type column.  Grouped case-insensitively.
    premium_col : str, default "premium_amount"
        Name of the premium column.  Values are parsed via ``_parse_premium``.

    Returns
    -------
    pd.DataFrame
        A copy of ``df`` with two new columns appended:
        - ``anomaly_flag``  (int):   1 = anomalous, 0 = normal, -1 = not scored
        - ``anomaly_score`` (float): IsolationForest decision_function score,
                                     NaN for unscored rows.

    Notes
    -----
    * The original DataFrame is never modified.
    * No rows are dropped.
    * Duplicate rows, missing values, and non-numeric premiums pass through
      unchanged with anomaly_flag = -1.
    * The function is safe to call on an empty DataFrame.
    """
    result = df.copy()
    result["anomaly_flag"]  = -1          # default: not scored
    result["anomaly_score"] = float("nan")

    if result.empty:
        return result

    # ------------------------------------------------------------------
    # 1. Parse premium_amount to float, record which rows are valid
    # ------------------------------------------------------------------
    parsed_premiums: pd.Series = result[premium_col].apply(_parse_premium)
    # Valid = successfully parsed AND strictly positive
    valid_mask: pd.Series = parsed_premiums.notna() & (parsed_premiums > 0)

    if valid_mask.sum() == 0:
        # Nothing to score
        return result

    # ------------------------------------------------------------------
    # 2. Normalise policy_type for grouping (case-insensitive, strip spaces)
    # ------------------------------------------------------------------
    if policy_type_col in result.columns:
        type_key: pd.Series = (
            result[policy_type_col]
            .fillna("")
            .str.strip()
            .str.upper()
        )
    else:
        # No policy_type column: treat everything as one group
        type_key = pd.Series(["ALL"] * len(result), index=result.index)

    # ------------------------------------------------------------------
    # 3. Fit one IsolationForest per group, score valid rows
    # ------------------------------------------------------------------
    for group_key, group_idx in _group_indices(type_key, valid_mask):
        n = len(group_idx)

        if n < min_group_size:
            # Not enough data for a reliable model; leave as not-scored (-1)
            _note(
                f"Group '{group_key}': only {n} valid premium(s) "
                f"(need >= {min_group_size}). Skipping model fit."
            )
            continue

        premiums_2d = parsed_premiums.loc[group_idx].values.reshape(-1, 1)

        # Clamp contamination so it never exceeds the fraction that is
        # logically possible given sample size (IsolationForest requires < 0.5)
        effective_contamination = min(contamination, 0.4999)

        model = IsolationForest(
            contamination=effective_contamination,
            random_state=random_state,
            n_estimators=100,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # suppress convergence noise
            model.fit(premiums_2d)

        # predict: -1 = anomaly, +1 = normal  -->  remap to 1 / 0
        predictions = model.predict(premiums_2d)         # shape (n,)
        scores      = model.decision_function(premiums_2d)  # shape (n,)

        flags = np.where(predictions == -1, 1, 0)        # 1 = anomaly

        result.loc[group_idx, "anomaly_flag"]  = flags
        result.loc[group_idx, "anomaly_score"] = scores

        n_anomalies = int(flags.sum())
        _note(
            f"Group '{group_key}': {n} records scored, "
            f"{n_anomalies} flagged as anomalous "
            f"(contamination={effective_contamination:.4f})"
        )

    return result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parse_premium(value: object) -> Optional[float]:
    """
    Parse a premium value to float.

    Handles:
    - Plain integers and decimals:  "1500", "854.14"
    - Comma-formatted numbers:      "1,932.27", "4,428.57"
    - GBP symbol with comma:        "£3,571.07"
    - Whitespace padding:           " 1500 "

    Returns None for empty strings, "ABC", negative results, and unparseable
    values.  Returns None (not 0.0) for zero so that zero premiums are
    excluded from model fitting (they represent missing data, not £0 policies).
    """
    if not isinstance(value, str):
        try:
            f = float(value)
            return f if f > 0 else None
        except (TypeError, ValueError):
            return None

    cleaned = value.strip()
    if not cleaned:
        return None

    # Strip currency symbols and thousands separators
    cleaned = cleaned.replace("\u00a3", "").replace(",", "").strip()

    try:
        f = float(cleaned)
        return f if f > 0 else None
    except ValueError:
        return None


def _group_indices(
    type_key: pd.Series,
    valid_mask: pd.Series,
) -> list[tuple[str, pd.Index]]:
    """
    For each unique normalised policy_type, return the index positions of
    valid rows belonging to that group.
    """
    result = []
    for key in type_key.unique():
        group_valid = valid_mask & (type_key == key)
        idx = group_valid[group_valid].index
        if len(idx) > 0:
            result.append((key, idx))
    return result


def _note(msg: str) -> None:
    from datetime import datetime, timezone
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[anomaly_detection {ts}] {msg}")
