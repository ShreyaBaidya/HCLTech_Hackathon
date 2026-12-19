"""
semantic_mapping.py
───────────────────
Optional AI-assisted column-name matching for PolicyFlow.

Uses the ``sentence-transformers`` library with the pretrained
``all-MiniLM-L6-v2`` model to compute cosine similarity between an
incoming column name and canonical attribute descriptions.

Design rules
────────────
* The model is loaded lazily on first call; nothing is imported at module level.
* The core pipeline (bronze.py + schema_mapping.py) must work without this module.
* Results are *suggestions* only.  schema_mapping.py controls whether to accept them.
* No mapping is auto-accepted when the score is below ``auto_accept_threshold``.
"""

from __future__ import annotations

from typing import Optional

# Module-level cache so the model is loaded at most once per process.
_model = None
_MODEL_NAME = "all-MiniLM-L6-v2"


def _get_model():
    """Load and cache the SentenceTransformer model."""
    global _model  # noqa: PLW0603
    if _model is None:
        from sentence_transformers import SentenceTransformer  # lazy import
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def _humanise(column_name: str) -> str:
    """
    Convert a raw column name to a space-separated natural phrase.

    ``HolderFullName``  → ``Holder Full Name``
    ``premium_amount``  → ``premium amount``
    ``Policy_Number``   → ``Policy Number``
    """
    import re
    # Insert spaces before uppercase letters that follow lowercase letters (camelCase)
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", column_name)
    # Replace underscores/hyphens/dots with spaces
    name = re.sub(r"[_\-.]", " ", name)
    return name.strip()


def suggest_mapping(
    source_column: str,
    description_index: dict[str, str],
    *,
    threshold: float = 0.50,
    auto_accept_threshold: float = 0.80,
) -> Optional[dict]:
    """
    Suggest a canonical target for *source_column* using semantic similarity.

    Parameters
    ----------
    source_column : str
        The raw column name from the incoming CSV.
    description_index : dict[str, str]
        {canonical_target: human_readable_description} from column_mapping.json.
    threshold : float
        Minimum cosine similarity to return any suggestion.
    auto_accept_threshold : float
        Score at or above which the suggestion may be accepted automatically
        by the caller (schema_mapping.py still decides).

    Returns
    -------
    dict or None
        ``{"target": str, "score": float, "auto_accept": bool}``
        or ``None`` when no candidate exceeds *threshold*.
    """
    try:
        model = _get_model()
    except Exception as exc:
        raise ImportError(
            f"Could not load sentence-transformers model '{_MODEL_NAME}': {exc}"
        ) from exc

    # Encode the source column name and all canonical descriptions.
    # We humanise the column name (split camelCase / underscores into words)
    # so the model receives natural-language tokens rather than opaque identifiers.
    targets      = list(description_index.keys())
    descriptions = list(description_index.values())

    source_phrase = _humanise(source_column)
    source_emb  = model.encode(source_phrase,  convert_to_tensor=True)
    desc_embs   = model.encode(descriptions,   convert_to_tensor=True)

    # Cosine similarities
    from sentence_transformers.util import cos_sim  # noqa: PLC0415
    scores = cos_sim(source_emb, desc_embs)[0]  # shape (n_targets,)

    best_idx   = int(scores.argmax())
    best_score = float(scores[best_idx])

    if best_score < threshold:
        return None

    return {
        "target":      targets[best_idx],
        "score":       round(best_score, 4),
        "auto_accept": best_score >= auto_accept_threshold,
    }


def suggest_all(
    source_columns: list[str],
    description_index: dict[str, str],
    *,
    threshold: float = 0.50,
    auto_accept_threshold: float = 0.80,
) -> list[dict]:
    """
    Batch version of ``suggest_mapping``.  Returns a list of suggestion dicts
    (one per source column); entries where no match was found are included with
    ``target=None``.
    """
    results = []
    for col in source_columns:
        try:
            suggestion = suggest_mapping(
                col,
                description_index,
                threshold=threshold,
                auto_accept_threshold=auto_accept_threshold,
            )
        except Exception as exc:  # noqa: BLE001
            suggestion = None
            print(f"[semantic_mapping] Error for column '{col}': {exc}")

        results.append({
            "source_column": col,
            "suggestion":    suggestion,
        })
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Quick smoke-test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    descriptions = {
        "policy_id":      "Unique identifier for the insurance policy",
        "customer_name":  "Full name of the customer or insured person",
        "premium_amount": "Annual or periodic premium amount paid by the customer",
        "start_date":     "Date the policy coverage begins or became effective",
    }

    test_cols = ["pol_ref", "holder_name", "yearly_cost", "coverage_begin", "mystery_col"]
    for col in test_cols:
        result = suggest_mapping(col, descriptions, threshold=0.3)
        if result:
            print(f"  '{col}' -> '{result['target']}'  score={result['score']:.3f}  "
                  f"auto_accept={result['auto_accept']}")
        else:
            print(f"  '{col}' -> no match above threshold")
