"""Write each step's unique_predicates.json provenance table.

One row per original predicate, with columns:
    original_predicate   VG predicate after preprocessing and aliasing (key of the step's original map)
    previous_predicate   the predicate before this step (empty for the first table)
    current_predicate    the predicate after this step (value of the original map)
    lemmatized_verb      verb part of current_predicate
    positional_canon     positional part of current_predicate

The verb and positional parts are looked up by current_predicate in the
previous step's table. The lemma and positional steps pass `splits` with their
own (verb, positional) parse, which overrides the inherited values.
"""
import json
import os


def _load_prev_rows(prev_unique_path):
    """Load the previous step's unique_predicates.json (or [] if absent)."""
    if not prev_unique_path or not os.path.exists(prev_unique_path):
        return []
    with open(prev_unique_path) as f:
        return json.load(f)


def _build_prev_index(prev_rows, prev_unique_path):
    """Return {current_predicate: (lemmatized_verb, positional_canon)} from the previous table.

    Rows that share a current_predicate must agree; this is asserted.
    """
    index = {}
    for row in prev_rows:
        cur = row["current_predicate"]
        val = (row.get("lemmatized_verb", ""), row.get("positional_canon", ""))
        if cur in index:
            assert index[cur] == val, (
                f"Inconsistent verb/canon for current_predicate={cur!r} "
                f"in {prev_unique_path}: {index[cur]} != {val}"
            )
        else:
            index[cur] = val
    return index


def save_unique_predicates(
    orig_map: dict,
    output_path: str,
    *,
    prev_unique_path: str = None,
    splits: dict = None,
    desc: str = "unique predicates",
):
    """Build this step's unique_predicates.json, write it to output_path, and return the rows.

    orig_map is {original_predicate: current_predicate}. prev_unique_path is the
    previous step's table, or None for the first table. splits is an optional
    {current_predicate: (verb_part, positional_part)}; a non-empty part
    overrides the inherited value.
    """
    splits = splits or {}
    prev_rows = _load_prev_rows(prev_unique_path)
    prev_index = _build_prev_index(prev_rows, prev_unique_path)

    # A step's input predicate is the previous table's current_predicate for the same original.
    prev_current_by_original = {
        row["original_predicate"]: row["current_predicate"] for row in prev_rows
    }

    rows = []
    for original, current in orig_map.items():
        # Inherit the verb and positional parts by current_predicate.
        inherited_verb, inherited_canon = prev_index.get(current, ("", ""))
        lemmatized_verb = inherited_verb
        positional_canon = inherited_canon

        # The step's own parse overrides each non-empty part.
        if current in splits:
            split_verb, split_canon = splits[current]
            if split_verb:
                lemmatized_verb = split_verb
            if split_canon:
                positional_canon = split_canon

        rows.append({
            "original_predicate": original,
            "previous_predicate": prev_current_by_original.get(original, ""),
            "current_predicate": current,
            "lemmatized_verb": lemmatized_verb,
            "positional_canon": positional_canon,
        })

    with open(output_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\u2713 Saved {desc} ({len(rows):,} rows) \u2192 {output_path}")

    return rows
