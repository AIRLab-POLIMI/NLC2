"""Normalization step (N): lowercase predicates, remove punctuation, and join words with underscores."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import re
import string

import pandas as pd


from utils.io_helpers import reconstruct_relationships_json, save_top50, save_json


# ASCII punctuation except "-" and "_", which separate words and become "_" below.
_PUNCT_RE = re.compile(
    f"[{re.escape(''.join(c for c in string.punctuation if c not in '-_'))}]"
)


def normalize_predicates(series: pd.Series) -> pd.Series:
    """Lowercase, remove punctuation, and join words with single underscores.

    Punctuation is removed first, so "grey." and "man's" become "grey" and "mans".
    """
    return (
        series
        .str.lower()
        .str.strip()
        .str.replace(_PUNCT_RE, "", regex=True)
        .str.replace(r"\s+", "_", regex=True)
        .str.replace(r"-+",   "_", regex=True)
        .str.replace(r"_+",   "_", regex=True)
        .str.strip("_")
    )


def normalize(obj_data=None, rel_data=None, rel_df=None, valid_object_ids=None, output_dir=None, output_file=None, top50_json=None, top50_txt=None, orig_map_file=None):
    """Normalize the predicates of rel_df and write the step's outputs.

    Returns (norm_rel_df, norm_orig_map, valid_object_ids).
    """
    os.makedirs(output_dir, exist_ok=True)

    norm_rel_df = rel_df.copy()
    norm_rel_df["predicate"] = normalize_predicates(norm_rel_df["predicate"])
    print(f"✓ norm_rel_df: {len(norm_rel_df):,} rows")
    print(f"  Unique predicates after normalisation: {norm_rel_df['predicate'].nunique():,}")

    # Original -> normalized predicate; later steps compose their maps onto it.
    norm_orig_map = dict(zip(rel_df["predicate"], norm_rel_df["predicate"]))

    save_top50(norm_rel_df, valid_object_ids, top50_json, top50_txt, label="norm")

    norm_rel_data = reconstruct_relationships_json(rel_data, norm_rel_df)
    with open(output_file, "w") as f:
        json.dump(norm_rel_data, f)
    print(f"✓ Saved normalised relationships.json → {output_file}")

    save_json(norm_orig_map, orig_map_file, desc="original→norm map")

    return norm_rel_df, norm_orig_map, valid_object_ids