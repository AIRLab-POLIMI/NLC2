"""Clean the raw VG annotations and build the relationships DataFrame for VG_analysis.py.

Applies the object and predicate aliases read from the dataset folder
(object_alias.txt, predicate_alias.txt), merges duplicate boxes, collects the
ids of objects in object_list.txt, and builds rel_df with one row per
relationship. Relationship objects missing from objects.json are not added
(the pipeline's preprocess adds them).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
from tqdm import tqdm

OBJECT_ALIAS_FILE="object_alias.txt"
ALIAS_FILE="predicate_alias.txt"
OBJECT_LIST_FILE="object_list.txt"
from .vg150_helpers import (
    make_alias_dict, make_list,
    preprocess_object_labels, preprocess_predicates,
    merge_duplicate_boxes, obj_rel_cross_check, sentence_preprocess,
)


def build_valid_object_ids(obj_data, obj_list):
    """Return the ids of objects with at least one name in obj_list."""
    obj_list_set = set(obj_list)
    valid_object_ids = set()
    for img in tqdm(obj_data, desc="Building valid_object_ids"):
        for obj in img["objects"]:
            for name in obj["names"]:
                if name in obj_list_set:
                    for oid in obj["ids"]:
                        valid_object_ids.add(oid)
                    break
    print(f"\n✓ valid_object_ids: {len(valid_object_ids):,} entries")
    return valid_object_ids


def build_rel_df(rel_data):
    """Return a DataFrame with one row per relationship."""
    def _name(entity):
        # preprocess_object_labels cleans only obj_data, so clean these names too.
        # Lemma and positional analyses parse them with spaCy, where stray
        # punctuation adds tokens.
        if "name" in entity:
            raw = entity["name"]
        else:
            names = entity.get("names", [])
            if isinstance(names, list):
                raw = names[0] if names else ""
            else:
                raw = str(names)
        return " ".join(sentence_preprocess(raw).split())

    rows = []
    for img in tqdm(rel_data, desc="Building rel_df"):
        image_id = img["image_id"]
        for rel in img["relationships"]:
            subj = rel["subject"]
            obj  = rel["object"]
            rows.append({
                "image_id":        image_id,
                "relationship_id": rel.get("relationship_id"),
                "subject_id":      subj["object_id"],
                "subject_name":    _name(subj),
                "predicate":       rel["predicate"],
                "object_id":       obj["object_id"],
                "object_name":     _name(obj),
            })

    rel_df = pd.DataFrame(rows)
    print(f"\n✓ rel_df: {len(rel_df):,} rows × {rel_df.shape[1]} columns")
    return rel_df


def preprocess(obj_data=None, rel_data=None, base=None):
    """Clean obj_data and rel_data in place; return them with rel_df and valid_object_ids."""

    obj_alias_dict, _ = make_alias_dict(base / OBJECT_ALIAS_FILE)
    pred_alias_dict, _ = make_alias_dict(base / ALIAS_FILE)
    obj_list           = make_list(base / OBJECT_LIST_FILE)

    print(f"  Object aliases : {len(obj_alias_dict):,}")
    print(f"  Pred aliases   : {len(pred_alias_dict):,}")
    print(f"  Object list    : {len(obj_list):,}")


    print("Preprocessing object labels …")
    preprocess_object_labels(obj_data, alias_dict=obj_alias_dict)

    print("Preprocessing predicates …")
    preprocess_predicates(rel_data, alias_dict=pred_alias_dict)

    merge_duplicate_boxes(obj_data)
    obj_rel_cross_check(obj_data, rel_data)

    valid_object_ids = build_valid_object_ids(obj_data, obj_list)
    rel_df = build_rel_df(rel_data)

    return obj_data, rel_data, rel_df, valid_object_ids

