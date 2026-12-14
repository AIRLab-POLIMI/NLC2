"""Clean the raw VG annotations and build the base relationships DataFrame.

Adds relationship objects missing from objects.json, applies the object and
predicate aliases, merges duplicate boxes, collects the ids of objects whose
label is in the object list, and builds rel_df with one row per relationship.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
from tqdm import tqdm

from utils.vg150_helpers import (
    make_alias_dict, make_list,
    sync_objects, preprocess_object_labels, preprocess_predicates,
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
        # The lemma and positional steps parse them with spaCy, where stray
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


def preprocess(obj_data, rel_data, object_alias_file, alias_file, object_list_file):
    """Clean obj_data and rel_data in place; return them with rel_df and valid_object_ids."""

    obj_alias_dict, _ = make_alias_dict(object_alias_file)
    pred_alias_dict, _ = make_alias_dict(alias_file)
    obj_list           = make_list(object_list_file)

    print(f"  Object aliases : {len(obj_alias_dict):,}")
    print(f"  Pred aliases   : {len(pred_alias_dict):,}")
    print(f"  Object list    : {len(obj_list):,}")

    sync_objects(obj_data, rel_data)

    print("Preprocessing object labels …")
    preprocess_object_labels(obj_data, alias_dict=obj_alias_dict)

    print("Preprocessing predicates …")
    preprocess_predicates(rel_data, alias_dict=pred_alias_dict)

    merge_duplicate_boxes(obj_data)
    obj_rel_cross_check(obj_data, rel_data)

    valid_object_ids = build_valid_object_ids(obj_data, obj_list)
    rel_df = build_rel_df(rel_data)

    return obj_data, rel_data, rel_df, valid_object_ids

