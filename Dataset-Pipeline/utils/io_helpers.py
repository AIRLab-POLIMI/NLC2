"""I/O utilities: saving relationship DataFrames, top-50 stats, and predicate maps."""
import json
from tqdm import tqdm


_ARTIFACT_KEYS = frozenset({"M_TYPE", "mobjs", "ids"})


def reconstruct_relationships_json(rel_data, rel_df):
    """Reconstruct a relationships.json list with predicates replaced from rel_df.

    - Underscores in predicates are converted to spaces.
    - Subject/object dicts are shallow-copied and stripped of processing artefacts.
    - The 'names' list injected by sync_objects is removed from entities
      that already carry the original VG 'name' field.
    - All extra top-level keys on image dicts are preserved.
    """
    lookup = (
        rel_df
        .set_index(["image_id", "relationship_id"])["predicate"]
        .to_dict()
    )
    out = []
    for img in tqdm(rel_data, desc="Reconstructing relationships.json"):
        image_id = img["image_id"]
        new_rels = []
        for rel in img["relationships"]:
            new_rel = dict(rel)
            pred = lookup.get(
                (image_id, rel.get("relationship_id")), rel["predicate"]
            )
            new_rel["predicate"] = pred.replace("_", " ")
            for role in ("subject", "object"):
                entity = {k: v for k, v in new_rel[role].items()
                          if k not in _ARTIFACT_KEYS}
                if "name" in entity:
                    entity.pop("names", None)
                new_rel[role] = entity
            new_rels.append(new_rel)
        new_img = {k: v for k, v in img.items() if k != "relationships"}
        new_img["relationships"] = new_rels
        out.append(new_img)
    return out


def save_top50(rel_df, valid_object_ids, output_json, output_txt, label=""):
    """Save the 50 most frequent predicates over all relationships.

    Also prints their coverage over the relationships whose subject and object
    are both in valid_object_ids. Returns (pred_counts, top50_predicates, valid_rel_df).
    """
    valid_mask = (
        rel_df["subject_id"].isin(valid_object_ids) &
        rel_df["object_id"].isin(valid_object_ids)
    )
    valid_rel_df = rel_df[valid_mask].copy()
    print(f"Relationships with valid subj & obj : {len(valid_rel_df):,} / {len(rel_df):,}")

    pred_counts = rel_df["predicate"].value_counts()
    top50 = pred_counts.head(50).index.tolist()

    coverage_count = int(valid_rel_df["predicate"].isin(top50).sum())
    tag = f" ({label})" if label else ""
    print(f"\n\u2713 Top-50 predicates{tag} (ordered by frequency):")
    for rank, (pred, cnt) in enumerate(pred_counts.head(50).items(), 1):
        print(f"  {rank:2d}. {pred:<35s} {cnt:>8,}")

    print(f"\n\u2713 Relationships covered by top-50 : {coverage_count:,}")
    print(f"  Coverage over valid rels : {coverage_count / len(valid_rel_df) * 100:.2f}%")

    payload = [
        {"rank": rank, "predicate": pred, "count": int(pred_counts[pred])}
        for rank, pred in enumerate(top50, 1)
    ]
    with open(output_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\u2713 Saved top-50 JSON \u2192 {output_json}")

    with open(output_txt, "w") as f:
        f.write("\n".join(p.replace("_", " ") for p in top50))
    print(f"\u2713 Saved top-50 .txt  \u2192 {output_txt}")

    return pred_counts, top50, valid_rel_df


def compose_map(base_map: dict, step_map: dict) -> dict:
    """Compose two predicate maps.

    base_map  : {original_pred -> intermediate_pred}
    step_map  : {intermediate_pred -> target_pred}
    Returns   : {original_pred -> target_pred}

    Predicates absent from step_map are kept as-is (identity fallback).
    """
    return {orig: step_map.get(mid, mid) for orig, mid in base_map.items()}


def save_json(obj, path, desc=""):
    """Dump obj as JSON to path, optionally printing a confirmation line."""
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    if desc:
        print(f"\u2713 Saved {desc} \u2192 {path}")
