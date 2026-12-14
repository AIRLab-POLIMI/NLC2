"""Load a VG150 scene-graph file produced by vg_to_roidb.py into a Dataset150.

A VG150 dataset folder holds:
  * VG-SGG.h5          boxes, labels, relationships, predicates and per-image
                       index ranges, filtered as the SGG models see them
                       (150 objects, 50 predicates, small-box filter,
                       duplicate-box merge, self-relationship filter).
  * VG-SGG-dicts.json  idx_to_label and idx_to_predicate vocabularies.

Statistics are computed from the .h5 itself, so they describe exactly what the
models train on.

h5 layout (vg_to_roidb.py):
  labels            (num_boxes, 1)  1-based index into idx_to_label
  relationships     (num_rels, 2)   global box indices [subject, object]
  predicates        (num_rels, 1)   1-based index into idx_to_predicate
  img_to_first_box / img_to_last_box   (num_images,) inclusive, -1 = no boxes
  img_to_first_rel / img_to_last_rel   (num_images,) inclusive, -1 = no relationships
  split             (num_images,)   0 = train, 1 = val, 2 = test
"""
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .classes import Dataset150

SPLITS = {"train": 0, "val": 1, "test": 2}


def _vocab(idx_to_name: dict) -> np.ndarray:
    """``{"1": "airplane", ...}`` -> array with ``arr[idx] = name`` (``arr[0]`` = background)."""
    arr = np.empty(max(int(k) for k in idx_to_name) + 1, dtype=object)
    arr[0] = "__background__"
    for k, v in idx_to_name.items():
        arr[int(k)] = v
    return arr


def _owner(first: np.ndarray, last: np.ndarray, n_items: int) -> np.ndarray:
    """Image index owning each box / relationship (-1 if no image range covers it)."""
    owner = np.full(n_items, -1, dtype=np.int64)
    for i in np.flatnonzero(first >= 0):
        owner[first[i]:last[i] + 1] = i
    return owner


def load_image_ids(imdb_path: Path) -> np.ndarray:
    """Real VG image ids for the .h5 rows, from ``imdb_1024.h5`` (aligned with valid_idx)."""
    with h5py.File(imdb_path, "r") as f:
        return f["image_ids"][:].astype(np.int64)


def count_raw_relationships(relationships_path: Path) -> int:
    """Number of relationships in a raw VG ``relationships.json`` (slow: loads the whole file)."""
    with open(relationships_path, "r", encoding="utf-8") as f:
        rel_data = json.load(f)
    return sum(len(img["relationships"]) for img in rel_data)


def load_vg150_dataset(
    folder_path: Path,
    h5_name: str = "VG-SGG.h5",
    dicts_name: str = "VG-SGG-dicts.json",
    map_name: str = "predicate_original_map.json",
    split: str = "all",
    image_ids: np.ndarray | None = None,
) -> Dataset150:
    """Load h5_name and dicts_name from `folder` into a Dataset150.

    map_name ({original predicate: current predicate}) becomes dataset.mapping
    when the folder has one, else None. `split` keeps one split ("train", "val",
    "test") or all images ("all"). `image_ids` (from load_image_ids) replaces the
    row index with the VG image id when its length matches the .h5.
    """
    folder_path = Path(folder_path)

    with open(folder_path / dicts_name, "r") as f:
        dicts = json.load(f)
    obj_vocab = _vocab(dicts["idx_to_label"])
    pred_vocab = _vocab(dicts["idx_to_predicate"])

    with h5py.File(folder_path / h5_name, "r") as f:
        labels = f["labels"][:].reshape(-1).astype(np.int64)
        rel_boxes = f["relationships"][:].astype(np.int64)
        predicates = f["predicates"][:].reshape(-1).astype(np.int64)
        first_box, last_box = f["img_to_first_box"][:], f["img_to_last_box"][:]
        first_rel, last_rel = f["img_to_first_rel"][:], f["img_to_last_rel"][:]
        split_flags = f["split"][:].reshape(-1)

    num_images = len(split_flags)
    box_img = _owner(first_box, last_box, len(labels))
    rel_img = _owner(first_rel, last_rel, len(predicates))

    if image_ids is None:
        image_ids = np.arange(num_images)
    elif len(image_ids) != num_images:
        print(f"  WARNING: {len(image_ids):,} image ids for {num_images:,} h5 images "
              f"— falling back to the h5 row index as image_id.")
        image_ids = np.arange(num_images)

    subj_box, obj_box = rel_boxes[:, 0], rel_boxes[:, 1]

    relationships = pd.DataFrame({
        "image_idx":     rel_img,
        "image_id":      image_ids[rel_img],
        "split":         split_flags[rel_img],
        "subject_box":   subj_box,
        "object_box":    obj_box,
        "subject_label": labels[subj_box],
        "object_label":  labels[obj_box],
        "subject_name":  obj_vocab[labels[subj_box]],
        "predicate":     pred_vocab[predicates],
        "object_name":   obj_vocab[labels[obj_box]],
    })

    objects = pd.DataFrame({
        "image_idx": box_img,
        "image_id":  image_ids[box_img],
        "split":     split_flags[box_img],
        "box":       np.arange(len(labels)),
        "label":     labels,
        "name":      obj_vocab[labels],
    })

    images = pd.DataFrame({
        "image_idx": np.arange(num_images),
        "image_id":  image_ids,
        "split":     split_flags,
        "num_boxes": np.bincount(box_img[box_img >= 0], minlength=num_images),
        "num_relationships": np.bincount(rel_img[rel_img >= 0], minlength=num_images),
    })

    # Sanity checks: every rel/box belongs to an image, and a relationship's
    # boxes belong to the same image as the relationship itself.
    info = {
        "h5_images": num_images,
        "h5_boxes": len(labels),
        "h5_relationships": len(predicates),
        "h5_orphan_boxes": int((box_img < 0).sum()),
        "h5_orphan_relationships": int((rel_img < 0).sum()),
        "h5_cross_image_relationships": int(
            ((box_img[subj_box] != rel_img) | (box_img[obj_box] != rel_img)).sum()
        ),
        "h5_self_relationships": int((subj_box == obj_box).sum()),
    }

    problems = {k: v for k, v in info.items() if k not in ("h5_images", "h5_boxes", "h5_relationships") and v}
    if problems:
        print(f"  WARNING: {folder_path.name}: unexpected h5 content {problems}")

    # Rows outside every image range cannot be attributed to an image: drop them
    # (they are counted in ``info`` above and should be 0 for a healthy file).
    relationships = relationships[rel_img >= 0].reset_index(drop=True)
    objects = objects[box_img >= 0].reset_index(drop=True)

    if split != "all":
        flag = SPLITS[split]
        relationships = relationships[relationships["split"] == flag].reset_index(drop=True)
        objects = objects[objects["split"] == flag].reset_index(drop=True)
        images = images[images["split"] == flag].reset_index(drop=True)
        if images.empty:
            print(f"  WARNING: no images with split == {flag} ({split}) in {folder_path / h5_name}")

    dataset = Dataset150()
    dataset.name = folder_path.name
    dataset.relationships = relationships
    dataset.objects = objects
    dataset.images = images
    dataset.predicate_list = [p for p in pred_vocab[1:] if p is not None]
    dataset.object_list = [o for o in obj_vocab[1:] if o is not None]
    dataset.info = info

    map_path = folder_path / map_name
    if map_path.is_file():
        with open(map_path, "r", encoding="utf-8") as f:
            dataset.mapping = json.load(f)
    else:
        dataset.mapping = None

    print(f"  ✓ {dataset.name}: {len(images):,} images, {len(objects):,} boxes, "
          f"{len(relationships):,} relationships (split={split})")
    return dataset


def find_vg150_folders(base_folder: Path, h5_name: str, dicts_name: str) -> list[Path]:
    """Every folder under ``base_folder`` (itself included) holding both files, sorted."""
    base_folder = Path(base_folder)
    return sorted({p.parent for p in base_folder.rglob(h5_name) if (p.parent / dicts_name).is_file()})
