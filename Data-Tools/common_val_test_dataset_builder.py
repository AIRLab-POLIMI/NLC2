#!/usr/bin/env python3
"""Build VG-SGG-Val_Test.h5 for each dataset: its own train/val rows plus a common test set.

The source VG-SGG.h5 files must already use the split codes 0=train, 1=val,
2=test, with the same test rows as the reference. For each dataset folder, the
output keeps splits 0 and 1 unchanged and replaces split 2, at the same image
rows, with the reference test annotations filtered to the keep-list predicates.
Reference predicate ids are mapped into each dataset's vocabulary through its
predicate_original_map.json, if present. Image rows are never moved, because
the SGG loader pairs H5 row i with image_data.json entry i.
"""

import argparse
import json
import sys
import traceback
import warnings
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np


# Split codes
SPLIT_TRAIN = 0
SPLIT_VAL   = 1
SPLIT_TEST  = 2

p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
p.add_argument(
    "--base_folder", default=None,
    help="Folder containing dataset subdirectories to process. "
            "Optional if --vg_baseline_folder is given."
)
p.add_argument(
    "--vg_baseline_folder", default=None,
    help="Optional path to a self-contained baseline folder (its own h5 + "
            "dict) to process together with the discovered variant folders, "
            "mirroring vg_to_roidb_folder.py. May be a single folder, or a "
            "comma-separated list of folders."
)
p.add_argument(
    "--reference_h5", required=True,
    help="Path to the reference .h5 (source of the common test split)."
)
p.add_argument(
    "--reference_dict", required=True,
    help="Path to the reference dict JSON (idx_to_predicate)."
)
p.add_argument(
    "--keep_predicates_txt", required=True,
    help="Path to the predicates_intersection.txt file (canonical names)."
)
p.add_argument(
    "--h5_name", default="VG-SGG.h5",
    help="Source h5 filename inside each dataset folder."
)
p.add_argument(
    "--dict_name", default="VG-SGG-dicts.json",
    help="Dict JSON filename inside each dataset folder."
)
p.add_argument(
    "--pred_map_name", default="predicate_original_map.json",
    help="Optional per-dataset predicate-alias map filename. "
            "Treated as absent if not present in the folder."
)
p.add_argument(
    "--output_filename", default="VG-SGG-Val_Test.h5",
    help="Filename for the combined output h5 (written inside each folder)."
)
p.add_argument(
    "--results_file", default="common_val_test_results.json",
    help="Name of the JSON file (inside base_folder) where per-dataset "
            "results are accumulated."
)

# I/O helpers

def load_h5(path):
    with h5py.File(path, 'r') as f:
        return {k: f[k][:] for k in f.keys()}


def load_dict(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        d = json.load(f)
    if 'idx_to_predicate' not in d:
        raise KeyError(f"'idx_to_predicate' not found in {json_path}")
    idx_to_pred = {int(k): v.strip().lower() for k, v in d['idx_to_predicate'].items()}
    pred_to_idx = {v: k for k, v in idx_to_pred.items()}
    return idx_to_pred, pred_to_idx


def load_predicate_txt(txt_path):
    """Parse the keep-predicates txt: each line's first token is the canonical name."""
    keep_names = set()
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            tokens = [t.strip().rstrip(',').strip().lower()
                      for t in line.split(',')
                      if t.strip().rstrip(',').strip()]
            if not tokens:
                continue
            canonical = tokens[0]
            keep_names.add(canonical)
    return keep_names


def load_name_map(json_path):
    """Load a predicate map as {source name: target name}, lowercased with spaces; {} if there is no file."""
    if not json_path:
        return {}
    p = Path(json_path)
    if not p.exists():
        warnings.warn(f"pred_map not found: {p} — treating as empty map")
        return {}
    with open(p, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    return {
        k.strip().lower(): v.strip().lower().replace('_', ' ')
        for k, v in raw.items()
    }


def _slice(arr, indices):
    if arr is None:
        return None
    indices = np.asarray(indices, dtype=np.int64)
    return arr[indices] if arr.ndim == 1 else arr[indices, ...]


def _empty_like(arr):
    if arr is None:
        return None
    return np.empty((0,) + arr.shape[1:], dtype=arr.dtype)


# Predicate remap builder

def build_ref_to_dataset_remap(ref_idx_to_pred, src_pred_to_idx, keep_names, name_map):
    """Return {reference predicate idx: dataset predicate idx} for the keep-list predicates.

    Each reference name is mapped through name_map. Results not in keep_names are
    skipped, and results missing from the dataset dict are skipped with a warning.
    """
    remap   = {}
    skipped = []
    for ref_idx, ref_name in ref_idx_to_pred.items():
        canonical = name_map.get(ref_name)
        if canonical not in keep_names:
            continue
        if canonical not in src_pred_to_idx:
            skipped.append(
                f"  '{canonical}' (ref: '{ref_name}', ref_idx={ref_idx}) "
                f"not in dataset dict — relation will be dropped"
            )
            continue
        remap[ref_idx] = src_pred_to_idx[canonical]
    if skipped:
        warnings.warn(
            f"{len(skipped)} reference predicate(s) could not be mapped to dataset dict:\n"
            + "\n".join(skipped)
        )
    return remap


# Subset extraction and remapping

def extract_subset(h5_data, image_indices, pred_list, override_split=None):
    """Extract a subset of images, keeping only relationships whose predicate
    index appears in `pred_list`. Predicate indices are preserved as-is.
    """
    pred_set = set(pred_list)
    image_indices = np.asarray(image_indices, dtype=np.int64)

    split            = h5_data['split']
    img_to_first_box = h5_data['img_to_first_box']
    img_to_last_box  = h5_data['img_to_last_box']
    img_to_first_rel = h5_data['img_to_first_rel']
    img_to_last_rel  = h5_data['img_to_last_rel']
    relationships    = h5_data['relationships']
    predicates       = h5_data['predicates']

    assert relationships.ndim == 2 and relationships.shape[1] == 2, (
        f'Expected relationships shape (N,2), got {relationships.shape}'
    )

    boxes_512          = h5_data.get('boxes_512')
    boxes_1024         = h5_data.get('boxes_1024')
    labels             = h5_data.get('labels')
    attributes         = h5_data.get('attributes')
    active_object_mask = h5_data.get('active_object_mask')

    new_first_box, new_last_box = [], []
    new_first_rel, new_last_rel = [], []
    new_split    = []
    kept_box_idx = []
    new_rels, new_preds = [], []

    old_to_new = {}
    next_box   = 0
    next_rel   = 0

    for img_i in image_indices:
        fb = int(img_to_first_box[img_i])
        lb = int(img_to_last_box[img_i])
        fr = int(img_to_first_rel[img_i])
        lr = int(img_to_last_rel[img_i])

        if fb >= 0 and lb >= fb:
            for old_b in range(fb, lb + 1):
                old_to_new[old_b] = next_box
                kept_box_idx.append(old_b)
                next_box += 1
            new_first_box.append(old_to_new[fb])
            new_last_box.append(old_to_new[lb])
        else:
            new_first_box.append(-1)
            new_last_box.append(-1)

        rel_start = next_rel
        rel_count = 0
        if fr >= 0 and lr >= fr:
            for ri in range(fr, lr + 1):
                pred_idx = int(predicates[ri, 0])
                if pred_idx not in pred_set:          # filter by pred_list
                    continue
                s_old = int(relationships[ri, 0])
                o_old = int(relationships[ri, 1])
                if s_old not in old_to_new or o_old not in old_to_new:
                    continue
                new_rels.append([old_to_new[s_old], old_to_new[o_old]])
                new_preds.append(pred_idx)            # keep the original index
                next_rel  += 1
                rel_count += 1

        if rel_count > 0:
            new_first_rel.append(rel_start)
            new_last_rel.append(next_rel - 1)
        else:
            new_first_rel.append(-1)
            new_last_rel.append(-1)

        sp = override_split if override_split is not None else int(split[img_i])
        new_split.append(sp)

    kept = np.asarray(kept_box_idx, dtype=np.int64)
    return {
        'img_to_first_box':   np.array(new_first_box, dtype=img_to_first_box.dtype),
        'img_to_last_box':    np.array(new_last_box,  dtype=img_to_last_box.dtype),
        'img_to_first_rel':   np.array(new_first_rel, dtype=img_to_first_rel.dtype),
        'img_to_last_rel':    np.array(new_last_rel,  dtype=img_to_last_rel.dtype),
        'split':              np.array(new_split,      dtype=split.dtype),
        'boxes_512':          _slice(boxes_512,  kept),
        'boxes_1024':         _slice(boxes_1024, kept),
        'labels':             _slice(labels,     kept),
        'attributes':         _slice(attributes, kept),
        'active_object_mask': _slice(active_object_mask, kept),
        'relationships': np.array(new_rels,  dtype=relationships.dtype)
                         if new_rels else _empty_like(relationships),
        'predicates':    np.array(new_preds, dtype=np.int32).reshape(-1, 1)
                         if new_preds else np.empty((0,), dtype=np.int32),
    }


def remap_subset(data, pred_remap):
    """Remap predicate indices in a subset dict produced by `extract_subset`.

    Relationships whose predicate has no entry in `pred_remap` are dropped,
    and the per-image first/last rel pointers are updated accordingly.
    """
    predicates    = data['predicates']
    relationships = data['relationships']

    img_to_first_rel = data['img_to_first_rel']
    img_to_last_rel  = data['img_to_last_rel']
    n_images         = len(img_to_first_rel)

    new_preds = []
    new_rels  = []
    new_first_rel = []
    new_last_rel  = []
    next_rel = 0

    for img_i in range(n_images):
        fr = int(img_to_first_rel[img_i])
        lr = int(img_to_last_rel[img_i])

        rel_start = next_rel
        rel_count = 0
        if fr >= 0 and lr >= fr:
            for ri in range(fr, lr + 1):
                old_pred = int(predicates[ri, 0])
                if old_pred not in pred_remap:        # drop unmapped predicates
                    warnings.warn(
                        f"Image {img_i}: dropping relation with unmapped predicate index {old_pred}"
                    )
                    continue
                new_preds.append(pred_remap[old_pred])
                new_rels.append(relationships[ri].tolist())
                next_rel  += 1
                rel_count += 1

        if rel_count > 0:
            new_first_rel.append(rel_start)
            new_last_rel.append(next_rel - 1)
        else:
            new_first_rel.append(-1)
            new_last_rel.append(-1)

    return {
        **data,                                       # carry all box/label fields
        'img_to_first_rel': np.array(new_first_rel, dtype=img_to_first_rel.dtype),
        'img_to_last_rel':  np.array(new_last_rel,  dtype=img_to_last_rel.dtype),
        'relationships': np.array(new_rels,  dtype=relationships.dtype)
                         if new_rels else _empty_like(relationships),
        'predicates':    np.array(new_preds, dtype=np.int32).reshape(-1, 1)
                         if new_preds else np.empty((0,), dtype=np.int32),
    }


# Row-preserving test replacement

def merge_source_with_common_test(src_data, common_test, reference_test_indices):
    """Return a full H5 dataset with only split==2 replaced by common_test.

    Image-level rows are NEVER removed, compacted or reordered.  This keeps
    H5 row i aligned with image_data.json row i, which is required by the VG
    loader.  Object/relation arrays are rebuilt because they are globally
    compact arrays addressed by per-image first/last pointers.

    `common_test` is the compact subset returned by extract_subset() for
    `reference_test_indices`, in that same order.
    """
    required = (
        'split', 'img_to_first_box', 'img_to_last_box',
        'img_to_first_rel', 'img_to_last_rel',
        'relationships', 'predicates', 'boxes_1024', 'labels',
    )
    for key in required:
        if src_data.get(key) is None:
            raise KeyError(f"Source H5 is missing required dataset '{key}'")
        if common_test.get(key) is None:
            raise KeyError(f"Reference/common test is missing required dataset '{key}'")

    n_images = len(src_data['split'])
    ref_test_idx = np.asarray(reference_test_indices, dtype=np.int64)
    src_test_idx = np.where(src_data['split'] == SPLIT_TEST)[0]

    if len(common_test['split']) != len(ref_test_idx):
        raise ValueError(
            "common_test row count does not match reference test index count: "
            f"{len(common_test['split'])} != {len(ref_test_idx)}"
        )
    if len(src_test_idx) != len(ref_test_idx) or not np.array_equal(src_test_idx, ref_test_idx):
        raise ValueError(
            "Source and reference test rows are not identical. This fixed builder "
            "assumes all VG-SGG files already use the same 0/1/2 image split and "
            "row alignment. Refusing to silently attach annotations to wrong images.\n"
            f"source test rows={len(src_test_idx)}, reference test rows={len(ref_test_idx)}"
        )
    if len(ref_test_idx) and int(ref_test_idx.max()) >= n_images:
        raise ValueError("Reference test index exceeds source image-row count")

    # Map global/original image row -> compact common_test row.
    test_row_to_compact = {int(row): j for j, row in enumerate(ref_test_idx)}

    object_keys = ('boxes_512', 'boxes_1024', 'labels', 'attributes', 'active_object_mask')
    output_object_keys = [k for k in object_keys if src_data.get(k) is not None]
    for k in output_object_keys:
        if common_test.get(k) is None:
            raise KeyError(
                f"Source H5 contains '{k}' but reference test does not; "
                "cannot safely replace test rows."
            )

    new_fb = np.full(n_images, -1, dtype=src_data['img_to_first_box'].dtype)
    new_lb = np.full(n_images, -1, dtype=src_data['img_to_last_box'].dtype)
    new_fr = np.full(n_images, -1, dtype=src_data['img_to_first_rel'].dtype)
    new_lr = np.full(n_images, -1, dtype=src_data['img_to_last_rel'].dtype)
    new_split = src_data['split'].copy()  # preserve all original 0/1/2 rows

    object_blocks = {k: [] for k in output_object_keys}
    rel_blocks = []
    pred_blocks = []
    box_offset = 0
    rel_offset = 0

    def append_image(data, row_i, out_i):
        nonlocal box_offset, rel_offset

        fb = int(data['img_to_first_box'][row_i])
        lb = int(data['img_to_last_box'][row_i])
        fr = int(data['img_to_first_rel'][row_i])
        lr = int(data['img_to_last_rel'][row_i])

        # Objects
        if fb >= 0 and lb >= fb:
            n_box = lb - fb + 1
            new_fb[out_i] = box_offset
            new_lb[out_i] = box_offset + n_box - 1

            for k in output_object_keys:
                block = np.asarray(data[k][fb:lb + 1])
                target_tail = src_data[k].shape[1:]
                if block.shape[1:] != target_tail:
                    try:
                        block = block.reshape((len(block),) + target_tail)
                    except ValueError as exc:
                        raise ValueError(
                            f"Shape mismatch for '{k}' at image row {out_i}: "
                            f"source expects (*,{target_tail}), selected block is {block.shape}"
                        ) from exc
                object_blocks[k].append(block.astype(src_data[k].dtype, copy=False))
        else:
            n_box = 0

        # Relations
        if fr >= 0 and lr >= fr:
            if n_box == 0:
                raise ValueError(f"Image row {out_i} has relations but no boxes")

            rel = np.asarray(data['relationships'][fr:lr + 1]).copy()
            pred = np.asarray(data['predicates'][fr:lr + 1]).reshape(-1, 1)

            # Relationship object IDs are global within the selected data.
            # Convert them to local IDs for this image, then to new global IDs.
            local_rel = rel - fb
            if (local_rel < 0).any() or (local_rel >= n_box).any():
                raise ValueError(
                    f"Image row {out_i} contains a relationship pointing outside "
                    "its own object block"
                )
            rel = local_rel + box_offset

            n_rel = len(rel)
            new_fr[out_i] = rel_offset
            new_lr[out_i] = rel_offset + n_rel - 1
            rel_blocks.append(rel.astype(src_data['relationships'].dtype, copy=False))
            pred_blocks.append(pred.astype(src_data['predicates'].dtype, copy=False))
            rel_offset += n_rel

        box_offset += n_box

    # Preserve original image-row order. Only test rows switch data source.
    for image_row in range(n_images):
        if int(src_data['split'][image_row]) == SPLIT_TEST:
            append_image(common_test, test_row_to_compact[image_row], image_row)
        else:
            append_image(src_data, image_row, image_row)

    result = {
        'img_to_first_box': new_fb,
        'img_to_last_box': new_lb,
        'img_to_first_rel': new_fr,
        'img_to_last_rel': new_lr,
        'split': new_split,
        'relationships': (
            np.concatenate(rel_blocks, axis=0)
            if rel_blocks else np.empty((0, 2), dtype=src_data['relationships'].dtype)
        ),
        'predicates': (
            np.concatenate(pred_blocks, axis=0)
            if pred_blocks else np.empty((0, 1), dtype=src_data['predicates'].dtype)
        ),
    }

    for k in output_object_keys:
        tail = src_data[k].shape[1:]
        result[k] = (
            np.concatenate(object_blocks[k], axis=0)
            if object_blocks[k]
            else np.empty((0,) + tail, dtype=src_data[k].dtype)
        )

    return result


# Write and summary

def write_h5(data, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, 'w') as f:
        for k, v in data.items():
            if v is not None:
                f.create_dataset(k, data=v)
    print(f'    -> Written: {output_path}')


def split_summary(data):
    sp = data['split']
    return {
        'n_images': len(sp),
        'n_train':  int((sp == SPLIT_TRAIN).sum()),
        'n_val':    int((sp == SPLIT_VAL).sum()),
        'n_test':   int((sp == SPLIT_TEST).sum()),
        'n_boxes':  int(len(data['labels']))     if data['labels']     is not None else 0,
        'n_rels':   int(len(data['predicates'])) if data['predicates'] is not None else 0,
    }


# Integrity check

def check_h5(path, dataset_idx_to_pred):
    """Structural + predicate-range integrity check for one output h5.

    Uses the dataset's own idx_to_pred (not the reference dict) because
    output predicate indices live in each dataset's own index space.
    """
    with h5py.File(path, 'r') as f:
        sp        = f['split'][:]
        fb        = f['img_to_first_box'][:]
        lb        = f['img_to_last_box'][:]
        fr        = f['img_to_first_rel'][:]
        lr        = f['img_to_last_rel'][:]
        n_boxes   = f['labels'].shape[0]
        n_rels    = f['relationships'].shape[0]
        pred_vals = f['predicates'][:]

    n_imgs      = len(sp)
    ok_ptr      = (len(fb) == n_imgs and len(lb) == n_imgs
                   and len(fr) == n_imgs and len(lr) == n_imgs)
    n_preds     = len(pred_vals)
    ok_rel_pred = n_rels == n_preds

    max_box_ref = int(np.max(lb[lb >= 0])) if (lb >= 0).any() else 0
    max_rel_ref = int(np.max(lr[lr >= 0])) if (lr >= 0).any() else 0
    ok_box_bounds = max_box_ref < n_boxes
    ok_rel_bounds = (max_rel_ref < n_rels) if n_rels > 0 else True

    pred_flat    = pred_vals.ravel().astype(int)
    valid_ids    = set(dataset_idx_to_pred.keys())
    unknown_pred = set(pred_flat.tolist()) - valid_ids

    return {
        'dataset':          path.parent.name,
        'n_train':          int((sp == 0).sum()),
        'n_val':            int((sp == 1).sum()),
        'n_test':           int((sp == 2).sum()),
        'ptr_ok':           bool(ok_ptr),
        'rel_pred_ok':      bool(ok_rel_pred),
        'box_bounds_ok':    bool(ok_box_bounds),
        'rel_bounds_ok':    bool(ok_rel_bounds),
        'pred_in_own_dict': len(unknown_pred) == 0,
        'unknown_pred_ids': sorted(unknown_pred) if unknown_pred else [],
    }


# Dataset discovery

def find_dataset_folders(base_folder, h5_name, dict_name):
    """Return the immediate subdirectories of base_folder that contain both the h5 and the dict file."""
    base = Path(base_folder)
    if not base.is_dir():
        raise NotADirectoryError(f"Not a directory: {base}")

    folders = []
    for entry in sorted(base.iterdir()):
        if not entry.is_dir():
            continue
        if (entry / h5_name).exists() and (entry / dict_name).exists():
            folders.append(entry)
    return folders


# Per-dataset processing

def process_dataset(
    folder, args,
    ref_idx_to_pred,
    keep_names,
    common_test,
    reference_test_indices,
):
    """Copy existing train/val rows and replace only split==2 with common test."""
    input_path  = folder / args.h5_name
    dict_path   = folder / args.dict_name
    map_path    = folder / args.pred_map_name
    output_path = folder / args.output_filename

    has_map = map_path.exists()

    print(f'    h5       : {input_path}')
    print(f'    dict     : {dict_path}')
    print(f'    pred_map : {map_path if has_map else "(none)"}')
    print(f'    output   : {output_path}')

    src_idx_to_pred, src_pred_to_idx = load_dict(dict_path)
    dataset_map = load_name_map(map_path if has_map else None)

    print(f'    Dict size : {len(src_idx_to_pred)} predicates')
    print(f'    Map size  : {len(dataset_map)} per-dataset entries')

    # Reference-test predicate IDs -> current dataset predicate IDs.
    test_pred_remap = None
    if dataset_map:
        test_pred_remap = build_ref_to_dataset_remap(
            ref_idx_to_pred, src_pred_to_idx, keep_names, dataset_map
        )
        print(f'    Test remap : {len(test_pred_remap)} reference predicates '
              f'mapped to dataset space')

    src_data = load_h5(input_path)
    if src_data.get('active_object_mask') is not None and src_data['active_object_mask'].ndim == 2:
        # Keep this normalization consistent with the reference data.
        src_data['active_object_mask'] = src_data['active_object_mask'].squeeze(axis=1)

    src_split = src_data['split']
    print(
        f'    Existing splits: train={(src_split == SPLIT_TRAIN).sum()}, '
        f'val={(src_split == SPLIT_VAL).sum()}, test={(src_split == SPLIT_TEST).sum()}'
    )

    remapped_test = remap_subset(common_test, test_pred_remap) if test_pred_remap else common_test

    merged = merge_source_with_common_test(
        src_data,
        remapped_test,
        reference_test_indices,
    )
    write_h5(merged, output_path)

    summary = split_summary(merged)
    summary['output'] = str(output_path)
    return summary, src_idx_to_pred



# Main

def collect_baseline_folders(spec, h5_name, dict_name):
    """Resolve --vg_baseline_folder into a list of dataset folder Paths.

    Accepts a single path or a comma-separated list. Each folder must contain
    both the source h5 and dict file (same requirement as discovered variants);
    folders missing either are skipped with a warning.
    """
    if not spec:
        return []
    folders = []
    for raw in spec.split(','):
        raw = raw.strip()
        if not raw:
            continue
        path = Path(raw)
        if not path.is_dir():
            warnings.warn(f"baseline folder not found, skipping: {path}")
            continue
        if not (path / h5_name).exists() or not (path / dict_name).exists():
            warnings.warn(
                f"baseline folder missing {h5_name} or {dict_name}, skipping: {path}"
            )
            continue
        folders.append(path)
    return folders


def main():
    args = p.parse_args()

    if not args.base_folder and not args.vg_baseline_folder:
        sys.exit("error: provide --base_folder and/or --vg_baseline_folder")

    base_folder = Path(args.base_folder) if args.base_folder else None

    # Keep list and reference dict
    keep_names = load_predicate_txt(args.keep_predicates_txt)
    print(f'Keep list   : {len(keep_names)} canonical predicates')

    ref_idx_to_pred, ref_pred_to_idx = load_dict(args.reference_dict)
    print(f'Reference dict: {len(ref_idx_to_pred)} predicates')

    missing_in_ref = keep_names - set(ref_pred_to_idx.keys())
    if missing_in_ref:
        warnings.warn(
            "The following canonical names are NOT in the reference dict "
            "(expected for normalised datasets): " + str(sorted(missing_in_ref))
        )

    index_list = [ref_pred_to_idx[name] for name in keep_names if name in ref_pred_to_idx]

    # Reference h5
    print(f'\nLoading reference h5: {args.reference_h5}')
    ref_data = load_h5(args.reference_h5)

    # VG150_ORIGINAL stores active_object_mask as (N, 1); squeeze to (N,)
    if ref_data.get('active_object_mask') is not None and ref_data['active_object_mask'].ndim == 2:
        ref_data['active_object_mask'] = ref_data['active_object_mask'].squeeze(axis=1)

    # The existing split is authoritative: 0=train, 1=val, 2=test
    ref_train_idx = np.where(ref_data['split'] == SPLIT_TRAIN)[0]
    ref_val_idx   = np.where(ref_data['split'] == SPLIT_VAL)[0]
    ref_test_idx  = np.where(ref_data['split'] == SPLIT_TEST)[0]

    known_mask = np.isin(ref_data['split'], [SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST])
    if not known_mask.all():
        unknown_vals, unknown_counts = np.unique(ref_data['split'][~known_mask], return_counts=True)
        warnings.warn(
            "Reference H5 contains split values outside {0,1,2}: "
            + str(dict(zip(unknown_vals.tolist(), unknown_counts.tolist())))
            + ". These rows are preserved in source datasets but are not part of common test."
        )

    print(f'  Reference train images : {len(ref_train_idx)}')
    print(f'  Reference val images   : {len(ref_val_idx)}')
    print(f'  Common test images     : {len(ref_test_idx)}')
    print('  Existing train/val splits are preserved; only split=2 is replaced.')

    # Extract only the reference test split, filtering to common predicates.
    common_test = extract_subset(
        ref_data, ref_test_idx, index_list, override_split=SPLIT_TEST
    )
    print(f'Common Test predicates length: {len(common_test["predicates"])}')

    # Dataset folders: variants plus optional baselines
    dataset_folders = []
    if base_folder is not None:
        dataset_folders += find_dataset_folders(base_folder, args.h5_name, args.dict_name)

    baseline_folders = collect_baseline_folders(
        args.vg_baseline_folder, args.h5_name, args.dict_name
    )
    # Avoid double-processing a baseline that also lives under base_folder.
    discovered = {f.resolve() for f in dataset_folders}
    for bf in baseline_folders:
        if bf.resolve() not in discovered:
            dataset_folders.append(bf)

    where = base_folder if base_folder is not None else "baseline(s)"
    print(f'\nFound {len(dataset_folders)} dataset folder(s) in {where}:')
    for f in dataset_folders:
        tag = ' (baseline)' if f in baseline_folders else ''
        print(f'  - {f.name}{tag}')
    if not dataset_folders:
        print('Nothing to do.')
        return

    # Process each folder
    summaries = {}     # dataset_name → summary dict (for the summary table)
    results   = []     # per-dataset result records (for the JSON file)
    checks    = []     # integrity-check records

    # The results file goes next to the variants, or in the first baseline folder for a baseline-only run.
    results_dir  = base_folder if base_folder is not None else dataset_folders[0]
    results_path = results_dir / args.results_file

    for folder in dataset_folders:
        dataset_name = folder.name
        print(f'\n{"="*60}')
        print(f'[{datetime.now():%H:%M:%S}] === {dataset_name} ===')
        print(f'{"="*60}')

        t0 = datetime.now()
        record = {
            "label":       dataset_name,
            "folder":      str(folder),
            "started_at":  t0.isoformat(timespec='seconds'),
        }

        try:
            summary, src_idx_to_pred = process_dataset(
                folder, args,
                ref_idx_to_pred=ref_idx_to_pred,
                keep_names=keep_names,
                common_test=common_test,
                reference_test_indices=ref_test_idx,
            )
            summaries[dataset_name] = summary

            # Integrity check on the just-written file
            output_path = folder / args.output_filename
            check = check_h5(output_path, src_idx_to_pred)
            checks.append(check)

            duration = (datetime.now() - t0).total_seconds()
            status   = "✓ OK"
            record.update({
                "status":     status,
                "duration_s": round(duration, 1),
                "summary":    summary,
                "check":      check,
            })
            print(f'[{datetime.now():%H:%M:%S}] {status} — {duration:.1f}s')

        except Exception as exc:
            duration = (datetime.now() - t0).total_seconds()
            tb = traceback.format_exc()
            print(f'[{datetime.now():%H:%M:%S}] ✗ FAILED — {duration:.1f}s')
            print(tb)
            record.update({
                "status":     f"✗ FAILED ({type(exc).__name__})",
                "duration_s": round(duration, 1),
                "error":      str(exc),
                "traceback":  tb,
            })

        results.append(record)

        # Incrementally persist results so a mid-run crash loses nothing
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)

    # Summary table
    print('\n' + '=' * 60)
    print('=== Summary ===')
    print('=' * 60)
    if summaries:
        cols = ('n_images', 'n_train', 'n_val', 'n_test', 'n_boxes', 'n_rels')
        name_w = max(len(n) for n in summaries) + 2
        header = f'{"dataset":<{name_w}}' + ''.join(f'{c:>12}' for c in cols)
        print(header)
        print('-' * len(header))
        for name, s in summaries.items():
            row = f'{name:<{name_w}}' + ''.join(f'{s[c]:>12}' for c in cols)
            print(row)

    # Integrity-check table
    if checks:
        print('\n=== Integrity checks ===')
        flag_cols = ('ptr_ok', 'rel_pred_ok', 'box_bounds_ok', 'rel_bounds_ok', 'pred_in_own_dict')
        name_w = max(len(c['dataset']) for c in checks) + 2
        header = f'{"dataset":<{name_w}}' + ''.join(f'{c:>20}' for c in flag_cols)
        print(header)
        print('-' * len(header))
        for c in checks:
            row = f'{c["dataset"]:<{name_w}}' + ''.join(f'{str(c[k]):>20}' for k in flag_cols)
            print(row)
            if c['unknown_pred_ids']:
                print(f'    ⚠ unknown_pred_ids: {c["unknown_pred_ids"]}')

    print(f'\nResults file: {results_path}')
    print('Each output file uses its own dataset dict for predicate indices.')


if __name__ == "__main__":
    main()
