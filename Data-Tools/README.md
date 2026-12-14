# Visual Genome conversion tools

Convert raw/refined Visual Genome JSON into the HDF5 format consumed by the [SGG benchmark](../SGG-Benchmark-Maelic/README.md). Refinement produces full relationship JSON; these tools perform object/predicate vocabulary selection, box filtering, and relationship encoding.

## Files

| File | Purpose |
| --- | --- |
| [vg_to_imdb.py](vg_to_imdb.py) | Scans JPEGs against image metadata and writes `imdb_<size>.h5` with valid indices, image IDs, and dimensions. |
| [vg_to_roidb.py](vg_to_roidb.py) | Converts one dataset: normalizes labels, synchronizes objects, filters small/duplicate boxes, selects vocabularies, and writes HDF5 plus dictionary JSON. |
| [vg_to_roidb_folder.py](vg_to_roidb_folder.py) | Runs the converter over immediate variant subfolders and an optional raw baseline; records logs, coverage checks, and an aggregate JSON summary. |
| [common_val_test_dataset_builder.py](common_val_test_dataset_builder.py) | Preserves each dataset's training/validation annotations and replaces test annotations with a filtered, predicate-remapped reference set without moving image rows. |

## Inputs and environment

Activate the [root environment](../README.md#1-prepare-the-environment-and-inputs). Run the examples from the repository root. All annotation files and image metadata must use the same VG release and image order.

```bash
VG_DATA=/path/to/vg12
VG_IMAGES=/path/to/VG_images
VG_ALIASES="$VG_DATA"
VARIANTS=/path/to/variants
```

`VG_DATA` contains `objects.json`, `relationships.json`, and `image_data.json`. `VG_IMAGES` must expose images as `<image_id>.jpg`; combine the required VG image directories into that view. Set `VG_ALIASES` to a separate directory if appropriate; it needs `object_alias.txt`, `object_list.txt`, and, for baseline conversion, `predicate_alias.txt` (a copy of `relationship_alias.txt`) and `predicate_list.txt`. The [root README](../README.md#1-prepare-the-environment-and-inputs) says where to download them.

Each refined variant contains `relationships.json` and normally `predicate_list.txt`, produced by [Dataset-Pipeline](../Dataset-Pipeline/README.md). Retain `predicate_original_map.json` for provenance and common-test remapping.

## 1. Build the image metadata HDF5

```bash
python Data-Tools/vg_to_imdb.py \
  --image_dir "$VG_IMAGES" \
  --metadata_input "$VG_DATA/image_data.json" \
  --imh5_dir "$VG_DATA" \
  --image_size 1024 --num_workers 8
```

This writes `imdb_1024.h5`. The current implementation stores image IDs, valid source indices, and original/resized dimensions; its `images` dataset is a placeholder, not a pixel archive. Keep the JPEGs for downstream training. Reuse the same image metadata HDF5 for comparable baseline and variant exports.

## 2. Export the baseline and variants

```bash
python Data-Tools/vg_to_roidb_folder.py \
  --base_folder "$VARIANTS" \
  --vg_baseline_folder "$VG_DATA" \
  --data_path "$VG_DATA" --alias_path "$VG_ALIASES" \
  --imdb "$VG_DATA/imdb_1024.h5" \
  --n_obj 150 --n_rel 50 --workers 1
```

Each job writes `VG-SGG.h5`, `VG-SGG-dicts.json`, and a conversion log into its dataset directory. The wrapper writes `vg_to_roidb_results.json` under `VARIANTS` and exits nonzero for failed, missing-output, low-coverage, or unparseable jobs. Keep only intended variant directories directly under that folder, because the wrapper treats every immediate subdirectory as a job.

Baseline conversion applies the baseline predicate aliases/list. Variant conversion deliberately disables predicate aliasing because refinement has already normalized those names; it still applies object aliases to the shared raw objects. `--no_pred_list` disables predicate-list restriction, while `--n_rel` still limits the selected vocabulary. Increase `--workers` when memory allows; each subprocess loads the annotation JSON.

For a single customized export, use `python Data-Tools/vg_to_roidb.py --help` and pass all source and destination paths explicitly. Its relevant controls include `--num_objects`, `--num_predicates`, `--min_box_area_frac`, and `--load_frac`. The current split encoding uses `0=train`, `1=val`, `2=test`; `--val_frac` sets the start of the test block and `--train_fraction` divides the preceding block into training and validation.

## Common-test annotations

The iterative benchmark wrappers also expect `VG-SGG-Val_Test.h5`. First derive a shared predicate list from the variant vocabularies/provenance and a baseline `predicate_list.txt`:

```bash
python Dataset-Pipeline/predicate_intersection.py \
  --base_dir "$VARIANTS" \
  --baseline_folder "$VG_ALIASES" \
  --output predicates_intersection.txt

python Data-Tools/common_val_test_dataset_builder.py \
  --base_folder "$VARIANTS" --vg_baseline_folder "$VG_DATA" \
  --reference_h5 "$VG_DATA/VG-SGG.h5" \
  --reference_dict "$VG_DATA/VG-SGG-dicts.json" \
  --keep_predicates_txt "$VARIANTS/predicates_intersection.txt"
```

The intersection command uses only the baseline predicate-list file from `--baseline_folder`, so the alias/list directory is suitable here. Use a list that matches the exported reference vocabulary.

Despite its filename, the current common builder replaces **test only** (`split == 2`). Training and validation annotations remain those of each source dataset. It keeps image-row positions, filters reference test relationships by the keep list, and uses each variant's optional `predicate_original_map.json` to map reference predicate IDs into that variant's dictionary. Keep object-class IDs and image-row alignment compatible across the source/reference exports.

Outputs are `VG-SGG-Val_Test.h5` in each dataset folder and `common_val_test_results.json` in the parent folder. The builder runs its own pointer/range and split checks.

## Next steps

- Run [VG150 analysis](../Analysis/README.md) to compare the encoded datasets and vocabularies.
- Follow the [benchmark training/evaluation guide](../SGG-Benchmark-Maelic/README.md) using the exported HDF5 files, corresponding dictionaries, original images, and matching image metadata.
