# Dataset analysis

Compare the original and refined annotations at two levels: the full predicate vocabulary in JSON, and the filtered VG150 data actually stored in HDF5. These analyses support the paper's vocabulary/noise study and generated-dataset comparisons; they do not train an SGG model. The paper's values are in [Results](../Results/README.md).

## Run

Activate the [root environment](../README.md#1-prepare-the-environment-and-inputs). Run these commands from the repository root, replacing the example paths.

### Full-vocabulary JSON statistics

```bash
python Analysis/VG_analysis.py \
  --baseline /path/to/vg12 \
  --gen_base_folder /path/to/variants \
  --output_dir /path/to/reports \
  --output vg_predicate_statistics.xlsx
```

The baseline directory must contain `objects.json`, `relationships.json`, `object_alias.txt`, `predicate_alias.txt`, and `object_list.txt`. Each immediate variant subfolder must contain `relationships.json` and `predicate_original_map.json` to be discovered. The script computes dataset and lexical/noise statistics and writes one Excel workbook. It loads `en_core_web_trf`, downloading the model if absent.

### Filtered VG150 statistics

First export the datasets with [Data-Tools](../Data-Tools/README.md).

```bash
python Analysis/VG150_analysis.py \
  --baseline /path/to/vg12 \
  --datasets_folder /path/to/variants \
  --output /path/to/reports \
  --split all --no_semantics
```

The baseline and each recursively discovered variant need `VG-SGG.h5` and `VG-SGG-dicts.json`. A variant's `predicate_original_map.json` supplies its provenance when available. The default workbook is `vg150_statistics.xlsx`, with metric, predicate-count, mapping/category, entity-pair overlap, and suggested-merge sheets.

Useful options:

| Option | Purpose |
| --- | --- |
| `--split all\|train\|val\|test` | Select the HDF5 image split; default `all`. |
| `--h5_name`, `--dicts_name`, `--map_name` | Use alternate per-folder filenames, including another HDF5 export. |
| `--predicate_alias /path/to/predicate_alias.txt` | Resolve raw provenance names to the baseline vocabulary. |
| `--imdb /path/to/imdb_1024.h5` | Attach real VG image IDs when rows align; not required for aggregate statistics. |
| `--no_semantics` | Skip MPNet loading and semantic-distance metrics. Omit it to include them. |
| `--mpnet_model` | Change the semantic encoder; default `sentence-transformers/all-mpnet-base-v2`. |
| `--output_name` | Override the workbook filename inside `--output`. |

Use `python Analysis/VG150_analysis.py --help` for distribution, entity-pair, and merge-candidate thresholds. Mapping statistics compare class frequencies; they do not identify individual relationships inserted or deleted in HDF5.
