# SGG benchmark and dataset-variant experiments

This subtree trains and evaluates scene graph models on the datasets produced by
the surrounding repository. In *NLC²: A Lexical and Semantic Predicate Refinement
Pipeline for Visual Genome*, Sections 4–5 define predicate refinement and VG150
construction; Section 6 describes the downstream REACT++ experiments. Their scores
are in [Results](../Results/README.md). Start with
the [repository workflow](../README.md), then use this guide after H5 export.

The paper-oriented route uses `custom_configs/` and the iterative wrappers below.
The COCO-format datasets, other model families, retrieval tools, ONNX export and
interactive demos are additional capabilities inherited from the upstream benchmark.

## Setup and inputs

Run the following commands from **`SGG-Benchmark-Maelic/`**. Replace `/path/to/...`
values with your own inputs; model weights, images, GloVe vectors and experiment
datasets are separate from this source archive.

```bash
bash scripts/install_uv.sh
source .venv/bin/activate
uv pip install openpyxl
```

The installer creates Python 3.11 `.venv`, installs requirements and this package,
and attempts optional ONNX/TensorRT dependencies. `openpyxl` is used by the Excel
report writers. See the retained [installation details](docs/INSTALL.md).

For the training wrapper below, each selected dataset directory must contain:

| Input | Use |
|---|---|
| `VG-SGG.h5` | Variant's ordinary train/validation/test annotations. |
| `VG-SGG-dicts.json` | Object/predicate index mappings matching that H5. |
| `VG-SGG-Val_Test.h5` | Companion H5 used by the second catalog. The current common-set builder rewrites **test only**, preserving training and validation rows. |

Also supply `image_data.json`, the VG image directory, the pretrained detector
weights ([`VG150_yolov8m_backbone.pt`](docs/MODEL_ZOO.md#backbones)) and the
[GloVe](https://github.com/stanfordnlp/GloVe) vectors (`glove.6B`). Filename
overrides for training are `--h5_name`, `--dict_name` and `--val_test_name`.
Build the shared test artifact using [Data-Tools](../Data-Tools/README.md).

## Train selected variants

The explicit-list wrapper accepts directory paths, or names under `--base_folder`.
It fills `datasets.catalog.CUSTOMVG150` and `CUSTOMVG1502` from the input files and
launches the double-validation Hydra trainer.

```bash
python run_training_iterative_list.py \
  --datasets /path/to/variants/VG150_NORM /path/to/baseline \
  --output_dir /path/to/runs --repo_dir "$PWD" \
  --config_path "$PWD/custom_configs" --config_name REACT++ \
  --image_dir /path/to/VG_100K \
  --image_data_json /path/to/image_data.json \
  --task sgdet --seed 0 --parallel_runs 1 \
  --extra_overrides \
    glove_dir=/path/to/glove \
    model.pretrained_detector_ckpt=/path/to/VG150_yolov8m_backbone.pt
```

Add `--dry_run` before `--extra_overrides` to validate paths and print the launch
command. Repeat with the required seeds and a separate output root for a different
task/model recipe. `--datasets_file` accepts one entry per line. Additional Hydra
overrides use lower-case `key=value` or `++key=value` tokens.

Runs are stored under `<output_dir>/<variant>/seed_<N>/`; without `--seed`, the
layout is `<output_dir>/<variant>/`. The wrapper records progress, resumes via
`last_checkpoint`, and skips `Finished.txt` runs. `--force` bypasses completion
markers but still allows resuming an existing checkpoint.

## Evaluate and aggregate

This example evaluates one trained seed against each variant's ordinary H5 and
writes JSON/Excel reports. Include the baseline in `--datasets` if it should also
be evaluated; `--baseline_folder` always supplies the reference vocabulary.

```bash
python run_testing_iterative_all_seeds_list.py \
  --datasets /path/to/variants/VG150_NORM /path/to/baseline \
  --baseline_folder /path/to/baseline \
  --predicate_intersection_file /path/to/predicates_intersection.txt \
  --output_dir /path/to/runs --repo_dir "$PWD" \
  --config_path "$PWD/custom_configs" --config_name REACT++ \
  --image_dir /path/to/VG_100K \
  --image_data_json /path/to/image_data.json \
  --task sgdet --seed 0 --ckpt_kind last --parallel_runs 1 \
  --extra_overrides \
    glove_dir=/path/to/glove \
    model.pretrained_detector_ckpt=/path/to/VG150_yolov8m_backbone.pt
```

Use `run_testing_iterative_comm_seeds_list.py` for the shared-test H5 (its default
is `VG-SGG-Val_Test.h5`). The paper uses `--ckpt_kind last`, the final epoch, for both
evaluations. Pass it explicitly, because the default is `all`: the best checkpoint on
the first validation source. `comm` selects the best one on the second.
The current builder does not make the companion
file's validation annotations common; checkpoint labels refer to configured sources.

After testing the desired seeds, replace `--seed 0` with
`--aggregate_seeds --seeds 0 1 2 3 4` to summarize existing per-seed results, keeping
the same `--ckpt_kind`. The paper averages these five seeds. Use
`--aggregate_only` to regenerate a report from saved logs. Full-vocabulary reports
keep all emitted predicates; the intersection list separates common/unique rows.
Common reports use the shared-test input and common predicate rows.
Each refined variant's `predicate_original_map.json` records original-to-refined
predicate provenance for report layout; testing/report wrappers expose
`--predicate_map_name`. This map is not a training or baseline input, and does not
construct the shared test set.

For one checkpoint, the separate evaluator accepts an explicit checkpoint:

```bash
python tools/relation_eval_hydra.py \
  --checkpoint /path/to/run/best_model_epoch_all_19.pth \
  --config-file /path/to/run/hydra_config.yaml \
  --task sgdet --save-predictions
```

Choose the actual checkpoint filename; the paper's is the one named in the run's
`last_checkpoint` file. Automatic `--checkpoint-dir` discovery
does not cover the double-validation `best_model_epoch_all/comm_*` series.
Evaluation supports `predcls`, `sgcls` and `sgdet`; the paper reports PredCls and SGDET.

## Credits and acknowledgments

The scene graph generation framework in this directory is adapted from
[SGG-Benchmark](https://github.com/Maelic/SGG-Benchmark), developed by
**Maëlic Neau and contributors**. We gratefully acknowledge their work and
the projects on which it builds:

- [Scene-Graph-Benchmark.pytorch](https://github.com/KaihuaTang/Scene-Graph-Benchmark.pytorch),
  by **Kaihua Tang and contributors**, provides the underlying scene graph generation framework.
- [maskrcnn-benchmark](https://github.com/facebookresearch/maskrcnn-benchmark),
  by **Facebook Research and contributors**, provides the object detection framework
  on which Scene-Graph-Benchmark.pytorch is built.

We thank the original authors and contributors for making their implementations
publicly available.

### Research references

When using the REACT or REACT++ models, please cite the corresponding work:

- **REACT++:** Maëlic Neau and Zoe Falomir.
  [REACT++: Efficient Cross-Attention for Real-Time Scene Graph Generation](https://arxiv.org/abs/2603.06386).
  arXiv:2603.06386, 2026.
- **REACT:** Maëlic Neau, Paulo E. Santos, Anne-Gwenn Bosser, Akihiro Sugimoto, and Cédric Buche.
  [REACT: Real-time Efficiency and Accuracy Compromise for Tradeoffs in Scene Graph Generation](https://bmvc2025.bmva.org/proceedings/239/).
  BMVC, 2025. [arXiv version](https://arxiv.org/abs/2405.16116).

### License

The upstream benchmark's MIT license is included in [LICENSE](LICENSE).
Please retain the original copyright and license notices when redistributing
the upstream code.

## Further documentation

The following guides and tutorial are retained from SGG-Benchmark:
[datasets](docs/DATASET.md), [model weights](docs/MODEL_ZOO.md),
[metrics](docs/METRICS.md), [annotation tools](docs/ANNOTATIONS.md), and
[the tutorial notebook](docs/TUTORIAL.ipynb).