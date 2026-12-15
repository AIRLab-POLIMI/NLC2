# Visual Genome Predicate Refinement

Code for **NLC²: A Lexical and Semantic Predicate Refinement Pipeline for Visual Genome**. The repository analyzes lexical and semantic ambiguity in Visual Genome, generates refined relationship annotations, exports VG150-style datasets, and evaluates them with scene graph generation models.

All tables and figures of the paper are in [Results](Results/README.md).

The paper studies VG 1.2 and VG 1.4 separately. Use the objects, relationships, image metadata, and baseline from the same release throughout an experiment.

## Workflow

| Stage | What it does | Where to start |
| --- | --- | --- |
| Analyze | Measure predicate frequencies, grammatical forms, noise, and dataset structure. | [Analysis](Analysis/README.md) |
| Refine | Apply normalization (N), lemmatization (L), semantic clustering (CL), and canonicalization (CA). | [Dataset-Pipeline](Dataset-Pipeline/README.md) |
| Export | Build image metadata and VG150 HDF5 files with object/predicate vocabularies. | [Data-Tools](Data-Tools/README.md) |
| Compare and evaluate | Compare annotation statistics; train and test downstream SGG models on full or common annotations. | [Analysis](Analysis/README.md), [SGG-Benchmark-Maelic](SGG-Benchmark-Maelic/README.md) |

**Naming:** the paper's canonicalization stage, **CA**, is called `positional` in Python and `POS` in output folder names. The refinement runner produces nine stage combinations. The proposed method, **NLC²**, is N+L+CL+CA, in the folder `VG150_LEMMA_CLUSTER_POS`. Refinement changes predicate labels in the full relationship JSON; the later HDF5 export performs the 150-object/50-predicate filtering.

## Quick start

Run the commands below from the repository root. Replace `/path/to/...` with your own locations.

### 1. Prepare the environment and inputs

The supplied analysis/refinement environment targets Python 3.11 and CUDA 12:

```bash
conda env create -f environment.yaml
conda activate sgg-analysis-env
python -m spacy download en_core_web_trf
```

For downstream SGG models, follow the benchmark's [installation guide](SGG-Benchmark-Maelic/README.md).

Supply the full Visual Genome images and annotations separately. For a convenient shared input directory, collect:

| Input | Used for |
| --- | --- |
| `objects.json`, `relationships.json` | Raw annotations for the chosen VG release. |
| `relationship_alias.txt` | Predicate aliases read by the refinement pipeline. |
| `object_alias.txt`, `object_list.txt` | Object normalization and the allowed object vocabulary. |
| `predicate_alias.txt`, `predicate_list.txt` | Baseline analysis/export aliases and predicate vocabulary. `predicate_alias.txt` is a copy of `relationship_alias.txt` under the name the exporter expects. |
| `image_data.json` and a directory of `<image_id>.jpg` images | Image metadata, HDF5 export, and downstream model input. |

The annotations, `image_data.json`, `relationship_alias.txt` and `object_alias.txt` are on the [Visual Genome download page](https://homes.cs.washington.edu/~ranjay/visualgenome/api.html). `object_list.txt` and `predicate_list.txt` define the VG150 vocabulary and come from [scene-graph-TF-release](https://github.com/danfeix/scene-graph-TF-release/tree/master/data_tools/VG).

Model loaders can download spaCy, MPNet, and local LLM weights when they are not cached. Allow sufficient memory for the full annotations and configure writable model-cache directories.

### 2. Configure and run refinement

Edit the base path assignments near the top of `Dataset-Pipeline/config_LLM_split.py` before running:

```python
BASE_INPUT_FOLDER = "/path/to/vg12"
BASE_OUTPUT_FOLDER = "/path/to/variants"
```

Set `HF_CACHE_DIR` and `CUPY_CACHE_DIR` to writable locations. The alias and list files are read from `BASE_INPUT_FOLDER`.

```bash
python Dataset-Pipeline/run_pipeline_LLM_split.py
```

This creates nine directories such as `VG150_NORM`, `VG150_LEMMA`, and `VG150_LEMMA_CLUSTER_POS_CLUSTER`. Each contains refined `relationships.json`, a predicate provenance map, and predicate summaries/lists. The defaults use the paper's distance threshold of 0.25 at all four clustering steps. See the [pipeline README](Dataset-Pipeline/README.md) for the variant table and the threshold sweep.

### 3. Export VG150 datasets

Set the following paths once for the remaining examples. Here the alias/list files are in `VG_DATA`; `--alias_path` can point elsewhere if needed.

```bash
VG_DATA=/path/to/vg12
VG_IMAGES=/path/to/VG_images
VARIANTS=/path/to/variants

python Data-Tools/vg_to_imdb.py \
  --image_dir "$VG_IMAGES" \
  --metadata_input "$VG_DATA/image_data.json" \
  --imh5_dir "$VG_DATA" --image_size 1024

python Data-Tools/vg_to_roidb_folder.py \
  --base_folder "$VARIANTS" --vg_baseline_folder "$VG_DATA" \
  --data_path "$VG_DATA" --alias_path "$VG_DATA" \
  --imdb "$VG_DATA/imdb_1024.h5" \
  --n_obj 150 --n_rel 50 --workers 1
```

The exporter writes `VG-SGG.h5` and `VG-SGG-dicts.json` into each variant and the requested baseline folder. It records conversion logs and an aggregate JSON summary. The image HDF5 currently stores image identifiers/dimensions plus a placeholder `images` array; keep the original JPEGs for training.

### 4. Analyze the exported datasets

```bash
python Analysis/VG150_analysis.py \
  --baseline "$VG_DATA" --datasets_folder "$VARIANTS" \
  --output /path/to/reports --split all --no_semantics
```

This writes `vg150_statistics.xlsx`. Omit `--no_semantics` to include MPNet-based semantic statistics. For full-vocabulary JSON analysis, use the separate [VG analysis command](Analysis/README.md).

### 5. Prepare common annotations and run SGG experiments

Use the [common-test export commands](Data-Tools/README.md#common-test-annotations) to create `VG-SGG-Val_Test.h5`. The current builder preserves each dataset's existing train/validation annotations and replaces its test annotations with filtered reference annotations at the same image-row positions.

Then follow the [benchmark quick start](SGG-Benchmark-Maelic/README.md) to configure dataset paths, GloVe vectors, detector weights, training tasks, and seeds. The iterative training wrappers use both `VG-SGG.h5` and `VG-SGG-Val_Test.h5`; their READMEs also explain checkpoint selection and full/common evaluation.

## License

| Part | License |
|---|---|
| Code in `Analysis/`, `Data-Tools/`, `Dataset-Pipeline/` | [MIT](LICENSE) |
| `SGG-Benchmark-Maelic/` | [MIT](SGG-Benchmark-Maelic/LICENSE), from [SGG-Benchmark](https://github.com/Maelic/SGG-Benchmark), except for files whose headers state another license (see below) |
| NLC² datasets (GitHub release) | [CC BY 4.0](DATA_LICENSE.md), derived from Visual Genome |

**Third-party code.** Files keep their original copyright headers. `Data-Tools/vg_to_roidb.py` and the helpers adapted from it come from [scene-graph-TF-release](https://github.com/danfeix/scene-graph-TF-release) (MIT). In `SGG-Benchmark-Maelic/`, `sgg_benchmark/solver/optimizer.py` and `sgg_benchmark/modeling/backbone/yolo_example.py` are adapted from [Ultralytics](https://github.com/ultralytics/ultralytics) and licensed under AGPL-3.0. The YOLO detector also depends on the `ultralytics` package (AGPL-3.0). Using or distributing the benchmark together with these components is subject to the AGPL-3.0 terms.

**Data.** Visual Genome images and original annotations are not redistributed here. Download them from the [official Visual Genome page](https://homes.cs.washington.edu/~ranjay/visualgenome/api.html); they keep their original terms. If you use the NLC² datasets, please cite the paper and Visual Genome as described in [DATA_LICENSE.md](DATA_LICENSE.md).

## Paper and upstream code

The accompanying paper describes the motivation and analysis in Section 3, refinement stages in Section 4, the nine pipeline configurations in Section 5, downstream experiments in Section 6, and their results in Section 7. This repository also includes upstream SGG-Benchmark implementations and utilities; retain their [license](SGG-Benchmark-Maelic/LICENSE) and the references in the [benchmark documentation](SGG-Benchmark-Maelic/README.md).
