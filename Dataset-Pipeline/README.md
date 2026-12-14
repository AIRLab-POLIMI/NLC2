# Predicate refinement pipeline

This folder implements **NLC²**, the paper's refinement pipeline: normalization (N), lemmatization (L), clustering (CL), and canonicalization (CA) (Sections 4–5). CA is named `positional`/`POS` in code. Nine annotation variants feed the [Data-Tools](../Data-Tools/README.md) VG150 export.

## Run the refinement pipeline

Activate the [root environment](../README.md), then enter this folder from the repository root:

```bash
cd Dataset-Pipeline
```

Choose the VG release through the input paths in [config_LLM_split.py](config_LLM_split.py). Edit the base/cache assignments near the top, before the derived filenames:

```python
BASE_INPUT_FOLDER = "/data/VisualGenome/vg_release"
BASE_OUTPUT_FOLDER = "/data/VisualGenome/refined_llm"
HF_CACHE_DIR = "/data/model-cache/huggingface"
CUPY_CACHE_DIR = "/data/model-cache/cupy"
```

Then run:

```bash
python run_pipeline_LLM_split.py
```

The runner uses Python configuration without CLI flags. Relative paths use the working directory; choose separate output roots per experiment to avoid overwriting results.

`config_LLM_split.py` defaults: `Qwen/Qwen2.5-7B-Instruct`, up to five examples per predicate, MPNet batches of 64, and a distance threshold of `0.25` for all four clustering calls, matching Section 4.3.

## Required inputs and initialization

| Input under `BASE_INPUT_FOLDER` | Contract |
|---|---|
| `objects.json` | Image IDs and object IDs, names, and bounding boxes. |
| `relationships.json` | Relationship IDs, predicates, subject/object annotations; image records must match `objects.json` in length/order. |
| `relationship_alias.txt`, `object_alias.txt` | Predicate/object alias groups: comma-separated forms, canonical first. Predicate aliases use `ALIAS_FILE`. |
| `object_list.txt` | One permitted object category per line. |

Supply these annotations separately (the [root README](../README.md#1-prepare-the-environment-and-inputs) links the downloads); `(image_id, relationship_id)` pairs must be unique. Images and image metadata are needed later for export/evaluation.

Missing spaCy `en_core_web_trf`, MPNet `sentence-transformers/all-mpnet-base-v2`, and LLM assets download automatically. Loaders use a GPU when available, otherwise CPU. The unquantized LLM uses float16/CUDA or float32/CPU; allow memory for models and full annotations. Cache locations come from the runner's config.

## Entrypoints and configuration files

| File | Configuration / purpose |
|---|---|
| [run_pipeline_LLM_split.py](run_pipeline_LLM_split.py) + [config_LLM_split.py](config_LLM_split.py) | Full pipeline: MPNet clustering with LLM subgroup partitioning via `steps.cluster_llm_split`. |
| [run_cluster_sweep.py](run_cluster_sweep.py) + [config_sweep.py](config_sweep.py) | Clustering-threshold sweep on N, with the same LLM splitting. |
| [predicate_intersection.py](predicate_intersection.py) | Common vocabulary from baseline/variant lists and composed maps. |

## Stage and utility modules

Use helpers through the runners, which supply DataFrames, maps, models, and output filenames.

| Module | Purpose |
|---|---|
| [steps/preprocess.py](steps/preprocess.py), [utils/vg150_helpers.py](utils/vg150_helpers.py) | Alias/label cleanup, object synchronization, box merging, vocabulary filtering, base DataFrame. |
| [steps/normalize.py](steps/normalize.py) | Lowercasing, punctuation removal, whitespace/hyphen normalization (N). |
| [steps/lemmatize.py](steps/lemmatize.py), [steps/positional.py](steps/positional.py) | Contextual verb lemmatization (L); positional substitutions/filtering (CA). |
| [utils/clustering.py](utils/clustering.py) | MPNet loading, contextual embeddings, average-linkage cosine clustering, frequency-based representatives. |
| [steps/cluster_llm_split.py](steps/cluster_llm_split.py), [utils/llm_refine_split.py](utils/llm_refine_split.py) | LLM loading, prompts and parsing; frequency-ordered subgroup partitioning with representative/majority votes. |
| [utils/nlp_setup.py](utils/nlp_setup.py) | spaCy loading and predicate-span lookup. |
| [utils/io_helpers.py](utils/io_helpers.py), [utils/unique_predicates.py](utils/unique_predicates.py) | Relationship serialization, top-50 summaries, map composition; provenance tables. |
| [steps/__init__.py](steps/__init__.py), [utils/__init__.py](utils/__init__.py) | Python package markers. |

## Stage combinations and outputs

The runner writes these folders under `BASE_OUTPUT_FOLDER`.

| Folder | Paper notation |
|---|---|
| `VG150_NORM` | N |
| `VG150_CLUSTER` | N+CL |
| `VG150_LEMMA` | N+L |
| `VG150_NORM_POS` | N+CA |
| `VG150_LEMMA_POS` | N+L+CA |
| `VG150_LEMMA_POS_CLUSTER` | N+L+CA+CL |
| `VG150_LEMMA_CLUSTER` | N+L+CL |
| `VG150_LEMMA_CLUSTER_POS` | **NLC²** (N+L+CL+CA), the proposed method |
| `VG150_LEMMA_CLUSTER_POS_CLUSTER` | N+L+CL+CA+CL |

| Output | Meaning |
|---|---|
| `relationships.json` | All relationship records, updated predicates, internal underscores restored to spaces. |
| `predicate_original_map.json` | Preprocessed source predicate → current form. |
| `unique_predicates.json` | Original/previous/current forms and verb/positional provenance; multiple rows may share a current form. |
| `top50_predicates.json`, `predicate_list.txt` | Top-50 counts from the full stage DataFrame; valid-object filtering affects printed coverage only. |
| `predicate_*_map.json`, `predicate_*_groups.json` | Direct stage maps; cluster representatives/members. |
| `llm_split_decisions.json`, `llm_unparsed.json` | Split decisions and unparseable replies. |

The 150-object/50-predicate restriction happens during [Data-Tools export](../Data-Tools/README.md), followed by [Analysis](../Analysis/README.md). Variants reuse the input `objects.json`; it is not copied into their folders.

## Common-vocabulary tools

From `Dataset-Pipeline`, after generating variant lists and maps:

```bash
python predicate_intersection.py \
  --base_dir /data/VisualGenome/refined_llm \
  --baseline_folder /data/VisualGenome/vg_release \
  --output predicates_intersection.txt
```

The baseline needs `predicate_list.txt`; variants need that list and `predicate_original_map.json`.

## Runner notes

- **LLM splitting:** `run_pipeline_LLM_split.py` uses `config_LLM_split.py` and `steps.cluster_llm_split`. It partitions clusters into frequency-ordered subgroups, requiring representative agreement and a strict majority of member votes, as described in Section 4.3.
- **Sweep:** configure `BASE_INPUT_FOLDER`, `SWEEP_ROOT` and the cache paths in `config_sweep.py`, then run `python run_cluster_sweep.py` here. It normalizes once, then clusters N and splits the clusters with the LLM (`steps.cluster_llm_split`) at every threshold. Thresholds come from `SWEEP_THRESHOLDS` when it is set, otherwise from the min/max/step range, which excludes its upper endpoint (default `0.05`–`0.35`). Outputs under `SWEEP_ROOT` are `VG150_NORM` and one `SPLIT/threshold_<t>/` folder per threshold, for example `SPLIT/threshold_0.25`.

