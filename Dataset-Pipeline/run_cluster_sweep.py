"""Sweep the clustering distance threshold on normalized predicates.

Normalizes the raw VG relationships once (N), then clusters N at every threshold
and lets the LLM split each cluster into sub-clusters (steps/cluster_llm_split.py).
Outputs go to SWEEP_ROOT/SPLIT/threshold_<t>/. MPNet and the LLM are loaded once.
All settings come from config_sweep.py.

Usage:
    python run_cluster_sweep.py
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config_sweep import HF_CACHE_DIR, CUPY_CACHE_DIR
os.environ["HF_HOME"]                    = HF_CACHE_DIR
os.environ["HUGGINGFACE_HUB_CACHE"]      = HF_CACHE_DIR
os.environ["TRANSFORMERS_CACHE"]         = HF_CACHE_DIR
os.environ["SENTENCE_TRANSFORMERS_HOME"] = HF_CACHE_DIR
os.environ["CUPY_CACHE_DIR"]             = CUPY_CACHE_DIR

from config_sweep import *

from steps.preprocess import preprocess
from steps.normalize  import normalize
from steps.cluster_llm_split import cluster_llm_split

from utils.unique_predicates import save_unique_predicates


def _banner(msg):
    print("\n" + "=" * 60)
    print(msg)
    print("=" * 60)


def _unique_path(orig_map_file):
    """Return the unique_predicates.json path next to a step's orig-map file."""
    return os.path.join(os.path.dirname(orig_map_file), "unique_predicates.json")


def main():

    os.makedirs(SWEEP_ROOT, exist_ok=True)

    _banner("STEP 0  Load raw data")

    print("Loading objects.json …")
    with open(OBJECTS_INPUT_FILE) as f:
        obj_data = json.load(f)

    print("Loading relationships.json …")
    with open(INPUT_RELATIONSHIPS_FILE) as f:
        rel_data = json.load(f)

    assert len(obj_data) == len(rel_data), "Mismatch between objects and relationships entries!"
    print(f"✓ {len(obj_data):,} images loaded")

    _banner("VG150 pre-processing")
    obj_data, rel_data, rel_df, valid_object_ids = preprocess(
        obj_data, rel_data,
        object_alias_file=OBJECT_ALIAS_FILE,
        alias_file=ALIAS_FILE,
        object_list_file=OBJECT_LIST_FILE,
    )

    _banner("NORMALIZATION")
    norm_rel_df, norm_orig_map, _ = normalize(
        obj_data=obj_data,
        rel_data=rel_data,
        rel_df=rel_df,
        valid_object_ids=valid_object_ids,
        output_dir=OUTPUT_NORM,
        output_file=NORM_OUTPUT_FILE,
        top50_json=NORM_TOP50_FILE,
        top50_txt=NORM_TOP50_TXT_FILE,
        orig_map_file=NORM_ORIG_MAP_FILE
    )
    save_unique_predicates(
        norm_orig_map, _unique_path(NORM_ORIG_MAP_FILE),
        prev_unique_path=None,
        desc="norm unique predicates",
    )
    stmodel = None  # MPNet model, loaded once and reused across all thresholds
    thresholds = SWEEP_THRESHOLDS or [
        SWEEP_MIN_THRESHOLD + i * SWEEP_STEP
        for i in range(round((SWEEP_MAX_THRESHOLD - SWEEP_MIN_THRESHOLD) / SWEEP_STEP))
    ]
    for threshold in thresholds:
        _banner(f"CLUSTERING  threshold={threshold:.2f}")
        output_dir    = os.path.join(OUTPUT_SPLIT, f"threshold_{threshold:.2f}")
        orig_map_file = os.path.join(output_dir, "predicate_original_map.json")
        _, _, cluster_orig_map, stmodel = cluster_llm_split(
            input_rel_df=norm_rel_df,
            valid_object_ids=valid_object_ids,
            orig_map=norm_orig_map,
            rel_data=rel_data,
            output_dir=output_dir,
            output_file=os.path.join(output_dir, "relationships.json"),
            map_file=os.path.join(output_dir, "cluster_map.json"),
            groups_file=os.path.join(output_dir, "cluster_groups.json"),
            top50_json=os.path.join(output_dir, "top50_predicates.json"),
            top50_txt=os.path.join(output_dir, "predicate_list.txt"),
            orig_map_file=orig_map_file,
            distance_threshold=threshold,
            stmodel=stmodel,
            mpnet_model_name=MPNET_MODEL_NAME,
            mpnet_batch_size=MPNET_BATCH_SIZE,
            llm_refine_model=LLM_REFINE_MODEL,
            llm_refine_max_examples=LLM_REFINE_MAX_EXAMPLES,
        )
        save_unique_predicates(
            cluster_orig_map, _unique_path(orig_map_file),
            prev_unique_path=_unique_path(NORM_ORIG_MAP_FILE),
            desc="split unique predicates",
        )

    _banner("✓ Pipeline complete.")


if __name__ == "__main__":
    main()
