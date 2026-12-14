"""Run the full predicate refinement pipeline with LLM-split clustering.

Reads the raw VG objects and relationships and writes the nine refined variants:
N, N+CA, N+CL, N+L, N+L+CA, N+L+CA+CL, N+L+CL, N+L+CL+CA and N+L+CL+CA+CL.
Each clustering step merges predicates with MPNet, then the LLM splits each
cluster into sub-clusters of equivalent predicates (steps/cluster_llm_split.py).
MPNet and the LLM are loaded once. All settings come from config_LLM_split.py.

Usage:
    python run_pipeline_LLM_split.py
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config_LLM_split import HF_CACHE_DIR, CUPY_CACHE_DIR
os.environ["HF_HOME"]                    = HF_CACHE_DIR
os.environ["HUGGINGFACE_HUB_CACHE"]      = HF_CACHE_DIR
os.environ["TRANSFORMERS_CACHE"]         = HF_CACHE_DIR
os.environ["SENTENCE_TRANSFORMERS_HOME"] = HF_CACHE_DIR
os.environ["CUPY_CACHE_DIR"]             = CUPY_CACHE_DIR

from config_LLM_split import (
    BASE_OUTPUT_FOLDER,
    OBJECTS_INPUT_FILE, INPUT_RELATIONSHIPS_FILE,
    ALIAS_FILE, OBJECT_ALIAS_FILE, OBJECT_LIST_FILE,
    OUTPUT_NORM,
    NORM_OUTPUT_FILE, NORM_TOP50_FILE, NORM_TOP50_TXT_FILE, NORM_ORIG_MAP_FILE,
    MPNET_MODEL_NAME, MPNET_BATCH_SIZE,LLM_REFINE_MODEL, LLM_REFINE_MAX_EXAMPLES,
    # N+CL
    CLUSTER_COSINE_THRESHOLD,
    OUTPUT_CLUSTER, CLUSTER_OUTPUT_FILE, CLUSTER_MAP_FILE, CLUSTER_GROUPS_FILE,
    CLUSTER_TOP50_FILE, CLUSTER_TOP50_TXT_FILE, CLUSTER_ORIG_MAP_FILE,
    # N+CA
    OUTPUT_NORM_POS, NORM_POS_OUTPUT_FILE, NORM_POS_MAP_FILE,
    NORM_POS_TOP50_FILE, NORM_POS_TOP50_TXT_FILE, NORM_POS_ORIG_MAP_FILE,
    # N+L
    OUTPUT_LEMMA, LEMMA_OUTPUT_FILE, LEMMA_MAP_FILE,
    LEMMA_TOP50_FILE, LEMMA_TOP50_TXT_FILE, LEMMA_ORIG_MAP_FILE,
    # N+L+CA
    OUTPUT_LEMMA_POS2, POSITIONAL2_OUTPUT_FILE, POSITIONAL2_MAP_FILE,
    POSITIONAL2_TOP50_FILE, POSITIONAL2_TOP50_TXT_FILE, POSITIONAL2_ORIG_MAP_FILE,
    # N+L+CA+CL
    CLUSTER4_COSINE_THRESHOLD,
    OUTPUT_CLUSTER4, CLUSTER4_OUTPUT_FILE, CLUSTER4_MAP_FILE, CLUSTER4_GROUPS_FILE,
    CLUSTER4_TOP50_FILE, CLUSTER4_TOP50_TXT_FILE, CLUSTER4_ORIG_MAP_FILE,
    # N+L+CL
    CLUSTER2_COSINE_THRESHOLD,
    OUTPUT_CLUSTER2, CLUSTER2_OUTPUT_FILE, CLUSTER2_MAP_FILE, CLUSTER2_GROUPS_FILE,
    CLUSTER2_TOP50_FILE, CLUSTER2_TOP50_TXT_FILE, CLUSTER2_ORIG_MAP_FILE,
    # N+L+CL+CA
    OUTPUT_LEMMA_POS, POSITIONAL_OUTPUT_FILE, POSITIONAL_MAP_FILE,
    POSITIONAL_TOP50_FILE, POSITIONAL_TOP50_TXT_FILE, POSITIONAL_ORIG_MAP_FILE,
    # N+L+CL+CA+CL
    CLUSTER3_COSINE_THRESHOLD,
    OUTPUT_CLUSTER3, CLUSTER3_OUTPUT_FILE, CLUSTER3_MAP_FILE, CLUSTER3_GROUPS_FILE,
    CLUSTER3_TOP50_FILE, CLUSTER3_TOP50_TXT_FILE, CLUSTER3_ORIG_MAP_FILE,
)

from steps.preprocess import preprocess
from steps.normalize  import normalize
from steps.lemmatize  import lemmatize
from steps.positional import positional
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
    _banner("STEP 0  Load raw data")

    os.makedirs(BASE_OUTPUT_FOLDER, exist_ok=True)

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

    _banner("NORM -> POSITIONAL")
    norm_pos_rel_df, norm_pos_orig_map, _, nlp, norm_pos_split = positional(
        input_rel_df     = norm_rel_df,
        valid_object_ids = valid_object_ids,
        orig_map         = norm_orig_map,
        rel_data         = rel_data,
        output_dir       = OUTPUT_NORM_POS,
        output_file      = NORM_POS_OUTPUT_FILE,
        map_file         = NORM_POS_MAP_FILE,
        top50_json       = NORM_POS_TOP50_FILE,
        top50_txt        = NORM_POS_TOP50_TXT_FILE,
        orig_map_file    = NORM_POS_ORIG_MAP_FILE,
        label            = "positional_norm",
        nlp              = None,
    )
    save_unique_predicates(
        norm_pos_orig_map, _unique_path(NORM_POS_ORIG_MAP_FILE),
        prev_unique_path=_unique_path(NORM_ORIG_MAP_FILE),
        splits=norm_pos_split,
        desc="positional_norm unique predicates",
    )

    _banner("NORM -> CLUSTER (LLM SPLIT)")
    _, _, cluster_a_orig_map, stmodel = cluster_llm_split(
        input_rel_df       = norm_rel_df,
        valid_object_ids   = valid_object_ids,
        orig_map           = norm_orig_map,
        distance_threshold = CLUSTER_COSINE_THRESHOLD,
        output_dir         = OUTPUT_CLUSTER,
        output_file        = CLUSTER_OUTPUT_FILE,
        map_file           = CLUSTER_MAP_FILE,
        groups_file        = CLUSTER_GROUPS_FILE,
        top50_json         = CLUSTER_TOP50_FILE,
        top50_txt          = CLUSTER_TOP50_TXT_FILE,
        orig_map_file      = CLUSTER_ORIG_MAP_FILE,
        rel_data           = rel_data,
        label              = "cluster_A",
        stmodel            = None,
        mpnet_model_name   = MPNET_MODEL_NAME,
        llm_refine_model   = LLM_REFINE_MODEL,
        mpnet_batch_size   = MPNET_BATCH_SIZE,
        llm_refine_max_examples = LLM_REFINE_MAX_EXAMPLES,
    )
    save_unique_predicates(
        cluster_a_orig_map, _unique_path(CLUSTER_ORIG_MAP_FILE),
        prev_unique_path=_unique_path(NORM_ORIG_MAP_FILE),
        desc="cluster_A unique predicates",
    )

    _banner("NORM -> LEMMA")
    lemma_rel_df, lemma_map, lemma_orig_map, nlp, lemma_split = lemmatize(
        norm_rel_df=norm_rel_df,
        norm_orig_map=norm_orig_map,
        valid_object_ids=valid_object_ids,
        rel_data=rel_data,
        nlp=nlp,
        output_dir=OUTPUT_LEMMA,
        output_file=LEMMA_OUTPUT_FILE,
        map_file=LEMMA_MAP_FILE,
        top50_file=LEMMA_TOP50_FILE,
        top50_txt_file=LEMMA_TOP50_TXT_FILE,
        orig_map_file=LEMMA_ORIG_MAP_FILE
    )
    save_unique_predicates(
        lemma_orig_map, _unique_path(LEMMA_ORIG_MAP_FILE),
        prev_unique_path=_unique_path(NORM_ORIG_MAP_FILE),
        splits=lemma_split,
        desc="lemma unique predicates",
    )

    _banner("LEMMA->POSITIONAL")
    pos2_rel_df, pos2_orig_map, _, nlp, pos2_split = positional(
        input_rel_df     = lemma_rel_df,
        valid_object_ids = valid_object_ids,
        orig_map         = lemma_orig_map,
        rel_data         = rel_data,
        output_dir       = OUTPUT_LEMMA_POS2,
        output_file      = POSITIONAL2_OUTPUT_FILE,
        map_file         = POSITIONAL2_MAP_FILE,
        top50_json       = POSITIONAL2_TOP50_FILE,
        top50_txt        = POSITIONAL2_TOP50_TXT_FILE,
        orig_map_file    = POSITIONAL2_ORIG_MAP_FILE,
        label            = "positional_B",
        nlp              = nlp,
    )
    save_unique_predicates(
        pos2_orig_map, _unique_path(POSITIONAL2_ORIG_MAP_FILE),
        prev_unique_path=_unique_path(LEMMA_ORIG_MAP_FILE),
        splits=pos2_split,
        desc="positional_B unique predicates",
    )

    _banner("LEMMA -> POSITIONAL -> CLUSTER (LLM SPLIT)")
    _, _, cluster_b_orig_map, stmodel = cluster_llm_split(
        input_rel_df       = pos2_rel_df,
        valid_object_ids   = valid_object_ids,
        orig_map           = pos2_orig_map,
        distance_threshold = CLUSTER4_COSINE_THRESHOLD,
        output_dir         = OUTPUT_CLUSTER4,
        output_file        = CLUSTER4_OUTPUT_FILE,
        map_file           = CLUSTER4_MAP_FILE,
        groups_file        = CLUSTER4_GROUPS_FILE,
        top50_json         = CLUSTER4_TOP50_FILE,
        top50_txt          = CLUSTER4_TOP50_TXT_FILE,
        orig_map_file      = CLUSTER4_ORIG_MAP_FILE,
        rel_data           = rel_data,
        label              = "cluster_B",
        stmodel            = stmodel,
        mpnet_model_name   = MPNET_MODEL_NAME,
        llm_refine_model   = LLM_REFINE_MODEL,
        mpnet_batch_size   = MPNET_BATCH_SIZE,
        llm_refine_max_examples = LLM_REFINE_MAX_EXAMPLES,
    )
    save_unique_predicates(
        cluster_b_orig_map, _unique_path(CLUSTER4_ORIG_MAP_FILE),
        prev_unique_path=_unique_path(POSITIONAL2_ORIG_MAP_FILE),
        desc="cluster_B unique predicates",
    )

    _banner("LEMMA -> CLUSTER (LLM SPLIT)")
    cluster2_rel_df, cluster2_map, cluster2_orig_map, stmodel = cluster_llm_split(
        input_rel_df       = lemma_rel_df,
        valid_object_ids   = valid_object_ids,
        orig_map           = lemma_orig_map,
        distance_threshold = CLUSTER2_COSINE_THRESHOLD,
        output_dir         = OUTPUT_CLUSTER2,
        output_file        = CLUSTER2_OUTPUT_FILE,
        map_file           = CLUSTER2_MAP_FILE,
        groups_file        = CLUSTER2_GROUPS_FILE,
        top50_json         = CLUSTER2_TOP50_FILE,
        top50_txt          = CLUSTER2_TOP50_TXT_FILE,
        orig_map_file      = CLUSTER2_ORIG_MAP_FILE,
        rel_data           = rel_data,
        label              = "cluster_C1",
        stmodel            = stmodel,
        mpnet_model_name   = MPNET_MODEL_NAME,
        llm_refine_model   = LLM_REFINE_MODEL,
        mpnet_batch_size   = MPNET_BATCH_SIZE,
        llm_refine_max_examples = LLM_REFINE_MAX_EXAMPLES,
    )
    save_unique_predicates(
        cluster2_orig_map, _unique_path(CLUSTER2_ORIG_MAP_FILE),
        prev_unique_path=_unique_path(LEMMA_ORIG_MAP_FILE),
        desc="cluster_C1 unique predicates",
    )

    _banner("LEMMA -> CLUSTER -> POSITIONAL")
    pos_rel_df, pos_orig_map, _, nlp, pos_split = positional(
        input_rel_df     = cluster2_rel_df,
        valid_object_ids = valid_object_ids,
        orig_map         = cluster2_orig_map,
        rel_data         = rel_data,
        output_dir       = OUTPUT_LEMMA_POS,
        output_file      = POSITIONAL_OUTPUT_FILE,
        map_file         = POSITIONAL_MAP_FILE,
        top50_json       = POSITIONAL_TOP50_FILE,
        top50_txt        = POSITIONAL_TOP50_TXT_FILE,
        orig_map_file    = POSITIONAL_ORIG_MAP_FILE,
        label            = "positional_C",
        nlp              = nlp,
    )
    save_unique_predicates(
        pos_orig_map, _unique_path(POSITIONAL_ORIG_MAP_FILE),
        prev_unique_path=_unique_path(CLUSTER2_ORIG_MAP_FILE),
        splits=pos_split,
        desc="positional_C unique predicates",
    )

    _banner("LEMMA -> CLUSTER -> POSITIONAL -> CLUSTER (LLM SPLIT)")
    _, _, cluster_c2_orig_map, stmodel = cluster_llm_split(
        input_rel_df       = pos_rel_df,
        valid_object_ids   = valid_object_ids,
        orig_map           = pos_orig_map,
        distance_threshold = CLUSTER3_COSINE_THRESHOLD,
        output_dir         = OUTPUT_CLUSTER3,
        output_file        = CLUSTER3_OUTPUT_FILE,
        map_file           = CLUSTER3_MAP_FILE,
        groups_file        = CLUSTER3_GROUPS_FILE,
        top50_json         = CLUSTER3_TOP50_FILE,
        top50_txt          = CLUSTER3_TOP50_TXT_FILE,
        orig_map_file      = CLUSTER3_ORIG_MAP_FILE,
        rel_data           = rel_data,
        label              = "cluster_C2",
        stmodel            = stmodel,
        mpnet_model_name   = MPNET_MODEL_NAME,
        llm_refine_model   = LLM_REFINE_MODEL,
        mpnet_batch_size   = MPNET_BATCH_SIZE,
        llm_refine_max_examples = LLM_REFINE_MAX_EXAMPLES,
    )
    save_unique_predicates(
        cluster_c2_orig_map, _unique_path(CLUSTER3_ORIG_MAP_FILE),
        prev_unique_path=_unique_path(POSITIONAL_ORIG_MAP_FILE),
        desc="cluster_C2 unique predicates",
    )

    _banner("✓ Pipeline complete.")


if __name__ == "__main__":
    main()
