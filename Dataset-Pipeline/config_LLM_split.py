import os

# Settings for run_pipeline_LLM_split.py, which takes no command-line arguments.
# All four clustering steps use distance threshold 0.25: MPNet merges broadly and
# the LLM then splits clusters that mix different meanings.

# Base folders
BASE_OUTPUT_FOLDER = "./VisualGenome/VG150_1_4"
BASE_INPUT_FOLDER  = "./VisualGenome/VG150_1.4"

# Input data
OBJECTS_INPUT_FILE       = os.path.join(BASE_INPUT_FOLDER, "objects.json")
INPUT_RELATIONSHIPS_FILE = os.path.join(BASE_INPUT_FOLDER, "relationships.json")
ALIAS_FILE               = os.path.join(BASE_INPUT_FOLDER, "relationship_alias.txt")
OBJECT_LIST_FILE         = os.path.join(BASE_INPUT_FOLDER, "object_list.txt")
OBJECT_ALIAS_FILE        = os.path.join(BASE_INPUT_FOLDER, "object_alias.txt")

HF_CACHE_DIR   = ".huggingface_cache"
CUPY_CACHE_DIR = ".cupy_cache"

# MPNet model
MPNET_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
MPNET_BATCH_SIZE = 64

# Local LLM that splits clusters
LLM_REFINE_MODEL       = "Qwen/Qwen2.5-7B-Instruct"
LLM_REFINE_MAX_EXAMPLES = 5

# N: normalization
OUTPUT_NORM          = os.path.join(BASE_OUTPUT_FOLDER, "VG150_NORM")
NORM_OUTPUT_FILE     = os.path.join(OUTPUT_NORM, "relationships.json")
NORM_TOP50_FILE      = os.path.join(OUTPUT_NORM, "top50_predicates.json")
NORM_TOP50_TXT_FILE  = os.path.join(OUTPUT_NORM, "predicate_list.txt")
NORM_ORIG_MAP_FILE   = os.path.join(OUTPUT_NORM, "predicate_original_map.json")

# N+CL: clustering of N
OUTPUT_CLUSTER           = os.path.join(BASE_OUTPUT_FOLDER, "VG150_CLUSTER")
CLUSTER_COSINE_THRESHOLD = 0.25
CLUSTER_OUTPUT_FILE      = os.path.join(OUTPUT_CLUSTER, "relationships.json")
CLUSTER_MAP_FILE         = os.path.join(OUTPUT_CLUSTER, "predicate_cluster_map.json")
CLUSTER_GROUPS_FILE      = os.path.join(OUTPUT_CLUSTER, "predicate_cluster_groups.json")
CLUSTER_TOP50_FILE       = os.path.join(OUTPUT_CLUSTER, "top50_predicates.json")
CLUSTER_TOP50_TXT_FILE   = os.path.join(OUTPUT_CLUSTER, "predicate_list.txt")
CLUSTER_ORIG_MAP_FILE    = os.path.join(OUTPUT_CLUSTER, "predicate_original_map.json")

# N+L: lemmatization of N
OUTPUT_LEMMA         = os.path.join(BASE_OUTPUT_FOLDER, "VG150_LEMMA")
LEMMA_OUTPUT_FILE    = os.path.join(OUTPUT_LEMMA, "relationships.json")
LEMMA_MAP_FILE       = os.path.join(OUTPUT_LEMMA, "predicate_lemma_map.json")
LEMMA_TOP50_FILE     = os.path.join(OUTPUT_LEMMA, "top50_predicates.json")
LEMMA_TOP50_TXT_FILE = os.path.join(OUTPUT_LEMMA, "predicate_list.txt")
LEMMA_ORIG_MAP_FILE  = os.path.join(OUTPUT_LEMMA, "predicate_original_map.json")

# N+L+CL: clustering of N+L
OUTPUT_CLUSTER2            = os.path.join(BASE_OUTPUT_FOLDER, "VG150_LEMMA_CLUSTER")
CLUSTER2_COSINE_THRESHOLD  = 0.25
CLUSTER2_OUTPUT_FILE       = os.path.join(OUTPUT_CLUSTER2, "relationships.json")
CLUSTER2_MAP_FILE          = os.path.join(OUTPUT_CLUSTER2, "predicate_lemma_cluster_map.json")
CLUSTER2_GROUPS_FILE       = os.path.join(OUTPUT_CLUSTER2, "predicate_lemma_cluster_groups.json")
CLUSTER2_TOP50_FILE        = os.path.join(OUTPUT_CLUSTER2, "top50_predicates.json")
CLUSTER2_TOP50_TXT_FILE    = os.path.join(OUTPUT_CLUSTER2, "predicate_list.txt")
CLUSTER2_ORIG_MAP_FILE     = os.path.join(OUTPUT_CLUSTER2, "predicate_original_map.json")

# N+L+CA: canonicalization of N+L
OUTPUT_LEMMA_POS2        = os.path.join(BASE_OUTPUT_FOLDER, "VG150_LEMMA_POS")
POSITIONAL2_OUTPUT_FILE  = os.path.join(OUTPUT_LEMMA_POS2, "relationships.json")
POSITIONAL2_MAP_FILE     = os.path.join(OUTPUT_LEMMA_POS2, "predicate_positional_map.json")
POSITIONAL2_TOP50_FILE   = os.path.join(OUTPUT_LEMMA_POS2, "top50_predicates.json")
POSITIONAL2_TOP50_TXT_FILE = os.path.join(OUTPUT_LEMMA_POS2, "predicate_list.txt")
POSITIONAL2_ORIG_MAP_FILE  = os.path.join(OUTPUT_LEMMA_POS2, "predicate_original_map.json")

# N+L+CL+CA: canonicalization of N+L+CL
OUTPUT_LEMMA_POS        = os.path.join(BASE_OUTPUT_FOLDER, "VG150_LEMMA_CLUSTER_POS")
POSITIONAL_OUTPUT_FILE  = os.path.join(OUTPUT_LEMMA_POS, "relationships.json")
POSITIONAL_MAP_FILE     = os.path.join(OUTPUT_LEMMA_POS, "predicate_positional_map.json")
POSITIONAL_TOP50_FILE   = os.path.join(OUTPUT_LEMMA_POS, "top50_predicates.json")
POSITIONAL_TOP50_TXT_FILE = os.path.join(OUTPUT_LEMMA_POS, "predicate_list.txt")
POSITIONAL_ORIG_MAP_FILE  = os.path.join(OUTPUT_LEMMA_POS, "predicate_original_map.json")

# N+L+CA+CL: clustering of N+L+CA
OUTPUT_CLUSTER4            = os.path.join(BASE_OUTPUT_FOLDER, "VG150_LEMMA_POS_CLUSTER")
CLUSTER4_COSINE_THRESHOLD  = 0.25
CLUSTER4_OUTPUT_FILE       = os.path.join(OUTPUT_CLUSTER4, "relationships.json")
CLUSTER4_MAP_FILE          = os.path.join(OUTPUT_CLUSTER4, "predicate_lemma_pos2_cluster_map.json")
CLUSTER4_GROUPS_FILE       = os.path.join(OUTPUT_CLUSTER4, "predicate_lemma_pos2_cluster_groups.json")
CLUSTER4_TOP50_FILE        = os.path.join(OUTPUT_CLUSTER4, "top50_predicates.json")
CLUSTER4_TOP50_TXT_FILE    = os.path.join(OUTPUT_CLUSTER4, "predicate_list.txt")
CLUSTER4_ORIG_MAP_FILE     = os.path.join(OUTPUT_CLUSTER4, "predicate_original_map.json")

# N+L+CL+CA+CL: clustering of N+L+CL+CA
OUTPUT_CLUSTER3            = os.path.join(BASE_OUTPUT_FOLDER, "VG150_LEMMA_CLUSTER_POS_CLUSTER")
CLUSTER3_COSINE_THRESHOLD  = 0.25
CLUSTER3_OUTPUT_FILE       = os.path.join(OUTPUT_CLUSTER3, "relationships.json")
CLUSTER3_MAP_FILE          = os.path.join(OUTPUT_CLUSTER3, "predicate_lemma_pos_cluster_map.json")
CLUSTER3_GROUPS_FILE       = os.path.join(OUTPUT_CLUSTER3, "predicate_lemma_pos_cluster_groups.json")
CLUSTER3_TOP50_FILE        = os.path.join(OUTPUT_CLUSTER3, "top50_predicates.json")
CLUSTER3_TOP50_TXT_FILE    = os.path.join(OUTPUT_CLUSTER3, "predicate_list.txt")
CLUSTER3_ORIG_MAP_FILE     = os.path.join(OUTPUT_CLUSTER3, "predicate_original_map.json")

# N+CA: canonicalization of N
OUTPUT_NORM_POS            = os.path.join(BASE_OUTPUT_FOLDER, "VG150_NORM_POS")
NORM_POS_OUTPUT_FILE       = os.path.join(OUTPUT_NORM_POS, "relationships.json")
NORM_POS_MAP_FILE          = os.path.join(OUTPUT_NORM_POS, "predicate_positional_map.json")
NORM_POS_TOP50_FILE        = os.path.join(OUTPUT_NORM_POS, "top50_predicates.json")
NORM_POS_TOP50_TXT_FILE    = os.path.join(OUTPUT_NORM_POS, "predicate_list.txt")
NORM_POS_ORIG_MAP_FILE     = os.path.join(OUTPUT_NORM_POS, "predicate_original_map.json")
