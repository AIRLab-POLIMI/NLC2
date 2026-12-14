import os
# Settings for run_cluster_sweep.py, which takes no command-line arguments.

# Paths
SWEEP_ROOT        = "./VisualGenome/VG150_CLUSTER_SWEEP"
BASE_INPUT_FOLDER = "./VisualGenome/VG150_1.4"

# Input data
OBJECTS_INPUT_FILE       = os.path.join(BASE_INPUT_FOLDER, "objects.json")
INPUT_RELATIONSHIPS_FILE = os.path.join(BASE_INPUT_FOLDER, "relationships.json")
ALIAS_FILE               = os.path.join(BASE_INPUT_FOLDER, "relationship_alias.txt")
OBJECT_LIST_FILE         = os.path.join(BASE_INPUT_FOLDER, "object_list.txt")
OBJECT_ALIAS_FILE        = os.path.join(BASE_INPUT_FOLDER, "object_alias.txt")

# Model caches
HF_CACHE_DIR   = "./huggingface_cache"
CUPY_CACHE_DIR = "./cupy_cache"

# Models
MPNET_MODEL_NAME        = "sentence-transformers/all-mpnet-base-v2"
MPNET_BATCH_SIZE        = 64
LLM_REFINE_MODEL        = "Qwen/Qwen2.5-7B-Instruct"
LLM_REFINE_MAX_EXAMPLES = 5

# Threshold grid: MIN up to MAX (excluded) in STEP increments
SWEEP_MIN_THRESHOLD = 0.05
SWEEP_MAX_THRESHOLD = 0.40
SWEEP_STEP          = 0.05

# If non-empty, used instead of the min/max/step grid.
SWEEP_THRESHOLDS: list[float] = []

# Clustering outputs, one threshold_<t> folder per threshold
OUTPUT_SPLIT = os.path.join(SWEEP_ROOT, "SPLIT")

# Normalization output, written once and shared by every threshold
OUTPUT_NORM         = os.path.join(SWEEP_ROOT, "VG150_NORM")
NORM_OUTPUT_FILE    = os.path.join(OUTPUT_NORM, "relationships.json")
NORM_TOP50_FILE     = os.path.join(OUTPUT_NORM, "top50_predicates.json")
NORM_TOP50_TXT_FILE = os.path.join(OUTPUT_NORM, "predicate_list.txt")
NORM_ORIG_MAP_FILE  = os.path.join(OUTPUT_NORM, "predicate_original_map.json")
