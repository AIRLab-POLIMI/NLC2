"""Clustering step with LLM splitting (used by both runners).

Embeds the predicates with MPNet, clusters them with average-linkage cosine
distance, then has a local LLM split each cluster into sub-clusters of
equivalent predicates (utils/llm_refine_split.py).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import pandas as pd
from sklearn.preprocessing import normalize as sknormalize

from utils.clustering import (
    _load_model,
    build_pred_example,
    mpnet_embed_predicates,
    run_agglomerative_clustering,
    build_cluster_map,
)
from utils.io_helpers import reconstruct_relationships_json, save_top50, save_json, compose_map
from utils.llm_refine_split import _load_llm, split_cluster_map


def cluster_llm_split(
    input_rel_df: pd.DataFrame,
    valid_object_ids: set,
    orig_map: dict,
    distance_threshold: float,
    output_dir: str,
    output_file: str,
    map_file: str,
    groups_file: str,
    top50_json: str,
    top50_txt: str,
    orig_map_file: str,
    rel_data: list,
    label: str = "cluster_llm_split",
    stmodel=None,
    mpnet_model_name: str = "sentence-transformers/all-mpnet-base-v2",
    llm_refine_model: str = "Qwen/Qwen2.5-7B-Instruct",
    mpnet_batch_size: int = 64,
    llm_refine_max_examples: int = 5,
):
    """Cluster input_rel_df's predicates, split clusters with the LLM, and write the outputs.

    Returns (cluster_rel_df, cluster_map, composed_orig_map, stmodel).
    """
    os.makedirs(output_dir, exist_ok=True)

    if stmodel is None:
        stmodel = _load_model(mpnet_model_name)

    unique_predicates = input_rel_df["predicate"].unique().tolist()
    print(f"Unique predicates in input: {len(unique_predicates):,}")

    predexample     = build_pred_example(input_rel_df)
    emb_matrix      = mpnet_embed_predicates(
        unique_predicates, predexample, stmodel, batch_size=mpnet_batch_size,
    )
    emb_matrix_norm = sknormalize(emb_matrix)
    print(f"Embedded {len(unique_predicates):,} predicates; matrix {emb_matrix.shape}")

    labels = run_agglomerative_clustering(emb_matrix_norm, distance_threshold)

    freq_dict = input_rel_df["predicate"].value_counts().to_dict()
    cluster_map, rep_groups = build_cluster_map(unique_predicates, labels, freq_dict)

    # Split each cluster into sub-clusters of equivalent predicates.
    llm_model, llm_tok = _load_llm(llm_refine_model)
    cluster_map, rep_groups, _ = split_cluster_map(
        rep_groups, freq_dict, predexample, llm_model, llm_tok,
        audit_path=os.path.join(output_dir, "llm_split_decisions.json"),
        max_examples=llm_refine_max_examples,
    )

    save_json(cluster_map, map_file,    desc=f"{label} map")
    save_json(rep_groups,  groups_file, desc=f"{label} groups")

    cluster_rel_df = input_rel_df.copy()
    cluster_rel_df["predicate"] = cluster_rel_df["predicate"].map(
        lambda p: cluster_map.get(p, p)
    )
    col = cluster_rel_df["predicate"]
    print(f"✓ cluster_rel_df: {len(cluster_rel_df):,} rows")
    print(f"  Unique predicates after clustering: {col.nunique():,}")

    save_top50(cluster_rel_df, valid_object_ids, top50_json, top50_txt, label=label)

    cluster_rel_data = reconstruct_relationships_json(rel_data, cluster_rel_df)
    with open(output_file, "w") as f:
        json.dump(cluster_rel_data, f)
    print(f"✓ Saved {label} relationships.json → {output_file}")

    composed_orig_map = compose_map(orig_map, cluster_map)
    save_json(composed_orig_map, orig_map_file, desc=f"original→{label} map")

    return cluster_rel_df, cluster_map, composed_orig_map, stmodel