import numpy as np
import pandas as pd

from utils.classes import Dataset150

REL_BINS = [-1, 0, 5, 10, 15, 20, np.inf]
REL_BIN_LABELS = ["0", "1-5", "6-10", "11-15", "16-20", "20+"]


def image_statistics(dataset: Dataset150, recall_k: int = 2):
    """Compute and save the image-level metrics of the 150 version:
    - Relationships, images, images without relationships
    - Mean / median / std relationships per image (over images with >= 1 relationship)
    - Histogram of relationships per image
    - Predicate diversity per image, images with a single distinct predicate
    - Rel-Object Density Correlation: corr(#relationships, #boxes taking part in them) per image
    - Recall feasibility (k): per predicate, fraction of the images containing it where it occurs
      >= k times, averaged over the vocabulary (absent predicates count as 0)
    - Mean graph density: distinct directed (subject box, object box) pairs / (n * (n - 1))
    - Predicate co-occurrence sparsity: fraction of predicate pairs never seen in the same image
    """
    images = dataset.images
    rels = dataset.relationships
    n_rels = images["num_relationships"]
    non_empty = n_rels[n_rels > 0]
    m = dataset.metrics

    m["Fully-Filtered Relationships"] = len(rels)
    m["Total Images"] = len(images)
    m["Images Without Valid Relationships"] = int((n_rels == 0).sum())
    m["Mean Valid Relationships per Image"] = float(non_empty.mean()) if len(non_empty) else 0.0
    m["Median Valid Relationships per Image"] = float(non_empty.median()) if len(non_empty) else 0.0
    m["Std Valid Relationships per Image"] = float(non_empty.std(ddof=0)) if len(non_empty) else 0.0

    hist = pd.cut(n_rels, bins=REL_BINS, labels=REL_BIN_LABELS).value_counts().reindex(REL_BIN_LABELS, fill_value=0)
    for label, count in hist.items():
        m[f"Images with {label} relationships"] = int(count)

    if rels.empty:
        return

    diversity = rels.groupby("image_idx")["predicate"].nunique()
    m["Mean Predicate Diversity per Image"] = float(diversity.mean())
    m["Images with 1 Unique Predicate"] = int((diversity == 1).sum())

    nodes = (
        pd.concat([
            rels[["image_idx", "subject_box"]].rename(columns={"subject_box": "box"}),
            rels[["image_idx", "object_box"]].rename(columns={"object_box": "box"}),
        ])
        .drop_duplicates()
        .groupby("image_idx")
        .size()
    )
    rels_per_image = rels.groupby("image_idx").size()
    m["Rel-Object Density Correlation"] = (
        float(np.nan_to_num(rels_per_image.corr(nodes.reindex(rels_per_image.index)))) if len(nodes) >= 2 else 0.0
    )

    vocab = dataset.predicate_list or sorted(rels["predicate"].unique())
    per_image_pred = rels.groupby(["predicate", "image_idx"]).size()
    feasibility = (per_image_pred >= recall_k).groupby(level="predicate").mean().reindex(vocab, fill_value=0.0)
    m[f"Mean Predicate Recall Feasibility (k={recall_k})"] = float(feasibility.mean())

    directed_pairs = rels.drop_duplicates(["image_idx", "subject_box", "object_box"]).groupby("image_idx").size()
    density = (directed_pairs / (nodes * (nodes - 1)))[nodes >= 2]
    m["Mean Graph Density per Image"] = float(density.mean()) if len(density) else 0.0

    presence = (
        pd.crosstab(rels["image_idx"], rels["predicate"])
        .reindex(columns=vocab, fill_value=0)
        .to_numpy() > 0
    ).astype(np.int32)
    cooccurrence = presence.T @ presence
    upper = np.triu_indices(len(vocab), k=1)
    m["Predicate Co-occurrence Sparsity"] = float((cooccurrence[upper] == 0).mean()) if len(vocab) > 1 else 0.0
