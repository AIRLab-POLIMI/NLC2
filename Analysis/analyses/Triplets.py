import numpy as np
import pandas as pd

from utils.classes import Dataset150
from utils.stats_helpers import entropy_bits, gini


def triplet_statistics(dataset: Dataset150, topk_entity: int = 5):
    """Compute and save the triplet- and entity-level metrics of the 150 version,
    on (subject class, predicate, object class):
    - Unique triplet ratio, singleton triplet fraction, mean triplet frequency
    - Mean subject / object vocabulary size per predicate
    - Mean predicate-conditioned object Gini and subject/object class Gini (full object vocabulary)
    - IAA Proxy: over (subject, object) class pairs annotated with >= 2 predicates,
      mean share of the majority predicate
    - Degenerate Relationship Fraction: subject class == object class (e.g. man-near-man)
    - Top-k subject / object coverage, entity-pair entropy (bits)
    """
    rels = dataset.relationships
    m = dataset.metrics
    n = len(rels)
    if n == 0:
        return
    obj_vocab = dataset.object_list or sorted(set(rels["subject_name"]) | set(rels["object_name"]))

    triplets = rels.groupby(["subject_name", "predicate", "object_name"]).size()
    m["Unique Triplet Ratio"] = len(triplets) / n

    class_freq = (
        pd.concat([rels["subject_name"], rels["object_name"]])
        .value_counts()
        .reindex(obj_vocab, fill_value=0)
    )
    m["Subject/Object Class Gini"] = gini(class_freq)

    m["Singleton Triplet Fraction"] = float((triplets == 1).mean())
    m["Mean Triplet Frequency"] = n / len(triplets)

    by_pred = rels.groupby("predicate")
    m["Mean Subject Vocab per Predicate"] = float(by_pred["subject_name"].nunique().mean())
    m["Mean Object Vocab per Predicate"] = float(by_pred["object_name"].nunique().mean())

    pred_obj = pd.crosstab(rels["predicate"], rels["object_name"]).reindex(columns=obj_vocab, fill_value=0)
    m["Mean Pred-Conditioned Object Gini"] = float(np.mean([gini(row) for row in pred_obj.to_numpy()]))

    per_pair = rels.groupby(["subject_name", "object_name", "predicate"]).size().groupby(level=["subject_name", "object_name"])
    agreement = (per_pair.max() / per_pair.sum())[per_pair.size() >= 2]
    m["IAA Proxy"] = float(agreement.mean()) if len(agreement) else 1.0

    m["Degenerate Relationship Fraction"] = float((rels["subject_label"] == rels["object_label"]).mean())

    m[f"Top-{topk_entity} Subject Coverage (%)"] = rels["subject_name"].value_counts().head(topk_entity).sum() / n
    m[f"Top-{topk_entity} Object Coverage (%)"] = rels["object_name"].value_counts().head(topk_entity).sum() / n
    m["Entity Pair Entropy (bits)"] = entropy_bits(rels.groupby(["subject_name", "object_name"]).size())
