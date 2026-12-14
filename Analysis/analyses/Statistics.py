import pandas as pd

from utils.classes import Dataset
from analyses.Mapping import canon

def pareto_coverage(predicates_df: pd.DataFrame, coverage_threshold: float = 0.8) -> int:
    """Return the number of most frequent predicates that cover coverage_threshold of the relationships."""
    sorted_predicates = predicates_df.sort_values(by='frequency', ascending=False)
    
    sorted_predicates['cumulative_frequency'] = sorted_predicates['frequency'].cumsum()
    
    total_frequency = sorted_predicates['frequency'].sum()
    
    num_predicates = (sorted_predicates['cumulative_frequency'] / total_frequency < coverage_threshold).sum() + 1
    
    return num_predicates

def dataset_statistics(dataset: Dataset):
    """Store relationship and predicate statistics of `dataset` in dataset.metrics.

    Includes counts, relationships per image, predicate frequencies, words per
    predicate, 80% Pareto coverage and the number of predicates the mapping changes.
    """

    frequency_df = dataset.relationships.groupby("predicate").size().reset_index(name="frequency")
    dataset.predicates = frequency_df

    dataset.metrics = {}
    dataset.metrics["num_relationships"] = len(dataset.relationships)
    dataset.metrics["num_unique_predicates"] = dataset.predicates["predicate"].nunique()
    dataset.metrics["num_predicates_freq_gt_10"] = int((dataset.predicates["frequency"] > 10).sum())
    dataset.metrics["max_relationships_per_image"] = dataset.relationships.groupby("image_id").size().max()
    dataset.metrics["min_relationships_per_image"] = dataset.relationships.groupby("image_id").size().min()
    dataset.metrics["mean_relationships_per_image"] = dataset.relationships.groupby("image_id").size().mean()
    dataset.metrics["median_relationships_per_image"] = dataset.relationships.groupby("image_id").size().median()
    dataset.metrics["max_predicate_frequency"] = dataset.predicates["frequency"].max()
    dataset.metrics["min_predicate_frequency"] = dataset.predicates["frequency"].min()
    dataset.metrics["mean_predicate_frequency"] = dataset.predicates["frequency"].mean()
    dataset.metrics["median_predicate_frequency"] = dataset.predicates["frequency"].median()
    dataset.metrics["avg_words_per_predicate"] = dataset.predicates["predicate"].apply(lambda x: len(x.split())).mean()
    dataset.metrics["pareto_coverage"] = pareto_coverage(dataset.predicates)
    if dataset.mapping:
        # Compare in one spelling: map keys use spaces, values use "_".
        dataset.metrics["num_predicates_changed_by_mapping"] = sum(1 for k, v in dataset.mapping.items() if canon(k) != canon(v))
    else:
        dataset.metrics["num_predicates_changed_by_mapping"] = 0
