"""Small numeric helpers shared by the VG150 analyses."""
import numpy as np
import pandas as pd


def entropy_bits(counts) -> float:
    """Shannon entropy (bits) of a count vector; zero counts are ignored."""
    c = np.asarray(counts, dtype=float)
    c = c[c > 0]
    if c.size == 0:
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def gini(counts) -> float:
    """Gini coefficient of a count vector (0 = uniform, -> 1 = one class takes all).

    Zero counts are kept: computing it over the full vocabulary is what makes
    values comparable across datasets that share the same vocabulary.
    """
    c = np.sort(np.asarray(counts, dtype=float))
    n, total = c.size, c.sum()
    if n == 0 or total == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2 * (idx * c).sum() - (n + 1) * total) / (n * total))


def predicate_frequencies(dataset) -> pd.Series:
    """Relationship count per predicate, reindexed on the full predicate vocabulary.

    Predicates of the vocabulary that never occur are kept with a 0 count, so
    metrics such as Gini or zero-occurrence predicates see them.
    """
    counts = dataset.relationships["predicate"].value_counts()
    if dataset.predicate_list:
        counts = counts.reindex(dataset.predicate_list, fill_value=0)
    return counts.sort_values(ascending=False)
