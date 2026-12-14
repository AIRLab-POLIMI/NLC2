import numpy as np
import pandas as pd

from utils.classes import Dataset150
from utils.stats_helpers import entropy_bits, gini, predicate_frequencies


def zipf_exponent(freq: pd.Series) -> float:
    """Slope of the log(count) vs log(rank) fit, sign-flipped (alpha ~ 1 for Zipfian data)."""
    counts = np.sort(freq[freq > 0].to_numpy(dtype=float))[::-1]
    if counts.size < 2:
        return 0.0
    slope, _ = np.polyfit(np.log(np.arange(1, counts.size + 1)), np.log(counts), 1)
    return float(-slope)


def predicate_distribution(
    dataset: Dataset150,
    head_threshold: int = 10000,
    tail_threshold: int = 5000,
    long_tail_k: int = 100,
):
    """Compute and save the predicate frequency distribution metrics of the 150 version:
    - Unique Predicates (vocabulary size), Shannon entropy, Gini, Top-5/10 coverage,
      zero-occurrence predicates, coefficient of variation, Zipf exponent
    - Class imbalance: head = count > head_threshold, tail = 0 < count <= tail_threshold;
      Head/Tail Ratio = relationships in head / relationships in tail
    - Long-tail fraction (share of the vocabulary with 0 < count <= k), effective number of classes (2^H)
    """
    freq = predicate_frequencies(dataset)
    dataset.tables["predicate_frequency"] = freq
    total = freq.sum()
    positive = freq[freq > 0]
    m = dataset.metrics

    h = entropy_bits(freq)
    m["Unique Predicates"] = len(freq)
    m["Predicate Shannon Entropy (bits)"] = h
    m["Predicate Gini Coefficient"] = gini(freq)
    m["Top-5 Predicate Coverage (%)"] = freq.head(5).sum() / total if total else 0.0
    m["Top-10 Predicate Coverage (%)"] = freq.head(10).sum() / total if total else 0.0
    m["Zero-occurrence Predicates"] = int((freq == 0).sum())
    m["Predicate Frequency CV"] = float(positive.std(ddof=0) / positive.mean()) if len(positive) else 0.0
    m["Zipf Exponent (alpha)"] = zipf_exponent(freq)

    head = positive[positive > head_threshold]
    tail = positive[positive <= tail_threshold]
    m["Head/Tail Ratio"] = head.sum() / tail.sum() if tail.sum() else np.nan
    m["Number of Head Classes"] = len(head)
    m["Number of Tail Classes"] = len(tail)
    m[f"Long-Tail Fraction (k={long_tail_k})"] = ((freq > 0) & (freq <= long_tail_k)).sum() / len(freq) if len(freq) else 0.0
    m["Effective Number of Classes"] = 2 ** h
