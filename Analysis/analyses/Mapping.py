"""VG150 predicate provenance and relationship-frequency changes against a baseline.

Counts are comparisons of class frequencies; they do NOT identify the exact rows
newly inserted, deleted, or relabeled in the underlying HDF5 files.
"""
from collections import defaultdict
import numpy as np
import pandas as pd

from utils.classes import Dataset150
from utils.vg150_helpers import sentence_preprocess

CATEGORIES = ["unchanged", "changed form", "merged", "new"]
CATEGORY_METRICS = (
    ("Predicate Names Added", "predicate_names_added"),
    ("Relationships", "current_relationships"),
    ("Baseline Source Relationships", "baseline_source_relationships"),
    ("Net Relationship Change", "net_relationship_change"),
    ("Relationship Frequency Increases", "frequency_increases"),
    ("Relationship Frequency Decreases", "frequency_decreases"),
)


def canon(predicate: str) -> str:
    """Comparable predicate form: lowercase, '_' -> ' ', punctuation removed."""
    return " ".join(sentence_preprocess(predicate.replace("_", " ")).split())


def _canonical_frequency(frequency: pd.Series) -> dict[str, int]:
    """Aggregate potentially differently formatted names with identical canonical form."""
    result: dict[str, int] = defaultdict(int)
    for name, count in frequency.items():
        result[canon(str(name))] += int(count)
    return dict(result)


def _record_category_metrics(dataset: Dataset150, summary: pd.DataFrame) -> None:
    for category in CATEGORIES:
        for suffix, column in CATEGORY_METRICS:
            dataset.metrics[f"{category.title()} {suffix}"] = summary.at[category, column]


def predicate_mapping(
    dataset: Dataset150,
    baseline_vocab: list[str],
    alias_dict: dict[str, str] | None = None,
    baseline_frequencies: pd.Series | None = None,
):
    """Compare each variant predicate with its baseline source predicates.

    dataset.mapping is {original predicate: resulting predicate}. Baseline
    predicates absent from the mapping map to themselves if they are still in the
    vocabulary; non-baseline originals are ignored. Each resulting predicate is:
      unchanged:    its only source is its own baseline label
      changed form: its only source is a different baseline label
      merged:       it has two or more baseline sources
      new:          no baseline source is found
    "New predicate name" means the label is absent from the baseline vocabulary,
    which is not the same as category "new".

    A predicate's baseline count is the sum of its sources' baseline counts; net
    change is its count minus that sum. "Relationship Frequency
    Increases/Decreases" sum the positive and negative per-predicate differences;
    they cannot tell relabeling from added or removed annotations. Without a
    mapping these metrics are NaN.
    """
    mapping = dataset.mapping
    alias_dict = alias_dict or {}
    base = {canon(b) for b in baseline_vocab}
    vocab = {canon(p): p for p in dataset.predicate_list}
    current_freq = _canonical_frequency(dataset.tables["predicate_frequency"])
    baseline_freq = _canonical_frequency(baseline_frequencies) if baseline_frequencies is not None else None
    m = dataset.metrics

    if mapping is None:
        m["Predicates Changed vs Baseline"] = sum(c not in base for c in vocab)
        for key in ("Merged Predicates", "Baseline Predicates Merged", "Changed-Form Predicates", "New Predicates", "Unchanged Predicates"):
            m[key] = np.nan
        m["Unmapped Baseline Relationships"] = np.nan
        m["Total Net Relationship Change vs Baseline"] = np.nan
        for category in CATEGORIES:
            for suffix, _ in CATEGORY_METRICS:
                m[f"{category.title()} {suffix}"] = np.nan
        dataset.tables["predicate_mapping"] = pd.DataFrame(
            {
                "category": ["unchanged" if c in base else "changed (no mapping)" for c in vocab],
                "sources": "",
                "current_relationships": [current_freq.get(c, 0) for c in vocab],
                "baseline_source_relationships": np.nan,
                "net_relationship_change": np.nan,
                "predicate_name_added": [int(c not in base) for c in vocab],
            },
            index=pd.Index(list(vocab.values()), name="predicate"),
        )
        dataset.tables["category_summary"] = pd.DataFrame(
            {"predicate_classes": np.nan,
             "predicate_names_added": np.nan,
             "baseline_source_predicates": np.nan,
             "current_relationships": np.nan,
             "baseline_source_relationships": np.nan,
             "net_relationship_change": np.nan,
             "frequency_increases": np.nan,
             "frequency_decreases": np.nan},
            index=pd.Index(CATEGORIES, name="category"),
        )
        return

    sources: dict[str, set[str]] = defaultdict(set)
    remapped: set[str] = set()
    for original, new in mapping.items():
        o = canon(original)
        o = canon(alias_dict.get(o, o))
        if o not in base:
            continue
        remapped.add(o)
        n = canon(new)
        if n in vocab:
            sources[n].add(o)
    for b in base - remapped:
        if b in vocab:
            sources[b].add(b)

    rows = []
    for c, p in vocab.items():
        src = sources.get(c, set())
        if src == {c}:
            category = "unchanged"
        elif len(src) == 1:
            category = "changed form"
        elif len(src) >= 2:
            category = "merged"
        else:
            category = "new"
        present = current_freq.get(c, 0)
        original = sum(baseline_freq.get(s, 0) for s in src) if baseline_freq is not None else np.nan
        delta = present - original if baseline_freq is not None else np.nan
        rows.append((p, category, ", ".join(sorted(src)), present, original, delta, int(c not in base)))

    table = pd.DataFrame(rows, columns=[
        "predicate", "category", "sources", "current_relationships", "baseline_source_relationships",
        "net_relationship_change", "predicate_name_added",
    ]).set_index("predicate")
    dataset.tables["predicate_mapping"] = table

    counts = table["category"].value_counts().reindex(CATEGORIES, fill_value=0)
    merged_sources = set().union(*[sources[canon(p)] for p in table.index[table["category"] == "merged"]])
    m["Predicates Changed vs Baseline"] = int(len(table) - counts["unchanged"])
    m["Unchanged Predicates"] = int(counts["unchanged"])
    m["Merged Predicates"] = int(counts["merged"])
    m["Baseline Predicates Merged"] = len(merged_sources)
    m["Changed-Form Predicates"] = int(counts["changed form"])
    m["New Predicates"] = int(counts["new"])

    summary_rows = []
    for category in CATEGORIES:
        category_table = table[table["category"] == category]
        cur = int(category_table["current_relationships"].sum())
        if baseline_freq is None:
            ref_total = delta = increases = decreases = np.nan
        else:
            ref_total = int(category_table["baseline_source_relationships"].sum())
            delta = cur - ref_total
            increases = int(category_table["net_relationship_change"].clip(lower=0).sum())
            decreases = int(-category_table["net_relationship_change"].clip(upper=0).sum())
        summary_rows.append({
            "category": category,
            "predicate_classes": int(counts[category]),
            "predicate_names_added": int(category_table["predicate_name_added"].sum()),
            "baseline_source_predicates": sum(len(sources[canon(p)]) for p in category_table.index),
            "current_relationships": cur,
            "baseline_source_relationships": ref_total,
            "net_relationship_change": delta,
            "frequency_increases": increases,
            "frequency_decreases": decreases,
        })
    summary = pd.DataFrame(summary_rows).set_index("category")
    dataset.tables["category_summary"] = summary
    _record_category_metrics(dataset, summary)

    if baseline_freq is None:
        m["Unmapped Baseline Relationships"] = np.nan
        m["Total Net Relationship Change vs Baseline"] = np.nan
    else:
        attributed = set().union(*sources.values()) if sources else set()
        m["Unmapped Baseline Relationships"] = sum(baseline_freq.get(b, 0) for b in base - attributed)
        m["Total Net Relationship Change vs Baseline"] = sum(current_freq.values()) - sum(baseline_freq.values())
        assert (summary["net_relationship_change"].sum() - m["Unmapped Baseline Relationships"]
                == m["Total Net Relationship Change vs Baseline"]), "Baseline attribution does not reconcile"
