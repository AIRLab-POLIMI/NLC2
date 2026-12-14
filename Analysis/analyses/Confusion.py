import numpy as np
import pandas as pd

from utils.classes import Dataset
from utils.stats_helpers import entropy_bits, predicate_frequencies


def _pair_counts(dataset: Dataset) -> pd.DataFrame:
    """(predicate x entity-pair) count matrix; entity pair = (subject class, object class)."""
    rels = dataset.relationships
    counts = (
        rels.groupby(["predicate", "subject_name", "object_name"]).size()
        .unstack(["subject_name", "object_name"], fill_value=0)
    )
    vocab = dataset.predicate_list or sorted(rels["predicate"].unique())
    return counts.reindex(vocab, fill_value=0)


def pmi_merge_candidates(
    counts: pd.DataFrame,
    freq: pd.Series,
    min_pair_support: int = 5,
    containment_threshold: float = 0.30,
    freq_sim_threshold: float = 0.20,
    npmi_threshold: float = 0.10,
) -> pd.DataFrame:
    """Predicate pairs that look exchangeable, and a non-chaining merge plan.

    A pair (p1, p2) is mergeable when, on their sets of distinct entity pairs:
      1. NPMI(p1, p2) >= npmi_threshold
      2. |S1 & S2| / min(|S1|, |S2|) >= containment_threshold
      3. mean over shared pairs of min(c1, c2) / max(c1, c2) >= freq_sim_threshold
    Only predicates with >= min_pair_support distinct entity pairs are considered.

    Merges are assigned greedily by decreasing NPMI: the less frequent predicate
    of a pair is merged into the more frequent one, a predicate is removed at
    most once, and a survivor is never removed. This avoids transitive chains
    (has ~ wearing ~ on ~ in ~ ...) that would merge almost every predicate into "on".
    """
    support = (counts > 0).sum(axis=1)
    keep = support[support >= min_pair_support].index.tolist()
    columns = ["removed", "survivor", "npmi", "containment", "freq_similarity", "merged"]
    if len(keep) < 2:
        return pd.DataFrame(columns=columns)

    sub = counts.loc[keep]
    C = sub.loc[:, (sub > 0).any(axis=0)].to_numpy(dtype=float)
    A = (C > 0).astype(np.int64)
    n_pairs = A.shape[1]
    sizes = A.sum(axis=1)
    shared = A @ A.T

    rows = []
    for i in range(len(keep)):
        for j in range(i + 1, len(keep)):
            c12 = shared[i, j]
            if c12 == 0:
                continue
            p12 = c12 / n_pairs
            pmi = np.log(n_pairs * c12 / (sizes[i] * sizes[j]))
            npmi = pmi / -np.log(p12) if p12 < 1.0 else 1.0
            if npmi < npmi_threshold:
                continue
            containment = c12 / min(sizes[i], sizes[j])
            if containment < containment_threshold:
                continue
            both = (C[i] > 0) & (C[j] > 0)
            similarity = float((np.minimum(C[i, both], C[j, both]) / np.maximum(C[i, both], C[j, both])).mean())
            if similarity < freq_sim_threshold:
                continue
            p1, p2 = keep[i], keep[j]
            removed, survivor = (p1, p2) if freq.get(p1, 0) < freq.get(p2, 0) else (p2, p1)
            rows.append((removed, survivor, float(npmi), float(containment), similarity))

    candidates = pd.DataFrame(rows, columns=columns[:-1]).sort_values("npmi", ascending=False, ignore_index=True)
    removed_set, survivors = set(), set()
    merged = []
    for removed, survivor in zip(candidates["removed"], candidates["survivor"]):
        ok = removed not in removed_set and removed not in survivors and survivor not in removed_set
        if ok:
            removed_set.add(removed)
            survivors.add(survivor)
        merged.append(ok)
    candidates["merged"] = merged
    return candidates


def predicate_confusion(
    dataset: Dataset,
    overlap_threshold: float = 0.40,
    min_pair_support: int = 5,
    containment_threshold: float = 0.30,
    freq_sim_threshold: float = 0.20,
    npmi_threshold: float = 0.10,
):
    """Compute and save how confusable the predicates are, based on shared (subject, object) class pairs:
    - Per predicate: the competitor sharing most of its distinct entity pairs, and that share
      (saved in ``dataset.tables["pair_overlap"]``)
    - Mean confusion entropy (bits) of each predicate's distribution over competitors
    - Pair-confusion density: fraction of the vocabulary whose top share > overlap_threshold
    - PMI mergeability: removable predicates under the non-chaining merge plan and mean NPMI
      of the top-10 exchangeable pairs (all pairs saved in ``dataset.tables["pmi_merges"]``)
    """
    if dataset.relationships.empty:
        return
    counts = _pair_counts(dataset)
    vocab = counts.index.tolist()
    A = (counts.to_numpy() > 0).astype(np.int64)
    sizes = A.sum(axis=1)
    shared = A @ A.T
    np.fill_diagonal(shared, 0)

    top_idx = shared.argmax(axis=1)
    top_shared = shared[np.arange(len(vocab)), top_idx]
    has_overlap = (sizes > 0) & (top_shared > 0)
    overlap = pd.DataFrame({
        "distinct_entity_pairs": sizes,
        "top_overlap_predicate": np.where(has_overlap, np.array(vocab, dtype=object)[top_idx], ""),
        "top_overlap_share": np.where(has_overlap, top_shared / np.maximum(sizes, 1), 0.0),
        "confusion_entropy_bits": [entropy_bits(row) for row in shared],
    }, index=pd.Index(vocab, name="predicate"))
    dataset.tables["pair_overlap"] = overlap

    m = dataset.metrics
    m["Mean Predicate Confusion Entropy (bits)"] = float(overlap["confusion_entropy_bits"].mean())
    m[f"Predicate-Pair Confusion Density (>{overlap_threshold:.0%})"] = float(
        (overlap["top_overlap_share"] > overlap_threshold).mean()
    )

    freq = predicate_frequencies(dataset)
    merges = pmi_merge_candidates(
        counts, freq,
        min_pair_support=min_pair_support,
        containment_threshold=containment_threshold,
        freq_sim_threshold=freq_sim_threshold,
        npmi_threshold=npmi_threshold,
    )
    dataset.tables["pmi_merges"] = merges
    m["PMI Removable Predicates"] = int(merges["merged"].sum()) if len(merges) else 0
    m["Mean NPMI Top-10 Pairs"] = float(merges["npmi"].head(10).mean()) if len(merges) else 0.0

    for row in merges[merges["merged"]].itertuples() if len(merges) else []:
        print(f"    {row.removed!r:30s} → {row.survivor!r:30s} "
              f"[npmi {row.npmi:.2f}, kept {freq[row.survivor]:,}, removed {freq[row.removed]:,}]")
