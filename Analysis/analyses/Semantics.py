import numpy as np
import pandas as pd

from utils.classes import Dataset150
from utils.stats_helpers import predicate_frequencies


def _pred_examples(rel_df: pd.DataFrame) -> dict:
    """{predicate: (most frequent subject class, most frequent object class)}."""
    return (
        rel_df.groupby(["predicate", "subject_name", "object_name"]).size()
        .reset_index(name="cnt")
        .sort_values("cnt", ascending=False)
        .drop_duplicates("predicate")
        .set_index("predicate")[["subject_name", "object_name"]]
        .apply(tuple, axis=1)
        .to_dict()
    )


def embed_predicates(predicates: list[str], examples: dict, model, batch_size: int = 64) -> np.ndarray:
    """L2-normalised predicate vectors from the predicate span of "subj pred obj" sentences.

    The sentence is run through the MPNet transformer and only the hidden states of the
    predicate tokens are mean-pooled, so each predicate is represented in a typical context.
    """
    import torch

    device = next(model.parameters()).device
    tokenizer = model.tokenizer
    transformer = model[0].auto_model

    sentences, spans = [], []
    for pred in predicates:
        subj, obj = examples.get(pred, ("person", "object"))
        surface = pred.replace("_", " ")
        subj = subj.replace("_", " ")
        sentences.append(f"{subj} {surface} {obj.replace('_', ' ')}")
        spans.append((len(subj) + 1, len(subj) + 1 + len(surface)))

    vectors = []
    for start in range(0, len(sentences), batch_size):
        encoded = tokenizer(
            sentences[start:start + batch_size], return_tensors="pt", padding=True,
            truncation=True, max_length=128, return_offsets_mapping=True,
        )
        offsets = encoded.pop("offset_mapping")
        with torch.no_grad():
            hidden = transformer(
                input_ids=encoded["input_ids"].to(device),
                attention_mask=encoded["attention_mask"].to(device),
            ).last_hidden_state
        for j, (p_start, p_end) in enumerate(spans[start:start + batch_size]):
            tokens = [
                k for k, (s, e) in enumerate(offsets[j].tolist())
                if not (s == 0 and e == 0) and e > p_start and s < p_end
            ]
            if not tokens:  # fall back to every non-special token
                tokens = [k for k, (s, e) in enumerate(offsets[j].tolist()) if not (s == 0 and e == 0)]
            vectors.append(hidden[j, tokens].mean(dim=0).float().cpu().numpy())

    E = np.stack(vectors)
    return (E / np.linalg.norm(E, axis=1, keepdims=True)).astype(np.float32)


def semantic_statistics(dataset: Dataset150, model):
    """Compute and save MPNet semantic diversity of the predicate vocabulary:
    - Mean / min / max pairwise cosine distance between predicates
    - Centroid dispersion: mean cosine distance to the normalised centroid
    - Mean cosine similarity among the 10 most frequent predicates
    Each predicate is embedded in the context of its most frequent (subject, object) class pair.
    """
    vocab = dataset.predicate_list or sorted(dataset.relationships["predicate"].unique())
    m = dataset.metrics
    if len(vocab) < 2:
        return

    E = embed_predicates(vocab, _pred_examples(dataset.relationships), model)
    distances = 1.0 - E @ E.T
    upper = np.triu_indices(len(vocab), k=1)
    m["Mean MPNet Distance"] = float(distances[upper].mean())
    m["Min MPNet Distance"] = float(distances[upper].min())
    m["Max MPNet Distance"] = float(distances[upper].max())

    centroid = E.mean(axis=0)
    norm = np.linalg.norm(centroid)
    m["Centroid Dispersion"] = float((1.0 - E @ (centroid / norm)).mean()) if norm > 0 else 0.0

    freq = predicate_frequencies(dataset)
    top = [vocab.index(p) for p in freq[freq > 0].head(10).index]
    if len(top) >= 2:
        sub = E[top] @ E[top].T
        m["Mean MPNet Similarity Top-10 Preds"] = float(sub[np.triu_indices(len(top), k=1)].mean())
