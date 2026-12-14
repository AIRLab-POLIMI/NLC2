"""Shared MPNet embedding + agglomerative clustering utilities."""
import numpy as np
from collections import defaultdict
from tqdm import tqdm
from sklearn.preprocessing import normalize as sknormalize
from sklearn.cluster import AgglomerativeClustering


def _load_model(model_name: str = "all-mpnet-base-v2"):
    """Load a SentenceTransformer on the GPU if one is available."""
    import torch
    from sentence_transformers import SentenceTransformer
    stmodel = SentenceTransformer(model_name)
    device  = "cuda" if torch.cuda.is_available() else "cpu"
    stmodel = stmodel.to(device)
    print(f"SentenceTransformer loaded: {model_name} on {device}")
    return stmodel


def build_pred_example(reldf, k=10):
    """Return predicate -> list of (subj, obj) top-k most frequent pairs."""
    return (
        reldf
        .groupby("predicate")
        .apply(lambda g: g.groupby(["subject_name", "object_name"]).size()
               .nlargest(k).index.tolist())
        .to_dict()
    )


def mpnet_embed_predicates(predicates, predexample, model, batch_size=64):
    """Embed each predicate in the context of its most frequent (subject, object) pairs.

    Each pair gives a sentence "<subject> <predicate> <object>". MPNet encodes the
    sentence and the hidden states of the predicate's tokens are mean-pooled. The
    vectors of a predicate's sentences are averaged and L2-normalized. Returns a
    float32 array with one row per predicate.
    """
    import torch
    device = next(model.parameters()).device
    tokenizer   = model[0].tokenizer
    transformer = model[0].auto_model

    sentences, pred_char_spans, pred_indices = [], [], []

    for pred_idx, pred in enumerate(predicates):
        examples = predexample.get(pred, [("subject_name", "object_name")])
        predsurf = pred.replace("_", " ")

        for subj, obj in examples:
            subj = subj.replace("_", " ")
            obj  = obj.replace("_", " ")

            sentence   = f"{subj} {predsurf} {obj}"
            pred_start = len(subj) + 1
            pred_end   = pred_start + len(predsurf)

            sentences.append(sentence)
            pred_char_spans.append((pred_start, pred_end))
            pred_indices.append(pred_idx)

    raw_embeddings = [[] for _ in range(len(predicates))]

    for i in tqdm(range(0, len(sentences), batch_size), desc="Embedding (span, top-k)"):
        batch_sentences = sentences[i : i + batch_size]
        batch_spans     = pred_char_spans[i : i + batch_size]
        batch_pidxs     = pred_indices[i : i + batch_size]

        encoded = tokenizer(
            batch_sentences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
            return_offsets_mapping=True,
        )
        offset_mappings = encoded.pop("offset_mapping")

        input_ids      = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)

        with torch.no_grad():
            hidden_states = transformer(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).last_hidden_state

        for j, (pred_start, pred_end) in enumerate(batch_spans):
            offsets = offset_mappings[j].tolist()
            hs      = hidden_states[j]

            pred_tok_ids = [
                tok_idx
                for tok_idx, (s, e) in enumerate(offsets)
                if not (s == 0 and e == 0)
                and e > pred_start
                and s < pred_end
            ]

            if pred_tok_ids:
                pred_vec = hs[pred_tok_ids].mean(dim=0)
            else:
                valid = [k for k, (s, e) in enumerate(offsets) if not (s == 0 and e == 0)]
                pred_vec = hs[valid].mean(dim=0)

            raw_embeddings[batch_pidxs[j]].append(pred_vec.cpu().float().numpy())

    averaged = np.stack([np.stack(vecs).mean(axis=0) for vecs in raw_embeddings])
    return sknormalize(averaged).astype(np.float32)


def run_agglomerative_clustering(emb_matrix_norm, distance_threshold):
    """Run average-linkage agglomerative clustering with cosine distance.

    Returns labels array (same length as emb_matrix_norm).
    """
    agg = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=distance_threshold,
    )
    labels = agg.fit_predict(emb_matrix_norm)
    print(f"\u2713 Agglomerative clustering done: {agg.n_clusters_} clusters")
    return labels


def build_cluster_map(cluster_preds, labels, freq_dict):
    """Build {predicate -> representative} and {representative -> [members]} dicts.

    The representative of each cluster is the most-frequent predicate in freq_dict.
    """
    cluster_groups: dict[int, list[str]] = defaultdict(list)
    for pred, lbl in zip(cluster_preds, labels):
        cluster_groups[int(lbl)].append(pred)

    cluster_map: dict[str, str] = {}
    for lbl, members in cluster_groups.items():
        representative = max(members, key=lambda p: freq_dict.get(p, 0))
        for m in members:
            cluster_map[m] = representative

    rep_groups: dict[str, list[str]] = defaultdict(list)
    for orig, rep in cluster_map.items():
        rep_groups[rep].append(orig)

    print(f"\u2713 Cluster map built: {len(cluster_map):,} entries")
    print(f"  Unique cluster representatives: {len(set(cluster_map.values())):,}")
    return cluster_map, dict(rep_groups)
