"""Lemmatization step (L): lemmatize the verbs in each predicate with spaCy.

Each predicate is parsed inside a "<subject> <predicate> <object>" sentence.
Active-voice verbs are lemmatized; passive constructions and other tokens are
kept. Known spaCy dropped-e errors ("riding" -> "rid") are corrected.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import re
import json
from tqdm import tqdm

from utils.io_helpers import reconstruct_relationships_json, save_top50, save_json, compose_map
from utils.nlp_setup import load_spacy_trf, predicate_span as _predicate_span

# Positional vocabulary shared with the positional step, used to split each
# predicate into a verb part and a positional part.
from steps.positional import CANONICAL_POSITIONALS as _CANONICAL_POSITIONALS


# Exact corrections for spaCy dropped-e lemmas

_LEMMA_OVERRIDES: dict[str, str] = {
    "riding":  "ride",
    "rides":   "ride",
    "dining":  "dine",
    "sloping": "slope",
    "sloped":  "slope",
    "plating": "plate",
    "plated":  "plate",
    "toting":  "tote",
    "piping":  "pipe",
    "piped":   "pipe",
    "mating":  "mate",
    "scaring": "scare",
}

_VOWELS             = frozenset("aeiou")
_TRIGGER_CONSONANTS = frozenset("bcdfghjklmnpqrstvwxz")
_COMPLETE_ENDINGS   = frozenset({"er", "en", "el", "ow", "ew"})
_VERB_TAGS = frozenset({"VB", "VBD", "VBG", "VBN", "VBP", "VBZ"})
_INFLECTED_ENDINGS = ("ing", "ed", "en")


def _is_strong_verb(token) -> bool:
    """Return True for a verb (pos_ VERB) or a VBG/VBN participle.

    Stricter than _is_verbal: the test frames can give a noun ("lemonade") a
    verb tag, which _is_verbal would accept.
    """
    return token.pos_ == "VERB" or token.tag_ in ("VBG", "VBN")



def _is_verbal(token) -> bool:
    """Return True for a verb by coarse POS or by any Penn Treebank verb tag.

    Also accepts gerunds with pos_ NOUN and participles with pos_ ADJ when they
    are tagged VBG or VBN, and auxiliaries.
    """
    return token.pos_ == "VERB" or token.tag_ in _VERB_TAGS

def _fix_lemma(surface: str, spacy_lemma: str) -> str:
    """Correct spaCy dropped-e lemmas ("riding" -> "rid" becomes "ride").

    Uses _LEMMA_OVERRIDES for known forms, then a consonant-vowel-consonant rule
    for other -ing forms.
    """
    s = surface.lower()
    l = spacy_lemma.lower()
    if s in _LEMMA_OVERRIDES:
        return _LEMMA_OVERRIDES[s]
    if not s.endswith("ing") or l + "ing" != s:
        return l
    if len(l) >= 1 and l + l[-1] + "ing" == s:
        return l
    if len(l) < 2:
        return l
    if l[-1] not in _TRIGGER_CONSONANTS:
        return l
    if l[-2] not in _VOWELS:
        return l
    if len(l) >= 3 and l[-3] in _VOWELS:
        return l
    if l[-2:] in _COMPLETE_ENDINGS:
        return l
    return l + "e"


_STATIVE_PASSIVE_RE = re.compile(
    r"^(made|composed|built|constructed|formed|created|crafted) (of|from|with|out of)"
    r"|^(covered|filled|lined|topped|coated|decorated) (with|in|by)"
    r"|^(attached|connected|linked|joined|fastened|fixed) (to|with|onto)"
    r"|^(owned|operated|run|managed|maintained) by"
    r"|^(known|called|named|labeled|referred to) (as|for)"
    r"|^(located|placed|mounted|hung|positioned|installed|situated) (on|in|at|above|below|near|beside|against)"
    r"|^(surrounded|enclosed|wrapped|bordered) (by|in|with)"
    r"|^(worn|carried|held|supported) (by|on|in)"
    r"|^(printed|written|painted|drawn|engraved) (on|in|with)"
)


def _is_passive(token) -> bool:
    """Return True if token is part of a passive construction (dynamic or stative)."""
    if token.dep_ in {"auxpass", "nsubjpass"}:
        return True
    if token.tag_ == "VBN":
        nodes_to_check = list(token.children) + list(token.head.children)
        if any(child.dep_ == "auxpass" for child in nodes_to_check):
            return True
        if token.dep_ == "ROOT":
            has_aux   = any(c.dep_ == "aux"   for c in token.children)
            has_agent = any(c.dep_ == "agent" for c in token.children)
            if has_aux and not has_agent:
                return True
        prep_children   = [c.text.lower() for c in token.children if c.dep_ in {"prep", "prt", "advmod"}]
        predicate_phrase = token.lemma_.lower()
        if prep_children:
            predicate_phrase += " " + " ".join(prep_children)
        if _STATIVE_PASSIVE_RE.match(predicate_phrase):
            return True
    return False


def _lemmatize_predicate(predicate: str, subj: str, obj: str, nlp) -> str:
    """Lemmatize a predicate inside a "<subj> <predicate> <obj>" sentence.

    Returns (lemmatized predicate, (verb part, positional part)).
    """
    pred_tokens = predicate.replace("_", " ")
    prefix      = f"{subj} "
    sentence    = f"{prefix}{pred_tokens} {obj}"
    doc         = nlp(sentence)

    pred_span = _predicate_span(doc, prefix, pred_tokens)

    # If no token is a verb but one ends in -ing/-ed/-en, spaCy probably read it
    # as a noun or adjective. Parse again with "is" before the predicate.
    has_inflected = any(t.text.lower().endswith(_INFLECTED_ENDINGS)
                        for t in pred_span)
    if has_inflected and not any(_is_strong_verb(t) for t in pred_span):
        prefix_aux   = f"{subj} is "
        sentence_aux = f"{prefix_aux}{pred_tokens} {obj}"
        doc_aux      = nlp(sentence_aux)
        pred_span    = _predicate_span(doc_aux, prefix_aux, pred_tokens)
        doc          = doc_aux
        sentence     = sentence_aux

    # Still no verb: the predicate may be a base-form verb that is also a common
    # noun ("ride", "cover", "park"). Parse it in the frame "they <pred> it",
    # which expects a verb after "they".
    if not any(_is_strong_verb(t)  for t in pred_span):
        # Keep the current parse to fall back on.
        pre_span, pre_doc, pre_sentence = pred_span, doc, sentence

        sentence_alt = f"they {pred_tokens} it"
        doc_alt      = nlp(sentence_alt)
        alt_span     = _predicate_span(doc_alt, "they ", pred_tokens)

        # A verb in the new parse is a noun -> verb flip.
        flipped = any(_is_strong_verb(t) for t in alt_span)

        accept_fallback = False
        if flipped:
            # Accept the flip only if three more verb frames also read a verb.
            gate_frames = (
                ("I ",         f"I {pred_tokens} it"),
                ("they will ", f"they will {pred_tokens} the thing"),
                ("please ",    f"please {pred_tokens} it"),
            )
            unanimous = True
            for frame_prefix, frame_sentence in gate_frames:
                frame_doc  = nlp(frame_sentence)
                frame_span = _predicate_span(frame_doc, frame_prefix, pred_tokens)
                if not any(_is_verbal(t) for t in frame_span):
                    unanimous = False
                    break
            accept_fallback = unanimous

        if accept_fallback:
            pred_span = alt_span
            doc       = doc_alt
            sentence  = sentence_alt
        else:
            # No flip, or the frames disagree: keep the earlier parse.
            pred_span = pre_span
            doc       = pre_doc
            sentence  = pre_sentence


    lemmatized_parts = []
    verb_parts: list[str] = []
    pos_parts:  list[str] = []
    for token in pred_span:
        # Drop auxiliaries, except in passive constructions where they mark voice.
        if token.pos_ == "AUX" and not _is_passive(token):
            continue
        if _is_strong_verb(token) and not _is_passive(token):
            piece = _fix_lemma(token.text, token.lemma_)
            lemmatized_parts.append(piece)
            verb_parts.append(piece)
        else:
            piece = token.text
            lemmatized_parts.append(piece)
            # Non-verb tokens in the positional vocabulary form the positional
            # part; the rest join the verb part, so "ride_on" gives ("ride", "on").
            if piece in _CANONICAL_POSITIONALS:
                pos_parts.append(piece)
            else:
                verb_parts.append(piece)
    predicate_out = "_".join(lemmatized_parts)
    split = ("_".join(verb_parts), "_".join(pos_parts))
    return predicate_out, split


def _build_pred_example_single(rel_df):
    """Return {predicate: (subject, object)} of its most frequent pair, used as spaCy context."""
    return (
        rel_df
        .groupby(["predicate", "subject_name", "object_name"])
        .size()
        .reset_index(name="cnt")
        .sort_values("cnt", ascending=False)
        .drop_duplicates("predicate")
        .set_index("predicate")[["subject_name", "object_name"]]
        .apply(tuple, axis=1)
        .to_dict()
    )


def build_lemma_map(norm_rel_df, nlp):
    """Return {predicate: lemma} and {lemma: (verb part, positional part)}."""
    _pred_example      = _build_pred_example_single(norm_rel_df)
    unique_norm_preds  = norm_rel_df["predicate"].unique().tolist()
    print(f"Unique predicates to lemmatize: {len(unique_norm_preds):,}")

    lemma_map: dict[str, str] = {}
    lemma_split: dict[str, tuple] = {}
    for pred in tqdm(unique_norm_preds, desc="Lemmatizing predicates"):
        example = _pred_example.get(pred, ("person", "object"))
        subj_ex = example[0] if example[0] else "person"
        obj_ex  = example[1] if example[1] else "object"
        lemma_pred, split = _lemmatize_predicate(pred, subj_ex, obj_ex, nlp)
        lemma_map[pred] = lemma_pred
        # Equal lemmas get equal splits, so overwriting is safe.
        lemma_split[lemma_pred] = split

    print(f"\u2713 Lemma map built: {len(lemma_map):,} entries")
    print(f"  Unique lemmas   : {len(set(lemma_map.values())):,}")
    return lemma_map, lemma_split


def lemmatize(norm_rel_df=None, norm_orig_map=None, valid_object_ids=None,
         rel_data=None, obj_data=None, nlp=None, output_dir=None, output_file=None, map_file=None, top50_file=None, top50_txt_file=None, orig_map_file=None):
    """Lemmatize norm_rel_df's predicates and write the step's outputs.

    Returns (lemma_rel_df, lemma_map, lemma_orig_map, nlp, lemma_split).
    """
    if norm_rel_df is None or norm_orig_map is None or rel_data is None:
        raise ValueError("norm_rel_df, norm_orig_map, and rel_data are required arguments for lemmatization.")

    os.makedirs(output_dir, exist_ok=True)

    # Reuse the caller's spaCy model, or load it.
    nlp_trf = nlp if nlp is not None else load_spacy_trf()

    lemma_map, lemma_split = build_lemma_map(norm_rel_df, nlp_trf)

    save_json(lemma_map, map_file, desc="lemma map")

    lemma_rel_df = norm_rel_df.copy()
    lemma_rel_df["predicate"] = lemma_rel_df["predicate"].map(lambda p: lemma_map.get(p, p))
    print(f"\u2713 lemma_rel_df: {len(lemma_rel_df):,} rows")
    col = lemma_rel_df["predicate"]
    print(f"  Unique predicates after lemmatization: {col.nunique():,}")

    save_top50(lemma_rel_df, valid_object_ids, top50_file, top50_txt_file, label="lemma")

    lemma_rel_data = reconstruct_relationships_json(rel_data, lemma_rel_df)
    with open(output_file, "w") as f:
        json.dump(lemma_rel_data, f)
    print(f"\u2713 Saved lemmatized relationships.json \u2192 {output_file}")

    lemma_orig_map = compose_map(norm_orig_map, lemma_map)
    save_json(lemma_orig_map, orig_map_file, desc="original\u2192lemma map")

    return lemma_rel_df, lemma_map, lemma_orig_map, nlp_trf, lemma_split
