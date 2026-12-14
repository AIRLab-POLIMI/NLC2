"""Canonicalization step (CA): map positional phrases to canonical forms, then filter tokens.

For each predicate:
  1. apply_positional_canonicalisation replaces positional phrases with their
     group's canonical form (POSITIONAL_GROUPS), e.g. "on_top_of" -> "on".
  2. _filter_predicate_tokens keeps verbs, auxiliaries, positional words and
     heads of complex prepositions ("side" in "on side of"). spaCy tags each
     token inside a "<subject> <predicate> <object>" sentence. A predicate that
     would become empty is kept as it was after step 1.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import pandas as pd
from tqdm import tqdm

from utils.io_helpers import reconstruct_relationships_json, save_top50, save_json, compose_map
from utils.nlp_setup import load_spacy_trf, predicate_span as _predicate_span


# Positional phrase groups. Each member is replaced by the group's canonical
# form; the temporal group has an empty canonical, so its members are kept.
POSITIONAL_GROUPS: list[dict] = [

    # Surface and vertical
    {
        "canonical": "on",
        "members": [
            "on_top_of", "on top of",
            "on_top",    "on top",
            "atop_of",
            "ontop",
            "on", "onto", "atop", "upon", "aboard",
        ],
        "note": "surface contact or resting on top",
    },
    {
        "canonical": "in",
        "members": [
            "inside_of", "inside of",
            "in", "inside", "within", "into",
            "inthe",                    # typo: "in the"
            "inn",                      # typo
        ],
        "note": "containment or movement into an enclosed space",
    },
    {
        "canonical": "under",
        "members": [
            "underneath",
            "under", "beneath", "below",
            "bellow",                   # frequent typo of "below"
        ],
        "note": "below or at a lower level",
    },
    {
        "canonical": "above",
        "members": [
            "overtop",                  # shorthand for "over the top of"
            "above", "over",
        ],
        "note": "above or at a higher level",
    },

    # Proximity
    {
        "canonical": "near",
        "members": [
            "close_to", "close to",
            "closeto",
            "near", "nearby",
            "by", "about",
            "close",
            "nea", "ner",               # typos
            "b",                        # typo of "by"
        ],
        "note": "close proximity without direct contact",
    },
    {
        "canonical": "next",
        "members": [
            "side_by_side", "side by side",
            "next_to",      "next to",
            "adjacent_to",  "adjacent to",
            "alongside_of", "alongside of",
            "beside_of",    "beside of",
            "besides",
            "adjacentto",   "nextto",
            "alongsideof",  "besideof",
            "beside", "alongside",
            "adjacent",
            "sideby",
        ],
        "note": "directly adjacent, side-by-side",
    },

    # Front and back
    {
        "canonical": "behind",
        "members": [
            "in_back_of", "in back of", "on_back_of", "on back of", "at_back_of", "at back of",
            "in_back",    "in back",
            "back_of",    "back of",
            "at_back",    "at back",
            "backof", "inback", "atback",
            "behind",
            "beind", "behnd", "behinds",  # typos
        ],
        "note": "at the rear of",
    },
    {
        "canonical": "in_front_of",
        "members": [
            "in_front_of", "in front of",
            "on_front_of", "on front of",
            "at_front_of", "at front of",
            "in_front",    "in front",
            "on_front",    "on front",
            "at_front",    "at front",
            "front_of",    "front of",
            "infrontof",   "infront",
            "fron", "front",
        ],
        "note": "at the front of",
    },

    # Encircling and separating
    {
        "canonical": "around",
        "members": [
            "surrounding",   # used as preposition in VG
            "encircling",
            "around",
        ],
        "note": "encircling or surrounding",
    },
    {
        "canonical": "between",
        "members": [
            "in_between", "in between",
            "inbetween",
            "between", "among", "amongst", "amid", "amidst",
            "beteween", "betwenn", "btween",  # typos
            "amonst", "inbtween",             # typos
        ],
        "note": "in the space separating two or more things",
    },

    # Exterior and path
    {
        "canonical": "outside",
        "members": [
            "outside_of", "outside of",
            "out_of",      "out of",
            "outsideof",   "outof",
            "outside",     "out",
            "beyond",
        ],
        "note": "exterior position or beyond a boundary",
    },
    {
        "canonical": "against",
        "members": ["against", "agianst", "aganst", "agnst"],
        "note": "in contact with, leaning on",
    },
    {
        "canonical": "along",
        "members": ["along", "alon"],
        "note": "parallel to or following a path",
    },
    {
        "canonical": "across",
        "members": ["across", "acros", "accross"],
        "note": "spanning or going from one side to the other",
    },
    {
        "canonical": "through",
        "members": ["throughout", "through", "thru", "throught"],
        "note": "moving or extending from one end to the other",
    },
    {
        "canonical": "up",
        "members": ["upward", "up"],
        "note": "upward direction",
    },
    {
        "canonical": "down",
        "members": ["downward", "down"],
        "note": "downward direction",
    },
    {
        "canonical": "off",
        "members": ["off_of", "off of", "offof", "off", "away"],
        "note": "detached from or moving away",
    },
    {
        "canonical": "toward",
        "members": ["toward", "towards", "twards"],
        "note": "moving in the direction of",
    },

    # Attachment
    {
        "canonical": "attached",
        "members": [
            "attached_to",  "attached to",
            "connected_to", "connected to",
            "fixed_to",     "fixed to",
            "tied_to",      "tied to",
            "attachedto",   "connectedto",
            "fastened",
            "fixedto",      "tiedto",
            "bondedto",     "secureto",
            "attached",     "connected",
        ],
        "note": "connected or attached to a target",
    },

    # Relational prepositions
    {
        "canonical": "from",
        "members": ["from", "frm"],
        "note": "origin or source point",
    },
    {
        "canonical": "at",
        "members": ["at", "att", "aat"],
        "note": "specific location or point",
    },
    {
        "canonical": "of",
        "members": ["of", "ofr", "od", "fo", "o"],
        "note": "belonging to or part of",
    },
    {
        "canonical": "with",
        "members": ["with", "whith", "wtih", "wiith", "iwith", "ith", "w"],
        "note": "accompanied by or in the company of",
    },
    {
        "canonical": "without",
        "members": ["without", "wihtout", "withouth", "withouht"],
        "note": "absence of",
    },
    {
        "canonical": "past",
        "members": ["past", "passt"],
        "note": "moving beyond a reference point",
    },

    # Temporal: not visually grounded, so the canonical is empty and members are kept
    {
        "canonical": "",
        "members": [
            "during",
            "since", "while", "whilst",
            "until",
        ],
        "note": "temporal relationship – not visually grounded",
    },
]

# Words the filter always keeps, whatever spaCy tags them as.
whitelist = {
    'on', 'in', 'inside', 'over', 'under', 'below', 'above', 'near', 'next',
    'behind', 'front', 'between', 'among', 'around', 'beside', 'along',
    'across', 'through', 'against', 'attached', 'back', 'left', 'right',
    'top', 'bottom', 'surface', 'middle', 'edge', 'end', 'corner',"besides","with","without","during", "since", "while", "until"
    # The missing comma above joins "until" and "aboard" into one entry. Kept as it
    # is, because the released datasets were generated this way.
    'aboard', 'about', 'adjacent', 'after', 'alongside', 'amid', 'amidst',
    'amongst', 'at', 'atop', 'away', 'back', 'before', 'beneath', 'beyond',
    'by', 'close', 'connected', 'down', 'downward', 'encircling', 'fastened',
    'fixed', 'following', 'from', 'front', 'into', 'nearby', 'next', 'of',
    'off', 'onto', 'out', 'outside', 'overtop', 'past', 'prior', 'side',
    'surrounding', 'throughout', 'tied', 'to', 'top', 'toward', 'towards',
    'underneath', 'up', 'upon', 'upward', 'within', 'without',
}

# Single words of the canonical forms ("in_front_of" gives "in", "front", "of").
# The filter always keeps them: spaCy often mis-tags short prepositions.
CANONICAL_POSITIONALS: frozenset = frozenset(
    tok
    for grp in POSITIONAL_GROUPS
    for tok in grp["canonical"].split("_")
    if tok
)


def _build_substitutions(groups):
    """Return (member, canonical) pairs with members in underscore form, longest first.

    Longer members such as "on_top_of" are thus matched before "on_top" or "on".
    """
    subs = []
    for grp in groups:
        canonical = grp["canonical"]
        for member in grp["members"]:
            subs.append((member.replace(" ", "_"), canonical))
    subs.sort(key=lambda x: -len(x[0]))
    return subs


POSITIONAL_SUBSTITUTIONS = _build_substitutions(POSITIONAL_GROUPS)


def _dedup_canonical_tokens(tokens: list) -> list:
    """Remove *immediately repeated* tokens, e.g. ['on','on','table'] -> ['on','table']."""
    if not tokens:
        return tokens
    out = [tokens[0]]
    for tok in tokens[1:]:
        if tok != out[-1]:
            out.append(tok)
    return out


def _remove_repeated_tokens(tokens: list) -> list:
    """Remove every repeated token, keeping the first, e.g. 'on_table_on' -> 'on_table'."""
    seen: set = set()
    out: list = []
    for tok in tokens:
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def apply_positional_canonicalisation(
    predicate: str,
    substitutions: list = POSITIONAL_SUBSTITUTIONS,
) -> str:
    """Replace the positional phrases in `predicate` with their canonical forms.

    Scans left to right and takes the longest member that matches. Other tokens
    and members of the temporal group stay unchanged.
    """
    tokens = predicate.split("_")
    out_tokens: list = []
    i = 0
    while i < len(tokens):
        matched = False
        for surface, canonical in substitutions:
            surf_toks = surface.split("_")
            width = len(surf_toks)
            if tokens[i : i + width] == surf_toks:
                if canonical:
                    out_tokens.append(canonical)
                else:
                    # Temporal group: keep the original words
                    out_tokens.extend(surf_toks)
                i += width
                matched = True
                break
        if not matched:
            out_tokens.append(tokens[i])
            i += 1

    out_tokens = _dedup_canonical_tokens(out_tokens)
    out_tokens = _remove_repeated_tokens(out_tokens)
    return "_".join(out_tokens)


# Token filtering

_VERB_TAGS = frozenset({"VB", "VBD", "VBG", "VBN", "VBP", "VBZ"})


def _is_verbal(token) -> bool:
    """Return True for a verb by coarse POS or by any Penn Treebank verb tag (as in lemmatize).

    Only used to decide whether to parse again with "is" before the predicate.
    """
    return token.pos_ == "VERB" or token.tag_ in _VERB_TAGS


def _is_strong_verb(token) -> bool:
    """Return True for a verb (pos_ VERB) or a VBG/VBN participle (as in lemmatize).

    Finite verb tags on other tokens are not accepted: the verb frames put them
    on nouns such as "lemonade" and "kettle".
    """
    return token.pos_ == "VERB" or token.tag_ in ("VBG", "VBN")


def load_known_verbs(prev_unique_path: str) -> frozenset:
    """Return the verb tokens in the lemmatized_verb column of a unique_predicates.json.

    Returns an empty set without a path or file; spaCy alone then decides.
    """
    if not prev_unique_path or not os.path.exists(prev_unique_path):
        return frozenset()
    with open(prev_unique_path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    verbs: set = set()
    for r in rows:
        verb_field = r.get("lemmatized_verb", "") or ""
        for tok in verb_field.split("_"):
            if tok:
                verbs.add(tok.lower())
    return frozenset(verbs)


def _token_is_kept(token, canonical_positionals: frozenset,
                   known_verbs: frozenset = frozenset()) -> bool:
    """Return True if the filter keeps `token`.

    Kept: canonical positional words, auxiliaries, verbs (in known_verbs or
    tagged by spaCy) and words in `whitelist`.
    """
    text = token.text.lower()
    if text in canonical_positionals:
        return True
    if token.pos_ == "AUX":
        # Auxiliaries left by lemmatization mark the passive voice.
        return True
    if text in known_verbs or _is_strong_verb(token):
        return True
    if text in whitelist:
        return True
    return False

_INFLECTED_ENDINGS = ("ing", "ed", "en")

def _filter_predicate_tokens(
    predicate: str,
    subj: str,
    obj: str,
    nlp,
    canonical_positionals: frozenset,
    known_verbs: frozenset = frozenset(),
) -> str:
    """Drop the tokens of `predicate` that are not verbs or positional words.

    spaCy tags the predicate inside a "<subj> <predicate> <obj>" sentence. Kept
    tokens use their text, not their lemma. Returns the kept tokens joined with
    "_", or "" if none are kept.
    """
    subj = subj.replace("_", " ")
    obj  = obj.replace("_", " ")
    pred_surface = predicate.replace("_", " ")
    prefix       = f"{subj} "
    sentence     = f"{prefix}{pred_surface} {obj}"
    doc          = nlp(sentence)

    pred_span = _predicate_span(doc, prefix, pred_surface)

    # If no token is verbal but one ends in -ing/-ed/-en, parse again with "is" before the predicate.
    has_inflected = any(t.text.lower().endswith(_INFLECTED_ENDINGS) for t in pred_span)
    if has_inflected and not any(_is_verbal(t) for t in pred_span):
        prefix_aux   = f"{subj} is "
        sentence_aux = f"{prefix_aux}{pred_surface} {obj}"
        doc_aux      = nlp(sentence_aux)
        pred_span    = _predicate_span(doc_aux, prefix_aux, pred_surface)

    kept: list[str] = []
    for j, token in enumerate(pred_span):
        if _token_is_kept(token, canonical_positionals, known_verbs):
            kept.append(token.text)
            continue
        # Keep a noun or adjective directly followed by "of" (skipping a
        # determiner): the head of a complex preposition such as "side" in
        # "on side of" or "left" in "to left of".
        if token.pos_ in ("NOUN", "PROPN", "ADJ"):
            nxt = j + 1
            while nxt < len(pred_span) and pred_span[nxt].pos_ == "DET":
                nxt += 1  # skip an intervening determiner ("side [the] of")
            if nxt < len(pred_span) and pred_span[nxt].text.lower() == "of":
                kept.append(token.text)
    return "_".join(kept)


def _build_pred_example_single(rel_df: pd.DataFrame) -> dict:
    """Return {predicate: (best_subj, best_obj)} using the most frequent pairing."""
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


def _split_filtered_predicate(predicate: str,
                              canonical_positionals: frozenset = CANONICAL_POSITIONALS):
    """Split a filtered predicate into (verb part, positional part).

    Canonical positional tokens go to the positional part and all others to the
    verb part; order is kept within each part.
    """
    if not predicate:
        return "", ""
    verb_toks, pos_toks = [], []
    for tok in predicate.split("_"):
        if tok in canonical_positionals:
            pos_toks.append(tok)
        elif tok:
            verb_toks.append(tok)
    return "_".join(verb_toks), "_".join(pos_toks)


def build_filter_map(
    pos_rel_df: pd.DataFrame,
    nlp,
    canonical_positionals: frozenset = CANONICAL_POSITIONALS,
    known_verbs: frozenset = frozenset(),
) -> tuple[dict, list]:
    """Return {canonicalized predicate: filtered predicate} and the predicates kept unchanged.

    A predicate that would filter to nothing is kept unchanged.
    """
    pred_example = _build_pred_example_single(pos_rel_df)
    unique_preds = pos_rel_df["predicate"].unique().tolist()
    print(f"Unique predicates to filter: {len(unique_preds):,}")

    filter_map: dict[str, str] = {}
    empty_kept_preds: list[str] = []

    for pred in tqdm(unique_preds, desc="Filtering predicate tokens"):
        example  = pred_example.get(pred, ("person", "object"))
        subj_ex  = example[0] if example[0] else "person"
        obj_ex   = example[1] if example[1] else "object"
        filtered = _filter_predicate_tokens(
            pred, subj_ex, obj_ex, nlp, canonical_positionals, known_verbs
        )
        if filtered == "":
            filter_map[pred] = pred
            empty_kept_preds.append(pred)
        else:
            filter_map[pred] = filtered

    changed = sum(1 for k, v in filter_map.items() if k != v)
    print(f"\u2713 Filter map built: {len(filter_map):,} entries ({changed:,} changed)")
    print(f"  Predicates kept unchanged (would be empty): {len(empty_kept_preds):,}")
    return filter_map, sorted(empty_kept_preds)


def positional(
    input_rel_df: pd.DataFrame,
    valid_object_ids: set,
    orig_map: dict,
    rel_data: list,
    output_dir: str,
    output_file: str,
    map_file: str,
    top50_json: str,
    top50_txt: str,
    orig_map_file: str,
    label: str = "positional",
    nlp=None,
    prev_unique_path: str = None,
):
    """Canonicalize and filter input_rel_df's predicates and write the step's outputs.

    Reuses `nlp` if given, else loads en_core_web_trf. prev_unique_path can name
    a previous step's unique_predicates.json whose verbs are always kept; the
    runner leaves it unset, so spaCy alone decides what is a verb.

    Returns (pos_rel_df, composed_orig_map, empty_kept_preds, nlp, pos_split):
    composed_orig_map maps original predicates to their final form,
    empty_kept_preds lists predicates kept because filtering would empty them,
    and pos_split maps each final predicate to its (verb part, positional part).
    """
    os.makedirs(output_dir, exist_ok=True)

    known_verbs = load_known_verbs(prev_unique_path)
    if known_verbs:
        print(f"\u2713 Loaded {len(known_verbs):,} known verb tokens from {prev_unique_path}")
    else:
        print("  No known-verb set (spaCy-only verb recognition for filtering)")

    # Canonicalization
    unique_preds   = input_rel_df["predicate"].unique().tolist()
    positional_map = {p: apply_positional_canonicalisation(p) for p in unique_preds}
    changed_pos    = sum(1 for k, v in positional_map.items() if k != v)
    print(f"\u2713 Positional map: {len(positional_map):,} entries ({changed_pos:,} changed)")

    pos_rel_df = input_rel_df.copy()
    pos_rel_df["predicate"] = pos_rel_df["predicate"].map(lambda p: positional_map.get(p, p))
    print(f"  Unique predicates after positional canon: {pos_rel_df['predicate'].nunique():,}")

    nlp_trf = nlp if nlp is not None else load_spacy_trf()

    # Token filtering
    filter_map, empty_kept_preds = build_filter_map(pos_rel_df, nlp_trf, known_verbs=known_verbs)

    pos_rel_df["predicate"] = pos_rel_df["predicate"].map(lambda p: filter_map.get(p, p))
    print(f"\u2713 pos_rel_df: {len(pos_rel_df):,} rows")
    print(f"  Unique predicates after token filtering: {pos_rel_df['predicate'].nunique():,}")

    print(f"\n  Predicates kept unchanged because filtering would empty them: {len(empty_kept_preds):,}")

    # Input -> final predicate: positional_map, then filter_map.
    combined_map = {
        orig: filter_map[positional_map[orig]]
        for orig in unique_preds
    }
    save_json(combined_map, map_file, desc=f"{label} map")

    save_top50(pos_rel_df, valid_object_ids, top50_json, top50_txt, label=label)

    pos_rel_data = reconstruct_relationships_json(rel_data, pos_rel_df)
    with open(output_file, "w") as f:
        json.dump(pos_rel_data, f)
    print(f"\u2713 Saved {label} relationships.json \u2192 {output_file}")

    composed_orig_map = compose_map(orig_map, combined_map)
    save_json(composed_orig_map, orig_map_file, desc=f"original\u2192{label} map")

    # (verb part, positional part) of each final predicate, for unique_predicates.json.
    pos_split = {
        final_pred: _split_filtered_predicate(final_pred)
        for final_pred in set(combined_map.values())
    }

    return pos_rel_df, composed_orig_map, empty_kept_preds, nlp_trf, pos_split
