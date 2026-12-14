import pandas as pd
from tqdm import tqdm
from utils.classes import Dataset

from .Verbs import find_verbs, _build_pred_example_single
from .Positional import extract_positional_part

 
 
def _tokenize(text) -> list[str]:
    """Split an underscore/space-joined string (or a list of such) into tokens."""
    if isinstance(text, (list, tuple)):
        return [t for part in text for t in _tokenize(part)]
    return [t for t in text.replace(" ", "_").split("_") if t]
 
 
import re

def _parse_tokens(predicate, pred_span):
    """Get one spaCy token per predicate word, without parsing again."""
    surface = predicate.replace("_", " ")
    parsed = []

    for match in re.finditer(r"\S+", surface):
        start = pred_span.start_char + match.start()
        end = pred_span.start_char + match.end()

        span = pred_span.doc.char_span(
            start, end,
            alignment_mode="expand"
        )

        if span is None:
            raise ValueError(f"Cannot align token: {match.group()}")

        parsed.append(span.root)

    return parsed
 
 
# Noise
 
def _noise_type(tok) -> str:
    """Return "noun", "attribute" or "other" for one spaCy token."""
    if tok.pos_ in ("NOUN", "PROPN", "PRON"):
        return "noun"
    if tok.pos_ in ("ADJ", "NUM"):
        return "attribute"
    if tok.pos_ == "VERB" and tok.dep_ in ("amod", "acomp"):
        return "attribute"                     # participle on a noun: "broken"
    return "other"
 
 
def extract_noise(predicate, verb, positional, pred_span):

    tokens = _tokenize(predicate)

    remove = {
        t.lower()
        for t in _tokenize(verb) + _tokenize(positional)
    }

    noise_idx = [
        k for k, t in enumerate(tokens)
        if t.lower() not in remove
    ]

    if not noise_idx:
        return False, []

    parsed = _parse_tokens(predicate, pred_span)

    noise_types = [
        _noise_type(parsed[k])
        for k in noise_idx
    ]

    return True, noise_types
 
 # ── Conjunctions ──────────────────────────────────────────────────────────────
 
def _is_strong_verb(token) -> bool:
    """Same strict verb test as Verbs._is_strong_verb."""
    return token.pos_ == "VERB" or token.tag_ in ("VBG", "VBN")
 
 
def has_conjunction(predicate, pred_span):

    tokens = _tokenize(predicate)

    if not tokens:
        return False

    parsed = _parse_tokens(predicate, pred_span)

    if any(
        p.pos_ == "CCONJ" or p.dep_ == "cc"
        for p in parsed
    ):
        return True

    if sum(
        1 for p in parsed
        if p.pos_ != "AUX" and _is_strong_verb(p)
    ) >= 2:
        return True

    n_positional, inside = 0, False

    for is_pos, p in zip(positional_mask(tokens), parsed):
        if is_pos:
            if not inside:
                n_positional += 1
            inside = True
        elif p.pos_ != "DET":
            inside = False

    return n_positional >= 2

def lexical_statistics(dataset:Dataset,rel_df, nlp):
    """Store lexical statistics of the predicates of rel_df in dataset.metrics.

    For each unique predicate it finds the verbs (surface form, voice, lemma),
    the positional part and noise words. Metrics count distinct verbs, lemmas
    and positionals, predicate shapes (verbs only, positionals only, both) and
    noisy predicates.
    """
    _pred_example      = _build_pred_example_single(rel_df)
    unique_preds  = rel_df["predicate"].unique().tolist()

    verbs = pd.DataFrame(columns=["verb", "is_passive"])
    lemmas = set()
    positionals = set()

    noisy = 0
    with_noun = 0
    with_attr = 0
    with_other = 0
    with_conj = 0
    verbs_only = 0
    pos_only = 0
    both = 0
    unclassified = 0
    for pred in tqdm(unique_preds, desc="Lexical Analysis"):
        example = _pred_example.get(pred, ("person", "object"))
        subj_ex = example[0] if example[0] else "person"
        obj_ex  = example[1] if example[1] else "object"

        verb, is_passive, has_verb, lemma, pred_span = find_verbs(
            pred, subj_ex, obj_ex, nlp
        )

        # Record recognized verbs.
        if verb.strip():
            verbs.loc[len(verbs)] = {
                "verb": verb,
                "is_passive": is_passive
            }

        if lemma.strip():
            lemmas.add(lemma)


        positional, has_positional = extract_positional_part(pred)

        if positional.strip():
            positionals.add(positional)
        
        has_noise, noise_types = extract_noise(
            pred, verb, positional, pred_span
        )

        is_conj = has_conjunction(pred, pred_span)

        if has_verb and not has_positional:
            verbs_only += 1
        elif not has_verb and has_positional:
            pos_only += 1
        elif has_verb and has_positional:
            both += 1
        else:
            unclassified += 1

        if is_conj:
            with_conj += 1
            
        if has_noise:
            noisy += 1
        if "noun" in noise_types:
            with_noun += 1
        if "attribute" in noise_types:
            with_attr += 1
        if "other" in noise_types:
            with_other +=1

    # Exclude predicates without recognized verbs.
    verbs = verbs[verbs["verb"].str.strip().ne("")]

    # Distinct surface expression and voice.
    verbs = verbs.drop_duplicates(
        subset=["verb", "is_passive"],
        keep="first"
    )

    dataset.metrics["number of verbs"] = len(verbs)
    dataset.metrics["Unique of lemma"] = len(lemmas)
    dataset.metrics["number of passive verbs"] = int(
        verbs["is_passive"].sum()
    )
    dataset.metrics["number of positionals"] = len(positionals)

    # Predicate shape
    dataset.metrics["only verbs"] = verbs_only
    dataset.metrics["only positionals"] = pos_only
    dataset.metrics["both verbs and positionals"] = both
    dataset.metrics["unclassified"] = unclassified

    # Noise
    dataset.metrics["Noisy"] = noisy
    dataset.metrics["Noisy-noun"] = with_noun
    dataset.metrics["Noisy-attr"] = with_attr
    dataset.metrics["Noisy-other"] = with_other