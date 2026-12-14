"""Find the verbs of a predicate with spaCy, keeping their surface form."""
import re

from utils.nlp_setup import predicate_span as _predicate_span

_VOWELS             = frozenset("aeiou")
_TRIGGER_CONSONANTS = frozenset("bcdfghjklmnpqrstvwxz")
_COMPLETE_ENDINGS   = frozenset({"er", "en", "el", "ow", "ew"})
_VERB_TAGS = frozenset({"VB", "VBD", "VBG", "VBN", "VBP", "VBZ"})
_INFLECTED_ENDINGS = ("ing", "ed", "en")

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

def _is_passive(token) -> bool:
    """Return True if token is part of a passive construction (dynamic or stative)."""
    if token.dep_ == "auxpass":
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
        predicate_phrase = token.text.lower()
        if prep_children:
            predicate_phrase += " " + " ".join(prep_children)
        if _STATIVE_PASSIVE_RE.match(predicate_phrase):
            return True
    return False

def find_verbs(predicate: str, subj: str, obj: str, nlp) -> str:
    """Find the verbs of a predicate inside a "<subj> <predicate> <obj>" sentence.

    Returns (verb surface, is_passive, has_verb, verb lemmas, span of the first parse).
    """
    pred_tokens = predicate.replace("_", " ")
    prefix      = f"{subj} "
    sentence = f"{prefix}{pred_tokens} {obj}"
    doc = nlp(sentence)

    pred_span = _predicate_span(doc, prefix, pred_tokens)
    initial_pred_span = pred_span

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


    verb_parts = []
    is_passive = False
    lemma_parts = []
    for token in pred_span:
        if token.pos_ == "AUX":
            # Preserve auxiliaries in the surface expression.
            verb_parts.append(token.text)

        elif _is_strong_verb(token):
            # Preserve the actual form, never the lemma.
            verb_parts.append(token.text)
            # Collect the lexical verb lemma separately.
            lemma = token.lemma_.lower().strip()
            if lemma:
                lemma_parts.append(lemma)

            # Only lexical verbs determine passive status.
            if _is_passive(token):
                is_passive = True

    verb = " ".join(verb_parts).strip()
    lemma = " ".join(lemma_parts).strip()
    
    return verb, is_passive, bool(verb),lemma,initial_pred_span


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