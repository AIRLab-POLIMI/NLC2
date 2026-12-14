"""spaCy model loading and predicate-span lookup."""
import subprocess

import spacy


def load_spacy_trf(model_name: str = "en_core_web_trf"):
    """Load the transformer spaCy model, downloading it once if missing.

    Returns the loaded ``Language`` object.  Raises ``RuntimeError`` if the
    model is absent and the download fails.
    """
    spacy.prefer_gpu()
    try:
        nlp = spacy.load(model_name)
    except OSError:
        print(f"Downloading spaCy model {model_name} ...")
        return_code = subprocess.call(["python", "-m", "spacy", "download", model_name])
        if return_code != 0:
            raise RuntimeError(f"Failed to download spaCy model {model_name}.")
        nlp = spacy.load(model_name)
    print(f"\u2713 Loaded spaCy model: {nlp.meta['name']} v{nlp.meta['version']}")
    return nlp


def predicate_span(doc, prefix: str, pred_surface: str):
    """Return the tokens of `pred_surface` in a sentence that starts with `prefix`.

    The span is found by character offset because spaCy tokens differ from
    whitespace words when the prefix has punctuation ("man.", "dog's", "t-shirt").
    alignment_mode="expand" widens a boundary that falls inside a token.
    """
    start = len(prefix)
    span  = doc.char_span(start, start + len(pred_surface), alignment_mode="expand")
    return span if span is not None else doc[0:0]
