"""Find the positional part of a predicate, keeping its original surface form.

    >>> extract_positional_part("sitting_on_top_of")
    ('on_top_of', True)
    >>> extract_positional_part("holding")
    ('', False)
"""

# Positional phrase groups. "canonical" only separates the temporal group
# (canonical == "") from the others; surface forms are never replaced.
POSITIONAL_GROUPS: list[dict] = [

    # Surface and vertical
    {
        "canonical": "on",
        "members": [
            "on_top_of", "on top of",
            "on_top", "on top",
            "atop_of",
            "ontop",
            "on", "onto", "atop", "upon", "aboard",
        ],
    },
    {
        "canonical": "in",
        "members": [
            "inside_of", "inside of",
            "in", "inside", "within", "into",
            "inthe", "inn",
        ],
    },
    {
        "canonical": "under",
        "members": ["underneath", "under", "beneath", "below", "bellow"],
    },
    {
        "canonical": "above",
        "members": ["overtop", "above", "over"],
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
            "nea", "ner",
            "b",
        ],
    },
    {
        "canonical": "next",
        "members": [
            "side_by_side", "side by side",
            "next_to", "next to",
            "adjacent_to", "adjacent to",
            "alongside_of", "alongside of",
            "beside_of", "beside of",
            "besides",
            "adjacentto", "nextto",
            "alongsideof", "besideof",
            "beside", "alongside",
            "adjacent",
            "sideby",
        ],
    },

    # Front and back
    {
        "canonical": "behind",
        "members": [
            "in_back_of", "in back of", "on_back_of", "on back of",
            "at_back_of", "at back of",
            "in_back", "in back",
            "back_of", "back of",
            "at_back", "at back",
            "backof", "inback", "atback",
            "behind",
            "beind", "behnd", "behinds",
        ],
    },
    {
        "canonical": "in_front_of",
        "members": [
            "in_front_of", "in front of",
            "on_front_of", "on front of",
            "at_front_of", "at front of",
            "in_front", "in front",
            "on_front", "on front",
            "at_front", "at front",
            "front_of", "front of",
            "infrontof", "infront",
            "fron", "front",
        ],
    },

    # Encircling and separating
    {
        "canonical": "around",
        "members": ["surrounding", "encircling", "around"],
    },
    {
        "canonical": "between",
        "members": [
            "in_between", "in between",
            "inbetween",
            "between", "among", "amongst", "amid", "amidst",
            "beteween", "betwenn", "btween",
            "amonst", "inbtween",
        ],
    },

    # Exterior and path
    {
        "canonical": "outside",
        "members": [
            "outside_of", "outside of",
            "out_of", "out of",
            "outsideof", "outof",
            "outside", "out",
            "beyond",
        ],
    },
    {"canonical": "against", "members": ["against", "agianst", "aganst", "agnst"]},
    {"canonical": "along",   "members": ["along", "alon"]},
    {"canonical": "across",  "members": ["across", "acros", "accross"]},
    {"canonical": "through", "members": ["throughout", "through", "thru", "throught"]},
    {"canonical": "up",      "members": ["upward", "up"]},
    {"canonical": "down",    "members": ["downward", "down"]},
    {"canonical": "off",     "members": ["off_of", "off of", "offof", "off", "away"]},
    {"canonical": "toward",  "members": ["toward", "towards", "twards"]},

    # Attachment
    {
        "canonical": "attached",
        "members": [
            "attached_to", "attached to",
            "connected_to", "connected to",
            "fixed_to", "fixed to",
            "tied_to", "tied to",
            "attachedto", "connectedto",
            "fastened",
            "fixedto", "tiedto",
            "bondedto", "secureto",
            "attached", "connected",
        ],
    },

    # Relational prepositions
    {"canonical": "from",    "members": ["from", "frm"]},
    {"canonical": "at",      "members": ["at", "att", "aat"]},
    {"canonical": "of",      "members": ["of", "ofr", "od", "fo", "o"]},
    {"canonical": "with",    "members": ["with", "whith", "wtih", "wiith", "iwith", "ith", "w"]},
    {"canonical": "without", "members": ["without", "wihtout", "withouth", "withouht"]},
    {"canonical": "past",    "members": ["past", "passt"]},

    # Temporal (not visually grounded)
    {"canonical": "", "members": ["during", "since", "while", "whilst", "until"]},
]

# Heads of complex prepositions ("on side of", "to left of", "at end of").
# Only counted when immediately followed by "of".
_SPATIAL_HEADS = frozenset({
    "side", "left", "right", "top", "bottom", "middle",
    "edge", "end", "corner", "surface", "back", "front", "center", "centre",
})


def _build_positional_surfaces(groups, include_temporal: bool = False) -> list:
    """Return every positional member as a lower-case token tuple, longest first.

    Sorted by token count (then character length) so multi-token forms like
    ("on", "top", "of") are always tried before ("on", "top") and ("on",).
    The temporal group (canonical == "") is skipped unless include_temporal.
    """
    surfaces = {
        tuple(member.lower().replace(" ", "_").split("_"))
        for grp in groups
        if grp["canonical"] or include_temporal
        for member in grp["members"]
    }
    return sorted(surfaces, key=lambda s: (-len(s), -len("_".join(s))))


POSITIONAL_SURFACES = _build_positional_surfaces(POSITIONAL_GROUPS)
POSITIONAL_SURFACES_WITH_TEMPORAL = _build_positional_surfaces(
    POSITIONAL_GROUPS, include_temporal=True
)


def extract_positional_part(
    predicate: str,
    include_temporal: bool = False,
) -> tuple[str, bool]:
    """Return (positional_part, has_positional) for a predicate.

    The positional part is made of the ORIGINAL tokens of the predicate
    (no canonicalisation, original casing kept), joined with "_", in the order
    they appear. Non-positional tokens (verbs, nouns, etc.) are left out.

    Examples:
        "sitting_on_top_of"  -> ("on_top_of", True)
        "standing next to"   -> ("next_to", True)
        "parked_on_side_of"  -> ("on_side_of", True)
        "hanging_bellow"     -> ("bellow", True)
        "holding"            -> ("", False)
    """
    tokens = [t for t in predicate.replace(" ", "_").split("_") if t]
    lower = [t.lower() for t in tokens]
    surfaces = (
        POSITIONAL_SURFACES_WITH_TEMPORAL if include_temporal
        else POSITIONAL_SURFACES
    )
    is_positional = [False] * len(tokens)

    # 1. Longest-first match against the positional members.
    i = 0
    while i < len(tokens):
        for surf in surfaces:
            width = len(surf)
            if tuple(lower[i : i + width]) == surf:
                for k in range(i, i + width):
                    is_positional[k] = True
                i += width
                break
        else:
            i += 1

    # 2. Complex prepositions: "<head> of", plus a leading "to" ("to left of").
    for j, tok in enumerate(lower):
        if tok in _SPATIAL_HEADS and j + 1 < len(lower) and lower[j + 1] == "of":
            is_positional[j] = is_positional[j + 1] = True
            if j > 0 and lower[j - 1] == "to":
                is_positional[j - 1] = True

    positional = "_".join(t for t, keep in zip(tokens, is_positional) if keep)
    return positional, bool(positional)

def positional_mask(tokens: list[str], include_temporal: bool = False) -> list[bool]:
    """True for each token that belongs to a positional surface form.
 
    1. Longest-first match against the positional members.
    2. Complex prepositions: "<head> of", plus a leading "to" ("to left of").
    """
    lower = [t.lower() for t in tokens]
    surfaces = (
        POSITIONAL_SURFACES_WITH_TEMPORAL if include_temporal
        else POSITIONAL_SURFACES
    )
    is_positional = [False] * len(tokens)
 
    i = 0
    while i < len(tokens):
        for surf in surfaces:
            width = len(surf)
            if tuple(lower[i : i + width]) == surf:
                for k in range(i, i + width):
                    is_positional[k] = True
                i += width
                break
        else:
            i += 1
 
    for j, tok in enumerate(lower):
        if tok in _SPATIAL_HEADS and j + 1 < len(lower) and lower[j + 1] == "of":
            is_positional[j] = is_positional[j + 1] = True
            if j > 0 and lower[j - 1] == "to":
                is_positional[j - 1] = True
    return is_positional
 
 
def extract_positional_part(
    predicate: str,
    include_temporal: bool = False,
) -> tuple[str, bool]:
    """Return (positional_part, has_positional) for a predicate.
 
    The positional part is made of the ORIGINAL tokens of the predicate
    (no canonicalisation, original casing kept), joined with "_", in the order
    they appear. Non-positional tokens (verbs, nouns, etc.) are left out.
 
    Examples:
        "sitting_on_top_of"  -> ("on_top_of", True)
        "standing next to"   -> ("next_to", True)
        "parked_on_side_of"  -> ("on_side_of", True)
        "hanging_bellow"     -> ("bellow", True)
        "holding"            -> ("", False)
    """
    tokens = [t for t in predicate.replace(" ", "_").split("_") if t]
    mask = positional_mask(tokens, include_temporal)
    positional = "_".join(t for t, keep in zip(tokens, mask) if keep)
    return positional, bool(positional)