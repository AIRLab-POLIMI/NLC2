import pandas as pd
from dataclasses import dataclass, field
@dataclass
class Dataset:
    """Full-vocabulary VG dataset (used by VG_analysis.py)."""
    relationships: pd.DataFrame = None
    pred_frequency: pd.DataFrame = None
    objects: pd.DataFrame = None
    mapping: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)

@dataclass
class Dataset150:
    """Exported VG150 dataset (used by VG150_analysis.py).

    Every field has a default, so loaders set only what they have.
    """
    name: str = ""
    relationships: pd.DataFrame = None   # one row per relationship
    objects: pd.DataFrame = None          # one row per box / object
    images: pd.DataFrame = None           # one row per image (VG150 .h5 only)
    predicates: pd.DataFrame = None       # predicate -> frequency (set by Statistics)
    predicate_list: list = field(default_factory=list)   # closed predicate vocabulary
    object_list: list = field(default_factory=list)      # closed object vocabulary
    mapping: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)              # loader facts (sizes, sanity checks)
    metrics: dict = field(default_factory=dict)
    tables: dict = field(default_factory=dict)            # extra per-dataset tables for the report