import json

import pandas as pd
from pathlib import Path


from .preprocess import preprocess, build_rel_df
from .classes import Dataset



def load_baseline_dataset(folder_path: Path) -> pd.DataFrame:
    """Load and preprocess objects.json and relationships.json from folder_path; return a Dataset."""

    relationships_path = folder_path / "relationships.json"
    objects_path = folder_path / "objects.json"

    with open(relationships_path, 'r') as f:
        rel_data = json.load(f)

    with open(objects_path, 'r') as f:
        obj_data = json.load(f)

    obj_data, rel_data, rel_df, _ = preprocess(obj_data, rel_data,folder_path)

    dataset = Dataset()
    dataset.relationships = rel_df
    dataset.objects = obj_data

    return dataset

def load_generated_dataset(folder_path: Path) -> pd.DataFrame:
    """Load a variant's relationships.json and predicate_original_map.json; return a Dataset."""
    
    relationships_path = folder_path / "relationships.json"
    predicate_map_path = folder_path / "predicate_original_map.json"

    with open(relationships_path, 'r') as f:
        rel_data = json.load(f)

    with open(predicate_map_path, 'r') as f:
        predicate_map = json.load(f)

    rel_df = build_rel_df(rel_data)
    dataset = Dataset()
    dataset.relationships = rel_df
    dataset.mapping = predicate_map

    return dataset
