"""Compute statistics of the full-vocabulary VG annotations and write them to Excel.

Reads relationships.json and objects.json from --baseline, and relationships.json
with predicate_original_map.json from each subfolder of --gen_base_folder. Writes
one column per dataset to <--output_dir>/<--output>.

Usage:
    python VG_analysis.py --baseline /path/to/vg --gen_base_folder /path/to/variants --output_dir /path/to/reports --output vg_statistics.xlsx
"""
import os
import pandas as pd
import argparse
from pathlib import Path

from utils.classes import *
from utils.loader import load_baseline_dataset, load_generated_dataset
from utils.nlp_setup import load_spacy_trf

from analyses.Statistics import dataset_statistics
from analyses.Lexical import lexical_statistics

arg_parser = argparse.ArgumentParser();
arg_parser.add_argument('--baseline', type=str, required=True)
arg_parser.add_argument('--gen_base_folder', type=str, required=True)
arg_parser.add_argument('--output', type=str,required=True)
arg_parser.add_argument('--output_dir', type=str,required=True)

def metrics_to_excel(datasets: dict[str, Dataset], path: str) -> None:
    """Write metrics to Excel: metrics in column A, one column per dataset."""
    table = pd.DataFrame({
        k: v.metrics for k, v in datasets.items()
    })
    table.to_excel(path, index_label="metric")


def main(args):
    baseline_folder = Path(args.baseline)
    gen_folder = Path(args.gen_base_folder)

    # Load and preprocess the baseline dataset
    baseline_dataset = load_baseline_dataset(baseline_folder)

    gen_datasets = {}
    # Variant datasets: the subfolders of gen_base_folder
    for sub in gen_folder.iterdir():
        if sub.is_dir() and (sub / "relationships.json").is_file() and (sub / "predicate_original_map.json").is_file():
            gen_datasets[sub] = load_generated_dataset(sub)


    nlp = load_spacy_trf()

    dataset_statistics(baseline_dataset)
    lexical_statistics(baseline_dataset, baseline_dataset.relationships, nlp)

    for dataset in gen_datasets.values():
        dataset_statistics(dataset)
        lexical_statistics(dataset, dataset.relationships, nlp)

    os.makedirs(Path(args.output_dir),exist_ok=True)
    metrics_to_excel(
    {baseline_folder.name: baseline_dataset} |
    {k.name: v for k, v in gen_datasets.items()},
    Path(args.output_dir) / args.output
)
    

    

if __name__ == "__main__":
    args = arg_parser.parse_args()
    main(args)