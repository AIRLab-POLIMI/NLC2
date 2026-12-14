"""Compute statistics of the baseline VG150 and every exported variant, and write them to Excel.

Reads the H5 and dicts JSON from --baseline and from each variant folder under
--datasets_folder. For each dataset it computes image, predicate distribution,
triplet, confusion, mapping and (unless --no_semantics) MPNet statistics, and
writes one column per dataset to <--output>/<--output_name>.

Usage:
    python VG150_analysis.py --baseline /path/to/VG150 --datasets_folder /path/to/variants --output /path/to/reports
"""
import argparse
import gc
import os
from pathlib import Path

import pandas as pd

from utils.classes import *
from utils.h5_loader import find_vg150_folders, load_image_ids, load_vg150_dataset
from utils.vg150_helpers import make_alias_dict

from analyses.Images import image_statistics
from analyses.Distribution import predicate_distribution
from analyses.Triplets import triplet_statistics
from analyses.Confusion import predicate_confusion
from analyses.Mapping import predicate_mapping

arg_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
arg_parser.add_argument('--baseline', type=str, required=True, help='Folder of the baseline VG150 (h5 + dicts)')
arg_parser.add_argument('--datasets_folder', type=str, required=True)
arg_parser.add_argument('--h5_name', type=str, default='VG-SGG.h5')
arg_parser.add_argument('--dicts_name', type=str, default='VG-SGG-dicts.json')
arg_parser.add_argument('--map_name', type=str, default='predicate_original_map.json',
                        help='Per-dataset {original predicate: current predicate} map')
arg_parser.add_argument('--predicate_alias', type=str, default=None,
                        help='predicate_alias.txt, to resolve raw original predicates to baseline ones')
arg_parser.add_argument('--imdb', type=str, default=None, help='imdb_1024.h5, only used for real image ids')
arg_parser.add_argument('--split', type=str, default='all', choices=['all', 'train', 'val', 'test'])
arg_parser.add_argument('--output', type=str, required=True, help='Output directory')
arg_parser.add_argument('--output_name', type=str, default='vg150_statistics.xlsx')
# Semantic analysis (MPNet)
arg_parser.add_argument('--no_semantics', action='store_true', help='Skip the MPNet analysis')
arg_parser.add_argument('--mpnet_model', type=str, default='sentence-transformers/all-mpnet-base-v2')
# Thresholds
arg_parser.add_argument('--head_threshold', type=int, default=10000)
arg_parser.add_argument('--tail_threshold', type=int, default=5000)
arg_parser.add_argument('--long_tail_k', type=int, default=100)
arg_parser.add_argument('--recall_k', type=int, default=2)
arg_parser.add_argument('--topk_entity', type=int, default=5)
arg_parser.add_argument('--overlap_threshold', type=float, default=0.40)
arg_parser.add_argument('--min_pair_support', type=int, default=5)
arg_parser.add_argument('--containment_threshold', type=float, default=0.30)
arg_parser.add_argument('--freq_sim_threshold', type=float, default=0.20)
arg_parser.add_argument('--npmi_threshold', type=float, default=0.10)


def metric_order(args) -> list[str]:
    """Return the metric row order of the Excel sheet."""
    return [
        "Fully-Filtered Relationships", "Total Images", "Images Without Valid Relationships",
        "Mean Valid Relationships per Image", "Median Valid Relationships per Image",
        "Std Valid Relationships per Image",
        "Unique Predicates", "Predicate Shannon Entropy (bits)", "Predicate Gini Coefficient",
        "Top-5 Predicate Coverage (%)", "Top-10 Predicate Coverage (%)", "Zero-occurrence Predicates",
        "Predicate Frequency CV", "Zipf Exponent (alpha)",
        "Mean MPNet Distance", "Min MPNet Distance", "Max MPNet Distance", "Centroid Dispersion",
        "Mean MPNet Similarity Top-10 Preds",
        "PMI Removable Predicates", "Mean NPMI Top-10 Pairs",
        "Head/Tail Ratio", "Number of Head Classes", "Number of Tail Classes",
        f"Long-Tail Fraction (k={args.long_tail_k})", "Effective Number of Classes",
        "Unique Triplet Ratio", "Mean Graph Density per Image", "Predicate Co-occurrence Sparsity",
        "Subject/Object Class Gini", "Singleton Triplet Fraction", "Mean Triplet Frequency",
        "Mean Subject Vocab per Predicate", "Mean Object Vocab per Predicate",
        "Mean Pred-Conditioned Object Gini", "IAA Proxy", "Degenerate Relationship Fraction",
        "Mean Predicate Diversity per Image", "Images with 1 Unique Predicate",
        "Rel-Object Density Correlation", f"Mean Predicate Recall Feasibility (k={args.recall_k})",
        f"Top-{args.topk_entity} Subject Coverage (%)", f"Top-{args.topk_entity} Object Coverage (%)",
        "Entity Pair Entropy (bits)", "Mean Predicate Confusion Entropy (bits)",
        f"Predicate-Pair Confusion Density (>{args.overlap_threshold:.0%})",
        "Images with 0 relationships", "Images with 1-5 relationships", "Images with 6-10 relationships",
        "Images with 11-15 relationships", "Images with 16-20 relationships", "Images with 20+ relationships",
        "Predicates Changed vs Baseline", "Unchanged Predicates", "Merged Predicates", "Baseline Predicates Merged",
        "Changed-Form Predicates", "New Predicates",
        *[f"{category.title()} {suffix}" for category in ("unchanged", "changed form", "merged", "new")
          for suffix in ("Predicate Names Added", "Relationships", "Baseline Source Relationships",
                         "Net Relationship Change", "Relationship Frequency Increases", "Relationship Frequency Decreases")],
        "Unmapped Baseline Relationships", "Total Net Relationship Change vs Baseline",
    ]


def metrics_to_excel(datasets: dict[str, Dataset150], path: Path, order: list[str]) -> None:
    """Write the metrics of all datasets to Excel: keys in column A, one column per dataset,
    plus the per-predicate mapping, pair overlap and PMI merge sheets."""
    table = pd.DataFrame({k: v.metrics for k, v in datasets.items()})
    table = table.reindex([r for r in order if r in table.index] + [r for r in table.index if r not in order])

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        table.to_excel(writer, sheet_name="metrics", index_label="metric")
        sheet = writer.sheets["metrics"]
        for row in sheet.iter_rows(min_row=2):
            if "(%)" in str(row[0].value):
                for cell in row[1:]:
                    cell.number_format = "0.00%"
        sheet.column_dimensions["A"].width = 45

        counts = pd.DataFrame({k: v.tables["predicate_frequency"] for k, v in datasets.items()}).fillna(0).astype(int)
        counts.loc[counts.sum(axis=1).sort_values(ascending=False).index].to_excel(
        writer, sheet_name="predicate_counts", index_label="predicate")

        mapping = pd.concat(
            {k: v.tables["predicate_mapping"] for k, v in datasets.items() if "predicate_mapping" in v.tables},
            names=["dataset", "predicate"],
        )
        mapping.to_excel(writer, sheet_name="predicate_mapping")

        category_summary = pd.concat(
            {k: v.tables["category_summary"] for k, v in datasets.items() if "category_summary" in v.tables},
            names=["dataset", "category"],
        )
        category_summary.to_excel(writer, sheet_name="category_summary")

        overlap = pd.concat(
            {k: v.tables["pair_overlap"][["top_overlap_predicate", "top_overlap_share"]]
             for k, v in datasets.items() if "pair_overlap" in v.tables},
            names=["dataset", "predicate"],
        )
        overlap.to_excel(writer, sheet_name="pair_overlap")

        merges = pd.concat(
            [v.tables["pmi_merges"].assign(dataset=k) for k, v in datasets.items() if "pmi_merges" in v.tables],
            ignore_index=True,
        )
        merges.to_excel(writer, sheet_name="pmi_merges", index=False)


def main(args):
    baseline_folder = Path(args.baseline)
    datasets_folder = Path(args.datasets_folder)
    folders = [baseline_folder] + [
        f for f in find_vg150_folders(datasets_folder, args.h5_name, args.dicts_name)
        if f.resolve() != baseline_folder.resolve()
    ]
    print(f"{len(folders)} dataset(s): baseline {baseline_folder}")
    for folder in folders[1:]:
        print(f"  - {folder}")

    image_ids = load_image_ids(Path(args.imdb)) if args.imdb else None
    alias_dict = make_alias_dict(args.predicate_alias)[0] if args.predicate_alias else {}

    model = None
    if not args.no_semantics:
        from sentence_transformers import SentenceTransformer
        from analyses.Semantics import semantic_statistics
        model = SentenceTransformer(args.mpnet_model)

    baseline_vocab = None
    baseline_frequencies = None
    results: dict[str, Dataset150] = {}
    for folder in folders:
        print(f"\n{'=' * 80}\nProcessing {folder}\n{'=' * 80}")
        dataset = load_vg150_dataset(folder, args.h5_name, args.dicts_name, args.map_name, args.split, image_ids)
        if baseline_vocab is None:
            baseline_vocab = dataset.predicate_list

        image_statistics(dataset, args.recall_k)
        predicate_distribution(dataset, args.head_threshold, args.tail_threshold, args.long_tail_k)
        if baseline_frequencies is None:
            baseline_frequencies = dataset.tables["predicate_frequency"].copy()
        triplet_statistics(dataset, args.topk_entity)
        predicate_confusion(
            dataset, args.overlap_threshold, args.min_pair_support,
            args.containment_threshold, args.freq_sim_threshold, args.npmi_threshold,
        )
        if model is not None:
            semantic_statistics(dataset, model)

        if folder == baseline_folder:
            dataset.mapping = {}  # identity: every baseline predicate maps to itself
        elif dataset.mapping is None:
            print(f"  WARNING: no {args.map_name} in {folder} — only 'Predicates Changed vs Baseline' is computed")
        predicate_mapping(dataset, baseline_vocab, alias_dict, baseline_frequencies)

        # Keep the metrics and small tables; free the per-relationship frames.
        dataset.relationships = dataset.objects = dataset.images = None
        label = folder.name if folder == baseline_folder else str(folder.relative_to(datasets_folder))
        results[label if label != "." else folder.name] = dataset
        gc.collect()

    os.makedirs(Path(args.output), exist_ok=True)
    out_path = Path(args.output) / args.output_name
    metrics_to_excel(results, out_path, metric_order(args))
    print(f"\n✓ Saved {out_path}")


if __name__ == "__main__":
    args = arg_parser.parse_args()
    main(args)
