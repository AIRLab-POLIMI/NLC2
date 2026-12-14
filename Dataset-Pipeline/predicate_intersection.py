#!/usr/bin/env python3
"""Find the baseline VG150 predicates that every refined variant keeps unmerged.

The baseline predicates come from --baseline_folder/predicate_list.txt. Each
variant subfolder of --base_dir maps them to its own forms through
predicate_original_map.json. A baseline predicate is dropped if it shares a
mapped form with another baseline predicate in any map, or if some variant's
predicate_list.txt lacks its mapped form. The remaining predicates and all
their mapped forms are written, with spaces, to <base_dir>/<--output>
(default predicates_intersection.txt).

Usage:
    python predicate_intersection.py --base_dir /path/to/variants --baseline_folder /path/to/VG150
"""
from __future__ import annotations
import json
import argparse
import sys
from functools import reduce
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--base_dir", type=str, required=True, help="Base directory containing subfolders with predicate_list.txt files.")
parser.add_argument("--pred_file", type = str, default = "predicate_list.txt")
parser.add_argument("--map_file", type = str, default = "predicate_original_map.json")
parser.add_argument("--output", type = str, default = "predicates_intersection.txt")
parser.add_argument("--baseline_folder", type=Path, required = True, default=None,)


def discover_predicate_files(base_dir: Path, args: argparse.Namespace) -> list[Path]:
    """Return every ``<base_dir>/<subfolder>/predicate_list.txt`` that exists."""
    return sorted(
        sub / args.pred_file
        for sub in base_dir.iterdir()
        if sub.is_dir()
        and not sub.name.startswith(".")
        and (sub / args.pred_file).is_file()
    )

def discover_map_files(base_dir: Path, args: argparse.Namespace) -> list[Path]:
    """Return every ``<base_dir>/<subfolder>/predicate_original_map.json`` that exists."""
    return sorted(
        sub / args.map_file
        for sub in base_dir.iterdir()
        if sub.is_dir()
        and not sub.name.startswith(".")
        and (sub / args.map_file).is_file()
    )


def full_mapping(predicates: pd.DataFrame, map_files: list[Path]) -> dict[str, set[str]]:
    """Return {baseline predicate: its forms in all maps}, without predicates that share a form."""
    full_map = {pred: set() for pred in predicates["original"]}
    for f in map_files:
        with f.open("r", encoding="utf-8") as fh:
            mapping = json.load(fh)
            for orig in predicates["original"]:
                if orig in mapping:
                    full_map[orig].update([mapping[orig]])

    print("Full mapping:")
    for orig, mapped in full_map.items():
        print(f"{orig}: {mapped}")
    print(f"Total original predicates: {len(full_map)}")
    # Drop every predicate that shares a mapped form with another one (both are dropped).
    filtred_map ={}
    for k, values in full_map.items():
        add = True
        for k2, values2 in full_map.items():
            if k!=k2 and len(values.intersection(values2))>0:
                add = False
                break
        if add:
            filtred_map[k] = values

    print("Filtered mapping:")
    for orig, mapped in filtred_map.items():
        print(f"{orig}: {mapped}")
    print(f"Total original predicates after filtering: {len(filtred_map)}")

    return filtred_map

def reverse_mapping(mapping: dict[str, set[str]]) -> dict[str, str]:
    """Return a dictionary mapping each mapped predicate to its original predicate."""
    reverse_map = {}
    for orig, mapped in mapping.items():
        for m in mapped:
            reverse_map[m] = orig
    return reverse_map

def load_base_predicates(pred_file: Path) -> pd.DataFrame:
    """Load a predicate_list.txt into a one-column DataFrame ("original")."""
    if not pred_file.is_file():
        raise FileNotFoundError(f"Missing predicate file: {pred_file}")
    with pred_file.open("r", encoding="utf-8") as fh:
        predicates = [line.strip() for line in fh if line.strip()]
    df = pd.DataFrame({"original": predicates})
    return df

def compute_intersection(predicates: pd.DataFrame, mapping: dict[str, set[str]], reverse_map: dict[str, str], predicate_file: list[Path]) -> set[str]:
    """Return the baseline predicates found in every variant's list, plus all their mapped forms, with spaces."""

    # One set of baseline predicates per source: the baseline itself, then each variant via reverse_map.
    predicates_sets = []

    predicates_sets.append(set(predicates["original"]))

    for f in predicate_file:
        with f.open("r", encoding="utf-8") as fh:
            file_predicates = {line.strip() for line in fh if line.strip()}
            # predicate_list.txt uses spaces; the mapped forms use "_".
            mapped_predicates = {reverse_map.get(p.replace(" ", "_"), None) for p in file_predicates}
            # Drop predicates that are not in reverse_map.
            mapped_predicates = {p for p in mapped_predicates if p is not None}
            predicates_sets.append(mapped_predicates)

            print(f"File: {f} - predicates: {len(file_predicates)} - mapped: {len(mapped_predicates)}")

    intersection = reduce(set.intersection, predicates_sets)

    print(f"Intersection size: {len(intersection)}")
    print(f"Intersection predicates:")
    for p in sorted(intersection):
        print(f"  {p}: {mapping.get(p, [])}")

    # The common-test builder compares names written with spaces.
    allowed_predicates = set()
    for orig in intersection:
        allowed_predicates.update([orig])
        if orig in mapping:
            allowed_predicates.update(m.replace("_", " ") for m in mapping[orig])
    return allowed_predicates

def main(argv=None) -> int:
    args = parser.parse_args(argv)
    base_dir = Path(args.base_dir)
    if not base_dir.is_dir():
        print(f"Error: base_dir is not a directory: {args.base_dir}", file=sys.stderr)
        return 2

    files = discover_predicate_files(base_dir, args)
    map_files = discover_map_files(base_dir, args)
    baseline_predicates = load_base_predicates(args.baseline_folder / args.pred_file)

    output_file = base_dir / args.output

    print(f"Found {len(files)} predicate file(s) under {base_dir}")

    print(f"Found {len(map_files)} map file(s) under {base_dir}")

    print(F"Baseline predicates: {len(baseline_predicates)}")

    mapping = full_mapping(baseline_predicates, map_files)
    reverse_map = reverse_mapping(mapping)
    allowed_predicates = compute_intersection(baseline_predicates, mapping, reverse_map, files)

    print(f"Total surface forms in intersection: {len(allowed_predicates)}")
    print("Allowed surface forms:")
    for p in sorted(allowed_predicates):
        print(f"  {p}")

    with output_file.open("w", encoding="utf-8") as fh:
        for p in sorted(allowed_predicates):
            fh.write(f"{p}\n")

    print(f"Saved {len(allowed_predicates)} surface forms -> '{output_file}'")
    return 0


if __name__ == "__main__":
   main()
