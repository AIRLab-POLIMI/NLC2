"""Run vg_to_roidb.py on every variant subfolder of --base_folder and on an optional raw VG baseline.

Each folder gets VG-SGG.h5, VG-SGG-dicts.json and vg_to_roidb.log. The results of
all jobs are written to --results_file; the exit code is 1 if any job failed or
looks wrong, for example because of low predicate coverage.

Usage (see Data-Tools/README.md for all paths):
    python vg_to_roidb_folder.py --base_folder /path/to/variants --vg_baseline_folder /path/to/VG150
"""
from __future__ import annotations
import os
import subprocess
import sys
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from datetime import datetime
from collections import Counter
import json
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--base_folder", type=str)
parser.add_argument("--data_path", type=str, default="./VisualGenome")
parser.add_argument("--alias_path", type=str, default="./VisualGenome/Alias")
parser.add_argument("--imdb", type=str, default="./VisualGenome/imdb_1024.h5")
parser.add_argument("--script", type=str, default=str(Path(__file__).with_name("vg_to_roidb.py")))
parser.add_argument("--n_obj", type=int, default=150)
parser.add_argument("--n_rel", type=int, default=50)
parser.add_argument("--h5", type=str, default="VG-SGG.h5")
parser.add_argument("--json_out", type=str, default="VG-SGG-dicts.json")
parser.add_argument("--frac", type=float, default=1)
parser.add_argument("--min_pred_coverage", type=float, default=0.10)
parser.add_argument("--results_file", type=str, default="vg_to_roidb_results.json")
parser.add_argument("--workers", type=int, default=4,
                    help="Number of dataset folders to process in parallel.")
parser.add_argument(
    "--vg_baseline_folder", type=str, default=None,
    help="Optional path to a self-contained raw VG baseline folder ")

parser.add_argument("--no_pred_list", action="store_true", help="Do not restrict predicates to predicate_list.txt")


def resolve_inputs(out_path: Path, args: argparse.Namespace,
                   baseline: bool = False) -> dict:
    """Return the input, alias and list paths vg_to_roidb.py uses for one folder.

    Variants read their own relationships.json and predicate_list.txt with
    predicate aliasing off, because the pipeline already applied
    relationship_alias.txt; objects and image metadata come from --data_path.
    The raw baseline reads its own objects.json, relationships.json and
    image_data.json (falling back to --data_path), with predicate_alias.txt and
    predicate_list.txt from --alias_path.
    """
    out_path     = Path(out_path)
    object_alias = os.path.join(args.alias_path, "object_alias.txt")
    object_list  = os.path.join(args.alias_path, "object_list.txt")
    if baseline:
        metadata = out_path / "image_data.json"
        if not metadata.exists():
            # Fall back to --data_path if the baseline has no image_data.json.
            metadata = Path(args.data_path) / "image_data.json"
        return {
            "object_input":       str(out_path / "objects.json"),
            "relationship_input": str(out_path / "relationships.json"),
            "metadata_input":     str(metadata),
            "object_alias":       object_alias,
            "object_list":        object_list,
            "pred_alias":         os.path.join(args.alias_path, "predicate_alias.txt"),
            "pred_list":          os.path.join(args.alias_path, "predicate_list.txt") if not args.no_pred_list else "",
        }
    return {
        "object_input":       os.path.join(args.data_path, "objects.json"),
        "relationship_input": str(out_path / "relationships.json"),
        "metadata_input":     os.path.join(args.data_path, "image_data.json"),
        "object_alias":       object_alias,
        "object_list":        object_list,
        "pred_alias":         "",   # disabled — predicates are already normalised
        "pred_list":          str(out_path / "predicate_list.txt") if not args.no_pred_list else "",
    }


def validate_inputs(out_path: Path, args: argparse.Namespace,
                    baseline: bool = False) -> list[str]:
    """Return "key=path" for every required input file that is missing."""
    src = resolve_inputs(out_path, args, baseline=baseline)
    required = ["object_input", "relationship_input", "metadata_input",
                "object_alias", "object_list"]
    if src["pred_alias"]:
        required.append("pred_alias")
    return [f"{key}={src[key]}" for key in required if not os.path.exists(src[key])]


def build_cmd(out_path: Path, args: argparse.Namespace, baseline: bool = False) -> list[str]:
    """Return the argv list for vg_to_roidb.py for a given dataset config.

    See resolve_inputs() for how variant vs. baseline inputs/aliasing differ.
    """
    out_path = Path(out_path)
    src = resolve_inputs(out_path, args, baseline=baseline)
    return [
        sys.executable, str(args.script),
        "--imdb",             str(args.imdb),
        "--json_file",        str(out_path / args.json_out),
        "--h5_file",          str(out_path / args.h5),
        "--load_frac",        str(args.frac),
        "--num_objects",      str(args.n_obj),
        "--num_predicates",   str(args.n_rel),
        # Dataset inputs
        "--object_input",       src["object_input"],
        "--relationship_input", src["relationship_input"],
        "--metadata_input",     src["metadata_input"],
        # Alias and list files
        "--object_alias",  src["object_alias"],
        "--pred_alias",    src["pred_alias"],
        "--object_list",   src["object_list"],
        "--pred_list",     src["pred_list"] if not args.no_pred_list else "",
    ]

def parse_log(log_path: Path, args: argparse.Namespace) -> dict:
    """Extract key counters from a vg_to_roidb log file."""
    text = log_path.read_text() if log_path.exists() else ""
    def _int(pattern):
        m = re.search(pattern, text)
        return int(m.group(1)) if m else None

    filtered_pred  = _int(r'(\d+) rel is filtered by predicate')
    filtered_obj   = _int(r'(\d+) rel is filtered by object')
    filtered_dup   = _int(r'(\d+) rel is filtered by duplicate')
    remaining      = _int(r'(\d+) rel remains')

    total = None
    if None not in (filtered_pred, filtered_obj, filtered_dup, remaining):
        total = filtered_pred + filtered_obj + filtered_dup + remaining
        pred_coverage = remaining / total if total > 0 else 0.0
    else:
        pred_coverage = None

    return {
        "filtered_pred":  filtered_pred,
        "filtered_obj":   filtered_obj,
        "filtered_dup":   filtered_dup,
        "remaining":      remaining,
        "total":          total,
        "pred_coverage":  pred_coverage,
        "suspicious":     pred_coverage is not None and pred_coverage < args.min_pred_coverage,
    }


def process_folder(out_path: Path, label: str, args: argparse.Namespace,
                   baseline: bool = False) -> dict:
    """Run vg_to_roidb.py on one folder and return its result dict.

    Safe to run in parallel threads: each call has its own folder, log and
    subprocess. The job's report is printed at once so reports don't interleave.
    """
    out_path = Path(out_path)
    log_file = out_path / "vg_to_roidb.log"
    cmd      = build_cmd(out_path, args, baseline=baseline)

    t0 = datetime.now()
    print(f"running command: {cmd}", flush=True)
    with open(log_file, "w") as log:
        proc = subprocess.run(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
    duration = (datetime.now() - t0).total_seconds()

    # Coverage counts from the log
    stats = parse_log(log_file, args)

    # Check that the output files exist
    h5_ok   = (out_path / args.h5).exists()
    json_ok = (out_path / args.json_out).exists()

    # Job status; the category drives the summary and the exit code
    counters_unparsable = stats["pred_coverage"] is None
    if proc.returncode != 0:
        category = "failed"
        status   = f"✗ FAILED (rc={proc.returncode})"
        reason   = f"rc={proc.returncode}"
    elif not h5_ok or not json_ok:
        missing  = [n for n, ok in ((args.h5, h5_ok), (args.json_out, json_ok)) if not ok]
        category = "missing_output"
        status   = "✗ MISSING OUTPUT FILES"
        reason   = "missing output: " + ", ".join(missing)
    elif counters_unparsable:
        category = "unparsable"
        status   = "⚠ LOG COUNTERS UNPARSABLE"
        reason   = "log counters unparsable (could not read filtered/remaining rel counts)"
    elif stats["suspicious"]:
        category = "low_coverage"
        status   = f"⚠ LOW COVERAGE ({stats['pred_coverage']:.1%})"
        reason   = f"low pred_coverage {stats['pred_coverage']:.1%} < {args.min_pred_coverage:.0%}"
    else:
        category = "ok"
        status   = f"✓ OK (pred_coverage={stats['pred_coverage']:.1%})"
        reason   = None

    # Print the report in one call so parallel jobs don't interleave
    lines = [
        f"[{datetime.now():%H:%M:%S}] {status} — {label} — {duration:.1f}s",
        f"  output → {out_path}",
        f"  log    → {log_file}",
    ]
    if reason is not None:
        lines.append(f"  reason → {reason}")
    if category != "ok":
        lines.append(f"  Last 30 lines of {log_file} (job: {label}):")
        for line in log_file.read_text().splitlines()[-30:]:
            lines.append(f"  {line}")
    print("\n".join(lines), flush=True)

    return {
        "label":         label,
        "category":      category,
        "reason":        reason,
        "returncode":    proc.returncode,
        "duration_s":    round(duration, 1),
        "log":           str(log_file),
        "h5_exists":     h5_ok,
        "json_exists":   json_ok,
        **stats,
    }


if __name__ == "__main__":
    args = parser.parse_args()

    if not args.base_folder and not args.vg_baseline_folder:
        sys.exit("error: provide --base_folder and/or --vg_baseline_folder")

    # Jobs (out_path, label, baseline): every variant subfolder, plus the raw baseline with predicate aliasing on.
    jobs = []
    if args.base_folder:
        base_folder = Path(args.base_folder)
        for folder in sorted(os.listdir(base_folder)):
            full = os.path.join(base_folder, folder)
            if os.path.isdir(full):
                jobs.append((full, folder, False))
    if args.vg_baseline_folder:
        baseline_path = Path(args.vg_baseline_folder)
        jobs.append((str(baseline_path), f"BASELINE ({baseline_path.name})", True))

    if not jobs:
        sys.exit("error: no dataset folders to process")

    # Aggregate results file lives next to the variants, or in the baseline
    # folder for a baseline-only run.
    results_dir  = Path(args.base_folder) if args.base_folder else Path(args.vg_baseline_folder)
    results_path = results_dir / args.results_file

    # Stop early if any input file is missing
    problems = []
    for out_path, label, baseline in jobs:
        for missing in validate_inputs(out_path, args, baseline=baseline):
            problems.append(f"  [{label}] missing {missing}")
    if problems:
        sys.exit("error: required input files are missing:\n" + "\n".join(problems))

    results = []
    results_lock = threading.Lock()  # guards results list + results_file write

    n_workers = max(1, min(args.workers, len(jobs)))
    print(f"[{datetime.now():%H:%M:%S}] Processing {len(jobs)} "
          f"job(s) with {n_workers} parallel worker(s)")

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {
            executor.submit(process_folder, out_path, label, args, baseline=baseline): label
            for out_path, label, baseline in jobs
        }
        for future in as_completed(futures):
            label = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001 — record, don't abort the batch
                result = {"label": label, "category": "exception", "error": repr(exc)}
                print(f"[{datetime.now():%H:%M:%S}] ✗ EXCEPTION — {label}: {exc!r}",
                      flush=True)

            # Write the results after every job, so a crash loses nothing
            with results_lock:
                results.append(result)
                with open(results_path, "w") as f:
                    json.dump(results, f, indent=2)

    # Summary; exit code 1 if any job is not OK
    counts = Counter(r.get("category", "unknown") for r in results)
    summary_labels = [
        ("ok",             "✓ OK"),
        ("low_coverage",   "⚠ LOW COVERAGE"),
        ("unparsable",     "⚠ LOG COUNTERS UNPARSABLE"),
        ("failed",         "✗ FAILED"),
        ("missing_output", "✗ MISSING OUTPUT"),
        ("exception",      "✗ EXCEPTION"),
    ]
    print(f"\n[{datetime.now():%H:%M:%S}] ── Summary ({len(results)} job(s)) ──")
    for key, text in summary_labels:
        if counts.get(key):
            print(f"  {text}: {counts[key]}")
    not_ok = [r for r in results if r.get("category") != "ok"]
    if not_ok:
        print("  Non-OK jobs:")
        for r in not_ok:
            detail = r.get("reason") or r.get("error") or r.get("category")
            print(f"    - {r.get('label')}: {detail}")
    print(f"  results → {results_path}")
    if not_ok:
        sys.exit(1)

