#!/usr/bin/env python3
"""Test trained variants on the common test set, one seed at a time, and write Excel reports.

Usage:
    python run_testing_iterative_comm_seeds_list.py --datasets VARIANT [VARIANT ...] \\
        --baseline_folder BASELINE --predicate_intersection_file predicates_intersection.txt \\
        --output_dir RUNS --repo_dir "$PWD" --config_path "$PWD/custom_configs" \\
        --config_name REACT++ --image_dir VG_100K --image_data_json image_data.json \\
        --task sgdet --seed 0

Each variant is tested on its --h5_name, by default VG-SGG-Val_Test.h5: the
variant's data with the test split replaced by the common test images.

Modes:
    --seed N                        Test seed N: load each variant's checkpoint from
                                    <output_dir>/<variant>/seed_N/ and write its test
                                    log and marker there; skip variants without a
                                    checkpoint. The results JSON and the Excel
                                    report go to <output_dir>/seed_N/.
    --seed N --aggregate_only       Rebuild seed N's Excel report from its logs.
    --aggregate_seeds --seeds ...   Average the per-seed results into
                                    <output_dir>/<excel_file_name>_<task>_<kind>_mean.xlsx.
                                    Seeds without results are skipped.

An entry of --datasets or --datasets_file is a folder path, a folder name under
--base_folder, or the folder name of --baseline_folder. Each must hold
--h5_name and --dict_name; otherwise the script lists the problems and exits.
The baseline is tested only if listed, but --baseline_folder is always needed:
its predicates are the reference rows of the predicate sheets.

Each test runs --script_path with --eval-only on the variant's checkpoint, with
the --h5_name file as CUSTOMVG150. --ckpt_kind picks the checkpoint: for all
and comm, the best_model_epoch_<kind>_<N>.pth with the highest N (written by
the double-validation trainer); for last, the checkpoint named in
last_checkpoint. For CausalAnalysisPredictor, --effect_type sets the test-time
effect.

Output names end in _<task>_<kind>, plus _<tag> with --run_tag or
--effect_type, so several evaluations of the same checkpoints stay apart:
    <output_dir>/<variant>/seed_<N>/testOutputLog_comm_<task>_<kind>.txt
    <output_dir>/<variant>/seed_<N>/Finished__<task>_<kind>.txt
    <output_dir>/seed_<N>/<results_file>_<task>_<kind>.json
    <output_dir>/seed_<N>/<excel_file_name>_<task>_<kind>.xlsx

A variant counts as tested for the seed if the results JSON has a successful
entry for it or its Finished marker exists; tested variants are skipped unless
--force is given. --parallel_runs N tests N variants at once (default 1).

Excel sheets:
    SGG Metrics                 per-variant mean of R, ngR, zR, mR, fwmR, wR, wmR,
                                F1, PCR, mPCR and Detection_mAP, plus
                                mR@100 (GT classes): mR@100 over the classes
                                with test ground truth in --h5_name
    SGG Metrics (Std)           standard deviation of the same (0 for one seed)
    Predicate Recall / PCR /    per-predicate values for the predicates listed in
      wmR                       --predicate_intersection_file, one column per
                                variant (wmR only if the logs have it)
    Common vs Baseline          per variant, how many Predicate Recall rows are
                                above the baseline's
    Object Detection            COCO AP and AR per variant
    Test GT Check               each variant's classes with test ground truth,
                                compared with the intersection list

A variant's predicate is common if its name is listed in
--predicate_intersection_file. Rows are laid out with each variant's
--predicate_map_name (baseline predicate -> variant predicate): a predicate
that one baseline predicate maps to shares that baseline row (holding / hold);
one that several map to (wearing, wears -> wear) gets its own row; one that
none maps to gets a dataset-only row. The Variations column lists every name
on a row.
"""

import argparse
import json
import os
import re
import subprocess
import codecs
import tempfile
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


# Command-line arguments

def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Datasets, baseline and predicate files
    p.add_argument(
        "--base_folder", default=None,
        help="Folder in which bare dataset names given to --datasets are looked up "
             "(<base_folder>/<name>). Not scanned. Optional if every entry is a path "
             "or the baseline name."
    )
    p.add_argument(
        "--datasets", nargs="+", metavar="NAME", default=None,
        help="Datasets to test, in order: folder names under --base_folder, folder "
             "paths, or the folder name of --baseline_folder (the baseline is tested "
             "only if listed). Required unless --datasets_file is given."
    )
    p.add_argument(
        "--datasets_file", default=None,
        help="Text file with one dataset entry per line (same forms as --datasets; "
             "'#' starts a comment). Merged after --datasets."
    )
    p.add_argument(
        "--baseline_folder", required=True,
        help="Baseline dataset folder every variant was derived from; its predicates "
             "are the reference rows of the predicate sheets. Tested only if listed "
             "in --datasets."
    )
    p.add_argument("--h5_name",   default="VG-SGG-Val_Test.h5",
                   help="Common-test H5.")
    p.add_argument("--dict_name", default="VG-SGG-dicts.json",
                   help="Per-variant predicate/object dict JSON.")
    p.add_argument("--predicate_intersection_file", "--common_predicates_file",
                   dest="predicate_intersection_file", default="predicates_intersection.txt",
                   help="Predicates common to all datasets, one per line. A dataset's "
                        "predicate counts as common iff its own name is listed "
                        "(the predicate maps are not used for this).")
    p.add_argument("--predicate_map_name", default="predicate_original_map.json",
                   help="Per-variant JSON mapping baseline/original predicates to that "
                        "dataset's predicates, looked up inside each non-baseline "
                        "variant folder. Used to put each dataset predicate on the row "
                        "of the baseline predicate it came from (display only).")

    # Output
    p.add_argument(
        "--output_dir", required=True,
        help="Base output dir; per variant the script reads checkpoints from "
             "<output_dir>/<variant>/seed_<N> and writes that seed's test "
             "logs/markers there."
    )
    p.add_argument(
        "--results_file", default="testing_results_comm",
        help="Results JSON stem (written inside <output_dir>/seed_<N>/) where "
             "per-variant results are incrementally accumulated."
    )
    p.add_argument(
        "--excel_file_name", default="sgg_metrics_common",
        help="Excel report stem; per-seed report goes to <output_dir>/seed_<N>/ "
             "and the across-seed mean to <output_dir>/<stem>_..._mean.xlsx."
    )

    # Test script and Hydra config
    p.add_argument(
        "--repo_dir", required=True,
        help="Path to the SGG-Benchmark repo (subprocess cwd)."
    )
    p.add_argument(
        "--script_path", default="tools/relation_train_net_hydra.py",
        help="Test script path, relative to --repo_dir."
    )
    p.add_argument(
        "--config_path", required=True,
        help="Hydra config DIRECTORY. Absolute paths are used as-is; "
             "relative paths are resolved against <repo_dir>/tools/ "
             "(matches the Hydra script's own resolution)."
    )
    p.add_argument(
        "--config_name", required=True,
        help="Hydra config name (without .yaml extension)."
    )

    # Inputs shared by all variants
    p.add_argument(
        "--image_dir", required=True,
        help="Directory of VG_100K images."
    )
    p.add_argument(
        "--image_data_json", required=True,
        help="Path to image_data.json."
    )

    # Test options
    p.add_argument("--task", required=True, choices=["predcls", "sgcls", "sgdet"],
                   help="Evaluation task, forwarded to the eval subprocess. REQUIRED — "
                        "there is intentionally NO default so a run can never silently "
                        "fall back to sgdet. Also namespaces the per-run log file so "
                        "predcls/sgcls/sgdet logs never overwrite each other.")
    p.add_argument("--seed", type=int, default=None,
                   help="Seed whose trained checkpoints to test. Reads each variant's "
                        "checkpoint from <output_dir>/<variant>/seed_<N>/ and writes that "
                        "seed's per-variant logs plus a results JSON and Excel under "
                        "<output_dir>/seed_<N>/. Required unless --aggregate_seeds is given.")
    p.add_argument(
        "--ckpt_kind", choices=['all', 'comm', 'last'], default='all',
        help="Which checkpoint to load: 'all'/'comm' are the training pipeline's primary "
             "best_model_epoch_<kind>_<N>.pth outputs; "
             "'last' bypasses the best-epoch tracker entirely and evaluates the fully-trained "
             "final-epoch checkpoint via <output_dir>/last_checkpoint.",
    )

    p.add_argument(
        "--effect_type", choices=["none", "TDE", "NIE", "TE"], default=None,
        help="CausalAnalysisPredictor only: causal effect used at test time "
             "(++model.roi_relation_head.causal.effect_type). Also becomes the default "
             "--run_tag, so TDE and none results of the same checkpoint are kept apart. "
             "Omit for MotifPredictor / VCTreePredictor / REACT++."
    )
    p.add_argument(
        "--run_tag", default=None,
        help="Suffix added to the per-variant log/marker names and to the results JSON "
             "and Excel names (…_<task>_<kind>_<tag>), so several evaluations of the "
             "same checkpoints (e.g. TDE vs none) don't skip or overwrite each other. "
             "Defaults to --effect_type when that is given."
    )
    p.add_argument(
        "--extra_overrides", nargs="+", default=[], metavar="KEY=VALUE",
        help="Extra Hydra overrides appended to every launched command, e.g. "
             "++solver.base_lr=0.005 ++model.roi_relation_head.use_frequency_bias=false. "
             "Use the ++ prefix (upsert)."
    )

    # Execution and reports
    p.add_argument(
        "--aggregate_seeds", action="store_true",
        help="Cross-seed mean mode: skip testing and average the per-seed results in "
             "<output_dir>/seed_<N>/ across --seeds into <output_dir>/<excel>_mean.xlsx "
             "(Std sheet becomes the across-seed spread).",
    )
    p.add_argument(
        "--seeds", type=int, nargs="+", default=None,
        help="Seeds to average in --aggregate_seeds mode (e.g. --seeds 0 1 2 3 4). "
             "Seeds without results are skipped.",
    )
    p.add_argument(
        "--parallel_runs", type=int, default=0,
    )
    p.add_argument(
        "--force", action="store_true",
        help="Ignore the Finished markers and re-test every variant for this seed."
    )
    p.add_argument(
        "--aggregate_only", action="store_true",
        help="Skip running tests; just re-parse existing per-run logs and "
             "rewrite the Excel report."
    )
    p.add_argument(
        "--no_aggregate", action="store_true",
        help="Skip the final Excel aggregation step."
    )

    return p.parse_args()


# Dataset list

def read_dataset_names(args) -> list[str]:
    """Return the --datasets entries, then the --datasets_file entries
    ('#' starts a comment), in order and without duplicates."""
    names: list[str] = list(args.datasets or [])
    if getattr(args, 'datasets_file', None):
        with open(args.datasets_file, encoding='utf-8') as f:
            for line in f:
                line = line.split('#', 1)[0].strip()
                if line:
                    names.append(line)
    if not names:
        raise SystemExit("No datasets given: pass --datasets NAME [NAME ...] and/or --datasets_file FILE.")
    return list(dict.fromkeys(names))


def resolve_dataset_dirs(names: list[str], base_folder, extra_dirs, required_files) -> list[Path]:
    """Map every requested entry to a dataset folder.

    An entry resolves, first match wins, to:
      1. itself, if it is an existing directory path (absolute, or containing a '/');
      2. one of ``extra_dirs`` whose folder name equals the entry
         (e.g. the baseline folder, which may live outside --base_folder);
      3. <base_folder>/<entry>.
    Every resolved folder must contain all ``required_files``. Problems are
    collected and reported together; nothing is launched if any entry fails.
    """
    base = Path(base_folder) if base_folder else None
    extras = {Path(d).name: Path(d) for d in extra_dirs if d}
    resolved: list[Path] = []
    errors: list[str] = []
    for name in names:
        cand = None
        as_path = Path(name).expanduser()
        if ('/' in name or as_path.is_absolute()) and as_path.is_dir():
            cand = as_path
        elif name in extras:
            cand = extras[name]
        elif base is not None and (base / name).is_dir():
            cand = base / name
        if cand is None:
            where = f"under {base}" if base is not None else "(no --base_folder given)"
            errors.append(f"  ✗ {name}: folder not found {where}")
            continue
        missing = [fn for fn in required_files if not (cand / fn).exists()]
        if missing:
            errors.append(f"  ✗ {name}: {cand} is missing {', '.join(missing)}")
            continue
        resolved.append(cand)

    labels = [d.name for d in resolved]
    dupes = sorted({l for l in labels if labels.count(l) > 1})
    for l in dupes:
        errors.append(f"  ✗ two requested folders share the name '{l}' — outputs are "
                      f"keyed by folder name, so they would overwrite each other")

    if errors:
        print('\n'.join(errors))
        if base is not None and base.is_dir():
            avail = sorted(e.name for e in base.iterdir()
                           if e.is_dir() and all((e / fn).exists() for fn in required_files))
            print(f"  Available under {base}: {avail}")
        raise SystemExit("Fix the --datasets entries above (nothing was launched).")
    return resolved

# Dataset inspection

def inspect_variant(variant_dir, h5_name, dict_name):
    """Confirm both required files exist; return a small info dict."""
    label = variant_dir.name
    info = {'label': label, 'all_ok': False}
    h5_path   = variant_dir / h5_name
    dict_path = variant_dir / dict_name
    ok = h5_path.exists() and dict_path.exists()
    info['all_ok'] = ok
    if ok:
        print(f'  ✓ [{label}] ATTR_H5: {h5_path.name}  |  DICT: {dict_path.name}')
    else:
        missing = [n for n, p in ((h5_name, h5_path), (dict_name, dict_path)) if not p.exists()]
        print(f'  ✗ [{label}] missing: {", ".join(missing)}')
    return info


# Checkpoint discovery

# best_model_epoch_<kind>_<N>.pth: the double-validation trainer keeps the best
# epoch N on each validation set, 'all' (CUSTOMVG150_val) and 'comm'
# (CUSTOMVG1502_val).
_EPOCH_CKPT_RE = re.compile(r'^best_model_epoch_(all|comm)_(\d+)\.pth$')

def find_checkpoint(output_dir: Path, kind: str = 'all') -> Path | None:
    """Return the checkpoint of the given kind in output_dir, or None.

    all, comm: the matching best-epoch file with the highest N. last: the
    checkpoint named in last_checkpoint, i.e. the final epoch rather than the
    best one.
    """
    if kind == 'last':
        pointer = output_dir / 'last_checkpoint'
        if not pointer.exists():
            return None
        try:
            raw = pointer.read_text().strip()
        except OSError:
            return None
        if not raw:
            return None
        p = Path(raw)
        if not p.is_absolute():
            p = output_dir / p
        return p if p.exists() else None

    candidates: list[tuple[int, str, Path]] = []  # (epoch_N, kind, path)
    for p in output_dir.glob('best_model_epoch_*.pth'):
        m = _EPOCH_CKPT_RE.match(p.name)
        if not m:
            continue
        ck_kind = m.group(1)
        n = int(m.group(2))
        if kind != 'auto' and ck_kind != kind:
            continue
        candidates.append((n, ck_kind, p))

    if not candidates:
        return None

    # Highest epoch first; with kind='auto', 'all' wins a tie.
    candidates.sort(key=lambda t: (-t[0], 0 if t[1] == 'all' else 1))
    best_n, best_kind, best_path = candidates[0]
    
    return best_path

# Input checks

def validate_infrastructure(args) -> bool:
    """Check that the test script, config and shared inputs exist, and
    create --output_dir. Returns True if every path exists."""
    repo_dir   = Path(args.repo_dir)
    script     = repo_dir / args.script_path
    config_yml = repo_dir / args.config_path / (args.config_name + '.yaml')

    infra = {
        'Test script':       script,
        'YAML config':       config_yml,
        'Image dir':         Path(args.image_dir),
        'image_data.json':   Path(args.image_data_json),
    }
    ok = True
    print('── Infrastructure files / dirs ──────────────────────────────────')
    for name, path in infra.items():
        exists = path.exists()
        print(f"  {'✓' if exists else '✗ MISSING'} {name}: {path}")
        if not exists:
            ok = False

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f'\n  output_dir created / confirmed: {output_dir}')
    print(f"\n{'✓ Infrastructure OK' if ok else '✗ Fix missing paths above before running'}")
    return ok


# Test command

def build_test_cmd(
    variant_dir: Path, run_output_dir: Path, ckpt: Path, args,
) -> list[str]:
    """Build the test command for one variant.

    Runs the Hydra script with --eval-only on ckpt, with the variant's dataset
    as CUSTOMVG150, plus --effect_type and --extra_overrides when given.
    """
    h5_abs       = (variant_dir / args.h5_name).resolve()
    dict_abs     = (variant_dir / args.dict_name).resolve()

    img_dir_abs        = Path(args.image_dir).resolve()
    image_data_abs     = Path(args.image_data_json).resolve()
    run_output_dir_abs = run_output_dir.resolve()

    cmd = [
        'python', args.script_path,
        '--eval-only',
        '--checkpoint', str(ckpt),
        '--config-path', args.config_path,
        '--config-name', args.config_name,
        '--task',        args.task,
    ]

    # "++" overrides add or replace a key. The data loader strips the
    # _train/_val/_test suffix from a dataset name and reads its paths from
    # datasets.catalog.<base name>.
    cmd += [
        f'++output_dir={run_output_dir_abs}',
        # CUSTOMVG150: the variant's --h5_name file
        f'++datasets.catalog.CUSTOMVG150.roidb_file={h5_abs}',
        f'++datasets.catalog.CUSTOMVG150.dict_file={dict_abs}',
        f'++datasets.catalog.CUSTOMVG150.image_file={image_data_abs}',
        f'++datasets.catalog.CUSTOMVG150.img_dir={img_dir_abs}',
    ]
    if getattr(args, 'effect_type', None):
        cmd += [f'++model.roi_relation_head.causal.effect_type={args.effect_type}']
    cmd += list(getattr(args, 'extra_overrides', None) or [])
    return cmd


# Resume: per-variant markers and the results JSON

def variant_seed_dir(output_dir: Path, label: str, seed: int) -> Path:
    """Return <output_dir>/<label>/seed_<seed>, the training run folder of that seed."""
    return output_dir / label / f'seed_{seed}'


RUN_TAG_SUFFIX = ''   # '_<run_tag>' or '', set in main()


def run_finished_marker(run_output_dir: Path, ckpt_kind: str, task: str) -> Path:
    return run_output_dir / f'Finished__{task}_{ckpt_kind}{RUN_TAG_SUFFIX}.txt'


def write_run_finished_marker(
    run_output_dir: Path, started_at: datetime,
    duration: float, ckpt: Path, args
) -> None:
    """Write the Finished marker of a successful test."""
    marker = run_finished_marker(run_output_dir, args.ckpt_kind, args.task)
    body = (
        f"finished_at: {datetime.now().isoformat(timespec='seconds')}\n"
        f"started_at:  {started_at.isoformat(timespec='seconds')}\n"
        f"duration_s:  {duration:.1f}\n"
        f"checkpoint:  {ckpt}\n"
    )
    marker.write_text(body)


def load_existing_results(results_path: Path) -> list[dict]:
    """Return the results list in results_path, or [] if it is missing or unreadable."""
    if not results_path.exists():
        return []
    try:
        with open(results_path) as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        print(f"  ⚠ {results_path.name}: unexpected format (not a list) — starting fresh.")
    except Exception as exc:
        print(f"  ⚠ Failed to read {results_path.name}: {exc} — starting fresh.")
    return []


def atomic_save_results(results: list[dict], results_path: Path) -> None:
    """Write JSON via tmp-then-rename so the file never appears half-written."""
    tmp = results_path.with_suffix(results_path.suffix + '.tmp')
    with open(tmp, 'w') as f:
        json.dump(results, f, indent=2)
    os.replace(tmp, results_path)


def build_completed_set(
    existing_results: list[dict], variant_dirs: list[Path],
    output_dir: Path, seed: int, args
) -> set[str]:
    """Return the labels already tested for this seed: successful entries in
    the results JSON, plus variants whose Finished marker exists."""
    done: set[str] = set()

    # Successful entries in the previous results JSON
    for r in existing_results:
        if r.get('returncode') == 0 and r.get('label'):
            done.add(r['label'])

    # Finished markers, which survive a lost JSON
    for vd in variant_dirs:
        seed_dir = variant_seed_dir(output_dir, vd.name, seed)
        if run_finished_marker(seed_dir, args.ckpt_kind, args.task).exists():
            done.add(vd.name)

    return done


# Log streaming

_ANSI_RE = re.compile(r'\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub('', text)


def stream_to_log(stdout_pipe, log_fh):
    """Copy the subprocess output to log_fh as plain UTF-8 lines.

    A \\r (tqdm redraw) drops the partial line read so far; a \\n writes the
    line without ANSI codes. The bytes are decoded incrementally, so a UTF-8
    character split across two reads stays intact.
    """
    decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
    buf = ''
    for chunk in iter(lambda: stdout_pipe.read(4096), b''):
        buf += decoder.decode(chunk)
        while True:
            nl = buf.find('\n')
            cr = buf.find('\r')
            if nl == -1 and cr == -1:
                break
            if cr != -1 and (nl == -1 or cr < nl):
                buf = buf[cr + 1:]
            else:
                line, buf = buf[:nl], buf[nl + 1:]
                txt = strip_ansi(line) + '\n'
                log_fh.write(txt); log_fh.flush()
    buf += decoder.decode(b'', final=True)
    if buf.strip():
        txt = strip_ansi(buf) + '\n'
        log_fh.write(txt); log_fh.flush()


# Registry of running test processes, so that Ctrl-C stops all of them

_active_procs: list[subprocess.Popen] = []
_active_procs_lock = threading.Lock()


def _register_proc(proc: subprocess.Popen) -> None:
    with _active_procs_lock:
        _active_procs.append(proc)


def _unregister_proc(proc: subprocess.Popen) -> None:
    with _active_procs_lock:
        try:
            _active_procs.remove(proc)
        except ValueError:
            pass

def _terminate_all_active_procs() -> None:
    with _active_procs_lock:
        procs = list(_active_procs)
    for p in procs:
        try:
            p.terminate()
        except Exception:
            pass


# Test subprocess

def build_env(args, tmp_dir: Path) -> dict:
    env = os.environ.copy()
    env['TMPDIR']               = '/tmp'
    env['TEMP']                 = '/tmp'
    env['TMP']                  = '/tmp'
    env['PYTHONUNBUFFERED']     = '1'
    env['FORCE_COLOR']          = '1'
    env['TQDM_DISABLE']         = '0'
    env['TQDM_NCOLS']           = '120'
    env['MPLCONFIGDIR']         = str(tmp_dir)
    env['YOLO_CONFIG_DIR']      = str(tmp_dir)
    return env


def run_testing(
    variant_dir: Path, run_output_dir: Path, log_file: Path,
    cmd: list[str], ckpt: Path, args
) -> tuple[int, float, datetime]:
    """Run one test subprocess. Returns (returncode, duration_s, started_at)."""
    label = variant_dir.name

    tmp_dir = run_output_dir / 'tmp'
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = build_env(args, tmp_dir)

    print(f"\n{'='*65}")
    print(f"[{datetime.now():%H:%M:%S}] START  {label}")
    print(f"  output -> {run_output_dir}")
    print(f"  log    -> {log_file}")
    print(f"  ckpt   -> {ckpt}")
    print(f"  H5     -> {variant_dir / args.h5_name}")
    print(f"{'='*65}")

    t0 = datetime.now()
    with open(log_file, 'w', encoding='utf-8') as log_fh:
        header = (
            f'# ======================================================\n'
            f'# Variant   : {label}\n'
            f'# Started   : {t0.isoformat()}\n'
            f'# Checkpoint: {ckpt}\n'
            f'# H5        : {variant_dir / args.h5_name}\n'
            f'# Dict      : {variant_dir / args.dict_name}\n'
            f'# OutputDir : {run_output_dir}\n'
            f'# CMD       : {" ".join(cmd)}\n'
            f'# ======================================================\n\n'
        )
        log_fh.write(header); log_fh.flush()

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=str(args.repo_dir),
            env=env,
            bufsize=0,
        )
        _register_proc(proc)

        try:
            try:
                stream_to_log(proc.stdout, log_fh)
            except KeyboardInterrupt:
                print(f'\n  Interrupted — terminating {label}...')
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise
        finally:
            _unregister_proc(proc)

        duration = (datetime.now() - t0).total_seconds()
        footer = (
            f'\n# ======================================================\n'
            f'# Finished   : {datetime.now().isoformat()}\n'
            f'# Duration   : {duration:.1f}s\n'
            f'# ReturnCode : {proc.returncode}\n'
            f'# ======================================================\n'
        )
        log_fh.write(footer)
    proc.wait()
    return proc.returncode, duration, t0


# Per-variant worker

def process_one_test(
    variant_dir: Path, run_output_dir: Path, ckpt: Path, args
) -> dict:
    """Test one variant, write its Finished marker on success, and return its
    result dict. Changes no shared state, so worker threads can call it in parallel.
    """
    label = variant_dir.name
    log_file = run_output_dir / f'testOutputLog_comm_{args.task}_{args.ckpt_kind}{RUN_TAG_SUFFIX}.txt'

    cmd = build_test_cmd(variant_dir, run_output_dir, ckpt, args)
    returncode, duration, started_at = run_testing(
        variant_dir, run_output_dir, log_file, cmd, ckpt, args
    )

    status = '✓ OK' if returncode == 0 else f'✗ FAILED (rc={returncode})'
    print(f"[{datetime.now():%H:%M:%S}] {status} -- {label} -- {duration:.1f}s")

    if returncode == 0:
        write_run_finished_marker(run_output_dir, started_at, duration, ckpt, args)
    else:
        print(f'\n  [{label}] Last 50 lines of {log_file.name}:')
        try:
            lines = log_file.read_text(encoding='utf-8').splitlines()
            for line in lines[-50:]:
                print(f'  [{label}] {line}')
        except Exception as exc:
            print(f'  [{label}] (could not read log: {exc})')

    return {
        'label':       label,
        'returncode':  returncode,
        'duration_s':  round(duration, 1),
        'status':      status,
        'output_dir':  str(run_output_dir),
        'log_file':    str(log_file),
        'checkpoint':  str(ckpt),
        'h5_file':     str(variant_dir / args.h5_name),
        'dict_file':   str(variant_dir / args.dict_name),
        'started_at':  started_at.isoformat(timespec='seconds'),
    }


# Predicate names, common predicates and predicate maps
#
# --predicate_intersection_file decides which predicates are common: a
# dataset's predicate is common if its own name is listed. Each non-baseline
# dataset's --predicate_map_name (baseline predicate -> dataset predicate,
# e.g. holding -> hold) only sets the row layout of the predicate sheets
# (see build_row_layout). The baseline is --baseline_folder.

def norm_pred(name) -> str:
    """Normalize a predicate name: lowercase, '_' to ' ', single spaces, so
    'in_front_of' and 'In front  of' compare equal. Used for log names, map
    keys and values, and the intersection list."""
    return ' '.join(str(name).replace('_', ' ').lower().split())


INTERSECTION_ORDER: list[str] = []
INTERSECTION_SET: set[str] = set()


def parse_predicate_intersection(file_path: str | Path) -> list[str]:
    """Read the common-predicate list (one per line), normalized and without
    duplicates."""
    order: list[str] = []
    with open(file_path, encoding='utf-8') as f:
        for line in f:
            p = norm_pred(line)
            if p and p not in order:
                order.append(p)
    return order


def load_predicate_map(variant_dir: Path, map_name: str) -> dict[str, str] | None:
    """Load ``<variant_dir>/<map_name>`` as {baseline predicate: dataset predicate}.

    Both sides are normalized.  Entries with an empty target (the original
    predicate has no counterpart in this dataset) are dropped.  Returns None
    when the variant has no map file."""
    path = variant_dir / map_name
    if not path.is_file():
        return None
    with open(path, encoding='utf-8') as f:
        raw = json.load(f)
    out: dict[str, str] = {}
    for k, v in raw.items():
        nk = norm_pred(k)
        nv = norm_pred(v) if isinstance(v, str) else ''
        if nk and nv:
            out.setdefault(nk, nv)
    return out


def load_dict_predicates(variant_dir: Path, dict_name: str) -> list[str]:
    """Return the normalized predicates of a dict JSON, without 'background'.

    Reads predicate_to_idx, else idx_to_predicate. Returns [] if the file
    cannot be read or has neither key; the baseline vocabulary then comes only
    from the predicates in the baseline logs."""
    try:
        with open(variant_dir / dict_name, encoding='utf-8') as f:
            d = json.load(f)
    except Exception:
        return []
    if isinstance(d.get('predicate_to_idx'), dict):
        names = list(d['predicate_to_idx'].keys())
    elif isinstance(d.get('idx_to_predicate'), dict):
        names = list(d['idx_to_predicate'].values())
    else:
        return []
    return [n for n in (norm_pred(x) for x in names) if n and n != 'background']


def predicate_targets(pred_map: dict[str, str], vocab: list[str]) -> dict[str, list[str]]:
    """Invert a dataset map over the baseline vocabulary:
    {dataset predicate: [baseline predicates mapping to it]} (vocab order)."""
    inv: dict[str, list[str]] = defaultdict(list)
    for b in vocab:
        t = pred_map.get(b)
        if t:
            inv[t].append(b)
    return dict(inv)


@dataclass
class PredicateContext:
    """What build_row_layout needs to lay out predicate rows.

    baseline_label : the baseline variant (its predicates are the baseline
                     vocabulary).
    baseline_vocab : baseline predicate names from the baseline dict file
                     (baseline log names are added at aggregation time).
    maps           : variant label → {baseline predicate: dataset predicate},
                     for every non-baseline variant that has a map file.
    test_gt        : variant label → test ground truth from load_test_gt
                     (filled in main).
    """
    baseline_label: str = ''
    baseline_vocab: list[str] = field(default_factory=list)
    maps: dict[str, dict[str, str]] = field(default_factory=dict)
    test_gt: dict[str, dict] = field(default_factory=dict)


def build_predicate_context(
    variant_dirs: list[Path], baseline_dir: Path,
    map_name: str, dict_name: str,
) -> PredicateContext:
    """Load the baseline vocabulary and every variant's predicate map, and
    print which baseline predicates each dataset merges into one."""
    vocab: list[str] = []
    for p in load_dict_predicates(baseline_dir, dict_name):
        if p not in vocab:
            vocab.append(p)

    print('\n── Predicate maps (row layout only) ─────────────────────────────')
    print(f'  Baseline: {baseline_dir.name} ({len(vocab)} predicates from {dict_name})')
    if not vocab:
        print('  ⚠ Could not read a predicate list from the baseline dict — '
              'falling back to predicates seen in the baseline logs.')

    maps: dict[str, dict[str, str]] = {}
    for d in variant_dirs:
        if d.name == baseline_dir.name:
            continue
        m = load_predicate_map(d, map_name)
        if m is None:
            print(f'  ⚠ [{d.name}] no {map_name} — predicates matched to '
                  f'baseline rows by name only')
            continue
        maps[d.name] = m
        merged = {t: bs for t, bs in predicate_targets(m, vocab).items() if len(bs) > 1}
        line = f'  ✓ [{d.name}] {len(m)} map entries'
        if merged:
            line += ' | merged (own rows): ' + '; '.join(
                f"{t} ← {' + '.join(bs)}" for t, bs in sorted(merged.items()))
        print(line)
    return PredicateContext(baseline_dir.name, vocab, maps)


# Log parser

def _parse_details_block(block_text: str) -> dict[str, float]:
    """Return {predicate: value} from a Details block, with normalized names.

    Names are kept as the variant spells them; build_row_layout assigns them
    to rows."""
    result: dict[str, float] = {}
    for m in re.finditer(r'\(([^:)]+):([\d.]+)\)', block_text):
        name = norm_pred(m.group(1))
        if name:
            result[name] = float(m.group(2))
    return result


def parse_log_file(log_path: str | Path):
    """Parse a testOutputLog_*.txt; returns (sgg, pred_recalls, pred_pcrs, pred_wmrs, det)."""
    try:
        text = Path(log_path).read_text(encoding='utf-8')
    except Exception as exc:
        print(f' ⚠ Could not read {log_path}: {exc}')
        return None, None, None, None, None

    det_metrics: dict[str, float] = {}
    coco_re = re.compile(
        r'Average (Precision|Recall)\s+\(A[PR]\) @\[ '
        r'IoU=([\d.:]+)\s*\| area=\s*(\w+)\s*\| maxDets=\s*(\d+) \] = ([\d.]+)'
    )
    for m in coco_re.finditer(text):
        abbr = 'AP' if m.group(1) == 'Precision' else 'AR'
        iou, area, mdets = m.group(2), m.group(3).strip(), m.group(4)
        det_metrics[f'{abbr}@{iou}|{area}|maxDets{mdets}'] = float(m.group(5))
    map_m = re.search(r'Detection evaluation mAp=([\d.]+)', text)
    if map_m:
        det_metrics['Detection_mAP'] = float(map_m.group(1))

    sgg_metrics: dict[str, float] = {}
    if map_m:
        sgg_metrics['Detection_mAP'] = float(map_m.group(1))

    # Scalar metrics, from lines such as
    #   "SGG eval:     R @ 20: 0.2209;  R @ 50: 0.2929;  R @ 100: 0.3418;  for mode=sgdet."
    # The name must follow the whitespace directly, so R does not match mR,
    # wR or fwmR, and PCR does not match mPCR. A metric missing from the log
    # gets no column.
    for key_prefix, regex_prefix in (
        ('R',    r'R'),
        ('ngR',  r'ng-R'),
        ('mR',   r'mR'),
        ('zR',   r'zR'),
        ('F1',   r'F1'),
        ('PCR',  r'PCR'),
        ('mPCR', r'mPCR'),
        ('fwmR', r'fwmR'),
        ('wR',   r'wR'),
        ('wmR',  r'wmR'),
    ):
        m = re.search(
            rf'SGG eval:\s+{regex_prefix} @ 20:\s*([\d.]+);\s+'
            rf'{regex_prefix} @ 50:\s*([\d.]+);\s+'
            rf'{regex_prefix} @ 100:\s*([\d.]+);?\s+for mode=',
            text,
        )
        if m:
            sgg_metrics[f'{key_prefix}@20']  = float(m.group(1))
            sgg_metrics[f'{key_prefix}@50']  = float(m.group(2))
            sgg_metrics[f'{key_prefix}@100'] = float(m.group(3))

    # Per-predicate recall: the Details block after the mR line. fwmR and wmR
    # print Details blocks too, so the search starts at the mR line; the
    # second pattern, for older logs, takes the first Details block.
    pred_recalls: dict[str, float] = {}
    details_m = re.search(
        r'SGG eval:\s+mR @ 20:[^\n]*\n-{5,} Details -{5,}\n(.*?)\n-{5,}',
        text, re.DOTALL,
    ) or re.search(r'-{5,} Details -{5,}\n(.*?)\n-{5,}', text, re.DOTALL)
    if details_m:
        pred_recalls = _parse_details_block(details_m.group(1))

    # Per-predicate PCR: the Details block after the mPCR line, if any.
    pred_pcrs: dict[str, float] = {}
    mpcr_details_m = re.search(
        r'SGG eval:\s+mPCR @ 20:[^\n]*\n-{5,} Details -{5,}\n(.*?)\n-{5,}',
        text, re.DOTALL,
    )
    if mpcr_details_m:
        pred_pcrs = _parse_details_block(mpcr_details_m.group(1))

    # Per-predicate wmR: the Details block after the wmR line, printed only if
    # 'weighted_mean_recall' is in sgg_eval.py's metrics_to_eval. fwmR gets no
    # sheet: its Details values equal mR's.
    pred_wmrs: dict[str, float] = {}
    wmr_details_m = re.search(
        r'SGG eval:\s+wmR @ 20:[^\n]*\n-{5,} Details -{5,}\n(.*?)\n-{5,}',
        text, re.DOTALL,
    )
    if wmr_details_m:
        pred_wmrs = _parse_details_block(wmr_details_m.group(1))

    return sgg_metrics, pred_recalls, pred_pcrs, pred_wmrs, det_metrics


# Excel report

SGG_COL_ORDER = [
    'Detection_mAP',
    'R@20',    'R@50',    'R@100',
    'ngR@20',  'ngR@50',  'ngR@100',
    'zR@20',   'zR@50',   'zR@100',
    'mR@20',   'mR@50',   'mR@100',
    'fwmR@20', 'fwmR@50', 'fwmR@100',
    'wR@20',   'wR@50',   'wR@100',
    'wmR@20',  'wmR@50',  'wmR@100',
    'F1@20',   'F1@50',   'F1@100',
    'PCR@20',  'PCR@50',  'PCR@100',
    'mPCR@20', 'mPCR@50', 'mPCR@100',
]

DET_COL_ORDER = [
    'AP@0.50:0.95|all|maxDets100', 'AP@0.50|all|maxDets100', 'AP@0.75|all|maxDets100',
    'AP@0.50:0.95|small|maxDets100', 'AP@0.50:0.95|medium|maxDets100',
    'AP@0.50:0.95|large|maxDets100',
    'AR@0.50:0.95|all|maxDets1', 'AR@0.50:0.95|all|maxDets10',
    'AR@0.50:0.95|all|maxDets100',
    'AR@0.50:0.95|small|maxDets100', 'AR@0.50:0.95|medium|maxDets100',
    'AR@0.50:0.95|large|maxDets100',
    'Detection_mAP',
]


def _aggregate_dicts(runs_list, func):
    """Apply func (np.mean / np.std) across a list of metric dicts.

    Keys present in only some runs are aggregated over those runs only.  A
    single sample goes through func too, so its std is 0.0."""
    if not runs_list:
        return {}
    all_keys = set().union(*runs_list)
    return {k: float(func([r[k] for r in runs_list if k in r])) for k in all_keys}


# Derived SGG columns, each placed right after the metric it refines.
EXTRA_SGG_COLS = {'mR@100': ['mR@100 (GT classes)']}


def _sgg_columns(df) -> list[str]:
    """SGG_COL_ORDER filtered to df's columns, with EXTRA_SGG_COLS inserted."""
    cols: list[str] = []
    for c in SGG_COL_ORDER:
        if c in df.columns:
            cols.append(c)
            cols.extend(x for x in EXTRA_SGG_COLS.get(c, []) if x in df.columns)
    return cols


def build_row_layout(
    names_by_label: dict[str, set[str]], label_order: list[str],
    ctx: PredicateContext,
) -> tuple[list[dict], dict[tuple[str, str], tuple]]:
    """Assign every (variant, predicate) pair to a display row.

    Layout only: whether a predicate is common is decided separately, by
    name, against the intersection list (build_common_mask).

    Rules, applied per variant with that variant's own map:
      * A baseline predicate b has the row ('base', b).
      * A dataset predicate that exactly ONE baseline predicate maps to joins
        that baseline predicate's row (holding / hold on one row).
      * A dataset predicate that SEVERAL baseline predicates map to
        (wearing, wears → wear) gets its own row ('merged', t, sources); the
        baseline rows stay separate, because the merged predicate isn't
        comparable to any one of them.
      * A dataset predicate no baseline predicate maps to gets its own row
        ('dataset', t).
    A non-baseline variant without a map is matched by name: names in the
    baseline vocabulary join that row, the rest are dataset-only.

    Returns (rows, assign).  ``rows`` is ordered: baseline rows alphabetically,
    each merged row right after the baseline row of the same name (else after
    its last source row), then dataset-only rows alphabetically.  Each row
    is a dict with keys key / label / kind / variations.  ``assign`` maps
    (variant label, predicate) → row key.
    """
    vocab = list(ctx.baseline_vocab)
    for lbl in label_order:
        if lbl == ctx.baseline_label:
            for n in sorted(names_by_label.get(lbl, ())):
                if n not in vocab:
                    vocab.append(n)
    vocab_set = set(vocab)
    inv_by_label = {lbl: predicate_targets(m, vocab) for lbl, m in ctx.maps.items()}

    assign: dict[tuple[str, str], tuple] = {}
    names: dict[tuple, list[str]] = defaultdict(list)

    def _add(key, n):
        if n not in names[key]:
            names[key].append(n)

    for lbl in label_order:
        inv = inv_by_label.get(lbl)
        for n in sorted(names_by_label.get(lbl, ())):
            if inv is None:
                key = ('base', n) if n in vocab_set else ('dataset', n)
            else:
                srcs = inv.get(n, [])
                if len(srcs) == 1:
                    key = ('base', srcs[0])
                elif srcs:
                    key = ('merged', n, tuple(srcs))
                else:
                    key = ('dataset', n)
            assign[(lbl, n)] = key
            if key[0] == 'base':
                _add(key, key[1])
            _add(key, n)

    # Row order: baseline rows, each merged row after its anchor, then dataset-only rows
    base_keys = sorted((k for k in names if k[0] == 'base'), key=lambda k: k[1])
    base_pos = {k[1]: i for i, k in enumerate(base_keys)}
    after: dict[int, list[tuple]] = defaultdict(list)
    for k in sorted((k for k in names if k[0] == 'merged'), key=lambda k: (k[1], k[2])):
        # Right after the baseline row of the same name if there is one (the
        # dataset's 'on' next to the baseline 'on'), else after the last source.
        anchors = [base_pos[s] for s in k[2] if s in base_pos]
        if k[1] in base_pos:
            anchor = base_pos[k[1]]
        else:
            anchor = max(anchors) if anchors else len(base_keys)
        after[anchor].append(k)
    ordered: list[tuple] = []
    for i, k in enumerate(base_keys):
        ordered.append(k)
        ordered.extend(after.get(i, []))
    ordered.extend(after.get(len(base_keys), []))
    ordered.extend(sorted((k for k in names if k[0] == 'dataset'), key=lambda k: k[1]))

    # Row labels and Variations text
    rows = []
    for k in ordered:
        kind, t = k[0], k[1]
        if kind == 'base':
            variations = ', '.join(names[k])
        elif kind == 'merged':
            variations = f"{t} ← {' + '.join(k[2])}"
        else:
            variations = f'{t} (dataset-only)'
        rows.append({'key': k, 'label': t, 'kind': kind, 'variations': variations})

    # Merged / dataset-only rows can share a name with a baseline row (the
    # dataset's 'on' vs the baseline 'on').  The baseline row keeps the plain
    # name; the other row gets its kind appended, and two merged rows with the
    # same name but different sources additionally get their sources.
    def _relabel_collisions(relabel):
        counts = defaultdict(int)
        for r in rows:
            counts[r['label']] += 1
        for r in rows:
            if counts[r['label']] > 1:
                new = relabel(r)
                if new:
                    r['label'] = new

    _relabel_collisions(lambda r: None if r['kind'] == 'base' else
                        f"{r['key'][1]} [{'merged' if r['kind'] == 'merged' else 'dataset-only'}]")
    _relabel_collisions(lambda r: f"{r['key'][1]} [merged: {' + '.join(r['key'][2])}]"
                        if r['kind'] == 'merged' else None)
    return rows, assign


def build_predicate_table(values_by_label, rows, assign, columns):
    """One unified predicate sheet: index = row label, first column
    'Variations', then one column per variant (NaN where the variant has no
    predicate on that row)."""
    import pandas as pd
    cells: dict[tuple, dict[str, float]] = {r['key']: {} for r in rows}
    for lbl in columns:
        for n, v in values_by_label.get(lbl, {}).items():
            key = assign.get((lbl, n))
            if key in cells:
                cells[key][lbl] = v
    df = pd.DataFrame(
        [{'Variations': r['variations'], **cells[r['key']]} for r in rows],
        index=[r['label'] for r in rows],
        columns=['Variations', *columns],
    )
    df.index.name = 'Predicate'
    return df


def build_common_mask(rows, assign, columns):
    """Boolean rows × variants frame: True where that variant's predicate on
    that row is in the intersection list (by the variant's own name).  Cells
    where the variant has no predicate are False."""
    import pandas as pd
    mask = pd.DataFrame(False, index=[r['label'] for r in rows], columns=list(columns))
    label_of = {r['key']: r['label'] for r in rows}
    for (lbl, name), key in assign.items():
        if lbl in mask.columns and key in label_of and name in INTERSECTION_SET:
            mask.loc[label_of[key], lbl] = True
    return mask


def warn_intersection_coverage(names_by_label: dict[str, set[str]]) -> None:
    """Report intersection predicates that are absent from some datasets.

    Every listed predicate should exist in every dataset; a gap means the
    list and the datasets disagree (or a name is spelled differently)."""
    if not INTERSECTION_ORDER:
        print('  ⚠ Predicate intersection list is empty — nothing counts as common.')
        return
    for lbl, names in names_by_label.items():
        missing = [p for p in INTERSECTION_ORDER if p not in names]
        if missing:
            shown = ', '.join(missing[:8]) + (f', … (+{len(missing) - 8})' if len(missing) > 8 else '')
            print(f'  ⚠ [{lbl}] {len(missing)}/{len(INTERSECTION_ORDER)} intersection '
                  f'predicates not found: {shown}')


def _highlight_max(ws, df, axis, cols=None):
    """Bold/green the max of each column (axis='column') or each row
    (axis='row'), considering only ``cols`` (default: all columns).  Assumes
    the sheet was written by DataFrame.to_excel with a single-level index."""
    import pandas as pd
    from openpyxl.styles import PatternFill, Font
    fill = PatternFill(start_color='C6EFCE', end_color='C6EFCE', fill_type='solid')
    font = Font(bold=True, color='276221')
    cols = list(df.columns) if cols is None else list(cols)
    if not cols or df.empty:
        return
    num = df[cols].apply(pd.to_numeric, errors='coerce')
    xl_col = {c: df.columns.get_loc(c) + 2 for c in cols}

    def _mark(r, c):
        cell = ws.cell(row=r + 2, column=xl_col[c])
        cell.fill = fill
        cell.font = font

    if axis == 'column':
        for c in cols:
            best = num[c].max()
            if pd.notna(best):
                for r, v in enumerate(num[c]):
                    if v == best:
                        _mark(r, c)
    else:
        for r in range(len(num)):
            best = num.iloc[r].max()
            if pd.notna(best):
                for c in cols:
                    if num.iloc[r][c] == best:
                        _mark(r, c)


def count_common_above_baseline(df_pred, variants, baseline_label):
    """Per dataset: how many common predicate rows beat the baseline in Recall.

    Works row by row on the common 'Predicate Recall' sheet, whose rows
    already pair each dataset predicate with the baseline predicate it came
    from: on every row where the dataset has a (common) value and the
    baseline has a value, the dataset counts if its Recall is strictly
    greater.  Merged and dataset-only rows have no baseline value, so they are
    never compared.  Returns a DataFrame indexed by dataset (baseline
    excluded), or None when the baseline isn't among the columns."""
    import pandas as pd
    if baseline_label not in variants:
        return None
    vals = df_pred[variants].apply(pd.to_numeric, errors='coerce')
    base = vals[baseline_label]
    records = []
    for lbl in variants:
        if lbl == baseline_label:
            continue
        both = vals[lbl].notna() & base.notna()
        above = both & (vals[lbl] > base)
        records.append({
            'Dataset': lbl,
            'Common preds > baseline': int(above.sum()),
            'Compared': int(both.sum()),
            'Share': above.sum() / both.sum() if both.any() else float('nan'),
            'Predicates above baseline': ', '.join(map(str, vals.index[above])),
        })
    df = pd.DataFrame(records, columns=['Dataset', 'Common preds > baseline', 'Compared',
                                        'Share', 'Predicates above baseline'])
    return df.set_index('Dataset')


def load_test_gt(variant_dir: Path, h5_name: str, dict_name: str) -> dict | None:
    """Test-split ground truth of one variant, as the evaluator sees it.

    Mirrors the SGG loader: test images are split == 2 with at least one
    relation (img_to_first_rel >= 0).  Returns
      {'classes': [every predicate of the dict, in index order],
       'gt': {predicate: number of test relations} (only classes with > 0),
       'n_images': evaluated test images, 'n_rels': their relations}
    or None when the H5 / dict can't be read."""
    try:
        import h5py
        import numpy as np
    except ImportError:
        return None
    h5_path, dict_path = variant_dir / h5_name, variant_dir / dict_name
    if not (h5_path.is_file() and dict_path.is_file()):
        return None
    try:
        with open(dict_path, encoding='utf-8') as f:
            raw = json.load(f).get('idx_to_predicate', {})
        idx_to_pred = {int(k): norm_pred(v) for k, v in raw.items()}
        with h5py.File(h5_path, 'r') as f:
            split = f['split'][:]
            first = f['img_to_first_rel'][:]
            last  = f['img_to_last_rel'][:]
            preds = f['predicates'][:].reshape(-1).astype(np.int64)
    except Exception as exc:
        print(f'  ⚠ [{variant_dir.name}] could not read test GT: {exc}')
        return None

    images = np.flatnonzero((split == 2) & (first >= 0))
    rel_mask = np.zeros(len(preds), dtype=bool)
    for i in images:
        rel_mask[first[i]:last[i] + 1] = True
    n_cls = max(idx_to_pred, default=0) + 1
    counts = np.bincount(preds[rel_mask], minlength=n_cls)
    classes = [idx_to_pred[i] for i in sorted(idx_to_pred) if i > 0]
    gt = {idx_to_pred[i]: int(counts[i])
          for i in sorted(idx_to_pred) if i > 0 and i < len(counts) and counts[i] > 0}
    return {'classes': classes, 'gt': gt,
            'n_images': int(len(images)), 'n_rels': int(rel_mask.sum())}


def gt_class_mean_recall(pred: dict[str, float], gt_info: dict | None) -> float | None:
    """Mean of the per-class Recall@100 (Details block) over the classes that
    have test ground truth.  None when the GT is unknown."""
    if not gt_info or not gt_info['gt']:
        return None
    vals = [pred[n] for n in gt_info['gt'] if n in pred]
    return sum(vals) / len(vals) if vals else None


def build_gt_check(variants: list[str], ctx: PredicateContext):
    """Per-variant consistency of the test GT with the intersection list.

    With a merge-free intersection, the classes with test GT should be exactly
    the dataset's common classes, and every variant should be evaluated on the
    same images with the same number of GT classes.  Flags:
      * common classes without test GT (they score 0 and pull means down),
      * GT classes that aren't common (e.g. a leftover merge),
      * a number of GT classes / test images different from the majority."""
    import pandas as pd
    from collections import Counter
    infos = {lbl: ctx.test_gt.get(lbl) for lbl in variants}
    known = {lbl: i for lbl, i in infos.items() if i}
    if not known:
        return None
    major_cls = Counter(len(i['gt']) for i in known.values()).most_common(1)[0][0]
    major_img = Counter(i['n_images'] for i in known.values()).most_common(1)[0][0]

    records = []
    for lbl in variants:
        info = infos[lbl]
        if not info:
            records.append({'Dataset': lbl, 'Status': 'test GT not readable'})
            continue
        common = [c for c in info['classes'] if c in INTERSECTION_SET]
        no_gt = [c for c in common if c not in info['gt']]
        not_common = [c for c in info['gt'] if c not in INTERSECTION_SET]
        issues = []
        if no_gt:
            issues.append(f'{len(no_gt)} common w/o GT')
        if not_common:
            issues.append(f'{len(not_common)} GT not common')
        if len(info['gt']) != major_cls:
            issues.append(f'GT classes {len(info["gt"])} ≠ {major_cls}')
        if info['n_images'] != major_img:
            issues.append(f'test images {info["n_images"]} ≠ {major_img}')
        records.append({
            'Dataset': lbl,
            'Test images': info['n_images'],
            'Test relations': info['n_rels'],
            'GT classes': len(info['gt']),
            'Common classes': len(common),
            'Common w/o GT': ', '.join(no_gt),
            'GT not common': ', '.join(not_common),
            'Status': 'OK' if not issues else '; '.join(issues),
        })
    cols = ['Dataset', 'Test images', 'Test relations', 'GT classes', 'Common classes',
            'Common w/o GT', 'GT not common', 'Status']
    return pd.DataFrame(records, columns=cols).set_index('Dataset')


def aggregate_to_excel(
    testing_results: list[dict], excel_path: Path,
    label_order: list[str], n_samples: int, pred_ctx: PredicateContext,
) -> None:
    """Parse every per-variant log, average across samples, write multi-sheet Excel.

    ``testing_results`` holds one entry per (variant, sample); entries are
    grouped by variant and averaged, so passing one seed's results yields a
    single-sample report and passing several seeds' results yields the
    across-seed mean (with the Std sheet as the across-seed spread).

    Sheets: SGG Metrics, SGG Metrics (Std), Predicate Recall, Common vs
    Baseline, Predicate PCR, Predicate wmR (only if a log printed it),
    Object Detection, Test GT Check.
      * SGG Metrics adds 'mR@100 (GT classes)': mR@100 over the classes with
        test ground truth in the variant's H5 (the evaluator counts classes
        without test relations as 0).
      * The predicate sheets keep only predicates in the intersection list:
        other cells are blank and empty rows are dropped. The baseline column
        stays on the remaining rows as the reference. Rows are laid out by
        build_row_layout.
      * Common vs Baseline counts, per dataset, the Predicate Recall rows where
        its Recall is strictly above the baseline's (count_common_above_baseline).
      * Test GT Check compares each variant's classes with test ground truth
        to the intersection list (build_gt_check).
    """
    try:
        import numpy as np
        import pandas as pd
    except ImportError as exc:
        print(f"\n  ⚠ Skipping Excel aggregation — missing dependency: {exc}")
        return

    sgg_runs:  dict[str, list[dict]] = defaultdict(list)
    pred_runs: dict[str, list[dict]] = defaultdict(list)
    pcr_runs:  dict[str, list[dict]] = defaultdict(list)
    wmr_runs:  dict[str, list[dict]] = defaultdict(list)
    det_runs:  dict[str, list[dict]] = defaultdict(list)

    for r in testing_results:
        if r.get('returncode') != 0:
            continue
        sgg, pred, pred_pcr, pred_wmr, det = parse_log_file(r['log_file'])
        label = r['label']
        # mR@100 over the classes that have test ground truth: the Details
        # values of classes without any test relation are 0.0 by construction
        # and only dilute the mean.
        if sgg and pred:
            gt_mr = gt_class_mean_recall(pred, pred_ctx.test_gt.get(label))
            if gt_mr is not None:
                sgg['mR@100 (GT classes)'] = gt_mr
        if sgg:
            sgg_runs[label].append(sgg)
        if pred:
            pred_runs[label].append(pred)
        if pred_pcr:
            pcr_runs[label].append(pred_pcr)
        if pred_wmr:
            wmr_runs[label].append(pred_wmr)
        if det:
            det_runs[label].append(det)

    if not sgg_runs:
        print("\n  ⚠ No successful runs to aggregate — skipping Excel output.")
        return

    all_sgg     = {lbl: _aggregate_dicts(sgg_runs[lbl],  np.mean) for lbl in label_order if lbl in sgg_runs}
    all_sgg_std = {lbl: _aggregate_dicts(sgg_runs[lbl],  np.std)  for lbl in label_order if lbl in sgg_runs}
    all_pred    = {lbl: _aggregate_dicts(pred_runs[lbl], np.mean) for lbl in label_order if lbl in pred_runs}
    all_pcr     = {lbl: _aggregate_dicts(pcr_runs[lbl],  np.mean) for lbl in label_order if lbl in pcr_runs}
    all_wmr     = {lbl: _aggregate_dicts(wmr_runs[lbl],  np.mean) for lbl in label_order if lbl in wmr_runs}
    all_det     = {lbl: _aggregate_dicts(det_runs[lbl],  np.mean) for lbl in label_order if lbl in det_runs}

    n_runs_used = {lbl: len(sgg_runs[lbl]) for lbl in all_sgg}
    print(f'\n  Averaging over runs: {dict(n_runs_used)}')

    df_sgg = pd.DataFrame(all_sgg).T
    df_sgg.index.name = 'Dataset'
    df_sgg = df_sgg.reindex(columns=_sgg_columns(df_sgg))

    df_sgg_std = pd.DataFrame(all_sgg_std).T
    df_sgg_std.index.name = 'Dataset'
    df_sgg_std = df_sgg_std.reindex(columns=_sgg_columns(df_sgg_std))

    df_det = pd.DataFrame(all_det).T
    df_det.index.name = 'Dataset'
    df_det = df_det.reindex(columns=[c for c in DET_COL_ORDER if c in df_det.columns])

    # Predicate rows: one layout for the Recall, PCR and wmR sheets
    variants = list(all_sgg.keys())
    names_by_label = {
        lbl: set(all_pred.get(lbl, {})) | set(all_pcr.get(lbl, {})) | set(all_wmr.get(lbl, {}))
        for lbl in variants
    }
    rows, assign = build_row_layout(names_by_label, variants, pred_ctx)
    common = build_common_mask(rows, assign, variants)
    warn_intersection_coverage(names_by_label)
    # This report covers common predicates only: blank every cell whose
    # predicate isn't in the intersection list, then drop rows left empty.
    # The baseline column stays unmasked on the kept rows: it is the reference
    # each row's dataset predicates are compared against, whatever name the
    # baseline uses for it.
    keep = common.any(axis=1).to_numpy()
    rows = [r for r, k in zip(rows, keep) if k]
    common = common.loc[keep]
    if pred_ctx.baseline_label in common.columns:
        common[pred_ctx.baseline_label] = True

    def _common_only(values):
        df = build_predicate_table(values, rows, assign, variants)
        df[variants] = df[variants].where(common.to_numpy())
        return df

    df_pred = _common_only(all_pred)
    df_pcr  = _common_only(all_pcr)
    df_wmr  = _common_only(all_wmr)
    df_vs_base = count_common_above_baseline(df_pred, variants, pred_ctx.baseline_label)
    df_gt_check = build_gt_check(variants, pred_ctx)
    if df_vs_base is None:
        print(f'  ⚠ No results for baseline {pred_ctx.baseline_label!r} — '
              f"skipping the 'Common vs Baseline' sheet.")

    with pd.ExcelWriter(str(excel_path), engine='openpyxl') as writer:
        df_sgg.to_excel(writer,     sheet_name='SGG Metrics')
        df_sgg_std.to_excel(writer, sheet_name='SGG Metrics (Std)')
        df_pred.to_excel(writer,    sheet_name='Predicate Recall')
        if df_vs_base is not None:
            df_vs_base.to_excel(writer, sheet_name='Common vs Baseline')
        df_pcr.to_excel(writer,     sheet_name='Predicate PCR')
        # wmR sheet only if a log printed wmR Details
        if wmr_runs:
            df_wmr.to_excel(writer, sheet_name='Predicate wmR')
        df_det.to_excel(writer,     sheet_name='Object Detection')
        if df_gt_check is not None:
            df_gt_check.to_excel(writer, sheet_name='Test GT Check')

        _highlight_max(writer.sheets['SGG Metrics'],      df_sgg, 'column')
        _highlight_max(writer.sheets['Predicate Recall'], df_pred, 'row', variants)
        if df_vs_base is not None:
            _highlight_max(writer.sheets['Common vs Baseline'], df_vs_base, 'column',
                           ['Common preds > baseline', 'Share'])
        _highlight_max(writer.sheets['Predicate PCR'],    df_pcr,  'row', variants)
        if wmr_runs:
            _highlight_max(writer.sheets['Predicate wmR'], df_wmr, 'row', variants)
        _highlight_max(writer.sheets['Object Detection'], df_det, 'column')

    n_kind = {k: sum(r['kind'] == k for r in rows) for k in ('base', 'merged', 'dataset')}
    print(f'  ✓ Excel saved → {excel_path}  (averaged over {n_samples} sample(s))')
    print(f'    SGG Metrics       : {len(df_sgg)} datasets × {len(df_sgg.columns)} metrics  [mean]')
    print(f'    SGG Metrics (Std) : {len(df_sgg_std)} datasets × {len(df_sgg_std.columns)} metrics  [std]')
    print(f'    Predicate Recall  : {len(df_pred)} common rows × {len(variants)} datasets  '
          f'({n_kind["base"]} baseline, {n_kind["merged"]} merged, {n_kind["dataset"]} dataset-only)')
    if df_vs_base is not None:
        print(f'    Common vs Baseline: ' + ', '.join(
            f'{lbl} {r["Common preds > baseline"]}/{r["Compared"]}'
            for lbl, r in df_vs_base.iterrows()))
    print(f'    Predicate PCR     : {len(df_pcr)} common rows × {len(variants)} datasets')
    if wmr_runs:
        print(f'    Predicate wmR     : {len(df_wmr)} common rows × {len(variants)} datasets')
    print(f'    Object Detection  : {len(df_det)} datasets × {len(df_det.columns)} metrics  [mean]')
    if df_gt_check is not None:
        bad = df_gt_check[df_gt_check['Status'] != 'OK']
        print(f'    Test GT Check     : {len(df_gt_check) - len(bad)}/{len(df_gt_check)} OK')
        for lbl, r in bad.iterrows():
            print(f'      ⚠ [{lbl}] {r["Status"]}')


# Mean over seeds

def aggregate_across_seeds(
    output_dir: Path, results_name: str, mean_excel: Path,
    label_order: list[str], seeds: list[int], pred_ctx: PredicateContext,
) -> None:
    """Average the per-seed results in <output_dir>/seed_<N>/ into one Excel.

    Pools every seed's successful per-variant entries and hands them to
    aggregate_to_excel, which groups by variant — so each variant's row is
    the across-seed mean and the Std sheet is the across-seed spread. Seeds
    with no results are skipped.
    """
    combined: list[dict] = []
    used: list[int] = []
    for s in seeds:
        seed_results = output_dir / f'seed_{s}' / results_name
        entries = [r for r in load_existing_results(seed_results) if r.get('returncode') == 0]
        if not entries:
            print(f'  ⚠ seed {s}: no successful results at {seed_results} — skipping')
            continue
        combined.extend(entries)
        used.append(s)
    if not combined:
        print('  No seed results found — nothing to aggregate.')
        return
    print(f'  Averaging across seeds {used} → {mean_excel.name}')
    aggregate_to_excel(combined, mean_excel, label_order, len(used), pred_ctx)


# Main

def main():
    args = parse_args()
    os.environ.setdefault('TMPDIR', '/tmp')
    tempfile.tempdir = '/tmp'

    INTERSECTION_ORDER.extend(parse_predicate_intersection(args.predicate_intersection_file))
    INTERSECTION_SET.update(INTERSECTION_ORDER)

    global RUN_TAG_SUFFIX
    run_tag = args.run_tag if args.run_tag else args.effect_type
    RUN_TAG_SUFFIX = f'_{run_tag}' if run_tag else ''

    output_dir   = Path(args.output_dir)
    results_name = args.results_file + "_" + args.task + "_" + args.ckpt_kind + RUN_TAG_SUFFIX + ".json"
    excel_stem   = args.excel_file_name + "_" + args.task + "_" + args.ckpt_kind + RUN_TAG_SUFFIX
    if RUN_TAG_SUFFIX:
        print(f"Run tag: {run_tag!r} → logs/markers/results/Excel names end with '{RUN_TAG_SUFFIX}'")

    # Check the shared inputs
    if not validate_infrastructure(args):
        raise RuntimeError("Pre-run infrastructure validation failed — see warnings above.")

    # Resolve and inspect the listed datasets
    print('\n' + '=' * 65)
    print('  Resolving and inspecting the requested datasets')
    print('=' * 65)
    variant_dirs = resolve_dataset_dirs(
        read_dataset_names(args), args.base_folder,
        [args.baseline_folder], (args.h5_name, args.dict_name),
    )
    if Path(args.baseline_folder).name not in {d.name for d in variant_dirs}:
        print(f'  (baseline {Path(args.baseline_folder).name!r} not listed — used only '
              f'for the predicate row layout, not tested)')

    print(f'Selected {len(variant_dirs)} dataset(s):')
    inspections = [inspect_variant(d, args.h5_name, args.dict_name) for d in variant_dirs]
    if not all(r['all_ok'] for r in inspections):
        raise RuntimeError("Some variants have missing required files — see above.")

    label_order = [vd.name for vd in variant_dirs]
    pred_ctx = build_predicate_context(
        variant_dirs, Path(args.baseline_folder),
        args.predicate_map_name, args.dict_name,
    )
    # Test ground truth, for mR@100 (GT classes) and the Test GT Check sheet
    for vd in variant_dirs:
        info = load_test_gt(vd, args.h5_name, args.dict_name)
        if info is None:
            print(f'  ⚠ [{vd.name}] test GT unavailable — no mR@100 (GT classes)')
        else:
            pred_ctx.test_gt[vd.name] = info
    print(f'  Test GT read for {len(pred_ctx.test_gt)}/{len(variant_dirs)} variant(s) '
          f'from {args.h5_name}')

    # --aggregate_seeds: average the per-seed results
    if args.aggregate_seeds:
        if not args.seeds:
            raise SystemExit("--aggregate_seeds requires --seeds (e.g. --seeds 0 1 2 3 4).")
        print('\n' + '=' * 65)
        print('  Averaging metrics across seeds')
        print('=' * 65)
        aggregate_across_seeds(
            output_dir, results_name, output_dir / (excel_stem + "_mean.xlsx"),
            label_order, args.seeds, pred_ctx,
        )
        return

    # Test one seed
    if args.seed is None:
        raise SystemExit("--seed is required (or pass --aggregate_seeds --seeds ...).")
    seed = args.seed
    seed_dir = output_dir / f'seed_{seed}'
    seed_dir.mkdir(parents=True, exist_ok=True)
    results_path = seed_dir / results_name
    excel_path   = seed_dir / (excel_stem + ".xlsx")

    # Find each variant's checkpoint for this seed; skip variants without one
    print('\n' + '=' * 65)
    print(f'  Checkpoint discovery for seed {seed}')
    print('=' * 65)
    ckpt_map: dict[str, Path] = {}
    for vd in variant_dirs:
        var_seed = variant_seed_dir(output_dir, vd.name, seed)
        ckpt = find_checkpoint(var_seed, args.ckpt_kind) if var_seed.exists() else None
        if ckpt:
            ckpt_map[vd.name] = ckpt
            print(f'  ✓ [{vd.name}] → {ckpt.name}')
        else:
            print(f'  ✗ [{vd.name}] → no seed_{seed} checkpoint in {var_seed} — skipping')
    testable = [vd for vd in variant_dirs if vd.name in ckpt_map]
    if not testable:
        print(f'\nNo variants have a seed_{seed} checkpoint — nothing to test.')
        return

    # --aggregate_only: rebuild this seed's Excel from the existing logs
    if args.aggregate_only:
        print('\n' + '=' * 65)
        print('  --aggregate_only: re-parsing existing logs')
        print('=' * 65)
        existing = load_existing_results(results_path)
        if not existing:
            print(f'  No results in {results_path} — nothing to aggregate.')
            return
        aggregate_to_excel(existing, excel_path, label_order, 1, pred_ctx)
        return

    n_workers = args.parallel_runs if args.parallel_runs > 0 else 1

    # Variants already tested for this seed
    existing_results = load_existing_results(results_path)
    completed_set = (
        set()
        if args.force
        else build_completed_set(existing_results, testable, output_dir, seed, args)
    )
    print(f'\nResume state: {len(completed_set)} variant(s) already complete'
          f' — {"will be ignored (--force)" if args.force else "will be skipped"}.')

    # The saved JSON keeps only the latest entry per label, so a --force rerun
    # is not counted twice.
    results_lock = threading.Lock()
    testing_results: list[dict] = list(existing_results)

    def _save_results():
        seen: dict[str, dict] = {}
        for r in testing_results:
            label = r.get('label')
            if label is not None:
                seen[label] = r
        atomic_save_results(list(seen.values()), results_path)

    def _append_result(r: dict) -> None:
        with results_lock:
            testing_results.append(r)
            _save_results()

    print(
        f'\n# ======================================================\n'
        f'# REACT YOLOv8 — Multi-Variant Test Run (seed {seed})\n'
        f'# Started   : {datetime.now().isoformat()}\n'
        f'# Variants  : {len(testable)}\n'
        f'# Workers   : up to {n_workers}\n'
        f'# Force     : {args.force}\n'
        f'# ======================================================\n\n'
    )

    # Work list: one test per variant not yet tested
    to_run = []
    for vd in testable:
        if vd.name in completed_set:
            print(f"  {vd.name}: ALREADY DONE — skipping")
            continue
        var_seed = variant_seed_dir(output_dir, vd.name, seed)
        var_seed.mkdir(parents=True, exist_ok=True)
        to_run.append((vd, var_seed, ckpt_map[vd.name]))

    try:
        if not to_run:
            print("  (Nothing to do — all variants already complete.)")
        elif n_workers <= 1:
            for vd, var_seed, ckpt in to_run:
                try:
                    result = process_one_test(vd, var_seed, ckpt, args)
                except KeyboardInterrupt:
                    print("\nInterrupted by user — exiting.")
                    return
                _append_result(result)
        else:
            with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix='tester') as ex:
                futures = {
                    ex.submit(process_one_test, vd, var_seed, ckpt, args): vd.name
                    for vd, var_seed, ckpt in to_run
                }
                try:
                    for fut in as_completed(futures):
                        label = futures[fut]
                        try:
                            result = fut.result()
                        except Exception as exc:
                            print(f"\n  [{label}] worker raised: {exc!r}")
                            result = {'label': label, 'status': f'worker error: {exc!r}',
                                      'returncode': -1, 'duration_s': 0}
                        _append_result(result)
                except KeyboardInterrupt:
                    print("\nInterrupted by user — terminating all active tests...")
                    _terminate_all_active_procs()
                    for fut in futures:
                        fut.cancel()
                    for fut in as_completed(futures):
                        label = futures[fut]
                        try:
                            result = fut.result()
                        except Exception as exc:
                            result = {'label': label, 'status': f'interrupted: {exc!r}',
                                      'returncode': -1, 'duration_s': 0}
                        _append_result(result)
                    return

        print(
            f'\n# ======================================================\n'
            f'# ALL VARIANTS PROCESSED (seed {seed})\n'
            f'# Finished : {datetime.now().isoformat()}\n'
            f'# ======================================================\n'
        )
    finally:
        with results_lock:
            _save_results()

    # Console summary
    print('\n' + '=' * 65)
    print('  Testing summary')
    print('=' * 65)
    final = load_existing_results(results_path)
    if not final:
        print('No results recorded.')
    else:
        status_by_label = {r['label']: r for r in final}
        name_w = max(len(lbl) for lbl in status_by_label) + 2
        header = f'{"variant":<{name_w}}{"status":<14}'
        print(header)
        print('-' * len(header))
        for label in label_order:
            r = status_by_label.get(label)
            if r is not None:
                ok = 'OK' if r.get('returncode') == 0 else 'FAILED'
                print(f'{label:<{name_w}}{ok:<14}')

    print(f'\nResults file: {results_path}')

    # Excel report for this seed
    if not args.no_aggregate:
        print('\n' + '=' * 65)
        print('  Aggregating metrics to Excel')
        print('=' * 65)
        aggregate_to_excel(final, excel_path, label_order, 1, pred_ctx)


if __name__ == "__main__":
    main()