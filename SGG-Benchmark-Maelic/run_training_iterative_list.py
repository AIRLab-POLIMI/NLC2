#!/usr/bin/env python3
"""Train one model per dataset variant, for an explicit list of variants.

Usage:
    python run_training_iterative_list.py --datasets VARIANT [VARIANT ...] \\
        --output_dir RUNS --repo_dir "$PWD" --config_path "$PWD/custom_configs" \\
        --config_name REACT++ --image_dir VG_100K \\
        --image_data_json image_data.json

Each variant is a folder holding VG-SGG.h5, VG-SGG-dicts.json and
VG-SGG-Val_Test.h5 (names set by --h5_name, --dict_name, --val_test_name).
An entry of --datasets or --datasets_file is a folder path, a folder name
under --base_folder, or the folder name of --vg150_1_2_folder /
--vg150_1_4_folder. Variants train in the given order. If an entry is missing
or lacks a file, the script lists the problems and exits before any run.

For each variant the script runs --script_path (default
tools/relation_train_net_hydra_double_val.py). The training recipe comes from
the Hydra config (--config_path, --config_name). The command passes --task
(default sgdet), --save-best (always) and these overrides:
    ++output_dir=<output_dir>/<variant>       (/seed_<N> appended with --seed)
    ++seed=<N>                                (only with --seed)
    ++datasets.catalog.CUSTOMVG150.{roidb_file,dict_file,image_file,img_dir}
    ++datasets.catalog.CUSTOMVG1502.{roidb_file,dict_file,image_file,img_dir}
    the --extra_overrides tokens
CUSTOMVG150 points at the variant's VG-SGG.h5 and CUSTOMVG1502 at its
VG-SGG-Val_Test.h5 (the second validation set). Both use the same dict file,
image_data.json and image folder.

Resume and skip, per run folder:
  * Finished.txt exists: skip the variant (retrain with --force).
  * Else last_checkpoint exists: resume from the checkpoint it names.
  * Else: start a fresh run.
A run that exits with code 0 writes Finished.txt.

Parallel runs:
  --parallel_runs N trains N variants at once on CUDA_VISIBLE_DEVICES. With 0
  (the default) the script reads the GPU memory with nvidia-smi and runs 2 at
  once if it is at least --vram_parallel_threshold_gib (45 GiB), otherwise 1.
  Each run logs to outputLog.txt in its run folder.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import h5py


# Command-line arguments

def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Datasets to train and their file names
    p.add_argument(
        "--base_folder", default=None,
        help="Folder in which bare dataset names given to --datasets are looked up "
             "(<base_folder>/<name>). Not scanned. Optional if every entry is a path."
    )
    p.add_argument(
        "--vg150_1_2_folder",
        help="Optional dataset folder outside --base_folder; trained only if its "
             "folder name (or path) is listed in --datasets."
    )
    p.add_argument(
        "--vg150_1_4_folder",
        help="Optional dataset folder outside --base_folder; trained only if its "
             "folder name (or path) is listed in --datasets."
    )
    p.add_argument(
        "--datasets", nargs="+", metavar="NAME", default=None,
        help="Datasets to train, in order: folder names under --base_folder, "
             "folder paths, or the folder name of --vg150_1_2_folder / "
             "--vg150_1_4_folder. Required unless --datasets_file is given."
    )
    p.add_argument(
        "--datasets_file", default=None,
        help="Text file with one dataset entry per line (same forms as --datasets; "
             "'#' starts a comment). Merged after --datasets."
    )
    p.add_argument("--h5_name",        default="VG-SGG.h5")
    p.add_argument("--dict_name",      default="VG-SGG-dicts.json")
    p.add_argument("--val_test_name",  default="VG-SGG-Val_Test.h5",
                   help="Per-variant file with the shared val/test images "
                        "(predicates in the variant's own index space). "
                        "Drives CUSTOMVG1502.roidb_file.")

    # Task and extra Hydra overrides
    p.add_argument(
        "--task", default="sgdet", choices=["predcls", "sgcls", "sgdet"],
        help="Training protocol passed to the Hydra script (default sgdet). "
             "Use a different --output_dir per task: "
             "the output layout does not include the task."
    )

    p.add_argument(
        "--extra_overrides", nargs="+", default=[], metavar="KEY=VALUE",
        help="Extra Hydra overrides appended to every launched command, e.g. "
             "++solver.base_lr=0.005 ++model.roi_relation_head.use_frequency_bias=false. "
             "Use the ++ prefix (upsert)."
    )

    # Output
    p.add_argument(
        "--output_dir", required=True,
        help="Base output directory; each variant trains into a same-named subdir."
    )
    p.add_argument(
        "--results_file", default="training_results.json",
        help="Filename (inside --output_dir) where per-variant results are "
             "incrementally accumulated."
    )
    p.add_argument(
        "--seed", type=int, default=None,
        help="If set, override the Hydra config seed (++seed=<N>) and nest "
             "each variant's output under <output_dir>/<variant>/seed_<N>. "
             "Lets the same variants be retrained across multiple seeds "
             "without clobbering each other; resume/skip markers live inside "
             "the per-seed dir so each seed resumes independently. Omit to "
             "use the config's seed and the flat <output_dir>/<variant> layout."
    )

    # Training script and Hydra config
    p.add_argument(
        "--repo_dir", required=True,
        help="Path to the SGG-Benchmark repo (subprocess cwd)."
    )
    p.add_argument(
        "--script_path", default="tools/relation_train_net_hydra_double_val.py",
        help="Training script path, relative to --repo_dir."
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
        help="Directory of VG_100K images (datasets.catalog.CUSTOMVG150*.img_dir)."
    )
    p.add_argument(
        "--image_data_json", required=True,
        help="Path to image_data.json (datasets.catalog.CUSTOMVG150*.image_file)."
    )

    # Execution
    p.add_argument("--cuda_device", default="0")
    p.add_argument(
        "--parallel_runs", type=int, default=0,
        help="Number of variants to train concurrently on the same GPU(s). "
             "0 (default) = auto: detect total VRAM on the selected device "
             "via nvidia-smi and pick 2 if VRAM ≥ ~45 GiB (covers all "
             "48 GB-class cards and 80 GB A100/H100), else 1. Pass an "
             "explicit integer to override (e.g. 2 to force two-in-parallel, "
             "1 to force the original sequential behavior)."
    )
    p.add_argument(
        "--vram_parallel_threshold_gib", type=float, default=45.0,
        help="VRAM threshold (GiB) at or above which --parallel_runs=0 "
             "auto-selects 2 workers. Default 45 GiB catches every "
             "48 GB-class card (which reports ~48.0 GiB)."
    )
    p.add_argument(
        "--force", action="store_true",
        help="Ignore Finished.txt and retrain. If a last_checkpoint file is "
             "present the run still resumes from it (delete the variant's "
             "output dir for a truly fresh start)."
    )
    p.add_argument(
        "--dry_run", action="store_true",
        help="Validate paths and print the per-variant command, then exit."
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

def inspect_variant(variant_dir, h5_name, dict_name, val_test_name):
    """Open the three required files and return basic stats."""
    label = variant_dir.name
    info = {'label': label, 'all_ok': False}

    h5_path       = variant_dir / h5_name
    dict_path     = variant_dir / dict_name
    val_test_path = variant_dir / val_test_name

    try:
        with h5py.File(h5_path, 'r') as f:
            n_images = f['labels'].shape[0] if 'labels' in f else '?'
        with h5py.File(val_test_path, 'r') as f:
            n_val_test = f['labels'].shape[0] if 'labels' in f else '?'
        with open(dict_path) as f:
            dicts = json.load(f)
        n_predicates = len(dicts.get('idx_to_predicate', {}))
        n_objects    = len(dicts.get('idx_to_label', {}))
        info.update({
            'all_ok':       True,
            'n_images':     n_images,
            'n_val_test':   n_val_test,
            'n_predicates': n_predicates,
            'n_objects':    n_objects,
        })
        print(f'  ✓ [{label}] ATTR: {n_images} images  |  '
              f'VAL_TEST: {n_val_test} images  |  '
              f'predicates: {n_predicates}  |  objects: {n_objects}')
    except Exception as exc:
        print(f'  ✗ [{label}] read failed: {exc}')

    return info


# Config path and input checks

def resolve_config_yaml(args) -> Path:
    """Return the path of the Hydra config YAML.

    Mirrors the Hydra script: an absolute --config_path is used as is, a
    relative one is resolved against <repo_dir>/tools.
    """
    if os.path.isabs(args.config_path):
        config_dir = Path(args.config_path)
    else:
        config_dir = Path(args.repo_dir) / 'tools' / args.config_path
    return (config_dir.resolve() / f"{args.config_name}.yaml")


def validate_infrastructure(args) -> bool:
    """Check that the training script, config and shared inputs exist, and
    create --output_dir. Returns True if every path exists."""
    repo_dir   = Path(args.repo_dir)
    script     = repo_dir / args.script_path
    config_yml = resolve_config_yaml(args)

    infra = {
        'Training script':   script,
        'Hydra config YAML': config_yml,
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


# GPU memory and number of parallel runs

def detect_vram_gib(cuda_device: str) -> float | None:
    """Return the total memory (GiB) of the first GPU in cuda_device, or None on failure.

    Uses nvidia-smi, so no Python GPU library is needed.
    """
    first = (cuda_device or "0").split(",")[0].strip() or "0"
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--id={first}",
             "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip().splitlines()
    except FileNotFoundError:
        print("  ⚠ nvidia-smi not found on PATH — cannot auto-detect VRAM.")
        return None
    except subprocess.SubprocessError as exc:
        print(f"  ⚠ nvidia-smi query failed: {exc}")
        return None

    if not out:
        return None
    try:
        mib = float(out[0].strip())
    except ValueError:
        return None
    return mib / 1024.0  # MiB → GiB


def resolve_parallel_runs(args) -> int:
    """Return the number of variants to train at once.

    --parallel_runs N (N >= 1) gives N. --parallel_runs 0 gives 2 if the GPU
    memory is at least --vram_parallel_threshold_gib, otherwise 1 (also when
    the memory cannot be read).
    """
    n = args.parallel_runs
    if n is not None and n >= 1:
        print(f"\nParallelism: {n} concurrent variant(s) "
              f"[explicit --parallel_runs={n}]")
        return n

    vram = detect_vram_gib(args.cuda_device)
    threshold = args.vram_parallel_threshold_gib
    if vram is None:
        print("\nParallelism: 1 [auto — VRAM unknown, defaulting to sequential]")
        return 1
    if vram >= threshold:
        print(f"\nParallelism: 2 concurrent variant(s) "
              f"[auto — detected {vram:.1f} GiB VRAM on cuda:{args.cuda_device.split(',')[0]}, "
              f"≥ {threshold:.1f} GiB threshold]")
        return 2
    print(f"\nParallelism: 1 [auto — detected {vram:.1f} GiB VRAM on "
          f"cuda:{args.cuda_device.split(',')[0]}, < {threshold:.1f} GiB threshold]")
    return 1


# Training command

def build_training_cmd(
    variant_dir: Path,
    run_output_dir: Path,
    resume_path: str | None,
    args,
) -> list[str]:
    """Build the training command for one variant.

    The recipe comes from the Hydra config. The command adds the task,
    --save-best, --resume, the seed and the per-variant dataset overrides.
    """
    h5_abs       = (variant_dir / args.h5_name).resolve()
    dict_abs     = (variant_dir / args.dict_name).resolve()
    val_test_abs = (variant_dir / args.val_test_name).resolve()

    img_dir_abs        = Path(args.image_dir).resolve()
    image_data_abs     = Path(args.image_data_json).resolve()
    run_output_dir_abs = run_output_dir.resolve()

    cmd = [
        'python', args.script_path,
        '--config-path', args.config_path,
        '--config-name', args.config_name,
        '--task',        args.task,
        '--save-best',
    ]
    if resume_path:
        cmd += ['--resume', resume_path]
    if getattr(args, 'seed', None) is not None:
        cmd += [f'++seed={args.seed}']

    # "++" overrides add or replace a key. The data loader strips the
    # _train/_val/_test suffix from a dataset name and reads its paths from
    # datasets.catalog.<base name>.
    cmd += [
        f'++output_dir={run_output_dir_abs}',
        # CUSTOMVG150: the variant's own train/val/test file
        f'++datasets.catalog.CUSTOMVG150.roidb_file={h5_abs}',
        f'++datasets.catalog.CUSTOMVG150.dict_file={dict_abs}',
        f'++datasets.catalog.CUSTOMVG150.image_file={image_data_abs}',
        f'++datasets.catalog.CUSTOMVG150.img_dir={img_dir_abs}',
        # CUSTOMVG1502: the variant's VG-SGG-Val_Test.h5 (second validation set)
        f'++datasets.catalog.CUSTOMVG1502.roidb_file={val_test_abs}',
        f'++datasets.catalog.CUSTOMVG1502.dict_file={dict_abs}',
        f'++datasets.catalog.CUSTOMVG1502.image_file={image_data_abs}',
        f'++datasets.catalog.CUSTOMVG1502.img_dir={img_dir_abs}',
    ]
    cmd += list(getattr(args, 'extra_overrides', None) or [])
    return cmd


# Resume and skip markers

FINISHED_MARKER  = 'Finished.txt'
LAST_CKPT_MARKER = 'last_checkpoint'   # written by DetectronCheckpointer


def variant_run_dir(output_dir: Path, label: str, args) -> Path:
    """Return <output_dir>/<variant>, or <output_dir>/<variant>/seed_<N> with --seed.

    Each seed then keeps its own Finished.txt and last_checkpoint.
    """
    run_dir = output_dir / label
    if getattr(args, 'seed', None) is not None:
        run_dir = run_dir / f'seed_{args.seed}'
    return run_dir


def find_resume_checkpoint(run_output_dir: Path) -> str | None:
    """Return the checkpoint named in run_output_dir/last_checkpoint, or None
    if that file is missing or empty or names a file that does not exist."""
    marker = run_output_dir / LAST_CKPT_MARKER
    if not marker.exists():
        return None
    try:
        content = marker.read_text().strip()
    except Exception:
        return None
    if not content:
        return None
    if not Path(content).exists():
        print(f"  ⚠ {marker.name} points to a non-existent file: {content}")
        return None
    return content


def write_finished_marker(run_output_dir: Path, started_at: datetime,
                          duration: float, resumed_from: str | None) -> None:
    """Write Finished.txt to mark the variant as fully trained."""
    finished = run_output_dir / FINISHED_MARKER
    body = (
        f"finished_at: {datetime.now().isoformat(timespec='seconds')}\n"
        f"started_at:  {started_at.isoformat(timespec='seconds')}\n"
        f"duration_s:  {duration:.1f}\n"
        f"resumed_from: {resumed_from or '(fresh run)'}\n"
    )
    finished.write_text(body)


# Log streaming

# ANSI escape sequences (colors, cursor moves, erase)
_ANSI_RE = re.compile(rb'\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')


def strip_ansi(raw: bytes) -> str:
    """Strip ANSI escape codes and decode bytes to a UTF-8 string."""
    return _ANSI_RE.sub(b'', raw).decode('utf-8', errors='replace')


def stream_to_log(stdout_pipe, log_fh):
    """Copy the subprocess output to log_fh as plain UTF-8 lines.

    A \\r (tqdm redraw) drops the partial line read so far; a \\n writes the
    line without ANSI codes.
    """
    buf = b''
    for chunk in iter(lambda: stdout_pipe.read(4096), b''):
        buf += chunk
        while True:
            nl = buf.find(b'\n')
            cr = buf.find(b'\r')
            if nl == -1 and cr == -1:
                break
            if cr != -1 and (nl == -1 or cr < nl):
                buf = buf[cr + 1:]
            else:
                line, buf = buf[:nl], buf[nl + 1:]
                log_fh.write(strip_ansi(line) + '\n')
                log_fh.flush()
    if buf.strip():
        log_fh.write(strip_ansi(buf) + '\n')
        log_fh.flush()


# Registry of running training processes, so that Ctrl-C also stops the
# processes started by worker threads.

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
    """Send SIGTERM to every registered process. Each worker returns once its
    process's output pipe closes."""
    with _active_procs_lock:
        procs = list(_active_procs)
    for p in procs:
        try:
            p.terminate()
        except Exception:
            pass


# Training subprocess

def build_env(args, tmp_dir: Path) -> dict:
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(args.cuda_device)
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


def run_training(
    variant_dir: Path, run_output_dir: Path, log_file: Path,
    cmd: list[str], resume_path: str | None, args,
) -> tuple[int, float, datetime]:
    """Run one training subprocess. Returns (returncode, duration_s, started_at)."""
    label = variant_dir.name

    tmp_dir = run_output_dir / 'tmp'
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = build_env(args, tmp_dir)

    print(f"\n{'='*65}")
    print(f"[{datetime.now():%H:%M:%S}] START  {label}")
    print(f"  output -> {run_output_dir}")
    print(f"  log    -> {log_file}")
    print(f"  ATTR   -> {variant_dir / args.h5_name}")
    print(f"  VALSET -> {variant_dir / args.val_test_name}")
    print(f"  resume -> {resume_path or '(fresh)'}")
    print(f"{'='*65}")

    t0 = datetime.now()
    with open(log_file, 'w', encoding='utf-8') as log_fh:
        header = (
            f'# ======================================================\n'
            f'# Variant  : {label}\n'
            f'# Started  : {t0.isoformat()}\n'
            f'# ATTR h5  : {variant_dir / args.h5_name}\n'
            f'# Dict     : {variant_dir / args.dict_name}\n'
            f'# Val/Test : {variant_dir / args.val_test_name}\n'
            f'# OutputDir: {run_output_dir}\n'
            f'# Resume   : {resume_path or "(fresh)"}\n'
            f'# CMD      : {" ".join(cmd)}\n'
            f'# ======================================================\n\n'
        )
        log_fh.write(header)
        log_fh.flush()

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
                proc.wait()
            except KeyboardInterrupt:
                # Only reachable in the sequential code path (main thread).
                print(f'\n  Interrupted -- terminating {label}...')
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
            f'# Finished  : {datetime.now().isoformat()}\n'
            f'# Duration  : {duration:.1f}s\n'
            f'# ReturnCode: {proc.returncode}\n'
            f'# ======================================================\n'
        )
        log_fh.write(footer)

    return proc.returncode, duration, t0


# Per-variant worker (sequential and parallel modes)

def process_one_variant(
    variant_dir: Path, run_output_dir: Path, resume_path: str | None, args,
) -> dict:
    """Train one variant and return its result dict.

    Changes no shared state, so worker threads can call it in parallel.
    """
    label = variant_dir.name
    log_file        = run_output_dir / 'outputLog.txt'
    finished_marker = run_output_dir / FINISHED_MARKER

    cmd = build_training_cmd(variant_dir, run_output_dir, resume_path, args)
    returncode, duration, started_at = run_training(
        variant_dir, run_output_dir, log_file, cmd, resume_path, args,
    )

    status = '✓ OK' if returncode == 0 else f'✗ FAILED (rc={returncode})'
    print(f"[{datetime.now():%H:%M:%S}] {status} -- {label} -- {duration:.1f}s")

    if returncode == 0:
        write_finished_marker(run_output_dir, started_at, duration, resume_path)
        print(f"  [{label}] wrote {finished_marker.name}")
    else:
        print(f'\n  [{label}] Last 50 lines of {log_file.name}:')
        try:
            lines = log_file.read_text(encoding='utf-8').splitlines()
            for line in lines[-50:]:
                print(f'  [{label}] {line}')
        except Exception as exc:
            print(f'  [{label}] (could not read log: {exc})')

    return {
        'label':        label,
        'returncode':   returncode,
        'duration_s':   round(duration, 1),
        'output_dir':   str(run_output_dir),
        'log_file':     str(log_file),
        'attr_h5':      str(variant_dir / args.h5_name),
        'val_test_h5':  str(variant_dir / args.val_test_name),
        'dict_file':    str(variant_dir / args.dict_name),
        'resumed_from': resume_path or '',
        'started_at':   started_at.isoformat(timespec='seconds'),
        'finished_marker_written': returncode == 0,
    }


# Main

def main():
    # Bash starts background jobs of a non-interactive script (`python ... &` in the
    # Slurm batch file) with SIGINT *ignored*, and Python then never raises
    # KeyboardInterrupt. Restore the default handler so the batch script's
    # preemption trap (kill -INT <runner>) really stops the training children.
    signal.signal(signal.SIGINT, signal.default_int_handler)

    args = parse_args()

    os.environ.setdefault('TMPDIR', '/tmp')
    tempfile.tempdir = '/tmp'

    output_dir = Path(args.output_dir)

    # Check the shared inputs
    if not validate_infrastructure(args):
        raise RuntimeError("Pre-run infrastructure validation failed — see warnings above.")

    # Resolve and inspect the listed datasets
    print('\n' + '=' * 65)
    print('  Resolving and inspecting the requested datasets')
    print('=' * 65)
    variant_dirs = resolve_dataset_dirs(
        read_dataset_names(args), args.base_folder,
        [args.vg150_1_2_folder, args.vg150_1_4_folder],
        (args.h5_name, args.dict_name, args.val_test_name),
    )

    print(f'Training {len(variant_dirs)} dataset(s) (task={args.task}, '
          f'seed={args.seed if args.seed is not None else "config"}):')
    inspections = [
        inspect_variant(d, args.h5_name, args.dict_name, args.val_test_name)
        for d in variant_dirs
    ]
    if not all(r['all_ok'] for r in inspections):
        raise RuntimeError(
            "Some discovered variants have unreadable required files — see warnings above."
        )

    # Number of parallel runs
    n_workers = resolve_parallel_runs(args)

    # Dry run: print the commands and exit
    if args.dry_run:
        print('\n── DRY RUN — commands that would be executed ────────────────')
        for variant_dir in variant_dirs:
            label = variant_dir.name
            run_output_dir = variant_run_dir(output_dir, label, args)
            finished_marker = run_output_dir / FINISHED_MARKER
            resume = find_resume_checkpoint(run_output_dir) if run_output_dir.exists() else None
            cmd = build_training_cmd(variant_dir, run_output_dir, resume, args)

            if finished_marker.exists() and not args.force:
                marker = '  [WOULD SKIP — Finished.txt present]'
            elif resume:
                marker = f'  [WOULD RESUME — from {resume}]'
            else:
                marker = '  [WOULD START FRESH]'

            print(f"\n{'='*65}")
            print(f"  {label}{marker}")
            print(f"{'='*65}")
            print('  ' + ' \\\n    '.join(cmd))
        print(f'\n(dry run — would launch with up to {n_workers} concurrent worker(s))')
        return

    # Skip finished variants; collect the others with their resume checkpoints
    training_results: list[dict] = []
    results_path  = output_dir / args.results_file
    results_lock  = threading.Lock()

    def _append_result(r: dict) -> None:
        with results_lock:
            training_results.append(r)
            with open(results_path, 'w') as f:
                json.dump(training_results, f, indent=2)

    to_run: list[tuple[Path, Path, str | None]] = []
    for variant_dir in variant_dirs:
        label = variant_dir.name
        run_output_dir  = variant_run_dir(output_dir, label, args)
        finished_marker = run_output_dir / FINISHED_MARKER

        if finished_marker.exists() and not args.force:
            print(f"\n{label}: Finished.txt present → skipping (use --force to retrain)")
            _append_result({
                'label':      label,
                'status':     'skipped (finished)',
                'output_dir': str(run_output_dir),
            })
            continue

        run_output_dir.mkdir(parents=True, exist_ok=True)
        resume_path = find_resume_checkpoint(run_output_dir)
        if resume_path:
            print(f"\n{label}: last_checkpoint → resuming from {resume_path}")
        else:
            print(f"\n{label}: no last_checkpoint → fresh start")
        to_run.append((variant_dir, run_output_dir, resume_path))

    # Run sequentially or in parallel
    effective_workers = min(n_workers, max(len(to_run), 1))
    if effective_workers <= 1:
        # Sequential
        for variant_dir, run_output_dir, resume_path in to_run:
            try:
                result = process_one_variant(variant_dir, run_output_dir, resume_path, args)
            except KeyboardInterrupt:
                print("\nInterrupted by user — exiting outer loop.")
                break
            _append_result(result)
    else:
        # Parallel: on Ctrl-C the registry stops every running process
        print(f"\n{'='*65}")
        print(f"  Launching {len(to_run)} variant(s), up to {effective_workers} "
              f"concurrent on CUDA_VISIBLE_DEVICES={args.cuda_device}")
        print(f"  Per-variant logs: <output_dir>/<variant>/outputLog.txt")
        print(f"{'='*65}")

        with ThreadPoolExecutor(
            max_workers=effective_workers, thread_name_prefix="trainer"
        ) as ex:
            futures = {
                ex.submit(process_one_variant, v, o, r, args): v.name
                for v, o, r in to_run
            }
            try:
                for fut in as_completed(futures):
                    label = futures[fut]
                    try:
                        result = fut.result()
                    except Exception as exc:
                        print(f"\n  [{label}] worker raised: {exc!r}")
                        result = {
                            'label':  label,
                            'status': f'worker error: {exc!r}',
                        }
                    _append_result(result)
            except KeyboardInterrupt:
                print("\nInterrupted by user — terminating all active trainings...")
                _terminate_all_active_procs()
                # Cancel queued runs; running ones return once their processes exit.
                for fut in futures:
                    fut.cancel()
                # Collect the remaining results so the executor can shut down.
                for fut in as_completed(futures):
                    label = futures[fut]
                    try:
                        result = fut.result()
                    except Exception as exc:
                        result = {
                            'label':  label,
                            'status': f'interrupted: {exc!r}',
                        }
                    _append_result(result)

    # Summary
    print('\n' + '=' * 65)
    print('  Training summary')
    print('=' * 65)
    if not training_results:
        print('No variants processed.')
    else:
        name_w = max(len(r['label']) for r in training_results) + 2
        header = f'{"variant":<{name_w}}{"status":<22}{"duration":>12}'
        print(header)
        print('-' * len(header))
        for r in training_results:
            if 'returncode' not in r:
                status = r.get('status', '?')
                dur_s  = '—'
            else:
                status = '✓ OK' if r['returncode'] == 0 else f'✗ FAILED (rc={r["returncode"]})'
                dur_s  = f'{r["duration_s"]:.1f}s'
            print(f'{r["label"]:<{name_w}}{status:<22}{dur_s:>12}')

    print(f'\nResults file: {results_path}')


if __name__ == "__main__":
    main()