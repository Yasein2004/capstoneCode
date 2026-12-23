"""
probe.py - a fixed set of replay samples for measuring dormancy on identical inputs in every run.

A probe is N samples taken from one run's replay files (buffer/*.npz, written by
DrM/replay_buffer.py): the wrist-camera images as one uint8 (C, 84, 84) array (cameras on the
channel axis), the 18-number arm state and the 5-number action, with the replay convention

    observation = observation[idx - 1], observation_sensor = observation_sensor[idx - 1],
    action = action[idx],    idx in 1..len-1

(len = time steps stored in the file, entry 0 is the reset). The trainer (train_fruitgym.py
--probe) copies the file into the run directory as probe.npz, records its sha256 in the run's
config and measures the networks' dormant ratios on that copy; a resumed run measures only a
file with the recorded sha256.

Build the probe once, before the experiment runs, preferably from a stopped run. All runs of an
experiment must measure the same file, so never replace (--force) a probe that runs have used:
a new probe gets a new name. The probe must show the kind of scenes the runs train in: for random
scenes student_rl/probe_scenes.py records new episodes first and then takes the samples with this module.

Reading a running trainer's buffer does not crash the trainer. Its replay keeps the files it
loaded in name order and, when full, deletes the oldest of them (DrM/replay_buffer.py). Windows
refuses to delete a file that another process has open; the replay worker catches that error
(it prints a traceback), holds one episode fewer until its next fetch (1000 samples, about 4
batches) and leaves the file on disk for good. After a resume the oldest files on disk can be
stale: files the resumed worker never loaded (it loads the newest files that fit in
replay_buffer_size) and never deletes, so the file it deletes next is the oldest one after them.
The probe therefore reads neither the newest file (it may still be being written) nor the oldest
ones: the stale files, i.e. those older than the replay window (the newest files whose lengths,
from their names, add up to at most the replay_buffer_size of the run's latest config_resume_*.json,
else of config.json; while the newest file is not fetched yet, the file the worker deletes when it
fetches it lies before this window too), plus the oldest max(3, ceil(5%)) of the window. Without a
readable size the oldest max(3, ceil(5%)) of all the files are skipped.

Run from fruit-gym/ (no torch and no GPU; importing student_rl loads gymnasium and fruit_gym;
the run directory is read, never written):

    python -m student_rl.probe --run student_rl/runs/<run_dir>    # -> student_rl/probes/probe_x02_bush_2cam.npz
    python -m student_rl.probe --run <run_dir> --n 512 --episodes 16 --seed 0 --out <file.npz> [--force]

or as a script from any folder (it then imports only numpy), e.g. from the repository root in PowerShell
or bash:

    python fruit-gym/student_rl/probe.py --run fruit-gym/student_rl/runs/<run_dir>

Probe files are git-ignored (fruit-gym/.gitignore: student_rl/probes/*.npz).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent  # fruit-gym/student_rl
PROBES_DIR = HERE / "probes"
DEFAULT_PROBE = PROBES_DIR / "probe_x02_bush_2cam.npz"  # shows the fixed scene; the trainer's default for fixed scenes
# The trainer's default for random scenes, by scene name (relative to student_rl); made by probe_scenes.py
RANDOM_PROBES = {"x02_bush_natural": "probes/probe_x02_bush_natural_2cam.npz"}
ARRAY_KEYS = ("observation", "observation_sensor", "action")
META_KEY = "meta_json"  # the metadata, as a JSON string (loads without pickle)
FORMAT = 1
IMAGE_SIZE = (84, 84)
SKIP_OLDEST_MIN = 3  # the oldest max(3, ceil(5% of the files)) are never used (_oldest_skipped)
CONVENTION = ("rows: files in the order of 'files' (name order), ascending idx within a file; each row is "
              "observation[idx-1], observation_sensor[idx-1] and action[idx] of that file, idx in 1..len-1, "
              "len = its 'file_lengths' entry (time steps stored, entry 0 = the reset; DrM/replay_buffer.py)")


# ============================================================
# Library
# ============================================================

def build_probe(run_dir, n: int = 512, episodes: int = 16, seed: int = 0) -> dict:
    """Take n replay samples from `episodes` of the run's episode files; read-only on the run.

    The files are buffer/*.npz in name order (<timestamp>_<index>_<length>.npz), the order in
    which DrM's replay deletes them; modification times are not used (copying a run changes
    them). Never used: the newest file, which may still be being written, the stale files before
    the replay window and the oldest max(3, ceil(5%)) of the window, one of which a running trainer
    deletes next (see the module docstring; without a known replay size the oldest max(3, ceil(5%))
    of all the files); so at least that many + 2 files are needed. `episodes` of the remaining files
    are taken spread evenly from the oldest to the newest (all of them if fewer remain), and
    n / episodes positions per file (the remainder one each to the first files) are drawn
    without replacement, uniformly from 1..len-1, with numpy.random.default_rng(seed); no global
    random state is used. The same files and seed give the same probe.

    Returns {"observation": (n, C, 84, 84) uint8, "observation_sensor": (n, S) float32,
    "action": (n, A) float32, "meta": dict (source run, files, indices, created, n, seed, ...)}.
    meta["skipped"]["oldest"] lists every old file skipped, the stale ones included;
    meta["replay_window"] is {"replay_buffer_size", "config", "files" (in the window), "stale"
    (names)}, or None without a known replay size.
    ValueError: bad arguments, too few files, a file that is unreadable or holds fewer
    transitions than its sample count. FileNotFoundError: no run or buffer directory, or a file
    deleted while the probe is built.
    """
    run_dir = Path(run_dir)
    n, episodes, seed = int(n), int(episodes), int(seed)
    if n < 1 or episodes < 1:
        raise ValueError(f"n ({n}) and episodes ({episodes}) must be positive")
    if n < episodes:
        raise ValueError(f"n ({n}) must be at least episodes ({episodes}): every file gives at least one sample")
    if seed < 0:
        raise ValueError(f"seed ({seed}) must be >= 0")
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    buffer_dir = run_dir / "buffer"
    if not buffer_dir.is_dir():
        raise FileNotFoundError(f"{run_dir} has no buffer/ directory (the run's replay episode files)")
    files = _episode_files(buffer_dir)
    window = _replay_window(run_dir, files)
    if window is None:
        n_oldest = _oldest_skipped(len(files))
    else:  # the stale files, then the window's oldest
        n_oldest = len(window["stale"]) + _oldest_skipped(window["files"])
    if len(files) < n_oldest + 2:
        raise ValueError(f"{buffer_dir} has {len(files)} episode file(s) (*.npz); the newest and the oldest "
                         f"{n_oldest} are never used, so at least {n_oldest + 2} are needed")
    oldest, candidates, newest = files[:n_oldest], files[n_oldest:-1], files[-1]
    k = min(episodes, len(candidates))
    chosen = [candidates[i] for i in np.round(np.linspace(0, len(candidates) - 1, k)).astype(int)]
    counts = [n // k + int(i < n % k) for i in range(k)]

    rng = np.random.default_rng(seed)
    parts = {key: [] for key in ARRAY_KEYS}
    lengths, indices = [], []
    reference = None  # (file name, per-sample shapes) of the first file
    for fn, count in zip(chosen, counts):
        episode = _read_episode(fn)
        length = _check_arrays(f"replay file {fn}", *(episode[key] for key in ARRAY_KEYS))
        shapes = tuple(episode[key].shape[1:] for key in ARRAY_KEYS)
        if reference is None:
            reference = (fn.name, shapes)
        elif shapes != reference[1]:
            raise ValueError(f"replay file {fn}: per-sample shapes (observation, observation_sensor, action) "
                             f"{shapes} differ from {reference[0]}'s {reference[1]}")
        if count > length - 1:
            raise ValueError(f"replay file {fn} holds {length - 1} transitions, fewer than the {count} samples "
                             "to take from it; use a smaller n or more episodes")
        idx = np.sort(rng.choice(length - 1, size=count, replace=False)) + 1
        parts["observation"].append(episode["observation"][idx - 1])
        parts["observation_sensor"].append(episode["observation_sensor"][idx - 1])
        parts["action"].append(episode["action"][idx])
        lengths.append(int(length))
        indices.append([int(i) for i in idx])
        del episode  # one decoded episode (~85 MB of images) in memory at a time

    probe = {key: np.ascontiguousarray(np.concatenate(parts[key])) for key in ARRAY_KEYS}
    run_path = run_dir.resolve()
    probe["meta"] = {
        "format": FORMAT,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_run": run_path.name,
        "source_run_path": str(run_path),
        "source_config": _source_config(run_dir),
        "buffer_files": len(files),
        "skipped": {"oldest": [fn.name for fn in oldest], "newest": [newest.name]},
        "replay_window": window,
        "n": n,
        "episodes": k,
        "episodes_requested": episodes,
        "seed": seed,
        "files": [fn.name for fn in chosen],
        "file_lengths": lengths,
        "indices": indices,
        "convention": CONVENTION,
        "observation_shape": list(probe["observation"].shape[1:]),
        "sensor_dim": int(probe["observation_sensor"].shape[1]),
        "action_dim": int(probe["action"].shape[1]),
    }
    return probe


def save_probe(probe: dict, path, force: bool = False) -> str:
    """Write the probe as .npz (its three arrays, plus "meta_json": probe["meta"] as a JSON string) and
    return the file's sha256 (hex). numpy gives every zip entry the same fixed date, so an identical
    dict gives an identical file (two builds differ in meta["created"]). An existing file is
    replaced only with force=True; never replace a probe that runs have used (runs started later
    would measure other inputs): a new probe gets a new name."""
    path = Path(path)
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists; pass force=True (--force) to replace it, but never replace "
                              "a probe that runs have used (give a new probe a new name)")
    missing = [key for key in ARRAY_KEYS if key not in probe]
    if missing:
        raise ValueError(f"the probe has no {', '.join(missing)}")
    arrays = {key: np.ascontiguousarray(probe[key]) for key in ARRAY_KEYS}
    _check_arrays("probe", *(arrays[key] for key in ARRAY_KEYS))
    meta = json.dumps(probe.get("meta", {}))
    with io.BytesIO() as buf:
        np.savez_compressed(buf, **arrays, **{META_KEY: np.array(meta)})
        data = buf.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:  # a complete file or none
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def load_probe(path) -> tuple[dict, str]:
    """(probe, sha256 hex of the file's bytes). probe holds the numpy arrays "observation"
    (N, C, 84, 84) uint8, "observation_sensor" (N, S) float32 and "action" (N, A) float32, and
    "meta" (dict). The file is read once, so the checksum is of exactly the bytes loaded."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        raise FileNotFoundError(f"probe file not found: {path} (create it from fruit-gym/ with "
                                "python -m student_rl.probe --run <run_dir>)") from None
    sha256 = hashlib.sha256(data).hexdigest()
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            arrays = {key: z[key] for key in z.files if key in ARRAY_KEYS + (META_KEY,)}
    except Exception as exc:  # noqa: BLE001 - not an .npz, truncated, pickled data, ...
        raise ValueError(f"{path} is not a readable probe file ({type(exc).__name__}: {exc})") from exc
    missing = [key for key in ARRAY_KEYS + (META_KEY,) if key not in arrays]
    if missing:
        raise ValueError(f"{path} is not a probe file: it has no {', '.join(missing)}")
    try:
        meta = json.loads(str(arrays.pop(META_KEY).item()))
    except ValueError as exc:
        raise ValueError(f"{path}: {META_KEY} is not a JSON string ({exc})") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"{path}: {META_KEY} is not a JSON object")
    _check_arrays(f"probe file {path}", *(arrays[key] for key in ARRAY_KEYS))
    arrays["meta"] = meta
    return arrays, sha256


def _episode_files(buffer_dir: Path) -> list[Path]:
    """The replay episode files, oldest first: sorted paths, the order in which DrM's replay keeps
    the files it loaded and deletes them (replay_buffer.py ReplayBuffer._store_episode). The
    names start with a fixed-width time stamp; the episode index after it restarts on --resume."""
    return sorted(buffer_dir.glob("*.npz"))


def _oldest_skipped(n_files: int) -> int:
    """How many of the oldest files (of the replay window, or of all of them) are never used:
    max(3, ceil(5% of the files)), in integers."""
    return max(SKIP_OLDEST_MIN, -(-n_files // 20))


def _replay_window(run_dir: Path, files: list) -> dict | None:
    """The replay window of the run's latest process: the newest files whose lengths (from their names)
    add up to at most its replay_buffer_size, the files a resumed replay worker loads, newest first up to
    the first that does not fit (DrM/replay_buffer.py ReplayBuffer._try_fetch); the older files are stale
    (never loaded, so never deleted). {"replay_buffer_size", "config", "files": how many are in the
    window, "stale": names}; None without a usable size or with a file name it cannot read."""
    size, config = _replay_size(run_dir)
    if size is None:
        return None
    total = count = 0
    for fn in reversed(files):
        parts = fn.stem.split("_")  # <timestamp>_<index>_<length>, as DrM's replay reads it
        try:
            length = int(parts[2]) if len(parts) == 3 else -1
        except ValueError:
            length = -1
        if length < 0:
            return None
        if total + length > size:
            break
        total, count = total + length, count + 1
    if count == 0:  # not even the newest file fits: not this buffer's size
        return None
    return {"replay_buffer_size": size, "config": config, "files": count,
            "stale": [fn.name for fn in files[:len(files) - count]]}


def _replay_size(run_dir: Path):
    """(replay_buffer_size, file name) from the run's latest config_resume_*.json (their names sort by
    time), else config.json; (None, None) without a usable value or with more than one replay worker
    (the trainer allows one; several split the files between them)."""
    resumes = sorted(run_dir.glob("config_resume_*.json"))
    path = resumes[-1] if resumes else run_dir / "config.json"
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        size, workers = int(cfg["replay_buffer_size"]), int(cfg.get("replay_buffer_num_workers", 1))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None, None
    if size <= 0 or workers != 1:
        return None, None
    return size, path.name


def _read_episode(fn: Path) -> dict:
    """observation, observation_sensor and action of one replay file. The bytes are read in one go and
    the file is closed before decoding, so it is open as briefly as possible."""
    try:
        data = fn.read_bytes()
    except FileNotFoundError:
        raise FileNotFoundError(f"replay file {fn} disappeared while the probe was built (a running trainer "
                                "deletes its oldest replay files); run the command again") from None
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            names = list(z.files)
            episode = {key: z[key] for key in ARRAY_KEYS if key in names}
    except Exception as exc:  # noqa: BLE001 - truncated or corrupt file
        raise ValueError(f"cannot read replay file {fn} ({type(exc).__name__}: {exc})") from exc
    missing = [key for key in ARRAY_KEYS if key not in episode]
    if missing:
        raise ValueError(f"replay file {fn} has no {', '.join(missing)} (it has {', '.join(names) or 'no arrays'})")
    return episode


def _check_arrays(where: str, observation, observation_sensor, action) -> int:
    """The number of rows; ValueError unless observation is uint8 (rows, 3 * cameras, 84, 84) and
    observation_sensor and action are float32 (rows, size), all with the same rows (at least one)."""
    problems = []
    if (observation.ndim != 4 or observation.dtype != np.uint8 or observation.shape[2:] != IMAGE_SIZE
            or observation.shape[1] == 0 or observation.shape[1] % 3):
        problems.append(f"observation is {observation.dtype} {observation.shape}, "
                        "expected uint8 (rows, 3 * cameras, 84, 84)")
    for name, array in (("observation_sensor", observation_sensor), ("action", action)):
        if array.ndim != 2 or array.dtype != np.float32 or array.shape[1] == 0:
            problems.append(f"{name} is {array.dtype} {array.shape}, expected float32 (rows, size)")
    if not problems:
        rows = {observation.shape[0], observation_sensor.shape[0], action.shape[0]}
        if len(rows) != 1:
            problems.append(f"observation, observation_sensor and action have {observation.shape[0]}, "
                            f"{observation_sensor.shape[0]} and {action.shape[0]} rows")
        elif observation.shape[0] == 0:
            problems.append("no rows")
    if problems:
        raise ValueError(f"{where}: " + "; ".join(problems))
    return int(observation.shape[0])


def _source_config(run_dir: Path) -> dict:
    """cameras, scene and randomize_domain from the run's config.json as the run started; {} without one."""
    try:
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {key: cfg[key] for key in ("cameras", "scene", "randomize_domain") if isinstance(cfg, dict) and key in cfg}


# ============================================================
# Command line
# ============================================================

def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Build the fixed probe set for the dormancy measurements from a run's replay files "
                    "(the run directory is only read).")
    ap.add_argument("--run", type=Path, required=True,
                    help="run directory whose buffer/*.npz replay files are sampled (read only; the newest "
                         "file, the stale files before the replay window and the window's oldest max(3, 5%%) "
                         "are never used); preferably a stopped run")
    ap.add_argument("--n", type=int, default=512, help="number of samples (default 512)")
    ap.add_argument("--episodes", type=int, default=16,
                    help="episode files they come from, spread evenly over the buffer (default 16; all of "
                         "them if fewer remain)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the sample positions (default 0)")
    ap.add_argument("--out", type=Path, default=DEFAULT_PROBE,
                    help=f"output file (default student_rl/probes/{DEFAULT_PROBE.name}, the trainer's "
                         "default --probe for a fixed scene)")
    ap.add_argument("--force", action="store_true",
                    help="replace an existing output file; never a probe that runs have used (a new probe "
                         "gets a new name)")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    out = args.out.resolve()
    if out.exists() and not args.force:  # before reading the replay files
        raise SystemExit(f"error: {out} exists; pass --force to replace it, but never replace a probe that "
                         "runs have used (give a new probe a new name)")
    print(f"building the probe from {args.run.resolve() / 'buffer'} ...")
    try:
        probe = build_probe(args.run, n=args.n, episodes=args.episodes, seed=args.seed)
        sha256 = save_probe(probe, out, force=args.force)
        loaded, loaded_sha256 = load_probe(out)
    except (OSError, ValueError) as exc:  # FileNotFoundError and FileExistsError are OSErrors
        raise SystemExit(f"error: {exc}") from None
    if loaded_sha256 != sha256 or not all(np.array_equal(loaded[key], probe[key]) for key in ARRAY_KEYS):
        raise SystemExit(f"error: {out} does not read back as written")

    meta = probe["meta"]
    source = meta["source_config"]
    about = ", ".join(f"{key} {'/'.join(v) if isinstance(v, list) else v}" for key, v in source.items())
    oldest, newest, window = meta["skipped"]["oldest"], meta["skipped"]["newest"], meta["replay_window"]
    print(f"run {meta['source_run']}" + (f" ({about})" if about else "") + f": {meta['buffer_files']} episode "
          "files, in name order")
    why = "a running trainer deletes one of them next"
    if window is not None:
        why = (f"{len(window['stale'])} stale, before the replay window of {window['files']} files (replay_buffer_size "
               f"{window['replay_buffer_size']:,} in {window['config']}), then the window's oldest; {why}")
    print(f"skipped the newest ({', '.join(newest)}; it may still be being written) and the oldest {len(oldest)} "
          f"({', '.join(oldest)}; {why})")
    if meta["episodes"] < meta["episodes_requested"]:
        print(f"note: only {meta['episodes']} episode files remain, fewer than --episodes "
              f"{meta['episodes_requested']}; all of them are used")
    print(f"probe: {meta['n']} samples from {meta['episodes']} episode files, seed {meta['seed']}")
    for name, length, idx in zip(meta["files"], meta["file_lengths"], meta["indices"]):
        print(f"  {name}  {length} time steps  {len(idx)} samples")
    print("  " + " | ".join(f"{key} {probe[key].shape} {probe[key].dtype}" for key in ARRAY_KEYS))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"sha256 {sha256}")
    try:
        probe_arg = out.relative_to(HERE).as_posix()  # the trainer tries the current directory, then student_rl/
    except ValueError:
        probe_arg = str(out)
    print(f"train with --probe {probe_arg}" + (" (the trainer's default for a fixed scene)" if out == DEFAULT_PROBE else ""))
    if out.parent != PROBES_DIR or out.suffix != ".npz":
        print(f"note: {out} is not git-ignored (only student_rl/probes/*.npz is)")


if __name__ == "__main__":
    main()
