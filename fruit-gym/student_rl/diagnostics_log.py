"""
diagnostics_log.py - the files of the dormancy diagnostics of a training run (train_fruitgym.py).

Written only by runs with Config.dormancy_diagnostics (every new run unless --no-dormancy-diagnostics;
never by runs from before the option), in the run directory next to train.csv:

    dormancy.csv  step, source, phase, since_perturb, n, network, part, layer, tau, dormant_ratio, n_units
    events.csv    step, event, value, aux, note
    picks.csv     split, step, episode, t, kind, count

student_rl/README.md ("Dormancy diagnostics") defines every column. This module writes the files
(DiagnosticsLog, which never raises), trims them on --resume (trim_for_resume) and holds the trainer's
bookkeeping as plain Python (per-episode means, picks, the probe schedule): no torch, no random numbers.
"""

from __future__ import annotations

import csv
import io
import math
import numbers
import os
from collections import deque
from collections.abc import Mapping
from functools import partial
from pathlib import Path

DORMANCY_COLUMNS = ("step", "source", "phase", "since_perturb", "n", "network", "part", "layer", "tau",
                    "dormant_ratio", "n_units")
EVENT_COLUMNS = ("step", "event", "value", "aux", "note")
PICK_COLUMNS = ("split", "step", "episode", "t", "kind", "count")
FILES = {  # writer name -> (file in the run directory, its columns)
    "dormancy": ("dormancy.csv", DORMANCY_COLUMNS),
    "events": ("events.csv", EVENT_COLUMNS),
    "picks": ("picks.csv", PICK_COLUMNS),
}
MEASURE_KEYS = ("network", "part", "layer", "tau", "dormant_ratio", "n_units")  # a row of dormancy_diag.measure*
PICK_KINDS = (("ripe", "ripe_fruits_picked"), ("unripe", "unripe_fruits_picked"))  # kind, info key
STATUS_EVENTS = ("start", "resume")
MAX_QUEUED_ROWS = 200_000  # per file, while it cannot be written


def error_text(exc: BaseException) -> str:
    """'<type>: <message>' of an exception, for a warning or an events.csv note; only '<type>' when the
    message cannot be rendered (its str() raises), so that reporting a failure never raises itself."""
    try:
        return f"{type(exc).__name__}: {exc}"
    except Exception:  # noqa: BLE001 - a message that cannot be rendered
        return type(exc).__name__


# ============================================================
# Writers
# ============================================================

def _open_append(path: Path):
    """An unbuffered binary append handle: a write() that returns has put its bytes in the file, so
    after a failed write the rest can be appended exactly where the file ends."""
    return open(path, "ab", buffering=0)


class DiagnosticsLog:
    """The writers of dormancy.csv, events.csv and picks.csv. Nothing here raises (logging only).

    One append handle per file is opened at the start and held until close(), and every write call
    reaches the file before it returns (like DrM's Logger for train.csv); while the trainer holds the
    handles, Excel can only open the files read-only. Rows that cannot be written (any OSError, e.g.
    PermissionError when Excel had a file open before the trainer started) wait in memory, up to
    max_queued per file (beyond that the oldest are dropped, with a warning), and are retried at every
    write and at close; one warning per file until it can be written again. A header is written only
    to a new or empty file."""

    def __init__(self, run_dir, max_queued: int = MAX_QUEUED_ROWS):
        self.run_dir = Path(run_dir)
        self.max_queued = int(max_queued)
        self._handles: dict = {}
        self._queues = {name: deque() for name in FILES}
        self._failing: set = set()  # files whose last open or write failed (warned once)
        self._dropped = dict.fromkeys(FILES, 0)
        for name in FILES:
            self._handle(name)

    def path(self, name: str) -> Path:
        return self.run_dir / FILES[name][0]

    def write(self, name: str, rows) -> None:
        """Append rows: dicts keyed by column (a missing key or None is an empty field) or sequences in
        column order. Floats keep full precision; text is kept on one line."""
        try:
            queue = self._queues[name]
            queue.extend(_csv_lines(rows, FILES[name][1]))
            excess = len(queue) - self.max_queued
            if excess > 0:
                for _ in range(excess):
                    queue.popleft()
                if not self._dropped[name]:
                    print(f"warning: {self.path(name).name}: more than {self.max_queued:,} rows are waiting to "
                          "be written; the oldest are dropped")
                self._dropped[name] += excess
            self._drain(name)
        except Exception as exc:  # noqa: BLE001 - logging only: never stops training
            print(f"warning: {name} rows not written ({error_text(exc)})")

    def event(self, step, event: str, value="", aux="", note="") -> None:
        self.write("events", [{"step": step, "event": event, "value": value, "aux": aux, "note": note}])

    def close(self) -> None:
        """Write what is waiting and close the files."""
        for name in FILES:
            try:
                if not self._drain(name):
                    print(f"warning: {len(self._queues[name]):,} rows of {self.path(name)} could not be written")
            except Exception as exc:  # noqa: BLE001
                print(f"warning: {name} rows not written ({error_text(exc)})")
            handle = self._handles.pop(name, None)
            if handle is not None:
                _close_quietly(handle)

    # ---------------------------------------------------------------- internals
    def _handle(self, name: str):
        """The file's append handle, opened once (with the header if the file is new or empty);
        None while it cannot be opened."""
        handle = self._handles.get(name)
        if handle is not None:
            return handle
        try:
            handle = _open_append(self.path(name))
        except OSError as exc:
            self._failed(name, exc)
            return None
        header = _csv_lines([FILES[name][1]], FILES[name][1])[0]
        try:
            if handle.tell() == 0:
                _write_all(handle, header)
        except OSError as exc:  # _ShortWrite included
            if getattr(exc, "done", 0):  # a cut header: its rest goes first (an empty file gets it anew)
                self._queues[name].appendleft(header[exc.done:])
            _close_quietly(handle)
            self._failed(name, getattr(exc, "error", exc))
            return None
        self._handles[name] = handle
        return handle

    def _drain(self, name: str) -> bool:
        """Write the waiting rows of one file; False while they still wait."""
        queue = self._queues[name]
        if not queue:
            return True
        handle = self._handle(name)
        if handle is None:
            return False
        data = b"".join(queue)
        queue.clear()
        try:
            _write_all(handle, data)
        except _ShortWrite as exc:
            queue.append(data[exc.done:])  # the rest, from exactly where the file now ends
            self._handles.pop(name, None)
            _close_quietly(handle)
            self._failed(name, exc.error)
            return False
        if name in self._failing:
            self._failing.discard(name)
            print(f"{self.path(name).name}: the waiting rows are written")
        return True

    def _failed(self, name: str, exc: BaseException) -> None:
        if name not in self._failing:
            self._failing.add(name)
            print(f"warning: cannot write {self.path(name)} ({error_text(exc)}); its rows wait in "
                  "memory and are written once it can be opened (close it if it is open in Excel)")


class _ShortWrite(OSError):
    """A write that failed after `done` bytes (`error`: the OSError it failed with)."""

    def __init__(self, done: int, error: OSError):
        super().__init__(str(error))
        self.done, self.error = done, error


def _write_all(handle, data: bytes) -> int:
    """Write all of data to an unbuffered handle; _ShortWrite on failure."""
    done = 0
    try:
        while done < len(data):
            n = handle.write(data[done:])
            if not n:
                raise OSError(f"short write ({done} of {len(data)} bytes)")
            done += n
    except OSError as exc:
        raise _ShortWrite(done, exc) from None
    return done


def _close_quietly(handle) -> None:
    try:
        handle.close()
    except Exception:  # noqa: BLE001
        pass


def _csv_lines(rows, columns) -> list:
    buf = io.StringIO()
    writer = csv.writer(buf)
    lines = []
    for row in rows:
        writer.writerow(_fields(row, columns))
        lines.append(buf.getvalue().encode("utf-8"))
        buf.seek(0)
        buf.truncate(0)
    return lines


def _fields(row, columns) -> list:
    values = [row.get(c) for c in columns] if isinstance(row, Mapping) else list(row)
    if len(values) != len(columns):
        raise ValueError(f"a row has {len(values)} fields, expected {len(columns)} ({', '.join(columns)})")
    return [_field(v) for v in values]


def _field(v):
    """Plain Python numbers (csv writes a float with repr: full precision), "" for None, one-line text."""
    if v is None:
        return ""
    if not isinstance(v, (str, bytes)) and hasattr(v, "item"):  # numpy / torch scalars
        v = v.item()
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, numbers.Integral):
        return int(v)
    if isinstance(v, numbers.Real):
        return float(v)
    return str(v).replace("\r", " ").replace("\n", " ")


# ============================================================
# Resume trim
# ============================================================

def trim_for_resume(run_dir, resume_step: int, redo_probe: bool = True) -> None:
    """Drop the rows that a process resumed at step R redoes (main() calls this on --resume of a run with
    the diagnostics, before the Workspace exists; files that do not exist are left alone).

    A regular checkpoint at R is saved at an episode end, before the update at R; a Ctrl+C checkpoint
    where the interrupt came in step R: after its update (in the environment step), which the resumed
    process then does again, or before it (during the episode-end evaluation or save, or before the
    update). Episode-end and evaluation rows at R come before the save; everything produced inside or
    after the update at R is redone (with other values: the resumed process reseeds the noise). Kept:
      dormancy.csv: source=train rows with step <= R, the other (probe) rows with step < R;
      events.csv:   start/resume rows with step <= R, every other event with step < R;
      picks.csv:    step <= R.
    redo_probe=False: the resumed process measures no probe (main(): no file with the run's sha256, or
    the measurements cannot be imported), so nothing measures the regular probe at R again. Its rows of
    phase regular at R, measured before any update at R, are kept, and with them the drm_state event at
    R (written with the step's first probe measurement, which is then the regular one). Without a kept
    regular row at R, the drm_state at R belongs to a measurement after the update at R and is dropped
    with that measurement's rows.
    Incomplete rows (a line cut by a crash) are dropped too. A file is rewritten (tmp + os.replace) only
    when something is dropped. A header other than the expected columns (a format change: move the file
    away) or a file that cannot be rewritten (PermissionError: open in Excel?) stops with SystemExit:
    the resume never continues with an untrimmed file."""
    run_dir, resume_step, redo_probe = Path(run_dir), int(resume_step), bool(redo_probe)
    regular_at_r = set()  # filled by the dormancy.csv pass, which runs first (FILES order)
    keep = {"dormancy": partial(_keep_dormancy, redo_probe=redo_probe, regular_at_r=regular_at_r),
            "events": partial(_keep_event, regular_at_r=regular_at_r),
            "picks": _keep_pick}
    for name, (filename, columns) in FILES.items():
        path = run_dir / filename
        if path.is_file():
            _trim(path, columns, keep[name], resume_step)


def _keep_dormancy(row: dict, step: float, resume: int, redo_probe: bool = True, regular_at_r=None) -> bool:
    if row["source"] == "train":
        return step <= resume
    if step < resume:
        return True
    if not redo_probe and step == resume and row["phase"] == "regular":  # measured before the update at R
        if regular_at_r is not None:
            regular_at_r.add(step)
        return True
    return False


def _keep_event(row: dict, step: float, resume: int, regular_at_r=frozenset()) -> bool:
    if row["event"] in STATUS_EVENTS:
        return step <= resume
    # the drm_state at R stays with the regular probe rows at R that dormancy.csv keeps
    return step < resume or (step == resume and row["event"] == "drm_state" and step in regular_at_r)


def _keep_pick(row: dict, step: float, resume: int) -> bool:
    return step <= resume


def _parse(line: str) -> list:
    return next(csv.reader([line.rstrip("\r")]), [])


def _trim(path: Path, columns: tuple, keep, resume: int) -> None:
    try:
        text = path.read_bytes().decode("utf-8", errors="surrogateescape")
    except OSError as exc:
        raise SystemExit(f"cannot read {path} to trim it for the resume ({type(exc).__name__}: {exc}); "
                         "close it (Excel?) and resume again") from None
    *lines, tail = text.split("\n")  # every entry of lines was ended by "\n"; tail is "" or a cut line
    header = ",".join(columns)
    if not lines:  # no complete line: empty, or a header cut by a crash
        if tail and not header.startswith(tail.rstrip("\r")):
            raise SystemExit(f"{path} does not start with the header {header}: move it away and resume again")
        if tail:
            _rewrite(path, "")
            print(f"{path.name}: dropped an incomplete header")
        return
    if _parse(lines[0]) != list(columns):
        raise SystemExit(f"{path} has the columns {lines[0].rstrip()!r}, not {header!r} (written by another "
                         "version of the trainer?): move it away and resume again")
    kept, dropped, cut = [lines[0] + "\n"], 0, int(bool(tail))
    for line in lines[1:]:
        fields = _parse(line)
        if len(fields) != len(columns):
            cut += 1
            continue
        row = dict(zip(columns, fields))
        try:
            step = float(row["step"])
        except ValueError:
            cut += 1
            continue
        if keep(row, step, resume):
            kept.append(line + "\n")
        else:
            dropped += 1
    if dropped or cut:
        _rewrite(path, "".join(kept))
        print(f"{path.name}: dropped {dropped} rows logged after the checkpoint at step {resume}"
              + (f" and {cut} incomplete row(s)" if cut else ""))


def _rewrite(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_bytes(text.encode("utf-8", errors="surrogateescape"))
        os.replace(tmp, path)
    except OSError as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        if isinstance(exc, PermissionError):
            raise SystemExit(f"close {path} (Excel?) and resume again: it has to be trimmed to the checkpoint "
                             f"first ({exc})") from None
        raise SystemExit(f"cannot trim {path} ({type(exc).__name__}: {exc}); resume again once it can be "
                         "written") from None


# ============================================================
# Schedule (pure helpers)
# ============================================================

def dormancy_taus(grid, run_tau: float) -> tuple:
    """The thresholds of every measurement: the grid plus the run's own DrM threshold, sorted."""
    return tuple(sorted({float(t) for t in grid} | {float(run_tau)}))


def next_probe_step(step: int, every: int) -> int:
    """The next regular probe after one measured at `step`: the next multiple of `every`."""
    return (int(step) // every + 1) * every


def next_probe_after_resume(step: int, num_seed_frames: int, every: int) -> int:
    """next_probe of a process resumed at `step`. Up to the first update, the first update (as in a new
    run); after it, the smallest multiple of `every` >= step, so a probe at the resumed step itself
    (dropped by trim_for_resume) is measured again on the same weights."""
    step, num_seed_frames = int(step), int(num_seed_frames)
    if step <= num_seed_frames:
        return num_seed_frames
    return -(-step // every) * every


def after_perturb_points(dense_every: int, dense_updates: int, tail_every: int, tail_updates: int) -> tuple:
    """The since_perturb values (gradient updates since a perturbation) with an after_perturb probe
    measurement: every dense_every up to dense_updates, then every tail_every while fewer than
    tail_updates (no tail when tail_every is 0). Defaults: 10..500 every 10 (50) + 750..4750 (17)."""
    dense = tuple(range(dense_every, dense_updates + 1, dense_every))
    tail = tuple(range(dense_updates + tail_every, tail_updates, tail_every)) if tail_every > 0 else ()
    return dense + tail


# ============================================================
# Rows
# ============================================================

def dormancy_rows(measured, step: int, source: str, phase: str, since_perturb=None, n: int = 1) -> list:
    """dormancy.csv rows of one measurement (rows of dormancy_diag.measure / measure_probe)."""
    head = {"step": int(step), "source": source, "phase": phase, "since_perturb": since_perturb, "n": n}
    return [{**head, **{k: r[k] for k in MEASURE_KEYS}} for r in measured]


def first_nan(rows):
    """The first row with a NaN ratio, a layer row if there is one (None if every ratio is a number)."""
    bad = [r for r in rows if math.isnan(float(r["dormant_ratio"]))]
    return next((r for r in bad if r["part"] != "all" and r["layer"] != "all"), bad[0] if bad else None)


class EpisodeMeans:
    """The training-batch measurements of one episode, averaged per (network, part, layer, tau)."""

    def __init__(self):
        self._sums: dict = {}  # key -> [sum of the ratios, measurements, n_units]

    def add(self, rows) -> None:
        for r in rows:
            entry = self._sums.setdefault((r["network"], r["part"], r["layer"], float(r["tau"])), [0.0, 0, 0])
            entry[0] += float(r["dormant_ratio"])
            entry[1] += 1
            entry[2] = int(r["n_units"])

    def rows(self, step: int) -> list:
        """One dormancy.csv row per key (none without a measurement): source train, phase regular,
        n = measurements averaged."""
        return [{"step": int(step), "source": "train", "phase": "regular", "since_perturb": None, "n": n,
                 "network": network, "part": part, "layer": layer, "tau": tau, "dormant_ratio": total / n,
                 "n_units": units}
                for (network, part, layer, tau), (total, n, units) in self._sums.items()]


class Picks:
    """picks.csv rows of one episode: one row per unit of increase of info["ripe_fruits_picked"] /
    info["unripe_fruits_picked"] over the previous step (the reset info; a missing key counts 0),
    count = the episode's total of that kind after the step. Buffered until take()."""

    def __init__(self):
        self.rows: list = []
        self._last = {kind: 0 for kind, _ in PICK_KINDS}

    def start(self, info) -> None:
        """A new episode: `info` is its reset info."""
        self.rows = []
        self._last = {kind: int(info.get(key, 0)) for kind, key in PICK_KINDS}

    def step(self, info, step: int, t: int) -> None:
        """After an environment step: `step` is the row's step, t the 1-based step within the episode."""
        for kind, key in PICK_KINDS:
            count = int(info.get(key, 0))
            for _ in range(count - self._last[kind]):
                self.rows.append({"step": int(step), "t": int(t), "kind": kind, "count": count})
            self._last[kind] = count

    def take(self, split: str, episode: int) -> list:
        rows, self.rows = self.rows, []
        return [{"split": split, "episode": int(episode), **r} for r in rows]
