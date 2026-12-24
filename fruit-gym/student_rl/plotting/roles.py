"""Which run plays which part, and whether the runs can be compared.

A run gets its part from its config.json, never from its folder name:
  shared, separate   experiment 1: training threshold 0.025, target 0.2, one shared encoder or one encoder per camera
  repeated run       a second run with the settings AND the seed of the shared run: the gap between two equal runs
  variants           experiment 2: another training threshold or target, in the encoder mode that experiment 1 chose
Runs with other scenes are never put together. Runs with equal settings and other seeds are the seeds of one part.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path, PureWindowsPath

from .runs import BASE_TARGET, BASE_THRESHOLD, NotDrawable, Run, Seeds, read_csv, stop
from .style import GREY, STYLE, VARIANT_STYLE, Curve

# Settings that differ between the experiments or the seeds on purpose; the parts take care of them
ROLE_KEYS = ("separate_encoders", "dormant_threshold", "target_dormant_ratio", "seed")
# Settings that only change logging, videos or saving
FREE_KEYS = ("tag", "use_tb", "video_every_evals", "video_width", "video_height", "save_every_frames", "dormant_log_every",
             "replay_auto", "replay_ram_gb", "dormancy_diagnostics", "probe_path")
# Which inputs the dormancy was measured on, and when: only the plots that use the same 512 inputs need them equal
INPUT_KEYS = ("probe_sha256", "probe_every_frames", "perturb_dense_every", "perturb_dense_updates",
              "perturb_tail_every", "perturb_tail_updates")
LOG_KEYS = ("dormancy_taus", "dormancy_every_updates")         # equal in all runs with a dormancy log
LABELS = {"shared": "shared encoder", "separate": "separate encoders", "repeat": "shared encoder, repeated run"}
OLD_RUN = 150_000                                             # Plot 16: shorter runs are left out


# ------------------------------------------------------------------------------------------------------ comparing
def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {prefix + k: json.dumps(v, sort_keys=True)})
    return out


def training_settings(run: Run) -> dict:
    skip = ROLE_KEYS + FREE_KEYS + INPUT_KEYS + LOG_KEYS
    return {**{k: json.dumps(v, sort_keys=True) for k, v in run.cfg.items() if k not in skip}, "scene": run.kind}


def environment(run: Run) -> dict:
    """The environment's arguments; of the settings file of the scenes only its name, its content is in the fingerprint."""
    return flat({k: PureWindowsPath(v).name if k == "config_path" else v for k, v in run.env.items()})


def fingerprint(run: Run) -> dict:
    return {k: v for k, v in flat(run.fingerprint).items() if not k.startswith("git_")}


def differences(runs: list[Run], label: str, getter, only=None, allow=()) -> list[str]:
    """One line for every key whose value is not the same in all runs."""
    tables = [(r, getter(r)) for r in runs]
    lines = []
    for key in sorted(set().union(*(t for _, t in tables)) if only is None else only):
        groups: dict[str, list[str]] = {}
        for r, t in tables:
            note = f" (from {r.resume_file})" if label == "config" and key in r.changed else ""
            groups.setdefault(str(t.get(key, "not set")), []).append(r.name + note)
        if len(groups) > 1 and key not in allow:
            lines += [f"  {label}: {key}"] + [f"      {v:<12} {', '.join(names)}" for v, names in groups.items()]
    return lines


def all_differences(runs: list[Run], allow=()) -> list[str]:
    """Everything that makes two runs incomparable: training settings, dormancy log, package versions, reward, environment. A
    file that a run does not have is not compared."""
    logged = [r for r in runs if r.has_log]
    return (differences(runs, "config", training_settings, allow=allow)
            + (differences(logged, "config", lambda r: r.cfg, LOG_KEYS, allow) if logged else [])
            + differences([r for r in runs if r.fingerprint], "env_fingerprint", fingerprint, allow=allow)
            + differences([r for r in runs if r.env], "env_kwargs", environment, allow=allow)) if runs else []


# ------------------------------------------------------------------------------------------------------ finding
def run_folders(root: Path, young: bool = False) -> list[Path]:
    """All run folders; those that have no finished episode yet (no train.csv) only with `young`."""
    return [p.resolve() for p in sorted(root.iterdir()) if (p / "config.json").is_file()
            and (young or (p / "train.csv").is_file())] if root.is_dir() else []


def find_run(text: str, folders: list[Path]) -> Path:
    """A run given on the command line: a path, a folder name, the end of a folder name, or a part of it."""
    if (Path(text) / "config.json").is_file():
        return Path(text).resolve()
    for match in (lambda p: p.name == text, lambda p: p.name.endswith(text), lambda p: text in p.name):
        hits = [p for p in folders if match(p)]
        if len(hits) == 1:
            return hits[0]
        if hits:
            stop(f"'{text}' fits {len(hits)} runs: {', '.join(p.name for p in hits)}. Give the full folder name.")
    stop(f"no run '{text}' found")


def steps_done(run: Run) -> int:
    step = read_csv(run.path / "train.csv", ("step",)).step
    return int(step.max()) if len(step) else 0


def first_episode(run: Run) -> tuple:
    """The first row of train.csv. It has measured times in it, so only a copy of a run folder has the same one. Without its
    empty cells: a run that is resumed with a newer version gets the new columns, empty in its old rows."""
    with (run.path / "train.csv").open(encoding="utf-8", newline="") as f:
        return tuple(sorted((k, v) for k, v in next(csv.DictReader(f), {}).items() if k and v))


class Found:
    """All runs of the folder, sorted into the parts of the two experiments (over all seeds), and the runs that are left."""

    def __init__(self, args):
        folders = run_folders(Path(args.runs))
        if not folders:
            stop(f"{args.runs}: no run folder (config.json and train.csv) found")
        self.unused: list[str] = []                       # with the reason
        self.remarks: list[str] = []
        self.shared: list[Run] = []
        self.separate: list[Run] = []
        self.repeat: list[Run] = []
        self.variants: list[Run] = []
        self.allow = tuple(args.allow or ())
        self.runs: list[Run] = []                         # every run of the folder, also those of other experiments
        for folder in folders:
            try:
                self.runs.append(Run(folder))
            except (KeyError, TypeError, ValueError, OSError) as exc:          # another program's folder, or a broken file
                self.unused.append(f"{folder.name} (its settings cannot be read: {type(exc).__name__}: {exc})")
        repeat = [] if args.repeat in (None, ["none"]) else args.repeat
        named = {k: [find_run(n, folders) for n in v or ()] for k, v in
                 (("shared", args.shared), ("separate", args.separate), ("variants", args.variants), ("repeat", repeat))}
        self.steps = {run.path: steps_done(run) for run in self.runs}          # the last step of every run
        if named["shared"] or named["separate"] or named["variants"]:       # named: the experiments use only these runs
            for k, v in named.items():
                setattr(self, k, [self._run(p) for p in v])
            self.kind = self._one_kind()
        else:
            self._from_settings([self._run(p) for p in named["repeat"]], args.scenes, args.repeat != ["none"])
        self._check()

    def _run(self, path: Path) -> Run:
        run = next((r for r in self.runs if r.path == path), None)
        if run is None:                                   # it may lie in another folder
            run = Run(path)
            self.runs.append(run)
            self.steps[path] = steps_done(run)
        return run

    # ---------------------------------------------------------------------------------------------- parts
    def _from_settings(self, repeat: list[Run], scenes: str, use_repeat: bool) -> None:
        usable = []
        for run in self.runs:
            steps, why = self.steps[run.path], ""
            if run.cfg.get("tag") == "smoke":
                why = "a smoke test"
            elif steps < run.block_size:
                why = f"only {steps:,} steps so far, less than one block of {run.block_size:,}; look at it with --run"
            elif run.kind == "switched":
                why = "its scenes changed in the middle: --resume with --randomize-domain"
            if not why:
                usable.append(run)
            elif run.has_log:                             # old test runs are not worth a line
                self.unused.append(f"{run.name} ({why})")
        self.kind = self._choose_kind([r for r in usable if r.has_log], scenes)
        groups: dict[tuple, list[Run]] = {}
        for run in (r for r in usable if r not in repeat):
            if run.has_log and run.kind != self.kind:
                self.unused.append(f"{run.name} (other scenes: {run.scenes_text})")
            elif run.has_log:
                groups.setdefault((run.separate, run.setting, run.seed), []).append(run)
        length = lambda r: min(self.steps[r.path], r.end - r.limit)  # noqa: E731 - finished runs are equally long, wherever
        for (separate, setting, _), runs in groups.items():          # their last episode ended
            runs.sort(key=lambda r: (-length(r), r.name))                      # the longest run; equal length: the older one
            base = setting == (BASE_THRESHOLD, BASE_TARGET)
            (self.variants if not base else self.separate if separate else self.shared).append(runs[0])
            rows = {first_episode(runs[0]): runs[0]}
            for extra in runs[1:]:
                original = rows.setdefault(first_episode(extra), extra)
                if original is not extra:
                    self.unused.append(f"{extra.name} (a copy of {original.name})")
                elif base and not separate and use_repeat and not repeat and len(rows) == 2:
                    self.repeat.append(extra)
                else:
                    self.unused.append(f"{extra.name} (another run with the settings and the seed of {runs[0].name})")
        self.repeat += repeat
        if use_repeat and not repeat:                     # a run from before the dormancy log can still be a repeated run
            for run in (r for r in usable if not r.has_log and r.kind == self.kind):
                same = [s for s in self.shared if (s.seed, s.separate, s.setting) == (run.seed, run.separate, run.setting)
                        and not differences([s, run], "config", training_settings)]
                if same and not any(r.seed == run.seed for r in self.repeat):
                    self.repeat.append(run)

    @staticmethod
    def _choose_kind(logged: list[Run], scenes: str) -> str | None:
        """The kind of scenes of the experiments: the one asked for, else that of the newest run with a dormancy log."""
        if scenes == "auto":
            return max(logged, key=lambda r: r.name).kind if logged else None
        kinds = sorted({r.kind for r in logged})
        hits = [k for k in kinds if k == scenes] or [k for k in kinds if scenes in k]
        if len(hits) == 1:
            return hits[0]
        stop(f"--scenes {scenes} fits {len(hits)} kinds of scenes. Runs with a dormancy log: {', '.join(kinds) or 'none'}")

    def _one_kind(self) -> str:
        kinds = {r.kind for r in self.all()}
        if len(kinds) > 1:
            stop("runs with different scenes cannot be compared:\n" + "\n".join(f"  {r.name}: {r.kind}" for r in self.all()))
        return kinds.pop()

    def all(self) -> list[Run]:
        return [*self.shared, *self.separate, *self.repeat, *self.variants]

    @property
    def seeds(self) -> list[int]:
        """The seeds of experiment 1 (of experiment 2, if there is no run of experiment 1)."""
        return sorted({r.seed for r in self.shared + self.separate} or {r.seed for r in self.variants})

    # ---------------------------------------------------------------------------------------------- checks
    def _check(self) -> None:
        if self.kind == "switched":
            stop("a run whose scenes changed in the middle (--resume with --randomize-domain) cannot be part of an "
                 "experiment: " + ", ".join(r.name for r in self.all()))
        for runs, separate, role in ((self.shared, False, "--shared"), (self.separate, True, "--separate")):
            runs.sort(key=lambda r: r.seed)
            for run in runs:
                if run.separate != separate:
                    stop(f"{role} {run.name}: its config.json has separate_encoders = {run.separate}")
            for a, b in zip(runs, runs[1:]):
                if a.seed == b.seed:
                    stop(f"two runs with seed {a.seed} for {role}:\n  {a.name}\n  {b.name}\n"
                         + ("Leave one out." if separate else "Name the second one with --repeat."))
        if len({r.setting for r in self.shared + self.separate}) > 1:
            stop("the runs of experiment 1 have different thresholds or targets:\n"
                 + "\n".join(f"  {r.name}: {r.setting}" for r in self.shared + self.separate))
        for run in self.repeat:
            if not any((run.separate, run.setting, run.seed) == (s.separate, s.setting, s.seed) for s in self.shared):
                stop(f"{run.name} is not a repeated run: no shared run has its encoder mode, threshold, target and seed")
        for seed in sorted({r.seed for r in self.repeat}):
            first, *more = [r.name for r in self.repeat if r.seed == seed]
            if more:
                self.remarks.append(f"seed {seed}: the figures of experiment 1 and Table 1 show only the repeated run {first}; "
                                    f"the decision and the equal runs of experiment 2 also use {', '.join(more)}")
        self.variants.sort(key=lambda r: (r.seed, r.setting))
        if len({r.separate for r in self.variants}) > 1:
            stop("the runs of experiment 2 have different encoder modes: " + ", ".join(r.name for r in self.variants))
        for seed in {r.seed for r in self.variants}:
            these = [r for r in self.variants if r.seed == seed]
            if len(these) > 2:
                stop("more than two runs of experiment 2 with one seed; choose two with --variants (then also give --shared "
                     "and --separate):\n  "
                     + "\n  ".join(f"{r.name} (threshold {r.threshold:g}, target {r.target:g})" for r in these))
        runs = self.all()
        if len({r.path for r in runs}) < len(runs):
            stop("one run is named for two parts: " + ", ".join(sorted(r.name for r in runs)))
        if len({r.simulated for r in runs}) > 1:
            stop("simulated and real runs must not be drawn together. Simulated: "
                 + ", ".join(r.name for r in runs if r.simulated))
        lines = all_differences(runs, self.allow)
        if lines:
            stop("these runs cannot be compared. The following settings differ:\n" + "\n".join(lines)
                 + "\nLeave a run out (name the others with --shared, --separate, --repeat and --variants), or accept a "
                   "difference that does not matter with --allow KEY.")
        if len({(r.steps, r.block_size) for r in runs}) > 1:
            stop("runs of different length cannot share a figure (--allow does not help here):\n"
                 + "\n".join(f"  {r.name}: {r.steps:,} steps" for r in runs))
        accepted = all_differences(runs) if self.allow else []
        if accepted:
            self.remarks.append("different settings were accepted (--allow): " + " ".join(" ".join(accepted).split()))
        shared, separate = ({r.seed for r in runs_} for runs_ in (self.shared, self.separate))
        if shared and separate and shared != separate:
            alone = ", ".join(map(str, sorted(shared ^ separate)))
            self.remarks.append(f"seed {alone}: only one encoder mode has it, so it counts neither in the mean of the seeds "
                                "nor in the decision of Table 1")
        code = {(r.fingerprint.get("git_commit"), r.fingerprint.get("git_worktree_sha256")) for r in runs if r.fingerprint}
        if len(code) > 1:
            self.remarks.append("the runs were made with different states of the code (git_commit and git_worktree_sha256 in "
                                "env_fingerprint.json)")

    def same_inputs(self, runs) -> bool:
        """All these runs measured their dormancy on the same 512 inputs and at the same steps."""
        single = [one for r in runs for one in (r.runs if isinstance(r, Seeds) else [r])]
        return all(r.cfg.get("probe_sha256") and r.last_measured["probe"] for r in single) \
            and not differences(single, "config", lambda r: r.cfg, INPUT_KEYS)

    # ---------------------------------------------------------------------------------------------- sets of figures
    def views(self) -> list["Roles"]:
        """One set of figures per seed, and with several seeds one more with the mean over the seeds (experiment 1 only)."""
        views = [Roles(self, s) for s in self.seeds]
        both = sorted({r.seed for r in self.shared} & {r.seed for r in self.separate})
        mean = both if self.shared and self.separate else self.seeds
        runs = [r for r in self.shared + self.separate if r.seed in mean]
        if len(mean) > 1 and runs:                        # with runs of experiment 2 alone there is nothing to average
            if all(self.steps[r.path] >= r.block_size for r in runs):
                views.append(Roles(self, mean))
            else:
                self.remarks.append("no mean of the seeds yet: one of the runs has no finished block")
        return views

    def earlier(self) -> list[Run]:
        """Plot 16: the runs in the fixed scenes from before the dormancy log."""
        return [r for r in self.runs if not r.has_log and not r.random and not r.simulated and self.steps[r.path] >= OLD_RUN]

    def scenes_pair(self) -> tuple[Run, Run]:
        """Plot 15: the newest run in the fixed scene and the newest one in random scenes with the same reward, seed, episode
        length, thresholds and encoder mode."""
        key = lambda r: (r.cfg.get("reward_mode"), r.seed, r.limit, r.setting, r.separate, r.simulated)  # noqa: E731
        fixed = [r for r in self.runs if r.kind.startswith("fixed") and self.steps[r.path] >= r.block_size]
        random = [r for r in self.shared if r.random] or [r for r in self.runs if r.kind.startswith("random")
                                                          and self.steps[r.path] >= r.block_size]
        for b in sorted(random, key=lambda r: r.name, reverse=True):
            for a in sorted(fixed, key=lambda r: r.name, reverse=True):
                if key(a) == key(b):
                    return a, b
        raise NotDrawable("no run in the fixed scene and run in random scenes with the same reward, seed and settings")


class Roles:
    """The runs of one set of figures: one run per part (one seed), or all seeds of a part together (a list of seeds)."""

    def __init__(self, found: Found, seed):
        self.found, self.mean = found, isinstance(seed, list)
        self.folder = "mean_of_seeds" if self.mean else f"seed{seed}"
        if self.mean:
            shared, separate = ([r for r in runs if r.seed in seed] for runs in (found.shared, found.separate))
            self.shared, self.separate = (Seeds(runs) if runs else None for runs in (shared, separate))
            self.repeat, self.variants = None, []
        else:
            one = lambda runs: next((r for r in runs if r.seed == seed), None)  # noqa: E731
            self.shared, self.separate, self.repeat = one(found.shared), one(found.separate), one(found.repeat)
            self.variants = [r for r in found.variants if r.seed == seed]
        self.missing: dict[str, str] = {}
        for role, text in (("shared", "no run with the shared encoder"), ("separate", "no run with separate encoders"),
                           ("repeat", "no repeated run")):
            if getattr(self, role) is None:
                self.missing[role] = text
        if not self.variants:
            self.missing["variants"] = "no run of experiment 2 (another threshold or target)"
        self.mode, self.baseline = "shared", self.shared

    def all(self) -> list[Run]:
        return [r for r in (self.shared, self.separate, self.repeat, *self.variants) if r is not None]

    def choose_baseline(self, choice: str, decided: str | None) -> None:
        """The encoder mode of experiment 2: --baseline, else the mode of its runs, else the decision of Table 1."""
        mode = choice
        if mode == "auto" and self.found.variants:                    # also for the seeds that have no variant
            mode = "separate" if self.found.variants[0].separate else "shared"
        elif mode == "auto":
            mode = decided or ("shared" if self.shared else "separate")
        self.mode, self.baseline = mode, getattr(self, mode)
        for v in self.variants:
            if v.separate != (mode == "separate"):
                stop(f"{v.name} has separate_encoders = {v.separate}, but the baseline is the {mode} run")
            if self.baseline is None:
                continue
            if v.setting == self.baseline.setting:
                stop(f"{v.name} has the same threshold and target as the baseline {self.baseline.name}")
            grid = [float(t) for t in self.baseline.cfg.get("dormancy_taus") or ()] + [self.baseline.threshold]
            if self.baseline.has_log and not any(abs(v.threshold - t) < 1e-9 for t in grid):
                stop(f"{v.name} was trained at threshold {v.threshold:g}, but the baseline {self.baseline.name} was only "
                     f"measured at {', '.join(f'{t:g}' for t in sorted(set(grid)))}. Its dormancy at {v.threshold:g} cannot "
                     f"be computed later, so the two runs cannot be compared at that threshold.")

    # ---------------------------------------------------------------------- curves: key, run, colour, marker, label
    def exp1(self) -> list[Curve]:
        return [Curve(k, getattr(self, k), *STYLE[k], LABELS[k]) for k in LABELS if getattr(self, k) is not None]

    def exp2(self) -> list[Curve]:
        """Baseline and variants, then thin grey lines of the other runs with the baseline's settings (a repeated run, other
        seeds): they show how far equal runs differ by chance."""
        if self.baseline is None:
            raise NotDrawable(f"the baseline of experiment 2 is missing ({self.missing[self.mode]})")
        if not self.variants:
            raise NotDrawable(self.missing["variants"])
        text = lambda name, r: f"{name}: τ {r.threshold:g}, target {r.target:g}"  # noqa: E731
        curves = [Curve("baseline", self.baseline, *STYLE[self.mode], text("baseline", self.baseline))]
        curves += [Curve(f"variant_{i + 1}", v, *VARIANT_STYLE[self.mode][i], text(f"variant {i + 1}", v))
                   for i, v in enumerate(self.variants)]
        equal = [r for r in (*(self.found.repeat if self.mode == "shared" else ()), *getattr(self.found, self.mode))
                 if r is not self.baseline]
        curves += [Curve(f"equal_{i + 1}", r, GREY, "", "equal runs (chance)" if i == 0 else "_") for i, r in enumerate(equal)]
        return curves
