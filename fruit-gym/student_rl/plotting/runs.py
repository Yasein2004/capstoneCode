"""One run folder: its settings, its log files and its values per block of steps.

A block is the 100,000 steps between two of DrM's perturbations, (P, P + 100K]. Every number of the plots and tables comes
from here, and nothing is ever written into a run folder. `Run` is one folder; `Seeds` is several runs with equal settings
and different seeds, with the same methods, but every value is the mean over the seeds.
"""
from __future__ import annotations

import io
import json
import math
import re
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd

from ..easy_start import fully_random_from

BASE_THRESHOLD, BASE_TARGET = 0.025, 0.2     # the setting of experiment 1
REF_TAU = 0.025                              # the common measuring threshold of all plots
OTHER_TAUS = (0.1, 0.05, 0.01)               # the other measuring thresholds (Plot 6)
HALF = 50.0                                  # % of the episodes of a block ("at least k ripe picks in half of the episodes")
FIXED_RIPE = 4                               # ripe fruits of the fixed scenes
ALL_BACKGROUNDS = 21                         # pictures in the project's folder of backgrounds
TEST_TRIALS = 30                             # the test after training: at least this many trials ...
TEST_SEED = {False: 17, True: 110_000}       # ... with this seed (fixed scene; random scenes)
FINAL_RIPE, FINAL_UNRIPE, FINAL_TRIALS = (1, 2, 3, 4), (0, 1, 2, 3, 4, 5), 30      # the full final test (final_test.py)
FINAL_STEPS, FINAL_SEED = 500, 200_000       # its steps per ripe fruit and its scenes
OWN, SAME = "train", "probe"                 # dormancy.csv, source: the run's own training data; the same 512 inputs
SOURCE_ERRORS = {SAME: ("probe:", "perturb_hook:", "setup:"),       # events.csv: errors that stop the measurements of a source
                 OWN: ("train:", "diag_fn:", "setup:")}
SIM_MARKER = "SIMULATED_EXAMPLE_DATA.txt"    # the file that marks a simulated run folder
START_FOLDER = Path(__file__).resolve().parents[3]                  # f_2: the printed commands are started there

# The six parts: key, (network, part) in dormancy.csv, title ({cam} = the camera's name in config.json)
PARTS = (("camera1", ("encoder", "cam0"), "Encoder camera 1 ({cam1})"),
         ("camera2", ("encoder", "cam1"), "Encoder camera 2 ({cam2})"),
         ("actor", ("actor", "all"), "Actor"),
         ("critic_q1", ("critic", "q1_path"), "Critic Q1"),
         ("critic_q2", ("critic", "q2_path"), "Critic Q2"),
         ("value", ("value", "all"), "Value function"))
JUMP_PARTS = ("actor", "critic_q1", "value")  # Plot 8 (the encoder is never perturbed; Q2 behaves like Q1)
# The cumulative reward of one episode has three parts (train.csv, sums per episode; the shaping terms are not in it)
REWARD_PARTS = {"picking": ("r_grasp", "r_progress", "r_ready", "r_attempt_close"),
                "time_and_motion": ("r_alive", "r_energy", "r_smooth", "r_gripper"),
                "touching": ("r_col", "r_dist", "r_bad_grasp", "r_green_in_box_penalty")}


class NotDrawable(Exception):
    """A plot or a table cannot be made; the text is the reason."""


def stop(message: str) -> None:
    raise SystemExit("STOP: " + message)


def quoted(text: str) -> str:
    """A text for a printed command: in quotes if it has a space or another special character."""
    return f'"{text}"' if re.search(r"[^\w./:\\-]", text) else text


def in_command(path: Path) -> str:
    """A path inside a printed command: from the folder f_2 on if it lies there."""
    path = Path(path).resolve()
    return quoted((path.relative_to(START_FOLDER) if path.is_relative_to(START_FOLDER) else path).as_posix())


def full_test(settings: dict) -> bool:
    """The final test with all 24 combinations of ripe and unripe fruits, not only with some of them (--ripe 1), and with the
    usual scenes and step limit."""
    return (set(FINAL_RIPE) <= set(settings["ripe"]) and set(FINAL_UNRIPE) <= set(settings["unripe"])
            and settings["trials"] >= FINAL_TRIALS
            and (settings["steps_per_ripe"], settings["seed"]) == (FINAL_STEPS, FINAL_SEED))


# ------------------------------------------------------------------------------------------------------ files
def csv_pieces(path: Path, size: int = 8_000_000):
    """The file in pieces of about `size` bytes, each with the header line. A last line without an end (a run that is
    still writing) is left out."""
    with path.open("rb") as f:
        header, rest = f.readline(), b""
        while header.endswith(b"\n"):
            data = f.read(size)
            if not data:
                return
            data = rest + data
            cut = data.rfind(b"\n") + 1
            rest = data[cut:]
            if cut:
                yield io.BytesIO(header + data[:cut])


def read_csv(path: Path, columns, optional=()) -> pd.DataFrame:
    """A small csv file, read once. Missing optional columns become empty."""
    keep = set(columns) | set(optional)
    parts = [pd.read_csv(p, usecols=lambda c: c in keep) for p in csv_pieces(path)]
    if not parts:                                                      # only a header, or nothing yet
        return pd.DataFrame({c: pd.Series(dtype=float) for c in keep})
    d = pd.concat(parts, ignore_index=True)
    missing = [c for c in columns if c not in d]
    if missing:
        stop(f"{path}: column {', '.join(missing)} is missing")
    return d.assign(**{c: np.nan for c in optional if c not in d})


def read_json(folder: Path, stem: str) -> tuple[dict, str, dict]:
    """<stem>.json with the newest <stem>_resume_*.json on top (a resumed run). Returns the settings, the name of the
    resume file and the keys that it changed."""
    path = folder / f"{stem}.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    resumed = sorted(folder.glob(f"{stem}_resume_*.json"))
    if not resumed:
        return data, "", {}
    new = json.loads(resumed[-1].read_text(encoding="utf-8"))
    changed = {k: v for k, v in new.items() if k in data and data[k] != v}
    return {**data, **new}, resumed[-1].name, changed


def backgrounds_of(folder: Path) -> int | None:
    """Number of backgrounds of a run's random scenes, from the copy of their settings file in the run folder; without a list
    in it the scenes show all pictures of the project's folder. None: no such file."""
    import yaml

    for path in folder.glob("*.yaml"):
        try:
            images = yaml.safe_load(path.read_text(encoding="utf-8"))["domain_randomization"]["skybox"].get("images")
        except (OSError, KeyError, TypeError, AttributeError, yaml.YAMLError):
            continue
        return len(images) if images else ALL_BACKGROUNDS
    return None


# ------------------------------------------------------------------------------------------------------ values
Series = namedtuple("Series", "value count finished sd x", defaults=(None, None))
Series.__doc__ = """One value per block: value, number of measurements, block finished or not. sd: several seeds, standard
deviation (n - 1) over them. x: the steps at which the values are drawn (None: the middle of the blocks)."""


def grouped(step, value, width: int, n: int, how="mean", weight=None) -> tuple[np.ndarray, np.ndarray]:
    """One value and one count per interval of `width` steps, (j * width, (j + 1) * width]. With `weight`: sum of value /
    sum of weight."""
    step, value = np.asarray(step, float), np.asarray(value, float)
    ok = np.isfinite(value) if weight is None else np.isfinite(value) & np.isfinite(np.asarray(weight, float))
    place = (step[ok].astype(int) - 1) // width
    index = range(n)
    if weight is None:
        g = pd.Series(value[ok]).groupby(place)
        return g.agg(how).reindex(index).to_numpy(float), g.size().reindex(index, fill_value=0).to_numpy(int)
    d = pd.DataFrame({"v": value[ok], "w": np.asarray(weight, float)[ok]}).groupby(place)
    total = d.sum().reindex(index)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (total.v / total.w).to_numpy(float), d.size().reindex(index, fill_value=0).to_numpy(int)


class Run:
    """One run folder: its settings first (cheap), its data after load()."""

    def __init__(self, path: Path):
        self.path, self.name = Path(path), Path(path).name
        self.cfg, self.resume_file, self.changed = read_json(self.path, "config")
        self.env, _, _ = read_json(self.path, "env_kwargs")
        fp = self.path / "env_fingerprint.json"
        self.fingerprint = json.loads(fp.read_text(encoding="utf-8")) if fp.is_file() else {}
        self.simulated = (self.path / SIM_MARKER).is_file()
        c = self.cfg
        self.seed = int(c.get("seed", 0))
        self.separate = bool(c.get("separate_encoders", False))
        self.random = bool(c.get("randomize_domain", False))
        self.scene = c.get("scene", "original")
        if not self.random and self.scene == "x02_bush_natural":      # only their random scenes differ (train_env.py)
            self.scene = "x02_bush"
        self.kind = f"{'random' if self.random else 'fixed'}_{self.scene}"
        if "randomize_domain" in self.changed:
            self.kind = "switched"
        self.threshold, self.target = float(c["dormant_threshold"]), float(c["target_dormant_ratio"])
        self.has_log = bool(c.get("dormancy_diagnostics", False))
        self.steps, self.block_size = int(c["num_train_frames"]), int(c["dormant_perturb_interval"])
        self.limit = int(c.get("episode_limit", 2000))
        self.end = self.steps // self.limit * self.limit               # the last step that ends a full episode
        self.n_blocks = math.ceil(self.end / self.block_size)
        begin = np.arange(self.n_blocks) * self.block_size
        self.middle = (begin + np.minimum(begin + self.block_size, self.steps)) / 2
        self.notes: list[str] = []            # remarks for the end of the output
        self.no_dormancy = ""                 # why there is no dormancy data
        self.dorm: dict = {}                  # (source, network, part, layer, tau) -> per block: dormant, units, measurements
        self.jumps: dict = {}                 # part key -> table: perturbation step x updates since, change in points
        self.control: dict = {}               # tau -> steps, beta: DrM's own ratio on its own training data at every tau
        self.last_measured = {OWN: 0, SAME: 0}
        self.test, self.no_test = None, "no test in training scenes yet: " + self.test_command
        self.final, self.no_final = None, "no final test of checkpoint.pt"
        self.final_tests: list[dict] = []     # every final test of checkpoint.pt: folder, settings, trials played and planned

    @property
    def setting(self):
        return round(self.threshold, 6), round(self.target, 6)

    @property
    def scenes_text(self) -> str:
        """The scenes in words, for the notes: "Fixed scene", "Random scenes (5 backgrounds)"."""
        if self.kind == "switched":
            return "First the fixed scene, then random scenes"
        if not self.random:
            return "Fixed scene" + ("" if self.scene == "x02_bush" else f" ({self.scene})")
        n = backgrounds_of(self.path)
        return f"Random scenes ({n} backgrounds)" if n else "Random scenes"

    @property
    def test_command(self) -> str:
        """The command of the test in training scenes that the plots accept, from the folder f_2."""
        run, checkpoint = in_command(self.path), in_command(self.path / "checkpoint.pt")
        special = f"--randomize-domain --episodes {TEST_TRIALS} --seed {TEST_SEED[True]}" if self.random else \
            f"--episodes {TEST_TRIALS} --seed {TEST_SEED[False]} --stochastic"
        return (f"python fruit-gym/student_rl/evaluate_record.py --run {run} --checkpoint {checkpoint} "
                f"{special} --video-episodes 0 --no-show")

    # -------------------------------------------------------------------------------------------------- files
    def load(self) -> "Run":
        cols = {"step": "step", "ripe_fruits_picked": "ripe", "unripe_fruits_picked": "unripe",
                "episode_reward": "reward", "success": "success", "actor_dormant_ratio": "beta", "actor_std": "sigma",
                "lambda": "lambda", "awaken_step": "awaken", "episode_length": "length", "update_ms": "update_ms",
                "episode": "episode", "raw_episode_reward": "raw_reward"}
        need = ("step", "ripe_fruits_picked", "unripe_fruits_picked", "episode_reward")
        path = self.path / "train.csv"
        if not path.is_file():
            raise NotDrawable(f"{self.name}: no finished episode yet (no train.csv); try again in a few minutes")
        terms = [t for part in REWARD_PARTS.values() for t in part]
        self.train = read_csv(path, need, [*(c for c in cols if c not in need), *terms]).rename(columns=cols)
        if not len(self.train):
            raise NotDrawable(f"{self.name}: no finished episode yet; try again in a few minutes")
        mode = str(self.cfg.get("reward_mode"))                        # the trainer of before 17 December 2026 logged the
        self.with_shaping = bool(self.train.raw_reward.isna().all()) and (mode.startswith("potential")   # reward with its
                                                                          or mode == "hybrid")           # shaping
        ev = self.path / "eval.csv"
        need = ("step", "ripe_fruits_picked", "episode_reward")
        self.eval = (read_csv(ev, need) if ev.is_file() else pd.DataFrame({c: pd.Series(dtype=float) for c in need})
                     ).rename(columns=cols)
        self.last_step = int(self.train.step.max())
        self.period = {"train": self.limit, "eval": int(self.cfg.get("eval_every_frames", 20_000)),
                       SAME: int(self.cfg.get("probe_every_frames", 10_000))}
        self.eval_episodes = int(self.cfg.get("num_eval_episodes", 1))
        ev = self.path / "events.csv"
        self.events = read_csv(ev, ("step", "event", "value", "aux"), ("note",)) if ev.is_file() else None
        self._read_scenes()
        self._read_perturbations()
        self._read_dormancy()
        self._read_test()
        self._read_final_test()
        return self

    def _read_scenes(self) -> None:
        """scenes.csv of a run with random scenes (what every episode's scene looked like and what was picked), and
        eval_episodes.csv (one row per evaluation episode; runs from before this file have only the means in eval.csv)."""
        path = self.path / "scenes.csv"
        self.scenes = None
        if path.is_file():
            need = ("frame", "split", "episode", "places", "random_look", "background", "ripe", "ripe_picked", "unripe_picked")
            self.scenes = read_csv(path, need).rename(columns={"frame": "step"})
        path = self.path / "eval_episodes.csv"
        self.eval_rows = None
        if path.is_file():
            need = ("frame", "episode", "success", "ripe_picked", "unripe_picked", "episode_reward")
            rows = read_csv(path, need).rename(columns={"frame": "step", "episode_reward": "reward"})
            if set(self.eval.step.astype(int)) <= set(rows.step.astype(int)):      # else the run began before this file existed
                self.eval_rows = rows

    def _read_perturbations(self) -> None:
        self.alpha, self.awaken = None, None
        if self.events is not None:
            e = self.events
            p = e[e.event == "perturb"].drop_duplicates("step", keep="last")
            self.alpha = (p.step.to_numpy(int), p.value.to_numpy(float))
            a = e[e.event == "awaken"]
            self.awaken = int(a.step.iloc[-1]) if len(a) else None
        if self.awaken is None:                       # a run without events.csv: the column in train.csv
            a = self.train.awaken.dropna()
            self.awaken = int(a.iloc[-1]) if len(a) and a.iloc[-1] > 0 else None

    def _dormancy_gaps(self, source: str) -> list[tuple[float, float]]:
        """The steps [begin, end) without usable measurements of one source: from an error of this measurement (or a start or
        resume without the 512 inputs) to the next resume that has it."""
        gaps, begin, why = [], None, ""

        def close(end: float) -> None:
            gaps.append((begin, end))
            until = "to the end" if end == math.inf else f"to {int(end):,}"
            what = "own training data" if source == OWN else "the same 512 inputs"
            self.notes.append(f"no dormancy measured on {what} from step {int(begin):,} {until}: events.csv has '{why}'")

        for e in self.events.itertuples() if self.events is not None else ():
            note, open_at = str(e.note), None
            if e.event in ("start", "resume"):
                if source == SAME and note.startswith("no probe"):
                    open_at = e.step + 1                        # what was measured at this step came before
                elif begin is not None:
                    close(e.step)
                    begin = None
            elif e.event == "diag_error" and note.startswith(SOURCE_ERRORS[source]):
                open_at = e.step + 1
            if open_at is not None and begin is None:
                begin, why = open_at, f"{e.event}: {note}"
        if begin is not None:
            close(math.inf)
        return gaps

    def _read_dormancy(self) -> None:
        path = self.path / "dormancy.csv"
        if not path.is_file():
            self.no_dormancy = "no dormancy.csv"
            return
        gaps = {source: self._dormancy_gaps(source) for source in (OWN, SAME)}
        first = int(self.cfg.get("num_seed_frames", 0))         # the 512 inputs at this step measure untrained networks
        cols = ["step", "source", "phase", "since_perturb", "n", "network", "part", "layer", "tau", "dormant_ratio", "n_units"]
        regular, around = [], []
        for piece in csv_pieces(path):
            d = pd.read_csv(piece, usecols=cols)
            for source in (OWN, SAME):
                for begin, end in gaps[source]:
                    d = d[(d.source != source) | (d.step < begin) | (d.step >= end)]
            own = d[(d.phase == "regular") & ((d.source == OWN) | (d.step > first))]
            regular.append(own.drop(columns=["phase", "since_perturb"]))
            d = d[(d.source == SAME) & (d.phase != "regular") & (d.layer == "all") & ((d.tau - REF_TAU).abs() < 1e-9)]
            around.append(d[["step", "phase", "since_perturb", "network", "part", "dormant_ratio"]])
        if not regular:                       # only the header: the run has just started, or the log could not start
            self.no_dormancy = "dormancy.csv has no rows yet"
            return
        d = pd.concat(regular, ignore_index=True)
        bad = d.dormant_ratio.isna()
        if bad.any():
            self.notes.append(f"dormancy.csv: {int(bad.sum())} rows without a number are left out")
            d = d[~bad]
        if d.empty:
            self.no_dormancy = "dormancy.csv has no usable rows"
            return
        # A row of the own training data is the mean of n measurements; ratio x units x n is a whole number of units
        d = d.assign(dormant=(d.dormant_ratio * d.n_units * d.n).round(), units=d.n_units * d.n,
                     block=(d.step.astype(int) - 1) // self.block_size, tau=d.tau.round(6))
        d = d[d.block < self.n_blocks]
        regular_at = {}
        for (source, net, part, layer, tau), g in d.groupby(["source", "network", "part", "layer", "tau"], sort=False):
            if part == "drm_control":
                if source == OWN:
                    self.control[tau] = (g.step.to_numpy(int), g.dormant_ratio.to_numpy(float))
                continue
            table = np.zeros((self.n_blocks, 3))
            np.add.at(table, g.block.to_numpy(), np.column_stack([g.dormant, g.units, g.n]))
            self.dorm[(source, net, part, layer, tau)] = table
            if source == SAME and layer == "all" and tau == REF_TAU:
                regular_at[(net, part)] = pd.Series(g.dormant_ratio.to_numpy(float), index=g.step.to_numpy(int))
        self.last_measured = {s: int(d.step[d.source == s].max()) if (d.source == s).any() else 0 for s in (OWN, SAME)}
        self._read_jumps(pd.concat(around, ignore_index=True), regular_at)

    def _read_jumps(self, d: pd.DataFrame, regular_at: dict) -> None:
        """Change of the dormant units (points) after every perturbation, against the value just before it. Only the same 512
        inputs are measured right before and after a perturbation."""
        tail = int(self.cfg.get("perturb_tail_updates", 5000))
        every = int(self.cfg.get("update_every_steps", 2))
        for key, (net, part), _ in PARTS:
            if key not in JUMP_PARTS or (net, part) not in regular_at:
                continue
            g = d[(d.network == net) & (d.part == part)]
            before = g[g.phase == "pre_perturb"].drop_duplicates("step", keep="last").set_index("step").dormant_ratio
            after = g[g.phase != "pre_perturb"]
            if before.empty or after.empty:
                continue
            steps = before.index.to_numpy(int)
            own = steps[np.searchsorted(steps, after.step.to_numpy(int), side="right") - 1]   # its perturbation
            t = after.assign(own=own).pivot_table(index="own", columns="since_perturb", values="dormant_ratio",
                                                  aggfunc="last")
            t[float(tail)] = regular_at[(net, part)].reindex(t.index + tail * every).to_numpy()  # 5,000 updates later
            self.jumps[key] = 100.0 * t.sub(before.reindex(t.index), axis=0)

    def inputs(self) -> dict:
        """Where the 512 inputs of this run come from: the metadata in its probe.npz ({} without the file)."""
        path = self.path / "probe.npz"
        if not path.is_file():
            return {}
        try:
            with np.load(path, allow_pickle=False) as z:
                return json.loads(str(z["meta_json"]))
        except (OSError, ValueError, KeyError):
            return {}

    # -------------------------------------------------------------------------------------------------- tests
    def _read_test(self) -> None:
        """The newest test in training scenes that fits (test_command); every other evaluation is listed as not used."""
        for path in sorted((self.path / "evaluations").glob("*/summary.json"), reverse=True):
            s = json.loads(path.read_text(encoding="utf-8"))
            why = self._not_this_test(s) or ("" if (path.parent / "episodes.csv").is_file() else "no episodes.csv")
            if why or self.test:
                self.notes.append(f"evaluation {path.parent.name} is not used as the test: {why or 'there is a newer one'}")
                continue
            e = read_csv(path.parent / "episodes.csv", ("ripe_fruits_picked", "unripe_fruits_picked", "return"),
                         ("ripe_fruits_at_start",))
            step = int(s.get("checkpoint_step") or self.last_step)
            picked = e.ripe_fruits_picked.to_numpy(int)
            present = e.ripe_fruits_at_start.fillna(FIXED_RIPE).to_numpy(int)
            unripe = e.unripe_fruits_picked.to_numpy(int)
            self.test = dict(folder=path.parent.name, trials=len(e), seed=s.get("seed"), checkpoint_step=step,
                             at_least=[int((picked >= k).sum()) for k in (1, 2, 3)] + [int((picked >= present).sum())],
                             with_unripe=int((unripe >= 1).sum()), picked=picked.tolist(), present=present.tolist(),
                             unripe=unripe.tolist(), reward_median=float(e["return"].median()),
                             sigma=None if self.random else self._sigma_at(step))
            if step < self.end:
                self.notes.append(f"the test used the checkpoint at step {step:,}, not the end of the training")
        if self.test is None and not self.done:
            self.no_test = "no test in training scenes yet: the training is not finished"

    def _not_this_test(self, s: dict) -> str:
        """Why an evaluation is not this run's test in training scenes ("" if it is)."""
        name = re.split(r"[\\/]", str(s.get("checkpoint", "")))[-1]
        if name != "checkpoint.pt":
            return f"it tested {name or 'no checkpoint'}, not checkpoint.pt"
        if s.get("ripe_fruits") is not None or s.get("green_fruits") is not None:
            return "it used --ripe-fruits or --green-fruits"
        if bool(s.get("randomize_domain", False)) != self.random or self.random and s.get("scene", self.scene) != self.scene:
            return "it used other scenes than the training" + (" (--randomize-domain)" if self.random else "")
        if bool(s.get("deterministic", True)) != self.random:
            return "random scenes are tested without noise" if self.random else "the fixed scene is tested with --stochastic"
        if int(s.get("episode_limit", self.limit)) != self.limit:
            return f"its episodes have {s['episode_limit']} steps instead of {self.limit}"
        if int(s.get("episodes", 0)) < TEST_TRIALS:
            return f"only {s.get('episodes')} of {TEST_TRIALS} trials"
        if s.get("seed") != TEST_SEED[self.random]:
            return f"seed {s.get('seed')} instead of {TEST_SEED[self.random]}"
        used, trained = (d.get("versions", {}).get("mujoco") for d in (s.get("environment", {}), self.fingerprint))
        return f"it used MuJoCo {used}, the training {trained}: other physics" if used and trained and used != trained else ""

    def _read_final_test(self) -> None:
        """The complete full final test of the last checkpoint (final_test.py). Without one, the test with the most trials: a
        full one that was stopped, or a part of it; then the newest. A trial counts once, also if two programs played it."""
        found = []
        for path in (self.path / "evaluations").glob("*_final_test_*/trials.csv"):
            s = json.loads((path.parent / "settings.json").read_text(encoding="utf-8"))
            if re.split(r"[\\/]", s["checkpoint"])[-1] == "checkpoint.pt":
                rows = read_csv(path, ("ripe", "unripe", "trial", "success", "success_clean", "ripe_picked", "unripe_grasped"),
                                ("background", "stems_reached")).drop_duplicates(["ripe", "unripe", "trial"])
                planned = len(s["ripe"]) * len(s["unripe"]) * s["trials"]
                found.append((len(rows) >= planned, path.parent.name, s, rows, planned))
                self.final_tests.append(dict(folder=path.parent.name, settings=s, played=len(rows), planned=planned))
        if not found:
            return
        complete, name, s, rows, planned = max(found, key=lambda f: (f[0] and full_test(f[2]), len(f[3]), f[0], f[1]))
        if len(rows) == 0:
            self.no_final = f"no finished trial in {name}"
            return
        self.final = dict(folder=name, settings=s, rows=rows, state="" if complete else f"{len(rows)} of {planned} trials")
        if not complete:
            self.notes.append(f"the final test {name} is not finished: {self.final['state']}")
        if len(found) > 1:
            self.notes.append(f"Plot 13 uses {name}; not used: {', '.join(sorted(f[1] for f in found if f[1] != name))}")
        if s["checkpoint_step"] < self.end:
            self.notes.append(f"the final test used the checkpoint at step {s['checkpoint_step']:,}, not the last one")

    def _sigma_at(self, step: int) -> float:
        """The exploration noise at the checkpoint, with which the fixed scene is tested: from events.csv, else the mean of the
        last training episode before it."""
        if self.events is not None:
            e = self.events[(self.events.event == "drm_state") & (self.events.step == step)]
            if len(e):
                return float(e.aux.iloc[-1])
        t = self.train[(self.train.step <= step) & self.train.sigma.notna()]
        return float(t.sigma.iloc[-1]) if len(t) else math.nan

    # -------------------------------------------------------------------------------------------------- blocks
    def finished(self, source: str, last_row: int) -> np.ndarray:
        """A block is finished when no further measurement of this source fits in before its end."""
        ends = np.minimum((np.arange(self.n_blocks) + 1) * self.block_size, self.end)
        return last_row > ends - self.period[source]

    @property
    def done(self) -> bool:
        """The training is finished."""
        return bool(self.finished("train", self.last_step)[-1])

    @property
    def last_block(self) -> int | None:
        """The last finished block of the training."""
        hit = np.nonzero(self.finished("train", self.last_step))[0]
        return int(hit[-1]) if len(hit) else None

    def block(self, column: str, how: str = "mean", at_least: int | None = None) -> Series:
        """Mean or median per block of a column of train.csv; with at_least = k the % of the episodes with k or more."""
        v = self.train[column].to_numpy(float)
        if at_least is not None:
            v = np.where(np.isnan(v), np.nan, 100.0 * (v >= at_least))
        value, count = grouped(self.train.step, v, self.block_size, self.n_blocks, how)
        return Series(value, count, self.finished("train", self.last_step))

    def reward_part(self, name: str) -> Series:
        """One of the three parts of the cumulative reward (REWARD_PARTS): median of the block."""
        total = self.train[list(REWARD_PARTS[name])].fillna(0.0).sum(axis=1)
        value, count = grouped(self.train.step, total, self.block_size, self.n_blocks, "median")
        return Series(value, count, self.finished("train", self.last_step))

    @property
    def reward_has_parts(self) -> bool:
        """The three parts add up to the logged reward (not for rewards with other terms, or logged with their shaping)."""
        columns = [c for part in REWARD_PARTS.values() for c in part]
        t = self.train[self.train.reward.notna()]
        if not len(t) or t[columns].isna().all(axis=None):
            return False
        return bool(np.allclose(t[columns].fillna(0.0).sum(axis=1), t.reward, atol=0.01))

    def evaluation(self, column: str) -> Series:
        """One value per block from the evaluations: column "ripe" (picks per episode) or "reward" (median of the evaluation
        episodes; from eval.csv, the mean of the scenes, if the run has no eval_episodes.csv)."""
        rows = self.eval_rows if self.eval_rows is not None and column == "reward" else self.eval
        value, count = grouped(rows.step, rows[column], self.block_size, self.n_blocks,
                               "median" if column == "reward" else "mean")
        return self._at_its_step(Series(value, count, self._evaluated()))

    def _evaluated(self) -> np.ndarray:
        """Blocks whose evaluations are finished; the last one waits for the evaluation at the end of the training."""
        last = int(self.eval.step.max()) if len(self.eval) else 0
        done = self.finished("eval", last)
        done[-1] &= last >= self.end
        return done

    def _at_its_step(self, s: Series) -> Series:
        """Random scenes: an evaluation is drawn at its own step (the mean step, if a block has two)."""
        if not self.random:
            return s
        x, _ = grouped(self.eval.step, self.eval.step, self.block_size, self.n_blocks)
        return s._replace(x=np.where(np.isfinite(x), x, self.middle))

    def fruit_share(self, split: str, rows=None) -> Series:
        """Random scenes: ripe fruits picked / ripe fruits in the scenes (%), all episodes of a block together. `split` is
        "train" or "eval"; `rows` chooses some of them (a condition on scenes.csv)."""
        if self.scenes is None:
            raise NotDrawable(f"{self.name}: no scenes.csv")
        d = self.scenes[self.scenes.split == split]
        done = self._evaluated() if split == "eval" else self.finished("train", self.last_step)
        d = d if rows is None else d[rows(d)]
        value, count = grouped(d.step, 100.0 * d.ripe_picked, self.block_size, self.n_blocks, weight=d.ripe)
        s = Series(value, count, done)
        return self._at_its_step(s) if split == "eval" else s

    def picks(self, split: str) -> Series:
        """How much is picked: fixed scene = ripe picks per episode (of 4), random scenes = % of the ripe fruits."""
        if self.random:
            return self.fruit_share(split)
        return self.evaluation("ripe") if split == "eval" else self.block("ripe")

    def ripe_per_scene(self, split: str) -> float:
        """Mean number of ripe fruits in the scenes of the training or of the evaluations."""
        if self.scenes is None:                                       # random scenes without scenes.csv: not known
            return math.nan if self.random else float(FIXED_RIPE)
        return float(self.scenes.ripe[self.scenes.split == split].mean())

    def at_least(self, k: int) -> Series:
        """% of the training episodes with k or more ripe picks."""
        return self.block("ripe", at_least=k)

    def half_from(self, k: int) -> int | None:
        """The first block from which at least half of the training episodes have k or more ripe picks, in every block until
        the last finished one."""
        s = self.at_least(k)
        ok = s.finished & (np.nan_to_num(s.value) >= HALF)
        last = self.last_block
        if last is None or not ok[last]:
            return None
        misses = np.nonzero(~ok[:last + 1])[0]
        return int(misses[-1]) + 1 if len(misses) else 0

    @property
    def learned_to_pick(self) -> bool:
        """At least half of the training episodes have a ripe pick in each of the last two finished blocks."""
        last = self.last_block
        return last is not None and last > 0 and bool((self.at_least(1).value[last - 1:last + 1] >= HALF).all())

    def successes(self) -> tuple[int, int]:
        """Training episodes in which every ripe fruit was picked, and all training episodes."""
        return int((self.train.success > 0.5).sum()), len(self.train)

    # -------------------------------------------------------------------------------------------------- dormancy
    def dormancy(self, net: str, part: str, tau: float, layer: str = "all", source: str = OWN) -> Series | None:
        """Dormant units (%) per block, pooled: all dormant units of the block / all units of the block."""
        t = self.dorm.get((source, net, part, layer, round(tau, 6)))
        if t is None:
            return None
        with np.errstate(invalid="ignore", divide="ignore"):
            value = 100.0 * t[:, 0] / t[:, 1]
        return Series(value, t[:, 2].astype(int), self.measured(source))

    def measured(self, source: str) -> np.ndarray:
        """Blocks whose dormancy measurements of this source are finished."""
        return self.finished("train" if source == OWN else SAME, self.last_measured[source])

    def finished_blocks(self) -> dict[str, int]:
        """How many blocks are finished, for numbers.json: the values of a later block can still change."""
        return {"training": int(self.finished("train", self.last_step).sum()), "evaluations": int(self._evaluated().sum()),
                "dormancy, own training data": int(self.measured(OWN).sum()),
                "dormancy, the same 512 inputs": int(self.measured(SAME).sum())}

    def pooled(self, net: str, part: str, tau: float, blocks, source: str) -> tuple[float, float]:
        """Dormant units (%) over several blocks, and the mean number of dormant units per measurement."""
        t = self.dorm.get((source, net, part, "all", round(tau, 6)))
        if t is None or not len(blocks) or t[blocks, 2].sum() == 0:
            return math.nan, math.nan
        a = t[blocks].sum(axis=0)
        return 100.0 * a[0] / a[1], a[0] / a[2]

    def ratio(self, net: str, part: str, tau: float, min_units: float, source: str) -> Series | None:
        """Dormant units at `tau` / dormant units at 0.025, per block: one network, two measuring thresholds. A block with
        fewer than `min_units` dormant units on average at 0.025 has no ratio."""
        a, b = (self.dorm.get((source, net, part, "all", round(t, 6))) for t in (tau, REF_TAU))
        if a is None or b is None:
            return None
        with np.errstate(invalid="ignore", divide="ignore"):
            ok = b[:, 0] / b[:, 2] >= min_units
            value = np.where(ok, (a[:, 0] / a[:, 1]) / (b[:, 0] / b[:, 1]), np.nan)
        return Series(value, b[:, 2].astype(int), self.measured(source))

    def beta_at(self, tau: float, blocks) -> float:
        """DrM's beta measured at `tau` on this run's own training data, mean over some blocks."""
        step, value = self.control.get(round(tau, 6), (np.zeros(0, int), np.zeros(0)))
        v = value[np.isin((step - 1) // self.block_size, blocks)]
        return float(np.nanmean(v)) if np.isfinite(v).any() else math.nan

    # -------------------------------------------------------------------------------------------------- single facts
    @property
    def full_difficulty(self) -> int:
        """Random scenes: the step from which every training scene is fully random (student_rl/easy_start.py); 0 without an
        easy start. The easy start counts episodes, so episodes that end early on success move it forward."""
        c = self.cfg
        first = int(c.get("easy_start_episode", -1))
        if not self.random or first < 0:
            return 0
        n = fully_random_from(c["first_places"], c["places_episodes"], c["first_looks"], c["more_looks"])
        if not n:                                                      # never, or no easy start (--full-random-percent 0)
            return 0
        episode = first + n                                            # the episodes before this one are easier
        t = self.train
        hit = t.step[t.episode >= episode]
        return int(hit.iloc[0]) if len(hit) else episode * self.limit

    def first_pick(self) -> int | None:
        """The step of the first ripe pick in training: exact from picks.csv, else the end of its episode."""
        p = self._pick_rows()
        if p is not None and len(p):
            return int(p.step.min())
        t = self.train[self.train.ripe > 0]
        return int(t.step.iloc[0]) if len(t) else None

    def _pick_rows(self) -> pd.DataFrame | None:
        path = self.path / "picks.csv"
        if not path.is_file():
            return None
        p = read_csv(path, ("split", "step", "t", "kind", "count"))
        return p[(p.split == "train") & (p.kind == "ripe")]

    def steps_to_first_pick(self, block: int) -> float:
        """Median number of steps from the start of an episode to its first ripe pick (episodes of one block with a pick)."""
        p = self._pick_rows()
        if p is None:
            return math.nan
        p = p[(p["count"] == 1) & ((p.step.astype(int) - 1) // self.block_size == block)]
        return float(p.t.median()) if len(p) else math.nan

    def reached(self, rows=None) -> Series:
        """Ripe stems brought between the open fingers, per training episode (the reward term r_ready / 10; partly counts
        partly). `rows` chooses episodes by the look of their scene."""
        t = self.train
        if rows is not None and self.scenes is not None:
            s = self.scenes[self.scenes.split == "train"]
            t = t[t.step.isin(s.step[rows(s)])]
        value, count = grouped(t.step, t.r_ready / 10.0, self.block_size, self.n_blocks)
        return Series(value, count, self.finished("train", self.last_step))

    def update_ms(self) -> float:
        """Median time of one network update (ms) over the training episodes with updates."""
        return float(self.train.update_ms[self.train.beta.notna()].median())


# ------------------------------------------------------------------------------------------------------ several seeds
def over_seeds(series: list[Series]) -> Series:
    """Mean and standard deviation (n - 1) over the seeds, only for blocks that are finished in every seed."""
    v = np.array([s.value for s in series], float)
    done = np.logical_and.reduce([s.finished for s in series]) & np.isfinite(v).all(axis=0)
    mean, sd = np.full(v.shape[1], np.nan), np.full(v.shape[1], np.nan)
    if done.any():
        mean[done], sd[done] = v[:, done].mean(axis=0), v[:, done].std(axis=0, ddof=1)
    return Series(mean, np.sum([s.count for s in series], axis=0), done, sd, series[0].x)


class Seeds:
    """Runs with equal settings and different seeds, used like one run: every value per block is computed inside each seed
    first, then averaged. The settings are those of the first run (roles.py checks that they are equal). Everything that only
    makes sense for a single run is missing on purpose; `runs` holds the single runs."""

    SAME_IN_ALL = ("cfg", "separate", "kind", "random", "scene", "threshold", "target", "setting", "has_log", "steps", "end",
                   "limit", "block_size", "n_blocks", "middle", "period", "eval_episodes", "simulated", "scenes_text",
                   "full_difficulty")
    MEAN = ("block", "reward_part", "evaluation", "fruit_share", "picks", "at_least", "dormancy")

    def __init__(self, runs: list[Run]):
        self.runs = runs
        self.name = ", ".join(r.name for r in runs)

    def __getattr__(self, name: str):
        if name in Seeds.SAME_IN_ALL:
            return getattr(self.runs[0], name)
        if name in Seeds.MEAN:
            return lambda *args, **kw: self._mean(lambda r: getattr(r, name)(*args, **kw))
        raise AttributeError(f"{name} is not defined for several seeds together")

    def _mean(self, get) -> Series | None:
        series = [get(r) for r in self.runs]
        return None if any(s is None for s in series) else over_seeds(series)

    @property
    def seeds(self) -> list[int]:
        return [r.seed for r in self.runs]

    @property
    def done(self) -> bool:
        return all(r.done for r in self.runs)

    @property
    def dorm(self) -> bool:
        return all(r.dorm for r in self.runs)

    @property
    def no_dormancy(self) -> str:
        return "; ".join(f"seed {r.seed}: {r.no_dormancy}" for r in self.runs if r.no_dormancy)

    @property
    def eval_rows(self) -> bool | None:
        return True if all(r.eval_rows is not None for r in self.runs) else None

    @property
    def reward_has_parts(self) -> bool:
        return all(r.reward_has_parts for r in self.runs)

    def ripe_per_scene(self, split: str) -> float:
        return float(np.mean([r.ripe_per_scene(split) for r in self.runs]))


def singles(run) -> list[Run]:
    """The single runs behind a run or behind several seeds."""
    return run.runs if isinstance(run, Seeds) else [run]
