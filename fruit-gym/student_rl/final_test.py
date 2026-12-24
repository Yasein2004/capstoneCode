"""The final test: success rate on new random scenes, by number of ripe and unripe fruit.

This is the test of the Fruit Gym paper (Williams & Polydoros, CASE 2025, Sec. VI and Fig. 7)
in this project's environment. The paper puts ONE ripe fruit among 0, 1, 2, 3, 4 or 5 unripe
ones and runs 30 trials for each number, with new random positions in every trial. Here the
same test is repeated with 1, 2, 3 and 4 ripe fruit:

    4 numbers of ripe fruit x 6 numbers of unripe fruit x 30 trials = 720 trials

A trial succeeds when every ripe fruit of the scene is picked within the step limit; it ends
there. For one ripe fruit this is the paper's rule for the simulation ("the agent receives the
grasp reward"). success_clean also asks that no unripe fruit was grasped before: the paper
counts a grasped green stem as a failure, but does not say whether this holds in simulation,
so report both.

The step limit is shared by the ripe fruit of a scene and all of them must be picked, so the
success rate falls with their number even if every single pick is equally good. Therefore the
percentage of all ripe fruit that was picked stands beside it; with one ripe fruit both are the
same number. ripe_picked and pick_steps show the single picks.

Main differences to the paper:
  - step limit: 500 steps (25 s) per ripe fruit, so 500, 1000, 1500 or 2000, instead of 300
    (15 s). The fixed stage-1 scene gives the same, 2000 steps for 4 ripe fruit; the random bush
    of stage 2 gives 2000 steps for 2 or more (7 on average). This arm is about 2.2 times
    slower than the paper's, so 300 steps there correspond to about 670 here. The result for
    any smaller limit follows from pick_steps.
  - a pick is this project's: both fingers on exactly one ripe stem, no unripe stem between
    them, the berry less than 5 cm from its start. The paper's code checks the fingers only.
  - the plants are stiffer (joint stiffness 0.005 and damping 0.01; the paper's 0 and 0.001), as
    in this project's training scenes, so they yield less when the gripper pushes them.
  - the cluster hangs 5 cm closer, because this gripper may only go to x 0.50 (there 0.55).
  - the berries vary in shape and size (about 1 to 3 cm; one size in the paper), and light,
    table and cameras vary with the ranges of multi_strawb.yaml. The background is one of the
    5 natural ones of the random training scenes (configs/x02_bush_natural.yaml; a stage-1 run
    has seen only campus); the paper's code has 21.
  - the gripper moves in x, y, z and turns about the vertical; in the paper it also tilts.
The scenes are described in fruit_gym/configs/final_test.yaml. The policy acts without
exploration noise. Trial k of a combination has the same scene for every checkpoint. In the
paper the policy was trained on scenes of this kind; a run trained on one fixed scene, or on the
random bush of stage 2 (configs/x02_bush_natural.yaml), has never seen them: here every plant has one
berry and hangs straight, and there are no leaves.

Run it after training, from the folder f_2, with the Python that trained the run:

    python fruit-gym/student_rl/final_test.py --run fruit-gym/student_rl/runs/<run>
    python fruit-gym/student_rl/final_test.py --run fruit-gym/student_rl/runs/<run> --ripe 1   # only the paper's test
    python fruit-gym/student_rl/final_test.py --resume <result folder>                         # continue after a stop

On the RTX 3050 the full test takes up to about 8 to 13 hours with --no-show and 13 to 20 with
the window; --ripe 1 takes 1 to 1.5 hours and is not enough for the plots. Trials that
succeed end earlier.

A window shows the third-person camera (zoom A) at screen size with the trial, the step and
the score so far. It stands still for some seconds between trials, while the next scene is
built. Type v in the terminal to close or reopen it; --no-show starts without it. Ctrl+C stops
the test; finished trials are kept.

Results, in <run>/evaluations/<timestamp>_final_test_<checkpoint>/ (or --out-dir):
    trials.csv      one row per trial, written as soon as it ends (trial counts from 0);
                    stems_reached: ripe stems that came between the open fingers (closer than
                    3 cm counts partly), so a trial without a pick shows whether it was close
    summary.csv     one row per combination: successes, rate and its 95% interval (Wilson),
                    mean_ripe_picked (per trial), ripe_fruits_picked_percent (of all ripe fruit of
                    these trials), median_steps_success (steps of the successes)
    settings.json   checkpoint, step limit, seed, scene settings and versions
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):
    # Run as a file from any folder: import student_rl and fruit_gym from this checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "student_rl"

import glfw
import gymnasium as gym
import numpy as np
import torch  # before the first env.reset, so MuJoCo renders on the NVIDIA GPU
import yaml

import fruit_gym
from fruit_gym.envs.constants import ripe_mats
from fruit_gym.randomisers.base import Randomiser
from fruit_gym.randomisers.factory import build_randomisers
from fruit_gym.randomisers.fruit_pose import _axis_angle_to_quat, _quat_mul

from .env_factory import ENV_ID
from .evaluate import _non_negative_int, _positive_int, load_agent, validate_action
from .returns import picked_percent
from .third_person import LiveView, screen_fit_size
from .train_env import CAMERAS, MultiCameraStateObservation, TrainEnvConfig, environment_fingerprint

DRM_AGENT = "student_rl.algorithms.drm_agent"
SCENE_CONFIG = Path(fruit_gym.__file__).resolve().parent / "configs" / "final_test.yaml"
RIPE_COUNTS = (1, 2, 3, 4)
UNRIPE_COUNTS = (0, 1, 2, 3, 4, 5)  # the paper's
TRIALS = 30                         # the paper's
STEPS_PER_RIPE = 500
BASE_SEED = 200_000  # away from the training seed 17 and the evaluation seeds 100000+
MAX_REDRAWS = 50
HANGING = np.array([0.707388, 0.0, 0.706825, 0.0])  # a vine straight down from its mount, as in the paper
UNRIPE_MATS = ("g1", "g2", "g3")  # green, as in the paper; the pale u1-u3 of multi_strawb.yaml are partly red

# `redraws` stays last: read_trials() recognises a cut-off last row by a number that is missing there
TRIAL_FIELDS = ("ripe", "unripe", "trial", "seed", "success", "success_clean", "ripe_picked", "unripe_grasped", "steps",
                "limit", "pick_steps", "first_unripe_step", "stems_reached", "background", "redraws")
TEXT_FIELDS = ("pick_steps", "first_unripe_step", "stems_reached", "background")  # the first two: "" if it did not happen


# ------------------------------------------------------------------------------------- scenes
class TestScene(Randomiser):
    """Hangs the plants of one test scene and makes exactly the first `ripe` fruit ripe.

    Plant 0 carries the first ripe fruit. It hangs at the mount plus the target noise; every
    other plant hangs around it (final_test in configs/final_test.yaml)."""

    __test__ = False  # not a pytest class
    affects_spec = False
    needs_ctx = False

    def __init__(self, ripe: int, placement: dict):
        self.ripe = int(ripe)
        self.mount = np.asarray(placement["mount"], dtype=float)
        self.target = (np.asarray(placement["target_low"], float), np.asarray(placement["target_high"], float))
        self.others = (np.asarray(placement["others_low"], float), np.asarray(placement["others_high"], float))
        self.yaw = tuple(float(v) for v in placement["yaw"])

    def apply(self, *, spec, model, data, rng, ctx=None):
        ripe_ids = [model.material(name).id for name in sorted(ripe_mats)]
        unripe_ids = [model.material(name).id for name in UNRIPE_MATS]
        plants = [b for b in range(1, model.nbody)
                  if model.body_parentid[b] == 0 and model.body(b).name.startswith("vine")]
        fruit_of = {}
        for gid in range(model.ngeom):
            if model.geom(gid).name.startswith("fruit_"):
                fruit_of.setdefault(int(model.body_rootid[model.geom_bodyid[gid]]), []).append(gid)

        target = self.mount + rng.uniform(*self.target)
        for k, body in enumerate(plants):
            model.body_pos[body] = target if k == 0 else target + rng.uniform(*self.others)
            turn = _axis_angle_to_quat(np.array([0.0, 0.0, 1.0]), rng.uniform(*self.yaw))
            model.body_quat[body] = _quat_mul(turn, HANGING)  # the vine model itself leans
            material = int(rng.choice(ripe_ids if k < self.ripe else unripe_ids))
            for gid in fruit_of[body]:
                model.geom_matid[gid] = material


def make_test_env(*, max_steps: int, cameras: Sequence[str], physics_dt: float, resolution: int = 84) -> gym.Env:
    """The training environment (same observations and actions) with the scenes of the final test. The reward plays no
    role in the test; potential_v3pro only gives r_ready, which counts the ripe stems between the open fingers."""
    config = TrainEnvConfig(seed=BASE_SEED, episode_limit=max_steps, cameras=tuple(cameras), resolution=resolution,
                            randomize_domain=True, reward_mode="potential_v3pro", physics_dt=physics_dt)
    env = gym.make(ENV_ID, **config.env_kwargs(), config_path=str(SCENE_CONFIG))
    return MultiCameraStateObservation(env, config.cameras)


def set_fruit(env: gym.Env, ripe: int, unripe: int) -> None:
    """From the next reset on, every scene has exactly this many ripe and unripe fruit."""
    u = env.unwrapped
    counts = u.cfg["domain_randomization"]["objects_count"]
    counts["min_fruits"] = counts["max_fruits"] = int(ripe) + int(unripe)
    u._randomisers = [*build_randomisers(u.cfg, xml_dir=u.xml_path), TestScene(ripe, u.cfg["final_test"])]


def ripe_in_reach(env: gym.Env) -> bool:
    """True if the gripper is allowed to go to the stem of every ripe fruit."""
    u = env.unwrapped
    low, high = u._CARTESIAN_BOUNDS
    stems = np.array([u.data.geom_xpos[u.fruit_instances[fid].stem_geom] for fid in u.red_blocks])
    return bool(np.all((stems >= low) & (stems <= high)))


def new_scene(env: gym.Env, ripe: int, unripe: int, seed: int):
    """Reset to the scene of this seed; returns (observation, number of redraws)."""
    observation, _ = env.reset(seed=seed)
    for redraws in range(MAX_REDRAWS + 1):
        u = env.unwrapped
        found = (len(u.red_blocks), len(u.green_blocks))
        if found != (ripe, unripe):
            raise RuntimeError(f"the scene has {found} ripe and unripe fruit instead of {(ripe, unripe)}")
        if ripe_in_reach(env):
            return observation, redraws
        observation, _ = env.reset()  # goes on with the same random stream: still set by the seed
    raise RuntimeError(f"no scene with every ripe fruit in reach in {MAX_REDRAWS} redraws (seed {seed})")


# -------------------------------------------------------------------------------------- trials
def trial_seed(base: int, ripe: int, unripe: int, trial: int) -> int:
    return base + 10_000 * ripe + 1_000 * unripe + trial


def run_trial(agent, env: gym.Env, *, ripe: int, unripe: int, trial: int, seed: int, limit: int,
              watch=None) -> dict:
    """One trial. `watch(step, picked)` is called after the reset (step 0) and after every step."""
    observation, redraws = new_scene(env, ripe, unripe, seed)
    agent.reset()
    pick_steps: list[int] = []
    first_unripe = ""
    grasped = step = 0
    reached = 0.0
    if watch is not None:
        watch(0, 0)
    while step < limit and len(pick_steps) < ripe:
        action = validate_action(agent.act(observation, deterministic=True), env.action_space)
        observation, _, _, _, info = env.step(action)
        step += 1
        pick_steps += [step] * (int(info["ripe_fruits_picked"]) - len(pick_steps))
        grasped = int(info["unripe_fruits_picked"])
        reached += float(info.get("r_ready", 0.0)) / 10  # 10 per ripe fruit whose stem was between the open fingers
        if grasped and first_unripe == "":
            first_unripe = step
        if watch is not None:
            watch(step, len(pick_steps))
    success = len(pick_steps) >= ripe
    background = getattr(env.unwrapped, "_last_reset_stats", {}).get("background", "")
    return dict(ripe=ripe, unripe=unripe, trial=trial, seed=seed, success=int(success),
                success_clean=int(success and grasped == 0), ripe_picked=len(pick_steps), unripe_grasped=grasped,
                steps=step, limit=limit, pick_steps=";".join(map(str, pick_steps)), first_unripe_step=first_unripe,
                stems_reached=f"{reached:.2f}", background=background, redraws=redraws)


# ------------------------------------------------------------------------------------- results
def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% interval of a success rate (Wilson)."""
    p, zz = successes / n, z * z
    centre = (p + zz / (2 * n)) / (1 + zz / n)
    half = z * np.sqrt(p * (1 - p) / n + zz / (4 * n * n)) / (1 + zz / n)
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def summarise(rows: list[dict]) -> list[dict]:
    """One row per combination that has trials, in the order ripe, unripe."""
    out = []
    for ripe, unripe in sorted({(r["ripe"], r["unripe"]) for r in rows}):
        cell = [r for r in rows if (r["ripe"], r["unripe"]) == (ripe, unripe)]
        n, wins = len(cell), sum(r["success"] for r in cell)
        low, high = wilson(wins, n)
        steps = [r["steps"] for r in cell if r["success"]]
        out.append(dict(
            ripe=ripe, unripe=unripe, trials=n, successes=wins, success_rate=round(wins / n, 4),
            rate_low=round(low, 4), rate_high=round(high, 4),
            successes_clean=sum(r["success_clean"] for r in cell),
            mean_ripe_picked=round(float(np.mean([r["ripe_picked"] for r in cell])), 4),
            ripe_fruits_picked_percent=round(picked_percent(sum(r["ripe_picked"] for r in cell), ripe * n), 1),
            trials_unripe_grasped=sum(r["unripe_grasped"] > 0 for r in cell),
            median_steps_success=float(np.median(steps)) if steps else "", limit=cell[0]["limit"],
        ))
    return out


def print_table(summary: list[dict]) -> None:
    """Successes / trials and the ripe fruit picked: one line per number of ripe fruit, one column per number of unripe."""
    if not summary:
        return
    unripe = sorted({s["unripe"] for s in summary})
    for title, text in (("successes / trials (all ripe fruit picked)", "{successes}/{trials}"),
                        ("the same, without grasping an unripe fruit", "{successes_clean}/{trials}"),
                        ("ripe fruit picked, in % of all ripe fruit", "{ripe_fruits_picked_percent:.0f}%")):
        cells = {(s["ripe"], s["unripe"]): text.format(**s) for s in summary}
        print(f"\n{title}")
        print("  unripe fruit:" + "".join(f"{u:>8}" for u in unripe))
        for ripe in sorted({s["ripe"] for s in summary}):
            print(f"  {ripe} ripe       " + "".join(f"{cells.get((ripe, u), '-'):>8}" for u in unripe))


def write_csv(path: Path, fields: Sequence[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(out_dir: Path, rows: list[dict]) -> None:
    """summary.csv. A program that has it open (Excel) must not stop the test."""
    summary = summarise(rows)
    if not summary:
        return
    try:
        write_csv(out_dir / "summary.csv", list(summary[0]), summary)
    except PermissionError:
        print("  note: summary.csv is open in another program. Close it there: it is written again after every "
              "trial and by --resume")


def read_trials(path: Path) -> list[dict]:
    """The finished trials; a last row cut off by a crash is dropped (that trial runs again). A trial that two programs
    played at the same time counts once."""
    rows = {}
    with path.open(newline="") as f:
        for raw in csv.DictReader(f):
            try:
                row = {k: raw[k] if k in TEXT_FIELDS else int(raw[k]) for k in TRIAL_FIELDS}
            except (TypeError, ValueError):
                break
            rows.setdefault((row["ripe"], row["unripe"], row["trial"]), row)
    return list(rows.values())


def _sha256(path: Path) -> str:
    data = path.read_bytes()
    if path == SCENE_CONFIG:  # Git may change the line ends of this text file; that is no change of the scenes
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------------------------- window
class TestWindow:
    """The live window. It only watches: if it fails, the test goes on without it."""

    __test__ = False

    def __init__(self, live: LiveView | None):
        self.live = live

    def open(self) -> None:
        self._guard(lambda: self.live.open())

    def show(self, env: gym.Env, caption: str) -> None:
        self._guard(lambda: self.live.poll() and self.live.update(env, caption))

    def close(self) -> None:
        self._guard(lambda: self.live.close(announce=False))

    def _guard(self, action) -> None:
        if self.live is None:
            return
        try:
            action()
        except Exception as exc:  # noqa: BLE001
            print(f"warning: the live window was closed ({type(exc).__name__}: {exc})")
            live, self.live = self.live, None
            try:
                live.close(announce=False)
            except Exception:  # noqa: BLE001
                pass


# ----------------------------------------------------------------------------------- command line
def build_final_test_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="final_test.py",
        description="The Fruit Gym paper's final test, with 1 to 4 ripe fruit (see the module docstring).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--run", type=Path, default=argparse.SUPPRESS,
                      help="finished run directory: tests its last checkpoint (checkpoint.pt)")
    what.add_argument("--checkpoint", type=Path, default=argparse.SUPPRESS,
                      help="test this checkpoint file instead, for example <run>/best.pt")
    what.add_argument("--resume", type=Path, default=argparse.SUPPRESS,
                      help="result folder of a stopped test: runs the missing trials with its settings")
    parser.add_argument("--ripe", type=int, nargs="+", choices=RIPE_COUNTS, default=list(RIPE_COUNTS),
                        help="numbers of ripe fruit; 1 is the paper's test")
    parser.add_argument("--unripe", type=int, nargs="+", choices=range(8), default=list(UNRIPE_COUNTS),
                        help="numbers of unripe fruit")
    parser.add_argument("--trials", type=_positive_int, default=TRIALS, help="trials per combination")
    parser.add_argument("--steps-per-ripe", type=_positive_int, default=STEPS_PER_RIPE,
                        help="step limit of a trial = this x the number of ripe fruit")
    parser.add_argument("--seed", type=_non_negative_int, default=BASE_SEED,
                        help="base seed of the scenes; keep it the same for all checkpoints you compare")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="default: <run>/evaluations/<timestamp>_final_test_<checkpoint>/")
    parser.add_argument("--show", action=argparse.BooleanOptionalAction, default=True,
                        help="live window with the third-person camera; type v in the terminal to close or reopen it")
    return parser


def _read_checkpoint(path: Path, parser) -> tuple[dict, int]:
    """The trainer's metadata and step stored in a checkpoint."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        return dict(checkpoint.get("meta") or {}), int(checkpoint["step"])
    except Exception:  # noqa: BLE001
        parser.error(f"{path} is not a checkpoint of this trainer")


def _new_settings(args, parser) -> dict:
    checkpoint = (args.run / "checkpoint.pt" if hasattr(args, "run") else args.checkpoint).resolve()
    if not checkpoint.is_file():
        parser.error(f"no checkpoint at {checkpoint}")
    if args.trials > 1000:
        parser.error("--trials can be at most 1000")
    meta, step = _read_checkpoint(checkpoint, parser)
    return dict(
        test="final_test", checkpoint=str(checkpoint), checkpoint_step=step, checkpoint_sha256=_sha256(checkpoint),
        ripe=sorted(set(args.ripe)), unripe=sorted(set(args.unripe)), trials=args.trials,
        steps_per_ripe=args.steps_per_ripe, seed=args.seed, deterministic=True,
        cameras=list(meta.get("cameras") or CAMERAS),
        physics_dt=float(meta.get("env_kwargs", {}).get("physics_dt", 0.001)),
        scene_config=SCENE_CONFIG.name, scene_config_sha256=_sha256(SCENE_CONFIG),
        scene_settings=yaml.safe_load(SCENE_CONFIG.read_text(encoding="utf-8")),
        started=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
    )


def _resumed_settings(folder: Path, args, parser) -> dict:
    for name in ("ripe", "unripe", "trials", "steps_per_ripe", "seed", "out_dir"):
        if getattr(args, name) != parser.get_default(name):
            parser.error(f"--resume uses the settings of the stopped test; leave out --{name.replace('_', '-')}")
    path = folder / "settings.json"
    if not path.is_file():
        parser.error(f"no settings.json in {folder}")
    settings = json.loads(path.read_text())
    for name, file in (("checkpoint", Path(settings["checkpoint"])), ("scene_config", SCENE_CONFIG)):
        if not file.is_file() or _sha256(file) != settings[f"{name}_sha256"]:
            parser.error(f"{file} is not the file this test started with; start a new test")
    return settings


def _hours(seconds: float) -> str:
    minutes = int(round(seconds / 60))
    return f"{minutes // 60} h {minutes % 60:02d} min"


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_final_test_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "resume"):
        out_dir = args.resume.resolve()
        settings = _resumed_settings(out_dir, args, parser)
        rows = read_trials(out_dir / "trials.csv") if (out_dir / "trials.csv").is_file() else []
    else:
        settings, rows = _new_settings(args, parser), []
        checkpoint = Path(settings["checkpoint"])
        out_dir = (args.out_dir or checkpoint.parent / "evaluations"
                   / f"{datetime.now():%Y%m%d_%H%M%S}_final_test_{checkpoint.stem}").resolve()
        if (out_dir / "trials.csv").exists():
            parser.error(f"{out_dir} already has results; use --resume or another --out-dir")

    done = {(r["ripe"], r["unripe"], r["trial"]) for r in rows}
    todo = [(ripe, unripe, trial) for ripe in settings["ripe"] for unripe in settings["unripe"]
            for trial in range(settings["trials"]) if (ripe, unripe, trial) not in done]
    per_ripe = settings["steps_per_ripe"]
    if not todo:
        write_summary(out_dir, rows)
        print_table(summarise(rows))
        print(f"\nthis test is already complete: {out_dir}")
        return 0

    checkpoint = Path(settings["checkpoint"])
    print(f"loading {checkpoint} ...", flush=True)
    env = make_test_env(max_steps=per_ripe * max(settings["ripe"]), cameras=settings["cameras"],
                        physics_dt=settings["physics_dt"])
    window = TestWindow(None)
    stopped = False
    try:
        agent = load_agent(DRM_AGENT, env.observation_space, env.action_space, settings["seed"],
                           checkpoint=str(checkpoint))
        out_dir.mkdir(parents=True, exist_ok=True)
        environment = environment_fingerprint(env)
        if settings.setdefault("environment", environment).get("versions") != environment.get("versions"):
            parser.error("this test was started with other library versions; resume it with the same Python")
        settings.setdefault("command", [sys.executable, *(sys.argv if argv is None else ["final_test.py", *argv])])
        (out_dir / "settings.json").write_text(json.dumps(settings, indent=2, default=str))
        try:
            write_csv(out_dir / "trials.csv", TRIAL_FIELDS, rows)
        except PermissionError:
            parser.error(f"{out_dir / 'trials.csv'} is open in another program; close it there first")

        glfw.init()  # Windows then reports the real screen pixels: a large, sharp window
        # Created even with --no-show, so that v can open it later.
        window = TestWindow(LiveView(f"Final test - {checkpoint.parent.name}", screen_fit_size(),
                                     samples=8, shadow_size=4096))
        print(f"final test at step {settings['checkpoint_step']}, trials to run: {len(todo)}")
        missing = set(RIPE_COUNTS) - set(settings["ripe"]) or set(UNRIPE_COUNTS) - set(settings["unripe"])
        if missing or settings["trials"] < TRIALS or (settings["steps_per_ripe"], settings["seed"]) != (
                STEPS_PER_RIPE, BASE_SEED):
            print("note: this is not the full final test. The plots and tables need all "
                  f"{len(RIPE_COUNTS) * len(UNRIPE_COUNTS) * TRIALS} trials with the usual settings: start it only with "
                  "--run (and --no-show). It begins with 1 ripe fruit, and --resume continues it after a stop")
        print(f"results in {out_dir}")
        print("type v in this terminal to open or close the window; Ctrl+C stops, finished trials are kept")
        if args.show:
            window.open()

        steps_left = sum(per_ripe * ripe for ripe, _, _ in todo)
        steps_done, started, combination, building = 0, time.perf_counter(), None, []
        with (out_dir / "trials.csv").open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(TRIAL_FIELDS))
            for number, (ripe, unripe, trial) in enumerate(todo, 1):
                if combination != (ripe, unripe):
                    combination = (ripe, unripe)
                    set_fruit(env, ripe, unripe)
                    print(f"\n{ripe} ripe + {unripe} unripe")
                cell = [r for r in rows if (r["ripe"], r["unripe"]) == combination]
                wins, limit = sum(r["success"] for r in cell), per_ripe * ripe

                begun = time.perf_counter()

                def watch(step: int, picked: int) -> None:
                    if step == 0:
                        building.append(time.perf_counter() - begun)
                    window.show(env, f"{ripe} ripe + {unripe} unripe | trial {trial + 1}/{settings['trials']} | "
                                     f"step {step}/{limit} | picked {picked}/{ripe} | "
                                     f"successes so far {wins}/{len(cell)}")

                row = run_trial(agent, env, ripe=ripe, unripe=unripe, trial=trial, limit=limit, watch=watch,
                                seed=trial_seed(settings["seed"], ripe, unripe, trial))
                rows.append(row)
                fruit = picked_percent(sum(r["ripe_picked"] for r in (*cell, row)), ripe * (len(cell) + 1))
                writer.writerow(row)
                f.flush()
                write_summary(out_dir, rows)
                steps_left -= limit
                steps_done += row["steps"]
                # scenes and steps apart: short successful trials must not make the steps look slow
                per_step = (time.perf_counter() - started - sum(building)) / steps_done
                left = _hours(steps_left * per_step + (len(todo) - number) * sum(building) / number)
                print(f"  trial {trial + 1:>3}/{settings['trials']}: {'success' if row['success'] else 'failed '} "
                      f"picked {row['ripe_picked']}/{ripe}, unripe grasped {row['unripe_grasped']}, "
                      f"{row['steps']} steps | {wins + row['success']}/{len(cell) + 1}, fruit {fruit:.0f}%"
                      + (f" | about {left} left if no trial succeeds" if steps_left else ""), flush=True)
    except KeyboardInterrupt:
        stopped = True
    finally:
        window.close()
        env.close()

    if not (out_dir / "settings.json").is_file():
        print("stopped before the first trial; nothing was saved")
        return 130
    write_summary(out_dir, rows)
    print_table(summarise(rows))
    print(f"\nresults: {out_dir}")
    if stopped:
        print(f"stopped with {len(rows)} trials finished. To continue: --resume \"{out_dir}\"")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
