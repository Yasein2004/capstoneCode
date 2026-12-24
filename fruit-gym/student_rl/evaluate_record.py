"""Test what a finished run has learned: full-resolution third-person video and result files.

It plays the checkpoint like student_rl.evaluate_multicam does: the environment is built from
the checkpoint (cameras, physics_dt), episode i resets with seed + i, actions are checked
and the picks are counted the same. The reward shown and logged is the one the run was trained
with, so in the run's own scene it compares with the run's eval.csv (not with --ripe-fruits or
--green-fruits: other scenes give other rewards); for a run trained with --randomize-domain the scenes
of its eval.csv are --randomize-domain --seed 100000 --episodes 5. --reward-mode picks another reward
('dense' is the one of the other evaluators: it loses points on nearly every step, so it is very
negative even in a successful episode). The episode limit is the run's own (2000 steps; 2500 in runs before
2026-12-19) unless --episode-limit is given. In addition it writes, to
<run>/evaluations/<timestamp>_<checkpoint>/ (or --out-dir):

    summary.json      the summary with the ripe fruits picked in % (of all ripe fruits of the
                      episodes), the checkpoint and its training step, every environment setting,
                      the video settings and the command line
    episodes.csv      one row per episode: seed, return, raw_return, length, success, ripe /
                      unripe picks, how many ripe and unripe fruits there were at the start and
                      which were ripe and the background
    steps_ep000.csv   one row per step: the action (action_4 is the gripper), the reward
                      (task_reward, student_rl/returns.py) and its running sum, the raw
                      environment reward and its terms, the shaping and its potentials, the fruit
                      counts and the gripper position (site long_pinch, the point the reward
                      measures from)
    ep000.mp4         the episode from the third-person camera (zoom A, the robot's left
                      side), 2880x2160 with 8x anti-aliasing by default

--ripe-fruits N (1 to 5) and --green-fruits N (0 to 15) give scenes with that many ripe and green
fruits (student_rl/ripe_fruits.py): the plants hang at new random places and the red fruits are
drawn at random from the berries in reach, on different plants, so they are somewhere else in every
episode and every run. A run draws a new seed and prints it; --seed with that number gives the same
scenes again (the picks can still differ a little: the policy is not exactly repeatable on the
GPU). With only --green-fruits, the scene's own number of fruits is ripe (4 in the stage-1 scenes); with only
--ripe-fruits, all other berries stay (20 minus the ripe ones) in their own colours. Without both,
the scene is the run's stage-1 scene; for a run trained with --randomize-domain, give that option
here too. An episode is a success when all of its ripe fruits are picked. At the end the terminal
also shows how many of all ripe fruits were picked, in numbers and in %.

While it runs, a live window shows the same view as large as the screen allows (it can be
resized or maximised; the full-resolution frames are scaled to it). Type v in the terminal to
close or reopen it, or start without it with --no-show; the files are written either way.

    python fruit-gym/student_rl/evaluate_record.py --run fruit-gym/student_rl/runs/<run>   (from any folder)
    python -m student_rl.evaluate_record --run <run> --checkpoint <run>/checkpoint.pt --episodes 3   (from fruit-gym/)
    python fruit-gym/student_rl/evaluate_record.py --run <run> --ripe-fruits 2 --green-fruits 5
    python fruit-gym/student_rl/evaluate_record.py --run <run> --randomize-domain   (a run trained on random scenes)

Full resolution is slow and needs GPU memory: run it after training, not next to a
training run on the same GPU. Measured on the RTX 3050 laptop with a trained policy, one
2500-step episode takes ~4 min without video and ~13 min with it, the video is ~125 MB
(mp4v) and the process peaks at ~1.3 GB of GPU memory (~0.4 GB without video).
--video-size, --codec and --video-episodes trade quality for time and disk space; h264
keeps more detail and encodes faster, but its files are ~7x larger (~0.9 GB per episode).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):
    # Run as a file (python <path>/student_rl/evaluate_record.py) from any folder: put this
    # checkout's fruit-gym folder first, so student_rl and fruit_gym are imported from here and
    # not from another installed copy, and let the relative imports below resolve.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "student_rl"

import mujoco
import numpy as np
import torch  # before the first env.reset, so MuJoCo renders on the NVIDIA GPU

from .evaluate import _non_negative_int, _positive_int, build_parser, evaluate, load_agent
from .returns import EPISODE_REWARD_DEFINITION, picked_percent, task_reward
from .ripe_fruits import GREEN_FRUIT_CHOICES, RIPE_FRUIT_CHOICES, RandomFruits
from .third_person import CODECS, TEST_VIDEO_SIZE, ZOOM_A, EpisodeVideo, LiveView, screen_fit_size
from .train_env import (CAMERAS, REWARD_MODES, TrainEnvConfig, environment_fingerprint, make_train_env,
                        new_random_scene)

DEFAULT_SEED = 17  # as the other evaluators; with --ripe-fruits / --green-fruits a new one is drawn
DRM_AGENT = "student_rl.algorithms.drm_agent"
RANDOM_AGENT = "student_rl.algorithms.random_agent"
HERE = Path(__file__).resolve().parent


def _checkpoint_meta(checkpoint: Path | None) -> tuple[dict, int | None]:
    """The trainer's metadata and step stored in a checkpoint ({} and None for other files)."""
    if checkpoint is None:
        return {}, None
    try:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - not a trainer checkpoint; the agent plug-in reports that properly
        return {}, None
    step = ckpt.get("step")
    return dict(ckpt.get("meta") or {}), (int(step) if step is not None else None)


def _reward_settings(requested: str | None, meta: dict) -> tuple[str, dict]:
    """The reward mode to report and its scale overrides: the run's own unless another mode is
    requested; 'dense' without a trainer checkpoint."""
    recorded = meta.get("env_config", {})
    trained = recorded.get("reward_mode")
    mode = requested or trained or "dense"
    return mode, dict(recorded.get("reward_scales") or {}) if mode == trained else {}


def _default_out_dir(checkpoint: Path | None) -> Path:
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    if checkpoint is not None and (checkpoint.parent / "config.json").is_file():  # inside a run directory
        return checkpoint.parent / "evaluations" / f"{stamp}_{checkpoint.stem}"
    return HERE / "videos" / f"{stamp}_{checkpoint.stem if checkpoint is not None else 'no_checkpoint'}"


class EpisodeFiles:
    """evaluate() observer: writes steps_epNNN.csv and epNNN.mp4 for each episode."""

    def __init__(self, env, out_dir: Path, *, video_episodes: int, video_size: tuple[int, int],
                 codec: str, antialias: int, shadow_size: int, live: LiveView | None = None,
                 reward_label: str = "reward"):
        self.live = live
        self.reward_label = reward_label
        self.env = env
        self.out_dir = out_dir
        self.video_episodes = video_episodes
        self.video_size = video_size
        self.codec = codec
        self.antialias = antialias
        self.shadow_size = shadow_size
        self.videos: list[str] = []
        self._video = None
        self._file = None
        self._writer = None
        self._episode = self._seed = 0
        self._return = self._raw_return = 0.0
        self._tcp_site = -1
        self._ripe_ids: list[int] = []
        self._unripe = 0

    def _caption(self, step: int, info: dict) -> str:
        return (f"episode {self._episode} (seed {self._seed}) | t {step} | "
                f"{self.reward_label} {self._return:.1f} | "
                f"ripe {int(info.get('ripe_fruits_picked', 0))}/{len(self._ripe_ids)} | "
                f"unripe {int(info.get('unripe_fruits_picked', 0))}/{self._unripe}")

    def on_reset(self, episode, seed, observation, info) -> None:
        self._close_episode()
        self._episode, self._seed, self._return, self._raw_return = episode, seed, 0.0, 0.0
        self._ripe_ids = [int(i) for i in self.env.unwrapped.ripe_ids]  # ripe at the start of the episode
        self._unripe = len(self.env.unwrapped.unripe_ids)
        model = self.env.unwrapped.model  # recompiled at every reset
        self._tcp_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "long_pinch")
        self._file = open(self.out_dir / f"steps_ep{episode:03d}.csv", "w", newline="")
        self._writer = None  # the header is written at the first step, from that step's keys
        if episode < self.video_episodes:
            path = self.out_dir / f"ep{episode:03d}.mp4"
            self._video = EpisodeVideo(self.env, path, self.video_size, view=ZOOM_A, codec=self.codec,
                                       samples=self.antialias, shadow_size=self.shadow_size)
            self.videos.append(path.name)
        self._frame(0, info)

    def _frame(self, step: int, info: dict) -> None:
        """Write the video frame and feed the live window (the video's frame, scaled to the window,
        or a render of its own when this episode has no video)."""
        frame = self._video.capture(self._caption(step, info)) if self._video is not None else None
        live = self.live
        if live is None:
            return
        try:
            if not live.poll():
                return
            if frame is not None:
                live.show(frame)
            else:
                live.update(self.env, self._caption(step, info))
        except Exception as exc:  # noqa: BLE001 - the window only watches: the evaluation goes on
            print(f"warning: live view closed ({type(exc).__name__}: {exc})")
            self.live = None
            try:
                live.close(announce=False)
            except Exception:  # noqa: BLE001
                pass

    def on_step(self, episode, step, action, observation, reward, terminated, truncated, info) -> None:
        step_reward = task_reward(reward, info)
        self._return += step_reward
        self._raw_return += float(reward)
        row = {"step": step}
        row.update({f"action_{i}": float(a) for i, a in enumerate(action)})
        # reward / episode_return: task_reward and its running sum (student_rl/returns.py);
        # raw_*: the reward env.step returned, whose terms are the r_* columns
        row.update(reward=step_reward, episode_return=self._return,
                   raw_reward=float(reward), raw_episode_return=self._raw_return,
                   shaping=float(info.get("shaping", 0.0)),
                   shaping_phi_prev=float(info.get("shaping_phi_prev", 0.0)),
                   shaping_phi_next=float(info.get("shaping_phi_next", 0.0)))
        row.update({k: float(info[k]) for k in sorted(info) if k.startswith("r_")})
        row.update(
            ripe_fruits_picked=int(info.get("ripe_fruits_picked", 0)),
            unripe_fruits_picked=int(info.get("unripe_fruits_picked", 0)),
            success=int(bool(info.get("success", False))),
            terminated=int(bool(terminated)),
            truncated=int(bool(truncated)),
        )
        if self._tcp_site >= 0:
            x, y, z = (float(v) for v in self.env.unwrapped.data.site_xpos[self._tcp_site])
            row.update(gripper_x=x, gripper_y=y, gripper_z=z)
        if self._writer is None:
            self._writer = csv.DictWriter(self._file, fieldnames=list(row), restval="", extrasaction="ignore")
            self._writer.writeheader()
        self._writer.writerow(row)
        self._frame(step, info)

    def on_episode_end(self, record) -> None:
        record["ripe_fruits_at_start"] = len(self._ripe_ids)
        record["unripe_fruits_at_start"] = self._unripe
        record["ripe_fruit_ids"] = " ".join(map(str, self._ripe_ids))
        record["background"] = getattr(self.env.unwrapped, "_last_reset_stats", {}).get("background", "")
        self._close_episode()

    def close(self) -> None:
        self._close_episode()

    def _close_episode(self) -> None:
        try:
            if self._video is not None:
                self._video.close()
        finally:
            self._video = None
            if self._file is not None:
                self._file.close()
            self._file = self._writer = None


def picked_of_all(records: Sequence[dict]) -> tuple[dict, str]:
    """How many of all ripe fruits were picked, all episodes together: two values for summary.json, and one line to read.
    "Every ripe fruit picked" is counted from the picks: success comes only when the last picked fruit has disappeared, so
    it misses a pick in the last 20 steps of an episode."""
    picked, present = (sum(r[k] for r in records) for k in ("ripe_fruits_picked", "ripe_fruits_at_start"))
    percent = round(picked_percent(picked, present), 1) if present else None
    every = sum(r["ripe_fruits_picked"] >= r["ripe_fruits_at_start"] > 0 for r in records)
    return dict(ripe_fruits_at_start=present, ripe_fruits_picked_percent=percent), (
        f"ripe fruits picked: {picked} of {present}" + (f" ({percent:.1f}%)" if present else "")
        + f" | every ripe fruit picked: {every} of {len(records)} episodes"
        f" | unripe picks: {sum(r['unripe_fruits_picked'] for r in records)}")


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Shows real defaults only: where the default is None, the help text says what happens."""

    def _get_help_string(self, action):
        return action.help if action.default is None else super()._get_help_string(action)


def build_record_parser():
    parser = build_parser()
    parser.formatter_class = _HelpFormatter
    parser.prog = "python -m student_rl.evaluate_record"
    parser.description = ("Test what a finished run has learned: full-resolution third-person video "
                          "and result files (see the module docstring).")
    parser.set_defaults(agent=None, episode_limit=None, seed=None)  # resolved in main()
    next(a for a in parser._actions if a.dest == "seed").help = (
        f"episode i uses seed + i (default: {DEFAULT_SEED}; with --ripe-fruits or --green-fruits a new one every run)")
    parser.add_argument("--run", type=Path,
                        help="finished run directory: tests its best.pt (or --checkpoint) with the DrM agent")
    parser.add_argument("--cameras", nargs="+", default=None, choices=list(CAMERAS),
                        help="default: the cameras recorded in the checkpoint, else both")
    parser.add_argument("--physics-dt", type=float, default=None,
                        help="default: the value recorded in the checkpoint, else 0.001")
    parser.add_argument("--reward-mode", choices=REWARD_MODES, default=None,
                        help="reward shown and logged per step (default: the one the run was trained with, "
                             "else 'dense', the reward of the other evaluators)")
    parser.add_argument("--ripe-fruits", type=int, choices=RIPE_FRUIT_CHOICES, default=None,
                        help="how many ripe (red) fruits each episode has, in new random places every run "
                             "(default: the scene's own number, 4 in the stage-1 scenes)")
    parser.add_argument("--green-fruits", type=int, choices=GREEN_FRUIT_CHOICES, default=None,
                        help="how many green fruits each episode has, also in random places (default: all "
                             "other berries of the scene in their own colours, some of them pale pink: 20 "
                             "minus the ripe ones in the stage-1 scenes)")
    parser.add_argument("--out-dir", type=Path,
                        help="default: <run>/evaluations/<timestamp>_<checkpoint>/")
    parser.add_argument("--video-size", type=_positive_int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                        default=list(TEST_VIDEO_SIZE), help="keep 4:3 to keep the zoom-A framing")
    parser.add_argument("--video-episodes", type=_non_negative_int, default=None,
                        help="record a video of the first N episodes only (default: all; 0 = none)")
    parser.add_argument("--codec", choices=CODECS, default="mp4v",
                        help="mp4v: MPEG-4, plays everywhere; h264: more detail, files ~7x larger (Windows only)")
    parser.add_argument("--antialias", type=_positive_int, default=8, help="multisample anti-aliasing samples")
    parser.add_argument("--shadow-size", type=_positive_int, default=4096, help="shadow map size in pixels")
    parser.add_argument("--show", action=argparse.BooleanOptionalAction, default=True,
                        help="live window with the third-person view while the evaluation runs, as large as "
                             "the screen allows (resizable); type v in the terminal to close or reopen it")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_record_parser()
    args = parser.parse_args(argv)
    if args.camera != "wrist1":
        parser.error("use --cameras (one or more) instead of --camera")
    run = args.run.resolve() if args.run is not None else None
    if args.randomize_domain and args.green_fruits is not None and args.ripe_fruits is None:
        parser.error("--green-fruits with --randomize-domain also needs --ripe-fruits: random scenes have "
                     "a varying number of ripe fruits, often more than 5")
    if run is not None and not run.is_dir():
        parser.error(f"--run {run} is not a directory")
    checkpoint = args.checkpoint if args.checkpoint is not None else (run / "best.pt" if run else None)
    if checkpoint is not None:
        checkpoint = Path(checkpoint).resolve()
        if not checkpoint.is_file():
            parser.error(f"no checkpoint at {checkpoint}")
    agent_module = args.agent or (DRM_AGENT if checkpoint is not None else RANDOM_AGENT)
    random_fruits = args.ripe_fruits is not None or args.green_fruits is not None
    new_seed = random_fruits and args.seed is None
    if args.seed is None:
        args.seed = int(np.random.default_rng().integers(1_000_000)) if new_seed else DEFAULT_SEED

    meta, step = _checkpoint_meta(checkpoint)
    env_kwargs = meta.get("env_kwargs", {})
    cameras = args.cameras or meta.get("cameras") or list(CAMERAS)
    physics_dt = args.physics_dt if args.physics_dt is not None else env_kwargs.get("physics_dt", 0.001)
    episode_limit = args.episode_limit or meta.get("env_config", {}).get("episode_limit") or 1000
    scene = meta.get("env_config", {}).get("scene", "original")  # with --randomize-domain: the random scenes built on it
    if args.randomize_domain and not meta.get("env_config", {}).get("randomize_domain"):  # trained on the fixed scene
        scene = new_random_scene(scene)
    video_episodes = args.episodes if args.video_episodes is None else min(args.video_episodes, args.episodes)
    reward_mode, reward_scales = _reward_settings(args.reward_mode, meta)
    own_reward = reward_mode == meta.get("env_config", {}).get("reward_mode")
    config = TrainEnvConfig(
        seed=args.seed,
        episode_limit=int(episode_limit),
        cameras=tuple(cameras),
        resolution=args.resolution,
        randomize_domain=args.randomize_domain,
        reward_mode=reward_mode,
        reward_scales=reward_scales,
        physics_dt=physics_dt,
        scene=scene,
    )

    out_dir = (args.out_dir or _default_out_dir(checkpoint)).resolve()
    out_dir.mkdir(parents=True, exist_ok=args.out_dir is not None)
    env = make_train_env(config)
    try:
        if random_fruits:
            env = RandomFruits(env, args.ripe_fruits, args.green_fruits)
        fingerprint = environment_fingerprint(env)
        agent = load_agent(agent_module, env.observation_space, env.action_space, args.seed,
                           checkpoint=str(checkpoint) if checkpoint is not None else None)
    except Exception:
        env.close()
        raise
    # The window starts as large as the screen allows in the video's shape; video frames are shown
    # scaled to it, and episodes without a video are rendered at that size.
    window = screen_fit_size(aspect=tuple(args.video_size))
    live = LiveView(f"Fruit Gym evaluation - {checkpoint.parent.name if checkpoint else 'random agent'}",
                    window, start_open=False, samples=args.antialias, shadow_size=args.shadow_size)
    files = EpisodeFiles(env, out_dir, video_episodes=video_episodes, video_size=tuple(args.video_size),
                         codec=args.codec, antialias=args.antialias, shadow_size=args.shadow_size, live=live,
                         reward_label="reward" if own_reward else f"reward ({reward_mode})")
    if meta.get("env_config", {}).get("randomize_domain") and not args.randomize_domain:
        print("warning: this run was trained with --randomize-domain, but it is tested on its stage-1 scene with "
              "the background campus, which runs with the 5 natural backgrounds never see; add --randomize-domain to "
              "test it on random scenes (with --seed 100000 --episodes 5: the scenes of its eval.csv)")
    print(f"reward: {reward_mode}" + (" (the one this run was trained with)" if own_reward else
                                      " (not a run's training reward: do not compare it with eval.csv)"))
    if new_seed:
        print(f"seed: {args.seed} (new for this run; add --seed {args.seed} for the same scenes)")
    print(f"live view: type {live.key} in this terminal to open or close the window")
    if args.show:
        try:
            live.open()
        except Exception as exc:  # noqa: BLE001
            print(f"warning: live view not available ({type(exc).__name__}: {exc})")
    started = time.perf_counter()
    try:
        records, summary = evaluate(agent, env, episodes=args.episodes, base_seed=args.seed,
                                    deterministic=args.deterministic, observer=files)
    finally:
        try:
            live.close(announce=False)
        except Exception:  # noqa: BLE001
            pass
    seconds = time.perf_counter() - started
    numbers, picked_line = picked_of_all(records)
    summary.update(numbers)

    for record in records:
        print(json.dumps(record, sort_keys=True))
    print(json.dumps(summary, sort_keys=True))

    with (out_dir / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[k for k in records[0] if k != "type"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    summary.update(
        evaluator="student_rl.evaluate_record",
        agent=agent_module,
        run=str(run) if run is not None else None,
        checkpoint=str(checkpoint) if checkpoint is not None else None,
        checkpoint_step=step,
        seed=args.seed,
        deterministic=args.deterministic,
        reward_mode=reward_mode,
        episode_reward=EPISODE_REWARD_DEFINITION,  # what "return" / mean_return sum (student_rl/returns.py)
        randomize_domain=args.randomize_domain,
        episode_limit=int(episode_limit),
        scene=scene,
        ripe_fruits=args.ripe_fruits,  # --ripe-fruits; null: the scene's own number
        green_fruits=args.green_fruits,  # --green-fruits; null: all other berries (numbers in episodes.csv)
        env_kwargs=config.env_kwargs(),
        environment=fingerprint,
        video={"files": files.videos, "size": list(args.video_size), "codec": args.codec,
               "antialias": args.antialias, "shadow_size": args.shadow_size, "view": asdict(ZOOM_A),
               "fps": env.unwrapped.metadata.get("render_fps")},
        seconds=round(seconds, 1),
        command=[sys.executable, str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:]),
                 *(["--seed", str(args.seed)] if new_seed else [])],
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(picked_line)
    print(f"results written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
