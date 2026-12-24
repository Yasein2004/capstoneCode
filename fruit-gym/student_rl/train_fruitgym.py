"""
train_fruitgym.py - train a DrM agent on Fruit Gym (PickMultiStrawbHardEnv-v1).

The agent (DrM/agents/drm_mv.py) sees one or both wrist cameras plus the 18-d arm state.
It reuses the DrM repo's replay buffer (DrM/replay_buffer.py), logger (DrM/logger.py)
and utilities (DrM/utils.py).

Run from the repo root with the system Python 3.11 (.venv311 has another MuJoCo version: other physics):

    python fruit-gym/student_rl/train_fruitgym.py --smoke              # ~5 min end-to-end check
    python fruit-gym/student_rl/train_fruitgym.py                      # stage 1: fixed scene
    python fruit-gym/student_rl/train_fruitgym.py --randomize-domain --reward-mode potential_v3pro --frames 5000000
                                                                       # stage 2: random scenes, new agent
    python fruit-gym/student_rl/train_fruitgym.py --resume <run_dir>   # go on after a stop, same settings
    python fruit-gym/student_rl/train_fruitgym.py --cameras wrist1     # one camera + arm state
    python fruit-gym/student_rl/train_fruitgym.py --separate-encoders  # one conv encoder per wrist camera

Everything a run writes (config, csv, tensorboard, replay files, checkpoints, and the
third-person videos of the evaluation episodes in videos/) goes to
fruit-gym/student_rl/runs/<timestamp>_<cameras>_seed<seed>/ (git-ignored).
Evaluate a checkpoint with student_rl.evaluate_multicam (two cameras) or
student_rl.evaluate (one camera) and --agent student_rl.algorithms.drm_agent; test a
finished run with full-resolution video and result files with student_rl.evaluate_record.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
import warnings
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from functools import partial
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import torch  # before any environment exists: without CUDA loaded, MuJoCo renders on the slow integrated GPU

HERE = Path(__file__).resolve().parent  # fruit-gym/student_rl
ROOT = HERE.parents[1]                  # f_2
for _p in (ROOT, ROOT / "DrM"):         # front of sys.path: DrM/utils.py must win over the PyPI "utils"
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dm_env import specs
import sys
sys.path.append(r'C:\Users\ACER\Desktop\f_2\fruit-gym')
sys.path.append(r'C:\Users\ACER\Desktop\f_2\DrM')


import fruit_gym  # only now: the lines above put this checkout before any installed copy
from student_rl import checkpointing, diagnostics_log, easy_start, scene_log
from student_rl.probe import RANDOM_PROBES
from student_rl.drm_adapter import FruitGymWrapper
from student_rl.env_factory import STATE_KEYS, STATE_SIZE
from student_rl.returns import EPISODE_REWARD_DEFINITION, picked_percent, task_reward
from student_rl.train_env import (CAMERAS, POTENTIAL_MODES, RANDOM_SCENES, REWARD_MODES, SCENES, TrainEnvConfig,
                                  environment_fingerprint, make_train_env, new_random_scene, random_scenes_file,
                                  random_scenes_sha256)
from student_rl.third_person import TRAINING_VIDEO_SIZE, LiveView
from replay_buffer import ReplayBufferStorage, make_replay_loader  # DrM/
from logger import Logger                                          # DrM/
from DrM import utils

torch.backends.cudnn.benchmark = True

RUNS_DIR = HERE / "runs"
# Keys DrMMultiViewAgent.update() returns. Fixed up front because the CSV logger freezes its
# columns at the first row, and seed-phase episodes are logged before any update has run.
AGENT_METRICS = (
    "batch_reward", "actor_dormant_ratio", "critic_dormant_ratio", "predictor_dormant_ratio",
    "predictor_loss", "critic_target_q", "critic_q1", "critic_q2", "critic_loss",
    "actor_loss", "actor_logprob", "actor_ent", "actor_std", "lambda", "awaken_step",
)
REWARD_TERMS = (
    "r_grasp", "r_red", "r_alignment", "r_in_box", "r_green_in_box_penalty", "r_col", "r_dist",
    "r_attempt_close", "r_bad_grasp", "r_energy", "r_smooth", "r_gripper", "r_alive",
)
# Logged only in hybrid runs, so the CSV columns of runs in the other modes (and their
# --resume) stay as they were.
HYBRID_TERMS = ("r_shaping",)
# Logged only in potential_v3pro runs (RewardConfig.task_records), for the same reason.
TASK_RECORD_TERMS = ("r_progress", "r_ready")


# Config fields that only a randomised run has; the config files of stage-1 runs stay without them.
STAGE_2_FIELDS = ("easy_start_episode", "first_places", "still_episodes", "places_episodes", "first_looks",
                  "more_looks", "eval_offset_frames")


# ============================================================
# Config
# ============================================================

@dataclass
class Config:
    seed: int = 17
    device: str = "cuda"
    tag: str = ""

    # environment (student_rl.train_env.TrainEnvConfig)
    cameras: tuple = CAMERAS                 # ("wrist1",) for one camera
    resolution: int = 84                     # the encoder is built for 84x84
    # 2000 since 2026-12-19 (v3/v3b/v3ve ran 2500): keeps 386 of the 388 picks of those runs' stored
    # episodes, 25% more episodes per step than 2500, evaluations stay on 20k multiples. evaluate.py and
    # evaluate_multicam default to 1000 (pass --episode-limit); evaluate_record uses the run's own limit.
    episode_limit: int = 2000
    randomize_domain: bool = False          # stage 1: fixed scene; stage 2: --randomize-domain
    reward_mode: str = "potential_v3pro"    # the newest (train_env.TrainEnvConfig); "dense" = evaluator reward
    physics_dt: float = 0.001
    # the fixed scene (student_rl.train_env.SCENES); with --randomize-domain the random scenes built on
    # it (RANDOM_SCENES). Runs saved before this field existed resume with "original" (Config.from_dict).
    scene: str = "x02_bush"

    # stage 2, only with randomize_domain (STAGE_2_FIELDS; set by enter_stage_2, fixed for the run):
    # the easy start (student_rl/easy_start.py), counted in training episodes from easy_start_episode
    # (0 = a new run, -1 = off: fully random scenes from the start). set_easy_start() replaces the four values
    # after first_places once, when the random scenes begin (the values here are only placeholders); 0, 0, 20, 0
    # is a run without an easy start (--full-random-percent 0). The run started on 2026-12-23 at 06:33 has
    # first_places 0.2, places_episodes 200 and more_looks 1 in its checkpoint and keeps them
    easy_start_episode: int = -1
    first_places: float = 0.0                # share of the random places in the first ...
    still_episodes: int = 0                  # ... still_episodes episodes; from there on it grows ...
    places_episodes: int = 400               # ... in a straight line and is 1 from this episode on
    first_looks: int = 1                     # episodes with a random look among the first 20 ...
    more_looks: float = 0.5                  # ... and more in every further 20, rounded down
    eval_offset_frames: int = 0              # evaluate this many steps before each multiple of eval_every_frames
    reward_scale: float = 1.0                # constant factor on the reward stored in replay

    # schedule (all counts are environment steps; action_repeat is 1)
    num_train_frames: int = 1_400_000
    num_seed_frames: int = 4_000             # steps before the first update (4 episodes)
    num_expl_steps: int = 4_000              # uniform-random actions for this many steps
    update_every_steps: int = 2              # one gradient update every 2 env steps (upstream DrM)
    eval_every_frames: int = 20_000
    num_eval_episodes: int = 1               # fixed scene + deterministic policy: 1 episode is exact
    eval_seed: int = 100_000                 # eval episode i resets with eval_seed + i
    # third-person video (student_rl/third_person.py) of the first episode of every Nth
    # evaluation and of the final one, in videos/; 0 = no videos. Only watches: the physics
    # and rewards are unchanged. Small, because the GPU is training.
    video_every_evals: int = 1
    video_width: int = TRAINING_VIDEO_SIZE[0]
    video_height: int = TRAINING_VIDEO_SIZE[1]
    save_every_frames: int = 10_000

    # replay
    batch_size: int = 256
    replay_buffer_size: int = 0              # 0 = as many transitions as fit in replay_ram_gb
    replay_auto: bool = False                # set by finalize(): size was derived, recompute on --resume
    replay_ram_gb: float = 8.5        #edited  from 6.4     # RAM budget for the replay buffer on the 16 GB laptop
    replay_buffer_num_workers: int = 1
    nstep: int = 3
    discount: float = 0.99

    # agent (DrM/agents/drm_mv.py, defaults from DrM/cfgs/agent/drm.yaml where they exist)
    lr: float = 8*1e-5
    feature_dim: int = 100
    hidden_dim: int = 1024
    critic_target_tau: float = 0.01
    separate_encoders: bool = False         # one conv encoder per camera instead of one shared (two cameras)
    use_bf16: bool = True                    # bf16 autocast on the image encoder only (CUDA)
    dormant_threshold: float = 0.025
    target_dormant_ratio: float = 0.2
    dormant_temp: float = 10.0
    target_lambda: float = 0.6
    lambda_temp: float = 50.0
    dormant_perturb_interval: int = 100_000
    no_perturb_tail_frames: int = 25_000     # never perturb in the last 25k steps of a run
    min_perturb_factor: float = 0.2
    max_perturb_factor: float = 0.9
    perturb_rate: float = 2.0
    stddev_type: str = "awake"
    stddev_schedule: str = "linear(1.0,0.1,500000)"  # counted from the step the agent "awakens"
    stddev_clip: float = 0.3
    expectile: float = 0.9
    dormant_log_every: int = 1000            # updates between the logging-only dormant ratios

    # dormancy diagnostics (logging only, training is identical with them off; README "Dormancy
    # diagnostics"). Runs saved before these fields existed resume with them off (Config.from_dict).
    dormancy_diagnostics: bool = True        # dormancy.csv, events.csv, picks.csv (--no-dormancy-diagnostics)
    dormancy_every_updates: int = 250        # training-batch measurements (averaged per episode)
    dormancy_taus: tuple = (0.01, 0.025, 0.05, 0.1)  # grid; plus the run's own dormant_threshold, always
    # relative paths are relative to fruit-gym/student_rl; a new run in random scenes: probe.RANDOM_PROBES (main())
    probe_path: str = "probes/probe_x02_bush_2cam.npz"
    probe_sha256: str = ""                   # set when the run starts; "" = no probe
    probe_every_frames: int = 10_000         # regular probe measurement (the first at the first update)
    perturb_dense_every: int = 10            # gradient updates between probe measurements after a perturbation ...
    perturb_dense_updates: int = 500         # ... up to this many updates after it
    perturb_tail_every: int = 250            # then every this many updates (0 = no tail) ...
    perturb_tail_updates: int = 5_000        # ... while fewer than this many updates after the perturbation

    use_tb: bool = True

    def enter_stage_2(self, episode: int, schedule: bool = True) -> None:
        """Randomised scenes from training episode `episode` on, evaluated on five of them. Where the
        scene has random scenes of its own (RANDOM_SCENES): with the easy start, and (schedule) with an
        evaluation every 100,000 steps, but 10,000 steps early: at 100,000, 200,000, ... DrM mixes random
        weights into the networks. An evaluation due at such a step runs when the episode ends: with full
        episodes just before the mixing, after an episode that ended early just after it. 10,000 steps
        earlier it is always before."""
        self.randomize_domain = True
        self.num_eval_episodes = max(self.num_eval_episodes, 5)
        self.scene = new_random_scene(self.scene)  # on the bush: with 5 natural backgrounds
        if RANDOM_SCENES[self.scene] is None:
            return
        self.easy_start_episode = int(episode)
        if schedule:
            self.eval_every_frames, self.eval_offset_frames = 100_000, 10_000

    def set_easy_start(self, percent: float, begin: int = 0) -> None:
        """The easy start ends at `percent` of the steps from step `begin` to the end of the run
        (--full-random-percent). Only for the start that begins the random scenes: the values are saved with
        the run, so a resumed or an extended run keeps its growth."""
        growth = easy_start.growth(percent, (self.num_train_frames - begin) / self.episode_limit, self.first_looks)
        self.still_episodes, self.places_episodes, self.first_looks, self.more_looks = growth

    def apply_smoke(self) -> None:
        """Tiny settings that exercise every code path (seed phase, updates, perturbation,
        evaluation, periodic and final saves) in a few minutes."""
        self.episode_limit = 100
        self.num_seed_frames = self.num_expl_steps = 300
        self.num_train_frames = 1_200
        self.eval_every_frames = self.save_every_frames = 500
        self.dormant_perturb_interval = 600
        self.no_perturb_tail_frames = 300
        self.replay_buffer_size = 5_000
        self.dormant_log_every = 50
        self.dormancy_every_updates, self.probe_every_frames = 25, 200
        self.perturb_dense_every, self.perturb_dense_updates = 10, 50
        self.perturb_tail_every, self.perturb_tail_updates = 25, 200
        self.tag = self.tag or "smoke"

    @property
    def frame_bytes(self) -> int:
        # one transition in replay: images + state + action (5) + reward + discount
        return 3 * len(self.cameras) * self.resolution ** 2 + 4 * STATE_SIZE + 4 * (5 + 1 + 1)

    def finalize(self) -> None:
        self.cameras = tuple(self.cameras)
        if self.replay_buffer_size <= 0 or self.replay_auto:
            self.replay_auto = True
            fit = int(self.replay_ram_gb * 1e9 // self.frame_bytes)
            self.replay_buffer_size = min(fit, self.num_train_frames + self.episode_limit)

    def validate(self) -> None:
        assert self.resolution == 84, "the encoder is built for 84x84 images"
        assert set(self.cameras) <= set(CAMERAS) and len(set(self.cameras)) == len(self.cameras) > 0
        assert self.reward_mode in REWARD_MODES
        assert self.scene in SCENES, f"scene must be one of {tuple(SCENES)}"
        assert self.num_seed_frames >= self.episode_limit, \
            "the seed phase must finish at least one episode (replay is written per episode)"
        assert self.num_expl_steps >= self.num_seed_frames, "random exploration should cover the seed phase"
        assert self.num_train_frames > self.num_seed_frames, "no update would ever run"
        assert self.episode_limit > self.nstep
        assert self.replay_buffer_num_workers == 1, "episodes are split across workers by index"
        assert self.replay_buffer_size >= 2 * self.episode_limit, "replay must hold several episodes"
        ram = self.replay_buffer_size * self.frame_bytes
        assert ram <= 1.05 * self.replay_ram_gb * 1e9, \
            f"replay needs {ram / 1e9:.1f} GB, over the {self.replay_ram_gb} GB budget"
        assert self.stddev_type in ("dormant", "awake", "max")
        assert self.update_every_steps >= 1 and self.eval_every_frames > 0 and self.save_every_frames > 0
        assert 0 <= self.eval_offset_frames < self.eval_every_frames
        assert 0 <= self.first_places <= 1 and 0 <= self.still_episodes <= max(0, self.places_episodes - 1)
        assert min(self.first_looks, self.more_looks, self.video_every_evals) >= 0 < min(self.video_width, self.video_height)
        if self.separate_encoders:
            assert len(self.cameras) >= 2, "separate_encoders needs two or more cameras (one encoder per camera)"
        assert self.dormant_perturb_interval % self.update_every_steps == 0, \
            "perturbation is checked on update steps only"
        assert 0 < self.dormant_threshold < 1 and 0 < self.target_dormant_ratio < 1, \
            "dormant_threshold and target_dormant_ratio must lie between 0 and 1"
        assert len(self.dormancy_taus) > 0 and all(0 < t < 1 for t in self.dormancy_taus), \
            "dormancy_taus must be thresholds between 0 and 1"
        assert min(self.dormancy_every_updates, self.probe_every_frames, self.perturb_dense_every,
                   self.perturb_dense_updates) > 0, "the dormancy diagnostics' intervals must be positive"
        assert self.perturb_tail_every >= 0, "perturb_tail_every must be >= 0 (0 = no tail)"
        if self.perturb_tail_every > 0:
            assert self.perturb_tail_updates > self.perturb_dense_updates, \
                "the tail after a perturbation must end after its dense window"
        assert self.probe_path or not self.probe_sha256, "a probe_sha256 needs its probe_path"

    def env_config(self) -> TrainEnvConfig:
        return TrainEnvConfig(
            seed=self.seed, episode_limit=self.episode_limit, cameras=self.cameras,
            resolution=self.resolution, randomize_domain=self.randomize_domain,
            reward_mode=self.reward_mode, physics_dt=self.physics_dt, scene=self.scene,
        )

    def agent_kwargs(self, obs_shape, action_shape) -> dict:
        return dict(
            obs_shape=list(obs_shape), action_shape=list(action_shape),
            lr=self.lr, feature_dim=self.feature_dim, hidden_dim=self.hidden_dim,
            critic_target_tau=self.critic_target_tau, dormant_threshold=self.dormant_threshold,
            target_dormant_ratio=self.target_dormant_ratio, dormant_temp=self.dormant_temp,
            target_lambda=self.target_lambda, lambda_temp=self.lambda_temp,
            dormant_perturb_interval=self.dormant_perturb_interval,
            min_perturb_factor=self.min_perturb_factor, max_perturb_factor=self.max_perturb_factor,
            perturb_rate=self.perturb_rate, num_expl_steps=self.num_expl_steps,
            stddev_type=self.stddev_type, stddev_schedule=self.stddev_schedule,
            stddev_clip=self.stddev_clip, expectile=self.expectile, use_tb=self.use_tb,
            n_cams=len(self.cameras), state_dim=STATE_SIZE, use_bf16=self.use_bf16,
            dormant_log_every=self.dormant_log_every, separate_encoders=self.separate_encoders,
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cameras"] = list(self.cameras)
        d["dormancy_taus"] = list(self.dormancy_taus)
        if not self.randomize_domain:  # not part of a stage-1 run
            for name in STAGE_2_FIELDS:
                del d[name]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        names = {f.name for f in fields(cls)}
        d = {"scene": "original", **d}  # saved before the scene option: those runs used the original scene
        if "dormancy_diagnostics" not in d:  # saved before the dormancy diagnostics: they stay off, no probe
            d = {"dormancy_diagnostics": False, "probe_path": "", "probe_sha256": "", **d}
        cfg = cls(**{k: v for k, v in d.items() if k in names})
        cfg.cameras = tuple(cfg.cameras)
        cfg.dormancy_taus = tuple(float(t) for t in cfg.dormancy_taus)
        return cfg


def _dormancy_diag():
    """DrM/agents/dormancy_diag.py (the dormancy measurements), imported by runs that measure dormancy."""
    from DrM.agents import dormancy_diag
    return dormancy_diag


def _dormancy_diag_importable() -> bool:
    """Whether the measurements import, asked by main() before the resume trim. The Workspace's own import
    then gives the same result: a module that loaded stays in sys.modules, a failed import fails again."""
    try:
        _dormancy_diag()
    except Exception:  # noqa: BLE001 - the Workspace reports it (a 'setup' diag_error row)
        return False
    return True


def _as_device_tensor(x, device, dtype) -> torch.Tensor:
    """A probe array (numpy or torch) as a tensor on the agent's device."""
    t = x if isinstance(x, torch.Tensor) else torch.as_tensor(np.ascontiguousarray(x))
    return t.to(device=device, dtype=dtype)


# ============================================================
# Workspace
# ============================================================

class Workspace:
    def __init__(self, cfg: Config, run_dir: Path, purge_step: int | None = None, live: bool = False,
                 probe: dict | None = None, probe_note: str | None = None):
        self.cfg = cfg
        self.run_dir = run_dir
        self.reward_terms = (REWARD_TERMS + (HYBRID_TERMS if cfg.reward_mode == "hybrid" else ())
                             + (TASK_RECORD_TERMS if cfg.reward_mode == "potential_v3pro" else ()))
        self.device = checkpointing.default_device() if cfg.device == "cuda" else torch.device(cfg.device)
        utils.set_seed_everywhere(cfg.seed)

        self.env_cfg = cfg.env_config()
        self.env = FruitGymWrapper(make_train_env(self.env_cfg), cfg.cameras, cfg.reward_scale)
        obs_spec = self.env.observation_spec()
        action_spec = self.env.action_spec()

        data_specs = (
            obs_spec,
            self.env.observation_sensor_spec(),
            action_spec,
            specs.Array((1,), np.float32, "reward"),
            specs.Array((1,), np.float32, "discount"),
        )
        buffer_dir = run_dir / "buffer"
        self.replay_storage = ReplayBufferStorage(data_specs, buffer_dir)
        # save_snapshot=True keeps the episode files so --resume can reload them; each run has
        # its own buffer/ directory, so a fresh run never sees another run's episodes.
        self.replay_loader, _ = make_replay_loader(
            buffer_dir, cfg.replay_buffer_size, cfg.batch_size, cfg.replay_buffer_num_workers,
            True, cfg.nstep, cfg.discount,
        )
        self._replay_iter = None

        self.logger = Logger(run_dir, use_tb=cfg.use_tb, use_wandb=False, purge_step=purge_step)
        self.agent = checkpointing.build_agent(cfg.agent_kwargs(obs_spec.shape, action_spec.shape), self.device)
        self.agent.perturb_stop_step = cfg.num_train_frames - cfg.no_perturb_tail_frames

        self.meta = {
            "cfg": cfg.to_dict(),
            "cameras": list(cfg.cameras),
            "env_config": self.env_cfg.to_dict(),
            "env_kwargs": self.env_cfg.env_kwargs(),
            "env_fingerprint": environment_fingerprint(self.env.env),
            "eval_protocol": self.eval_protocol(),
            "obs_layout": "uint8 CHW, cameras concatenated on the channel axis in 'cameras' order",
            "state_keys": list(STATE_KEYS),
        }
        self.global_step = 0
        self.global_episode = 0
        self.best_score = [-math.inf, -math.inf, -math.inf]  # see evaluate()
        self.next_eval = self._next_eval()
        self.next_save = cfg.save_every_frames
        self.time_offset = 0.0
        self.timer = utils.Timer()
        self.seed_rng = np.random.default_rng([cfg.seed, 0])
        # randomised runs: scenes.csv (student_rl/scene_log.py) and the facts of the current training scene
        self.scene_log = scene_log.SceneLog(run_dir) if cfg.randomize_domain else None
        self.train_scene: dict = {}
        self.eval_log = scene_log.SceneLog(run_dir, scene_log.EVAL_FILE, scene_log.EVAL_COLUMNS + self.reward_terms)
        self._last_video_warning = None
        # live third-person window, opened and closed by typing "v" in the training terminal (or
        # --live); it only watches and is not part of the configuration or the checkpoints
        self.live = LiveView(f"Fruit Gym training - {run_dir.name}", (cfg.video_width, cfg.video_height))
        self._live_start_open = live
        # dormancy diagnostics (logging only; README "Dormancy diagnostics"). probe: the run's probe as
        # main() loaded it (run_dir/probe.npz) or None; probe_note: its status for events.csv. With
        # cfg.dormancy_diagnostics off (every run from before the option) nothing of it runs and no
        # file is created.
        self.diag = None
        if cfg.dormancy_diagnostics:
            self._diag_setup(probe, probe_note)

    # ---------------------------------------------------------------- helpers
    @property
    def replay_iter(self):
        if self._replay_iter is None:
            self._replay_iter = iter(self.replay_loader)
        return self._replay_iter

    def total_time(self) -> float:
        return self.time_offset + self.timer.total_time()

    def _reset_train(self):
        # Every training reset gets its own seed, so evaluation resets (fixed seeds) never
        # change the sequence of training scenes.
        cfg = self.cfg
        if cfg.randomize_domain and cfg.easy_start_episode >= 0:
            # seeds from 1,000,000 on: the evaluations and the final test use smaller ones
            seed = int(self.seed_rng.integers(1_000_000, 2**31 - 1))
            time_step = self.env.reset(seed=seed, options=easy_start.scene_options(
                self.global_episode - cfg.easy_start_episode, seed=cfg.seed, first_places=cfg.first_places,
                still_episodes=cfg.still_episodes, places_episodes=cfg.places_episodes, first_looks=cfg.first_looks,
                more_looks=cfg.more_looks, backgrounds=easy_start.backgrounds_of(self.env.env)))
        else:
            seed = int(self.seed_rng.integers(2**31 - 1))
            time_step = self.env.reset(seed=seed)
        if self.scene_log is not None:
            self.train_scene = scene_log.scene_facts(self.env.env, seed)
        if self.diag is not None:  # picks.csv counts from the reset info
            self._diag_guard("picks", self.train_picks.start, time_step.info)
        return time_step

    def _act(self, time_step, eval_mode: bool):
        with torch.no_grad(), utils.eval_mode(self.agent):
            return self.agent.act(time_step.observation, self.global_step, eval_mode=eval_mode,
                                  obs_sensor=time_step.observation_sensor)

    def check_rendering(self) -> None:
        """Warn loudly if MuJoCo renders on the integrated GPU (about 175 ms instead of 2 ms per frame)."""
        try:
            viewer = self.env.env.unwrapped.mujoco_renderer._get_viewer("rgb_array")
            viewer.make_context_current()
            from OpenGL.GL import GL_RENDERER, glGetString
            name = (glGetString(GL_RENDERER) or b"?").decode()
        except Exception as exc:  # noqa: BLE001 - diagnostics only
            name = f"unknown ({exc})"
        unwrapped = self.env.env.unwrapped
        t0 = time.perf_counter()
        for cam in self.cfg.cameras:
            unwrapped._render_camera(cam)
        ms = (time.perf_counter() - t0) * 1e3 / len(self.cfg.cameras)
        print(f"rendering on: {name} ({ms:.1f} ms per camera)")
        if "NVIDIA" not in name.upper() or ms > 20:
            print("WARNING: MuJoCo is not rendering on the NVIDIA GPU. Set python.exe to 'High performance' "
                  "in Windows Settings > System > Display > Graphics.")

    # ---------------------------------------------------------------- saving
    def save(self, path: Path | None = None) -> None:
        checkpointing.save_checkpoint(
            path or self.run_dir / "checkpoint.pt",
            step=self.global_step, episode=self.global_episode, agent=self.agent, meta=self.meta,
            extra={"best_score": self.best_score, "total_time": self.total_time(),
                   "next_eval": self.next_eval, "next_save": self.next_save},
        )

    def eval_protocol(self) -> dict:
        """What an evaluation score means; best.pt is only compared within one protocol."""
        cfg = self.cfg
        own_scenes = RANDOM_SCENES[cfg.scene] if cfg.randomize_domain else None
        return {"randomize_domain": cfg.randomize_domain, "num_eval_episodes": cfg.num_eval_episodes,
                **({"random_scenes": own_scenes, "score": "ripe picks first"} if own_scenes else {}),
                "eval_seed": cfg.eval_seed, "episode_limit": cfg.episode_limit,
                "reward_mode": cfg.reward_mode, "cameras": list(cfg.cameras), "physics_dt": cfg.physics_dt,
                # the return in the score (its third entry); scores of runs from before this
                # definition summed the raw environment reward and are archived, not compared
                "episode_reward": EPISODE_REWARD_DEFINITION}

    def load(self) -> None:
        ckpt = checkpointing.load_checkpoint(self.run_dir / "checkpoint.pt", self.agent, self.device)
        self.global_step, self.global_episode = ckpt["step"], ckpt["episode"]
        self.time_offset = float(ckpt.get("total_time", 0.0))
        # pending evaluations/saves (e.g. after Ctrl+C) still run; never at the step just restored
        self.next_eval = max(int(ckpt.get("next_eval", self.cfg.eval_every_frames)), self.global_step + 1)
        self.next_save = max(int(ckpt.get("next_save", self.cfg.save_every_frames)), self.global_step + 1)
        self.best_score = self._load_best(list(ckpt.get("best_score", [-math.inf] * 3)),
                                          ckpt.get("meta", {}).get("eval_protocol"))
        # new streams after a resume: do not replay the original run's scenes or noise
        utils.set_seed_everywhere(self.cfg.seed + self.global_step)
        self.seed_rng = np.random.default_rng([self.cfg.seed, self.global_episode])
        if self.diag is not None:
            self._diag_resumed()

    def _load_best(self, fallback: list, fallback_protocol: dict | None = None) -> list:
        """Best score to beat after a resume. fallback/fallback_protocol: the score stored in the
        checkpoint and the protocol it was saved under (used when best.json is missing or unreadable)."""
        best_json, best_pt = self.run_dir / "best.json", self.run_dir / "best.pt"
        try:
            record = json.loads(best_json.read_text()) if best_json.is_file() else None
        except json.JSONDecodeError:
            record = None
        current = self.eval_protocol()
        mode = getattr(getattr(self, "cfg", None), "reward_mode", None)
        if record is not None and _same_protocol(record.get("protocol"), current, mode):
            return list(record["score"])
        if record is None and not best_pt.is_file():
            return fallback if _same_protocol(fallback_protocol, current, mode) else [-math.inf] * 3
        if record is None:  # best.json missing or unreadable: best.pt records its own protocol
            try:
                saved = torch.load(best_pt, map_location="cpu", weights_only=True)
                if _same_protocol(saved.get("meta", {}).get("eval_protocol"), current, mode):
                    return list(saved["best_score"])
            except Exception:  # noqa: BLE001 - unreadable: archived below
                pass
        # the evaluation protocol changed (e.g. stage 2: randomized scenes, 5 episodes): keep the old
        # best under another name and start a new best for the new protocol
        stamp = f"before_step{self.global_step}"
        for path in (best_pt, best_json):
            if path.is_file():
                path.replace(path.with_name(f"{path.stem}_{stamp}{path.suffix}"))
        print(f"evaluation protocol changed: previous best kept as best_{stamp}.pt")
        return [-math.inf] * 3

    # ---------------------------------------------------------------- evaluation videos
    # A video only watches the evaluation: any failure (no OpenCV, a full disk, a GPU error)
    # is reported and the evaluation and the training go on without it.
    def _eval_video_path(self, final: bool) -> Path | None:
        every = self.cfg.video_every_evals
        if every <= 0:
            return None
        # evaluate() runs before next_eval advances, so next_eval / eval_every is the evaluation's number
        number = (self.next_eval + getattr(self.cfg, "eval_offset_frames", 0)) // self.cfg.eval_every_frames
        if not final and number % every:
            return None
        return self.run_dir / "videos" / f"eval_step{self.global_step:08d}.mp4"

    def _video_warning(self, exc: Exception) -> None:
        message = f"{type(exc).__name__}: {exc}"
        if message != self._last_video_warning:  # do not repeat the same warning every evaluation
            print(f"warning: evaluation video skipped ({message})")
            self._last_video_warning = message

    def _start_video(self, path: Path):
        try:
            from student_rl.third_person import EpisodeVideo
            return EpisodeVideo(self.env.env, path, (self.cfg.video_width, self.cfg.video_height))
        except Exception as exc:  # noqa: BLE001
            self._video_warning(exc)
            return None

    def _ripe_present(self) -> int:
        """Ripe fruit of the current scene at its start (red_blocks loses the picked ones); 0 if not known."""
        return len(getattr(self.env.env.unwrapped, "ripe_ids", None) or ())

    def _eval_caption(self, length: int, ret: float, info: dict) -> str:
        return (f"eval at train step {self.global_step:,} | t {length} | reward {ret:.1f} | "
                f"ripe {int(info.get('ripe_fruits_picked', 0))}/{self._ripe_present()} | "
                f"unripe {int(info.get('unripe_fruits_picked', 0))}")

    def _capture(self, video, length: int, ret: float, info: dict):
        try:
            self._live(lambda: "", frame=video.capture(self._eval_caption(length, ret, info)))
            return video
        except Exception as exc:  # noqa: BLE001
            self._video_warning(exc)
            self._close_video(video)
            return None

    def _close_video(self, video) -> None:
        try:
            video.close()
        except Exception as exc:  # noqa: BLE001
            self._video_warning(exc)

    # ---------------------------------------------------------------- live window
    def _live(self, caption, frame=None) -> None:
        """Feed the live window if it is open: a frame rendered anyway (an evaluation video's) or a
        render of the current state. `caption` is a function, so nothing is formatted while the
        window is closed. Watching never stops training: an error closes the window."""
        try:
            if not self.live.poll():
                return
            if frame is not None:
                self.live.show(frame)
            else:
                self.live.update(self.env.env, caption())
        except Exception as exc:  # noqa: BLE001
            print(f"warning: live view closed ({type(exc).__name__}: {exc})")
            try:
                self.live.close(announce=False)
            except Exception:  # noqa: BLE001
                pass

    def _train_caption(self, ep: dict, info: dict) -> str:
        return (f"train step {self.global_step:,} | episode {self.global_episode + 1} | t {ep['steps']} | "
                f"reward {ep['ret']:.1f} | ripe {int(info.get('ripe_fruits_picked', 0))}/{self._ripe_present()} | "
                f"unripe {int(info.get('unripe_fruits_picked', 0))}")

    # ---------------------------------------------------------------- evaluation
    def evaluate(self, final: bool = False) -> None:
        cfg = self.cfg
        video_path = self._eval_video_path(final)
        rows, present = [], 0  # present: ripe fruit of all scenes at their start
        picks, pick_rows = (diagnostics_log.Picks() if self.diag is not None else None), []  # picks.csv
        scene_rows, eval_rows = [], []  # scenes.csv, eval_episodes.csv
        for i in range(cfg.num_eval_episodes):
            time_step = self.env.reset(seed=cfg.eval_seed + i)
            present += self._ripe_present()
            scene = scene_log.scene_facts(self.env.env, cfg.eval_seed + i) if self.scene_log is not None else {}
            if picks is not None:
                self._diag_guard("picks", picks.start, time_step.info)
            video = self._start_video(video_path) if i == 0 and video_path is not None else None
            ret, raw_ret, length, terms = 0.0, 0.0, 0, defaultdict(float)
            try:
                if video is not None:
                    video = self._capture(video, length, ret, time_step.info)
                while not time_step.last():
                    time_step = self.env.step(self._act(time_step, eval_mode=True))
                    ret += task_reward(time_step.raw_reward, time_step.info)
                    raw_ret += time_step.raw_reward
                    length += 1
                    self._add_terms(terms, time_step.info)
                    if picks is not None:
                        self._diag_guard("picks", picks.step, time_step.info, self.global_step, length)
                    if video is not None:
                        video = self._capture(video, length, ret, time_step.info)
                    else:
                        self._live(lambda: self._eval_caption(length, ret, time_step.info))
            finally:
                if video is not None:
                    self._close_video(video)
            info = time_step.info
            rows.append((float(info.get("success", False)), float(info.get("ripe_fruits_picked", 0)),
                         float(info.get("unripe_fruits_picked", 0)), ret, raw_ret, length))
            scene_rows.append(self._scene_row(scene, "eval", i, length, info))
            eval_rows.append({"frame": self.global_step, "episode": i, "seed": cfg.eval_seed + i,
                              "success": int(rows[-1][0]), "ripe_picked": int(rows[-1][1]),
                              "unripe_picked": int(rows[-1][2]), "episode_reward": ret, "raw_episode_reward": raw_ret,
                              "episode_length": length, **{k: terms.get(k, 0.0) for k in self.reward_terms}})
            if picks is not None:
                pick_rows += picks.take("eval", i)
        success, ripe, unripe, ret, raw_ret, length = (float(np.mean(col)) for col in zip(*rows))
        with self.logger.log_and_dump_ctx(self.global_step, ty="eval") as log:
            log("success_rate", success)
            log("ripe_fruits_picked", ripe)
            log("ripe_fruits_picked_percent", picked_percent(sum(row[1] for row in rows), present))
            log("unripe_fruits_picked", unripe)
            log("episode_reward", ret)          # sum of task_reward (student_rl/returns.py)
            log("raw_episode_reward", raw_ret)  # sum of the environment reward as returned
            log("episode_length", length)
            log("episode", self.global_episode)
            log("step", self.global_step)
            log("total_time", self.total_time())
        if pick_rows:  # after eval.csv's row: an interrupted evaluation writes nothing
            self._diag_guard("picks", self.diag.write, "picks", pick_rows)
        self.eval_log.write(eval_rows)
        if self.scene_log is not None:
            self.scene_log.write(scene_rows)
        score = [success, ripe, ret]
        if "score" in self.eval_protocol():
            # random scenes have 2 or more ripe fruit (7 on average): one lucky scene with 2 must not
            # beat many picks
            score = [ripe, success, ret]
        if score > self.best_score:
            try:
                checkpointing.save_checkpoint(
                    self.run_dir / "best.pt", step=self.global_step, episode=self.global_episode,
                    agent=self.agent, meta=self.meta, extra={"best_score": score}, optimizers=False)
                record = {"score": score, "step": self.global_step, "protocol": self.eval_protocol()}
                tmp = self.run_dir / "best.json.tmp"
                tmp.write_text(json.dumps(record))
                tmp.replace(self.run_dir / "best.json")
                self.best_score = score  # only once best.pt and best.json are on disk
            except OSError as exc:  # e.g. best.pt held open by an evaluator: never stop training for it
                print(f"warning: could not update best.pt ({exc})")

    # ---------------------------------------------------------------- training
    def _new_episode(self) -> dict:
        return {"ret": 0.0, "raw_ret": 0.0, "steps": 0, "env_s": 0.0, "act_s": 0.0, "update_s": 0.0, "updates": 0,
                "terms": defaultdict(float), "metrics": defaultdict(float)}

    def _add_terms(self, terms: dict, info: dict) -> None:
        for k in self.reward_terms:
            if k in info:
                terms[k] += float(info[k])

    def _scene_row(self, scene: dict, split: str, episode: int, steps: int, info: dict) -> dict:
        return {**scene, "frame": self.global_step, "split": split, "episode": episode, "steps": steps,
                "ripe_picked": int(info.get("ripe_fruits_picked", 0)),
                "unripe_picked": int(info.get("unripe_fruits_picked", 0))}

    def _log_episode(self, ep: dict, time_step) -> None:
        elapsed, _ = self.timer.reset()
        info = time_step.info
        with self.logger.log_and_dump_ctx(self.global_step, ty="train") as log:
            log("episode_reward", ep["ret"])          # sum of task_reward (student_rl/returns.py)
            log("raw_episode_reward", ep["raw_ret"])  # sum of the environment reward as returned (not scaled)
            log("episode_length", ep["steps"])
            log("success", float(info.get("success", False)))
            log("ripe_fruits_picked", float(info.get("ripe_fruits_picked", 0)))
            log("ripe_fruits_picked_percent", picked_percent(info.get("ripe_fruits_picked", 0), self._ripe_present()))
            log("unripe_fruits_picked", float(info.get("unripe_fruits_picked", 0)))
            log("episode", self.global_episode)
            log("step", self.global_step)
            log("buffer_size", min(len(self.replay_storage), self.cfg.replay_buffer_size))  # what replay holds
            log("fps", ep["steps"] / max(elapsed, 1e-9))
            log("total_time", self.total_time())
            log("env_ms", 1e3 * ep["env_s"] / max(1, ep["steps"]))
            log("act_ms", 1e3 * ep["act_s"] / max(1, ep["steps"]))
            log("update_ms", 1e3 * ep["update_s"] / ep["updates"] if ep["updates"] else math.nan)
            for k in self.reward_terms:
                log(k, ep["terms"].get(k, 0.0))
            for k in AGENT_METRICS:  # per-episode means (awaken_step: latest value); NaN before the first update
                if not ep["updates"]:
                    log(k, math.nan)
                else:
                    log(k, ep["metrics"][k] if k == "awaken_step" else ep["metrics"][k] / ep["updates"])
        if self.scene_log is not None:
            self.scene_log.write([self._scene_row(self.train_scene, "train", self.global_episode, ep["steps"], info)])
        if self.diag is not None:  # after train.csv's row (an error inside its `with` would discard that row)
            self._diag_episode_end()

    def train(self) -> None:
        cfg = self.cfg
        if self.diag is not None and not self._resumed:
            self._diag_status("start")
        ep = self._new_episode()
        time_step = self._reset_train()
        self.replay_storage.add(time_step)
        self.check_rendering()
        print(f"live view: type {self.live.key} in this terminal to open or close a window showing the arm "
              "(about 15 ms per step, ~10% slower, while it is open)")
        if self._live_start_open:
            try:
                self.live.open()
            except Exception as exc:  # noqa: BLE001
                print(f"warning: live view not available ({type(exc).__name__}: {exc})")
        self.timer.reset()  # start-up and the rendering check are not part of the first episode's fps

        while self.global_step < cfg.num_train_frames:
            if time_step.last():
                self.global_episode += 1
                self._log_episode(ep, time_step)
                # evaluate before saving, so the checkpoint carries the current best score; advance the
                # thresholds first, so the saved checkpoint records the next pending save/eval
                if self.global_step >= self.next_eval:
                    self.evaluate()  # if interrupted, next_eval is unchanged and the evaluation reruns on resume
                    self.next_eval = self._next_eval()
                if self.global_step >= self.next_save:
                    self.next_save = self._next_multiple(cfg.save_every_frames)
                    self.save()
                self.timer.reset()  # keep evaluation/saving time out of the next episode's fps
                time_step = self._reset_train()
                self.replay_storage.add(time_step)
                ep = self._new_episode()

            t0 = time.perf_counter()
            action = self._act(time_step, eval_mode=False)
            t1 = time.perf_counter()
            ep["act_s"] += t1 - t0

            if self.global_step >= cfg.num_seed_frames and self.global_step % cfg.update_every_steps == 0:
                if self.diag is not None:  # the diagnostics count as update time (update_ms, fps), never env_ms
                    self._diag_before_update()
                metrics = self.agent.update(self.replay_iter, self.global_step)
                if self.diag is not None:
                    self._diag_after_update()
                t2 = time.perf_counter()
                ep["update_s"] += t2 - t1
                ep["updates"] += 1
                for k in AGENT_METRICS:
                    value = float(metrics.get(k, math.nan))
                    if k == "awaken_step":
                        ep["metrics"][k] = value
                    else:
                        ep["metrics"][k] += value
                t1 = t2

            time_step = self.env.step(action)
            ep["env_s"] += time.perf_counter() - t1
            ep["ret"] += task_reward(time_step.raw_reward, time_step.info)
            ep["raw_ret"] += time_step.raw_reward
            ep["steps"] += 1
            self._add_terms(ep["terms"], time_step.info)
            self.global_step += 1
            self.replay_storage.add(time_step)
            if self.diag is not None:
                self._diag_guard("picks", self.train_picks.step, time_step.info, self.global_step, ep["steps"])
            self._live(lambda: self._train_caption(ep, time_step.info))

        if time_step.last():  # an episode that ended exactly at the last step
            self.global_episode += 1
            self._log_episode(ep, time_step)
        if self.diag is not None and self._probe_on():  # the last probe: the weights evaluated and saved below
            self._diag_guard("probe", self._probe_now, "regular")
        print(f"training finished at step {self.global_step}; now the last evaluation, then saving. Please wait: with "
              f"{cfg.num_eval_episodes} scene(s) this takes up to {3.4 * cfg.num_eval_episodes:.0f} minutes without a new line")
        self.next_eval = self._next_eval()
        self.next_save = self._next_multiple(cfg.save_every_frames)
        self.evaluate(final=True)
        self.save()

    def _next_multiple(self, every: int) -> int:
        return (self.global_step // every + 1) * every

    def _next_eval(self) -> int:
        """The next evaluation: eval_offset_frames before a multiple of eval_every_frames."""
        every, offset = self.cfg.eval_every_frames, self.cfg.eval_offset_frames
        return ((self.global_step + offset) // every + 1) * every - offset

    # ---------------------------------------------------------------- dormancy diagnostics
    # Logging only (README "Dormancy diagnostics"). The measurements (DrM/agents/dormancy_diag.py) use
    # no random numbers and change nothing in the agent, so training is identical with them on or off.
    # Every step is guarded: a failure switches that diagnostic off for the rest of the process (one
    # warning, one events.csv row) and never stops training. No file I/O happens inside agent.update().
    def _diag_setup(self, probe, probe_note) -> None:
        cfg, agent = self.cfg, self.agent
        try:
            self.diag = diagnostics_log.DiagnosticsLog(self.run_dir)
        except Exception as exc:  # noqa: BLE001 - logging only: the run starts without the diagnostics
            print(f"warning: dormancy diagnostics off for this process ({diagnostics_log.error_text(exc)})")
            return
        self.diag_taus = diagnostics_log.dormancy_taus(cfg.dormancy_taus, cfg.dormant_threshold)
        points = diagnostics_log.after_perturb_points(cfg.perturb_dense_every, cfg.perturb_dense_updates,
                                                     cfg.perturb_tail_every, cfg.perturb_tail_updates)
        self._after_perturb, self._after_perturb_last = frozenset(points), max(points, default=0)
        self.next_probe = cfg.num_seed_frames  # the first probe at the first update
        self.awake = agent.awaken_step is not None
        self.since_perturb = None  # gradient updates since the last perturbation, while its window runs
        self.episode_means = diagnostics_log.EpisodeMeans()
        self.train_picks = diagnostics_log.Picks()
        self._diag_off = set()  # trainer-side diagnostics switched off after a failure
        self._diag_pending, self._diag_states = [], []  # built by the perturbation hook inside agent.update()
        self._drm_state_step = None  # step of the last drm_state event
        self._agent_error = None  # the last agent.diag_error reported
        self._hook_error = None  # the perturbation hook's own failure (agent.diag_error can be overwritten)
        # failures here, before load() restores the step: written after the start/resume row (_diag_status)
        self._setup_errors = []
        self._nan_reported = False
        self._resumed = False
        self._dd = self.probe = self.probe_size = None
        self.probe_note = probe_note or ("no probe" if probe is None
                                         else f"{cfg.probe_path} sha256 {cfg.probe_sha256[:12]}")
        try:
            self._dd = _dormancy_diag()
            agent.diag_every = cfg.dormancy_every_updates
            agent.diag_fn = partial(self._dd.measure, agent, taus=self.diag_taus)
        except Exception as exc:  # noqa: BLE001 - logging only
            error = diagnostics_log.error_text(exc)
            self.probe_note = f"no probe: the diagnostics could not start ({error})"
            self._diag_disable("setup", f"setup: {error}", defer=True)
            return
        if probe is not None:
            try:  # moved to the agent's device once
                self.probe = {key: _as_device_tensor(probe[key], self.device, dtype) for key, dtype in
                              (("observation", torch.uint8), ("observation_sensor", torch.float32),
                               ("action", torch.float32))}
                self.probe_size = int(self.probe["observation"].shape[0])
                agent.perturb_hook = self._perturb_hook
            except Exception as exc:  # noqa: BLE001 - logging only
                self.probe = self.probe_size = None
                error = diagnostics_log.error_text(exc)
                self.probe_note = f"no probe: it could not be moved to {self.device} ({error})"
                self._diag_disable("probe", f"probe: {error}", defer=True)

    def _diag_guard(self, name: str, fn, *args):
        """fn(*args) as diagnostic `name`; a failure switches that diagnostic off, never training."""
        if name in self._diag_off:
            return None
        try:
            return fn(*args)
        except Exception as exc:  # noqa: BLE001 - logging only: never stops or changes training
            self._diag_disable(name, f"{name}: {diagnostics_log.error_text(exc)}")
            return None

    def _diag_disable(self, name: str, message: str, defer: bool = False) -> None:
        """Switch diagnostic `name` off: one warning and one diag_error row. defer: a failure while the
        Workspace starts, before load() restores the step; its row follows the start/resume row."""
        off = ("train", "probe") if name == "setup" else (name,)
        self._diag_off.update(off)
        if "train" in off:
            self.agent.diag_fn = None
        if "probe" in off:
            self.agent.perturb_hook = None
        if name == "events":
            self.since_perturb = None  # no longer counted: no window after a perturbation
        what = {"setup": "the dormancy measurements are", "train": "the training-batch measurements are",
                "probe": "the probe measurements are", "picks": "picks.csv is",
                "events": "the perturb/awaken events are"}.get(name, f"{name} is")
        print(f"warning: dormancy diagnostics: {message}; {what} off for the rest of this process "
              "(training goes on)")
        if defer:
            self._setup_errors.append(message)
        else:
            self.diag.event(self.global_step, "diag_error", note=message)

    def _probe_on(self) -> bool:
        return self.probe is not None and "probe" not in self._diag_off

    def _diag_status(self, event: str) -> None:
        """events.csv 'start' (new run, step 0) or 'resume' (step R): the probe in use; then a diag_error
        row, at the same step, for each diagnostic that could not start in this process."""
        self.diag.event(self.global_step, event, value=self.probe_size, note=self.probe_note)
        errors, self._setup_errors = self._setup_errors, []
        for message in errors:
            self.diag.event(self.global_step, "diag_error", note=message)

    def _diag_resumed(self) -> None:
        """End of load(): the schedule state of the resumed process."""
        cfg, agent = self.cfg, self.agent
        self._resumed = True
        # a probe at the resumed step (dropped by trim_for_resume) is measured again on the same weights
        self.next_probe = diagnostics_log.next_probe_after_resume(self.global_step, cfg.num_seed_frames,
                                                                  cfg.probe_every_frames)
        self.awake = agent.awaken_step is not None  # never a second awaken row
        self.since_perturb = None  # a window after a perturbation that the resume cut is not continued
        self._diag_status("resume")
        if self.awake and agent.awaken_step >= self.global_step:
            # a checkpoint saved in the middle of step R (Ctrl+C), after the update at R that awakened the
            # agent: the trim dropped that update's awaken row, and the restored dormant_ratio is the ratio
            # that triggered it (a regular checkpoint at R comes before the update at R)
            self.diag.event(agent.awaken_step, "awaken", aux=float(agent.dormant_ratio))

    def _probe_rows(self, step: int, phase: str, since) -> list:
        with torch.no_grad():
            rows = self._dd.measure_probe(self.agent, self.probe, self.diag_taus, chunk=self.cfg.batch_size)
        return diagnostics_log.dormancy_rows(rows, step, "probe", phase, since, 1)

    def _drm_state(self, step: int) -> tuple:
        """(step, beta, sigma): DrM's actor ratio of the latest update's batch and the noise std now."""
        return int(step), float(self.agent.dormant_ratio), float(self.agent.stddev(step))

    def _perturb_hook(self, phase: str, step: int) -> None:
        """agent.perturb_hook, inside agent.update() right before ("pre") and after ("post") the
        perturbation. It only builds rows; they are written after the update."""
        try:
            name, since = {"pre": ("pre_perturb", None), "post": ("post_perturb", 0)}[phase]
            if self._probe_on():
                self._diag_pending += self._probe_rows(step, name, since)
                self._diag_states.append(self._drm_state(step))
        except Exception as exc:  # noqa: BLE001 - re-raised: agent._call_diag switches the hook off. Its message
            # is kept here too: a diag_fn failure later in the same update overwrites agent.diag_error
            self._hook_error = f"perturb_hook: {diagnostics_log.error_text(exc)}"
            raise

    def _probe_now(self, phase: str, since=None) -> None:
        """A probe measurement outside agent.update(), written at once."""
        step = self.global_step
        self._write_probe(self._probe_rows(step, phase, since), [self._drm_state(step)])

    def _write_probe(self, rows: list, states: list) -> None:
        self._check_nan(rows, "probe")
        self.diag.write("dormancy", rows)
        for step, beta, sigma in states:  # one drm_state row per step with a probe measurement
            if step != self._drm_state_step:
                self._drm_state_step = step
                self.diag.event(step, "drm_state", value=beta, aux=sigma)

    def _check_nan(self, rows: list, source: str) -> None:
        if self._nan_reported:
            return
        row = diagnostics_log.first_nan(rows)
        if row is not None:  # the first NaN ratio of the process
            self._nan_reported = True
            where = f"{row['network']}/{row['part']}/{row['layer']}"
            print(f"warning: dormancy diagnostics: NaN dormant ratio at step {self.global_step} ({source} source, "
                  f"{where}, tau {row['tau']}): an activation is not finite")
            self.diag.event(self.global_step, "diag_nan", value=row["tau"], note=f"{source}: {where}")

    def _add_train_rows(self, rows: list) -> None:
        self._check_nan(rows, "train")
        self.episode_means.add(rows)

    def _diag_before_update(self) -> None:
        """The regular probe, before agent.update(): the weights evaluated and saved at this step."""
        if self._probe_on() and self.global_step >= self.next_probe:
            self.next_probe = diagnostics_log.next_probe_step(self.global_step, self.cfg.probe_every_frames)
            self._diag_guard("probe", self._probe_now, "regular")

    def _diag_after_update(self) -> None:
        agent = self.agent
        # the training-batch measurement of this update (every dormancy_every_updates updates)
        rows, agent.last_train_diag = getattr(agent, "last_train_diag", None), None
        if rows:
            self._diag_guard("train", self._add_train_rows, rows)
        # the probe rows the perturbation hook built during the update
        pending, states, self._diag_pending, self._diag_states = self._diag_pending, self._diag_states, [], []
        if pending or states:
            self._diag_guard("probe", self._write_probe, pending, states)
        self._diag_guard("events", self._track_perturbation)
        if self.since_perturb in self._after_perturb and self._probe_on():  # the window after a perturbation
            self._diag_guard("probe", self._probe_now, "after_perturb", self.since_perturb)
        if self.since_perturb is not None and self.since_perturb >= self._after_perturb_last:
            self.since_perturb = None
        self._diag_guard("events", self._track_awakening)
        self._report_agent_errors()

    def _track_perturbation(self) -> None:
        last = getattr(self.agent, "last_perturb", None)
        if last and int(last["step"]) == self.global_step:  # this update perturbed, then took one gradient step
            self.diag.event(last["step"], "perturb", value=last["factor"], aux=last["beta"])
            self.since_perturb = 1
        elif self.since_perturb is not None:
            self.since_perturb += 1

    def _track_awakening(self) -> None:
        if not self.awake and self.agent.awaken_step is not None:
            self.awake = True
            self.diag.event(self.agent.awaken_step, "awaken", aux=float(self.agent.dormant_ratio))

    def _report_agent_errors(self) -> None:
        """A measurement that raised inside agent.update() (agent._call_diag switched it off): one warning
        and one diag_error row each. agent.diag_error holds only the latest message, so a perturbation
        hook that failed before diag_fn failed in the same update is reported from the hook's own record."""
        error = getattr(self.agent, "diag_error", None)
        if self._probe_on() and getattr(self.agent, "perturb_hook", None) is None:
            self._diag_off.add("probe")  # the perturbation hook failed: no probe measurements from now on
            if not (error or "").startswith("perturb_hook:"):  # its message was overwritten
                self._agent_failure(self._hook_error or "perturb_hook: switched off inside agent.update() (its "
                                    "message was overwritten by a later failure in the same update)")
        if error is not None and error != self._agent_error:
            self._agent_error = error
            self._agent_failure(error)

    def _agent_failure(self, message: str) -> None:
        print(f"warning: dormancy diagnostics: {message}; it is off for the rest of this process "
              "(training goes on)")
        self.diag.event(self.global_step, "diag_error", note=message)

    def _diag_episode_end(self) -> None:
        """After train.csv's row: the episode's training-source means and its picks."""
        means, self.episode_means = self.episode_means, diagnostics_log.EpisodeMeans()
        step, episode = self.global_step, self.global_episode
        self._diag_guard("train", lambda: self.diag.write("dormancy", means.rows(step)))
        self._diag_guard("picks", lambda: self.diag.write("picks", self.train_picks.take("train", episode)))

    def close(self) -> None:
        try:
            self.live.close(announce=False)
        except Exception:  # noqa: BLE001
            pass
        if self.diag is not None:
            self.diag.close()  # writes the rows still waiting; never raises
        for log in (self.scene_log, self.eval_log):
            if log is not None:
                log.close()
        self.logger.close()
        self.env.close()


# ============================================================
# Entry point
# ============================================================

def _quarantine_unreadable(buffer_dir: Path, full_check_newest: int = 10) -> None:
    """The replay loader stops at the first unreadable file (newest first), e.g. one cut off by a crash.
    Crash damage hits the latest writes, so the newest files are decompressed completely; for the
    rest the zip directory is checked."""
    bad = []
    files = sorted(buffer_dir.glob("*.npz"))
    newest = set(files[-full_check_newest:])
    for fn in files:
        try:
            with np.load(fn) as z:
                if fn in newest:
                    for key in z.files:
                        z[key]
                else:
                    z.files
        except Exception:  # noqa: BLE001
            bad.append(fn)
    for fn in bad:  # renamed outside the except block: Windows refuses to rename a file that is still open
        fn.rename(fn.with_suffix(".bad"))
        print(f"quarantined unreadable replay file {fn.name}")


def _percent(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 <= value <= 100:
        raise argparse.ArgumentTypeError(f"{text!r} is not a percentage from 0 to 100, for example 80")
    return value


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Train DrM on Fruit Gym (one or two wrist cameras + arm state).")
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end run (a few minutes)")
    ap.add_argument("--resume", type=Path, help="run directory to continue")
    ap.add_argument("--frames", type=int, help="total number of environment steps for the run")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--cameras", nargs="+", choices=CAMERAS)
    ap.add_argument("--randomize-domain", action="store_true",
                    help="stage 2: another random scene in every episode, with the easy start "
                         "(student_rl/easy_start.py); best with a new run")
    ap.add_argument("--full-random-percent", type=_percent, default=None, metavar="PERCENT",
                    help="with --randomize-domain: from this percentage of the run's steps on, every training scene is "
                         "fully random (0 to 100, default 80; 0 = from the first episode). The plants keep their places "
                         "for the first eighth of that time and have their full range a little after half of it. Turned "
                         "into steps once, when the random scenes begin; fixed for the run, also when --resume extends it")
    ap.add_argument("--reward-mode", choices=REWARD_MODES,
                    help="reward of a new run (default potential_v3pro, the newest); fixed for the run")
    ap.add_argument("--scene", choices=("original", "x02_bush"),
                    help="scene of a new run (default x02_bush; 'original' = the scene of the runs before "
                         "2026-12-19); with --randomize-domain the random scenes built on it (x02_bush: with 5 "
                         "natural backgrounds, saved as scene x02_bush_natural; original: multi_strawb.yaml with "
                         "21 backgrounds, without the easy start); fixed for the run")
    ap.add_argument("--physics-dt", type=float)
    ap.add_argument("--update-every", type=int, dest="update_every_steps")
    ap.add_argument("--separate-encoders", action="store_true", default=None,
                    help="one conv encoder per wrist camera instead of one shared by both "
                         "(two cameras only; fixed for the run)")
    ap.add_argument("--dormant-threshold", type=float, default=None,
                    help="DrM's dormancy threshold tau of a new run (default 0.025): it scores the actor's dormant "
                         "ratio that sets the exploration noise, lambda, the perturbation factor and the awakening; "
                         "take it from the diagnostics' tau grid (0.01 0.025 0.05 0.1); fixed for the run")
    ap.add_argument("--target-dormant-ratio", type=float, default=None,
                    help="DrM's target dormant ratio of a new run (default 0.2); fixed for the run")
    ap.add_argument("--probe", default=None, metavar="PATH|none",
                    help="fixed probe set for the dormancy measurements of a new run (build it with "
                         "python -m student_rl.probe, for random scenes with python -m student_rl.probe_scenes); a "
                         "relative PATH is looked up in the current directory, then in student_rl/ (default there: "
                         "probes/probe_x02_bush_2cam.npz, for random scenes probes/probe_x02_bush_natural_2cam.npz; "
                         "skipped with a warning if missing); 'none' = no probe measurements; fixed for the run "
                         "(copied to probe.npz)")
    ap.add_argument("--no-dormancy-diagnostics", action="store_true", default=None,
                    help="a new run without the dormancy diagnostics (no dormancy.csv, events.csv, picks.csv); "
                         "fixed for the run")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--video-every", type=int, dest="video_every_evals",
                    help="third-person video of every Nth evaluation and of the final one "
                         "(default 1 = every evaluation; 0 = none); may change on --resume")
    ap.add_argument("--video-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                    help=f"size of those videos and of the live window "
                         f"(default {TRAINING_VIDEO_SIZE[0]} {TRAINING_VIDEO_SIZE[1]})")
    ap.add_argument("--live", action="store_true",
                    help="start with the live third-person window open (type v in the terminal to close or "
                         "reopen it at any time; without --live it starts closed)")
    return ap.parse_args(argv)


def _trim_csv(path: Path, max_frame: int) -> None:
    """Drop rows logged after the checkpoint being resumed (from a process that crashed later), and a last
    row that a power cut left incomplete or as zero bytes: the logger would stop the run at it."""
    if not path.is_file():
        return
    with path.open("r", newline="") as f:
        lines = f.readlines()
    reader = csv.DictReader(line for line in lines if "\0" not in line)
    fields, rows = reader.fieldnames, list(reader)
    kept = [r for r in rows if None not in r.values() and float(r.get("frame") or 0) <= max_frame]
    if fields and (len(kept) != len(lines) - 1 or not lines[-1].endswith("\n")):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(kept)
        print(f"{path.name}: dropped {len(lines) - 1 - len(kept)} rows logged after step {max_frame} or incomplete")


def _last_frame(path: Path) -> int:
    """The largest step in a csv file of the run; 0 without one."""
    if not path.is_file():
        return 0
    with path.open(newline="") as f:
        rows = list(csv.DictReader(line for line in f if "\0" not in line))
    return max((int(float(r["frame"])) for r in rows if r.get("frame")), default=0)


def _same_protocol(saved, current: dict, reward_mode: str | None) -> bool:
    """Whether a stored best score was measured under the current evaluation protocol. Scores saved
    before the protocol named its episode reward summed the raw reward; without potential shaping
    (dense, staged) that is the same number, so those still count."""
    if saved == current:
        return True
    if (isinstance(saved, dict) and "episode_reward" not in saved and reward_mode is not None
            and not _has_potential_shaping(reward_mode)):
        return saved == {k: v for k, v in current.items() if k != "episode_reward"}
    return False


def _has_potential_shaping(reward_mode: str) -> bool:
    """True if the mode's reward contains potential-based shaping (task_reward != reward)."""
    return reward_mode in POTENTIAL_MODES or reward_mode == "hybrid"


def _upgrade_reward_columns(path: Path, reward_mode: str) -> None:
    """Resuming a run logged before episode_reward meant the sum of task_reward: its old values are
    raw environment sums. They go to raw_episode_reward. With potential shaping, episode_reward is
    left empty in those rows (it cannot be recomputed without the per-step potentials); without it
    (dense, staged) the raw sum is the new value too, so it is kept. Every value in a column then
    has one meaning; TensorBoard's earlier train/episode_reward points stay raw sums. The file as it
    was is kept next to it as <name>.before_task_reward.csv."""
    if not path.is_file():
        return
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    if not fields or "episode_reward" not in fields or "raw_episode_reward" in fields:
        return
    shaped = _has_potential_shaping(reward_mode)
    for row in rows:
        row["raw_episode_reward"] = row["episode_reward"]
        if shaped:
            row["episode_reward"] = ""
    backup = path.with_name(f"{path.stem}.before_task_reward{path.suffix}")
    if not backup.exists():
        shutil.copy2(path, backup)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(fields + ["raw_episode_reward"]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
    what = "episode_reward is empty there" if shaped else "episode_reward is unchanged (no shaping in this mode)"
    print(f"{path.name}: earlier rows' raw sums copied to raw_episode_reward, {what}; "
          f"original kept as {backup.name}")


# ------------------------------------------------------------ probe of the dormancy diagnostics
PROBE_ACTION_DIM = 5  # the arm's action size (Config.frame_bytes assumes it too)


def _load_probe(path: Path):
    """(probe, sha256 of the file's bytes), by student_rl.probe.load_probe."""
    from student_rl import probe as probe_tool
    return probe_tool.load_probe(path)


def _probe_record(path: Path) -> str:
    """cfg.probe_path of a probe file: relative to student_rl when it lies inside it, else absolute."""
    path = path.resolve()
    try:
        return path.relative_to(HERE.resolve()).as_posix()
    except ValueError:
        return str(path)


def _probe_check(probe: dict, cfg: Config) -> tuple[list, list]:
    """(problems, warnings) of a probe for this run; a problem makes it unusable."""
    meta = probe.get("meta") or {}
    problems, warns = [], []
    expected = (3 * len(cfg.cameras), cfg.resolution, cfg.resolution)
    shape = tuple(int(x) for x in probe["observation"].shape[1:])
    if shape != expected:
        problems.append(f"its images are {shape}, this run's are {expected} ({len(cfg.cameras)} camera(s))")
    for what, array, key, size in (("arm state", "observation_sensor", "sensor_dim", STATE_SIZE),
                                   ("action", "action", "action_dim", PROBE_ACTION_DIM)):
        sizes = {int(probe[array].shape[1]), int(meta.get(key, probe[array].shape[1]))}
        if sizes != {size}:
            problems.append(f"its {what} size is {'/'.join(str(s) for s in sorted(sizes))}, this run's is {size}")
    source = meta.get("source_config") or {}
    if "cameras" in source:
        if list(source["cameras"]) != list(cfg.cameras):
            problems.append(f"it was built from a run with the cameras {list(source['cameras'])}, this run has "
                            f"{list(cfg.cameras)} (the order matters: camera rows would go to the wrong camera)")
    else:
        warns.append("its metadata does not record the cameras of the run it was built from (order unchecked)")
    if "scene" not in source:
        warns.append("its metadata does not record the scenes it shows")
    else:
        scene, random = source["scene"], bool(source.get("randomize_domain", False))
        if (scene, random) != (cfg.scene, cfg.randomize_domain):
            warns.append(f"it shows {_scenes_text(scene, random)}, this run trains in "
                         f"{_scenes_text(cfg.scene, cfg.randomize_domain)}: the dormancy on these inputs is not the "
                         "dormancy in the run's own scenes")
    return problems, warns


def _scenes_text(scene: str, random: bool) -> str:
    return f"the random scenes {scene}" if random else f"the fixed scene {scene}"


def _warn_no_default_probe(reason: str, default: str, random: bool) -> None:
    bar = "=" * 100
    print(f"{bar}\nWARNING: no probe for the dormancy measurements: {reason}.\n"
          "This run measures only the training batches (dormancy.csv source=train); probe measurements cannot "
          "be added later\non --resume. If an earlier run measured this file, copy that run's probe.npz to "
          f"student_rl/{default}.\nElse build it once from fruit-gym/ (other cameras: under a new name, --out) with\n"
          f"    python -m student_rl.{'probe_scenes' if random else 'probe'} --run student_rl/runs/<run_dir>\n"
          f"and start the run with --probe {default}; --probe none starts without a probe and without "
          f"this warning.\n{bar}")


def _probe_for_new_run(cfg: Config, arg: str | None):
    """Choose and check the probe of a new run, before its directory exists: --probe PATH (strict: a
    missing or unusable file stops the start), --probe none, or the default cfg.probe_path (lenient: a
    warning, and no probe). Sets cfg.probe_path / cfg.probe_sha256 ("" without a probe); returns (the
    file or None, its status note for events.csv)."""
    default, cfg.probe_path, cfg.probe_sha256 = cfg.probe_path, "", ""
    if not cfg.dormancy_diagnostics:
        return None, None
    if arg is not None and arg.strip().lower() == "none":
        print("dormancy diagnostics: no probe (--probe none); only the training batches are measured")
        return None, "no probe: --probe none"
    warns = []
    if arg is not None:
        given = Path(arg)
        candidates = [given] if given.is_absolute() else [given, HERE / given]  # the current directory first
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise SystemExit(f"--probe {arg}: no such file: " + " or ".join(str(p.resolve()) for p in candidates))
        try:
            probe, sha256 = _load_probe(path)
            problems, warns = _probe_check(probe, cfg)
        except Exception as exc:  # noqa: BLE001 - not a probe file, unreadable, ...
            raise SystemExit(f"--probe {path}: {diagnostics_log.error_text(exc)}") from None
        if problems:
            raise SystemExit(f"--probe {path} does not fit this run: " + "; ".join(problems))
    else:
        path, reason = (HERE / default if default else None), None
        if path is None:
            reason = "no default probe is configured"
        elif not path.is_file():
            reason = f"the default probe {path} does not exist"
        else:
            try:
                probe, sha256 = _load_probe(path)
                problems, warns = _probe_check(probe, cfg)
            except Exception as exc:  # noqa: BLE001
                problems = [diagnostics_log.error_text(exc)]
            if problems:
                reason = f"the default probe {path} cannot be used: " + "; ".join(problems)
        if reason is not None:
            _warn_no_default_probe(reason, default, cfg.randomize_domain)
            return None, f"no probe: {reason}"
    for warn in warns:
        print(f"warning: probe {path}: {warn}")
    cfg.probe_path, cfg.probe_sha256 = _probe_record(path), sha256
    return path, f"{cfg.probe_path} sha256 {sha256[:12]}"


def _copy_probe(source: Path, run_dir: Path, sha256: str) -> dict:
    """Copy the probe of a new run to run_dir/probe.npz (the file the run measures; probe_path is
    provenance only) and load the copy; SystemExit unless it has the bytes that were checked."""
    copy = run_dir / "probe.npz"
    try:
        shutil.copyfile(source, copy)
        probe, copied = _load_probe(copy)
        if copied != sha256:
            raise ValueError(f"the copy has sha256 {copied[:12]}, not {sha256[:12]} (changed while copied?)")
    except Exception as exc:  # noqa: BLE001
        for remove in (lambda: copy.unlink(missing_ok=True), run_dir.rmdir):  # leave no run directory behind
            try:
                remove()
            except OSError:
                pass
        raise SystemExit(f"cannot copy the probe {source} to {copy}: {diagnostics_log.error_text(exc)}") from None
    return probe


def _probe_for_resume(cfg: Config, run_dir: Path):
    """The probe of a resumed run that recorded one: run_dir/probe.npz, else cfg.probe_path, the first
    with the sha256 recorded when the run started. Never stops the resume, never measures another file
    and never changes cfg: without a match this process makes no probe measurements. Returns (probe or
    None, its status note for events.csv)."""
    if not cfg.dormancy_diagnostics:
        return None, None
    if not cfg.probe_sha256:
        return None, "no probe: the run started without one"
    tried = []
    for path in (run_dir / "probe.npz", HERE / cfg.probe_path if cfg.probe_path else None):
        if path is None:
            continue
        if not path.is_file():
            tried.append(f"{path} does not exist")
            continue
        try:
            probe, sha256 = _load_probe(path)
        except Exception as exc:  # noqa: BLE001
            tried.append(f"{path}: {diagnostics_log.error_text(exc)}")
            continue
        if sha256 == cfg.probe_sha256:
            if tried:
                print(f"note: {'; '.join(tried)}; the probe is read from {path}")
            return probe, f"{cfg.probe_path} sha256 {sha256[:12]}"
        tried.append(f"{path} has sha256 {sha256[:12]}")
    reason = f"no file has the run's probe sha256 {cfg.probe_sha256[:12]} ({'; '.join(tried)})"
    print(f"WARNING: {reason}; this process makes no probe measurements (the training batches are still measured)")
    return None, f"no probe: {reason}"


def main(argv=None) -> None:
    args = parse_args(argv)
    resume_step = None
    random_begin = None  # the step at which this start begins random scenes; None: it does not
    if args.resume:
        run_dir = args.resume.resolve()
        ckpt_path = run_dir / "checkpoint.pt"
        if not ckpt_path.is_file():
            raise SystemExit(f"no checkpoint.pt in {run_dir}")
        for name in ("cameras", "reward_mode", "scene", "physics_dt", "separate_encoders", "seed", "tag",
                     "dormant_threshold", "target_dormant_ratio", "probe", "no_dormancy_diagnostics"):
            if getattr(args, name, None) is not None:
                raise SystemExit(f"--{name.replace('_', '-')} cannot change on --resume")
        if args.smoke:
            raise SystemExit("--smoke cannot be combined with --resume")
        # start from the configuration in effect at the last save (it includes earlier resume overrides)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if ckpt.get("format") != checkpointing.FORMAT or "cfg" not in ckpt.get("meta", {}):
            raise SystemExit(f"{ckpt_path} was not written by this trainer (format {ckpt.get('format')}); "
                             "it cannot be resumed")
        try:  # e.g. a removed encoder layout: refuse before any environment, agent or file is made
            checkpointing.normalise_agent_kwargs(ckpt["agent_kwargs"])
        except ValueError as exc:
            raise SystemExit(f"{ckpt_path}: {exc}") from None
        cfg, resume_step = Config.from_dict(ckpt["meta"]["cfg"]), int(ckpt["step"])
        episode, fingerprint = int(ckpt["episode"]), ckpt["meta"].get("env_fingerprint") or {}
        del ckpt
        saved = fingerprint.get("randomisation_config_sha256")
        if cfg.randomize_domain and saved and saved != random_scenes_sha256(cfg.scene):
            raise SystemExit(f"the settings of this run's random scenes (scene {cfg.scene!r}, "
                             f"{random_scenes_file(cfg.scene).name}) have changed since it was saved; restore that "
                             "file to resume the run (the run folder has a copy of it), or start a new one")
        if args.randomize_domain and not cfg.randomize_domain:  # stage 2 switch
            cfg.enter_stage_2(episode)
            random_begin = resume_step
    else:
        if args.probe is not None and args.no_dormancy_diagnostics is not None:
            raise SystemExit("--probe cannot be combined with --no-dormancy-diagnostics")
        cfg = Config()
        if args.smoke:
            cfg.apply_smoke()
        if args.seed is not None:
            cfg.seed = args.seed
        if args.cameras:
            cfg.cameras = tuple(args.cameras)
        if args.reward_mode:
            cfg.reward_mode = args.reward_mode
        if args.scene:
            cfg.scene = args.scene
        if args.randomize_domain:
            cfg.enter_stage_2(0, schedule=not args.smoke)
            random_begin = 0
            cfg.probe_path = RANDOM_PROBES.get(cfg.scene, cfg.probe_path)  # inputs that show the run's kind of scenes
        if args.physics_dt:
            cfg.physics_dt = args.physics_dt
        if args.separate_encoders:
            cfg.separate_encoders = True
        if args.tag:
            cfg.tag = args.tag
        if args.dormant_threshold is not None:
            cfg.dormant_threshold = args.dormant_threshold
        if args.target_dormant_ratio is not None:
            cfg.target_dormant_ratio = args.target_dormant_ratio
        if args.no_dormancy_diagnostics is not None:
            cfg.dormancy_diagnostics = not args.no_dormancy_diagnostics
    if args.full_random_percent is not None:
        if random_begin is None:
            raise SystemExit("--full-random-percent " + ("cannot change on --resume" if cfg.randomize_domain
                                                         else "needs --randomize-domain"))
        if cfg.easy_start_episode < 0:
            raise SystemExit("--full-random-percent does not fit --scene original: its random scenes have no easy start")
    if args.frames:
        cfg.num_train_frames = args.frames
    if random_begin is not None and cfg.easy_start_episode >= 0:  # after --frames, and never for a run that has a growth
        cfg.set_easy_start(easy_start.FULL_RANDOM_PERCENT if args.full_random_percent is None
                           else args.full_random_percent, random_begin)
    if args.update_every_steps:
        cfg.update_every_steps = args.update_every_steps
    if args.no_bf16:
        cfg.use_bf16 = False
    if args.video_every_evals is not None:  # videos only watch, so they may change on --resume
        cfg.video_every_evals = args.video_every_evals
    if args.video_size:
        cfg.video_width, cfg.video_height = args.video_size
    cfg.finalize()
    cfg.validate()

    probe = probe_note = None  # the dormancy diagnostics' probe (README "Dormancy diagnostics")
    if args.resume:
        # stopped during the last evaluation: the training is complete, --resume makes only this evaluation
        only_evaluation = resume_step == cfg.num_train_frames and _last_frame(run_dir / "eval.csv") < resume_step
        if resume_step >= cfg.num_train_frames and not only_evaluation:
            raise SystemExit(f"the checkpoint is at step {resume_step:,}; pass --frames larger than that "
                             f"(the run's target is {cfg.num_train_frames:,})")
        _quarantine_unreadable(run_dir / "buffer")
        if not any((run_dir / "buffer").glob("*.npz")):
            raise SystemExit("resume needs the run's buffer/*.npz files")
        for name in ("train.csv", "eval.csv", scene_log.EVAL_FILE, scene_log.FILE):
            _trim_csv(run_dir / name, resume_step)
        probe, probe_note = _probe_for_resume(cfg, run_dir)  # only reads files
        if cfg.dormancy_diagnostics:  # dormancy/events/picks.csv where they exist; never a run from before them
            # only a process with the probe and the measurements measures the regular probe at R again;
            # otherwise its rows at R (taken before the update at R) and their drm_state row stay
            diagnostics_log.trim_for_resume(run_dir, resume_step,
                                            redo_probe=probe is not None and _dormancy_diag_importable())
    else:
        probe_file, probe_note = _probe_for_new_run(cfg, args.probe)  # checked before the run directory exists
        cams = "-".join(cfg.cameras)
        name = f"{datetime.now():%Y%m%d_%H%M%S}_{cams}_seed{cfg.seed}" + (f"_{cfg.tag}" if cfg.tag else "")
        run_dir = RUNS_DIR / name
        run_dir.mkdir(parents=True, exist_ok=False)
        if probe_file is not None:
            probe = _copy_probe(probe_file, run_dir, cfg.probe_sha256)
        (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
        (run_dir / "env_kwargs.json").write_text(json.dumps(cfg.env_config().env_kwargs(), indent=2))
    if cfg.randomize_domain:
        shutil.copy2(random_scenes_file(cfg.scene), run_dir)  # a resume is refused with other settings

    print(f"run directory: {run_dir}")
    print(f"utils module: {utils.__file__}")
    random_begin = scene_log.random_begin(run_dir) if random_begin is None else random_begin
    ends = easy_start.complete_from(cfg.to_dict(), random_begin)
    print(f"scenes: {cfg.scene}" + (f", random ({random_scenes_file(cfg.scene).name}), easy start "
                                    f"{'on' if ends else 'off'}" if cfg.randomize_domain
                                    else ", fixed") + f" | environment: {Path(fruit_gym.__file__).parent}")
    if ends:
        grow = ends[0] - (cfg.places_episodes - cfg.still_episodes) * cfg.episode_limit
        print(f"easy start: the plants' places change from about step {grow:,} on, have their full range from about step "
              f"{ends[0]:,}; background, light, table and plant colours are random in every episode from about step {ends[1]:,}"
              + ("" if max(ends) < cfg.num_train_frames else "; the scenes get harder until the end of this run"))
    elif cfg.randomize_domain:
        print("every training scene is fully random")
    print(f"cameras {list(cfg.cameras)} | randomize_domain {cfg.randomize_domain} | reward {cfg.reward_mode} | "
          f"steps {cfg.num_train_frames:,} | replay {cfg.replay_buffer_size:,} transitions "
          f"({cfg.replay_buffer_size * cfg.frame_bytes / 1e9:.2f} GB)")

    # purge TensorBoard events logged after the checkpoint (the checkpoint's own step is kept)
    workspace = Workspace(cfg, run_dir, purge_step=None if resume_step is None else resume_step + 1,
                          live=args.live, probe=probe, probe_note=probe_note)
    if args.resume:
        workspace.load()
        for name in ("train.csv", "eval.csv"):  # only once the checkpoint has loaded
            _upgrade_reward_columns(run_dir / name, cfg.reward_mode)
        # Held open to the end, so that Excel can open them only read-only: DrM's logger rewrites each file at its
        # first row after a resume (eval.csv: up to 100,000 steps later), and a file locked by Excel ended the run.
        held = [(run_dir / name).open("a") for name in ("train.csv", "eval.csv")  # noqa: F841
                if (run_dir / name).is_file()]
        stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
        (run_dir / f"config_resume_{stamp}.json").write_text(json.dumps(cfg.to_dict(), indent=2))
        (run_dir / f"env_kwargs_resume_{stamp}.json").write_text(json.dumps(cfg.env_config().env_kwargs(), indent=2))
        print(f"resumed at step {workspace.global_step}, episode {workspace.global_episode}")
    else:
        (run_dir / "env_fingerprint.json").write_text(json.dumps(workspace.meta["env_fingerprint"], indent=2))
    try:
        workspace.train()
    except KeyboardInterrupt:
        workspace.save()
        print(f"interrupted: checkpoint saved at step {workspace.global_step}")
    except RuntimeError as exc:
        if "DataLoader worker" not in str(exc):
            workspace.save(run_dir / "checkpoint_crash.pt")  # keep checkpoint.pt as the last good state
            raise
        workspace.save()
        if "Caught " in str(exc):  # an error raised inside the replay worker: report it
            raise
        # the worker died, usually because Ctrl+C reached it first on Windows
        print(f"replay worker stopped ({exc}); checkpoint saved at step {workspace.global_step}")
        raise SystemExit(130)
    except Exception:
        workspace.save(run_dir / "checkpoint_crash.pt")
        print(f"crashed at step {workspace.global_step}; state saved to checkpoint_crash.pt "
              "(checkpoint.pt is the last regular save)")
        raise
    finally:
        workspace.close()
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
