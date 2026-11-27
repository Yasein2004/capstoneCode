"""
train_fruitgym.py - train a DrM agent on Fruit Gym (PickMultiStrawbHardEnv-v1).

The agent (DrM/agents/drm_mv.py) sees one or both wrist cameras plus the 18-d arm state.
It reuses the DrM repo's replay buffer (DrM/replay_buffer.py), logger (DrM/logger.py)
and utilities (DrM/utils.py).

Run from the repo root with the training venv (.venv311):

    python fruit-gym/student_rl/train_fruitgym.py --smoke              # ~5 min end-to-end check
    python fruit-gym/student_rl/train_fruitgym.py                      # stage 1: fixed scene, 200k steps
    python fruit-gym/student_rl/train_fruitgym.py --resume <run_dir> --frames 400000 --randomize-domain
    python fruit-gym/student_rl/train_fruitgym.py --cameras wrist1     # one camera + arm state

Everything a run writes (config, csv, tensorboard, replay files, checkpoints) goes to
fruit-gym/student_rl/runs/<timestamp>_<cameras>_seed<seed>/ (git-ignored).
Evaluate a checkpoint with student_rl.evaluate_multicam (two cameras) or
student_rl.evaluate (one camera) and --agent student_rl.algorithms.drm_agent.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import warnings
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from datetime import datetime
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


from student_rl import checkpointing
from student_rl.drm_adapter import FruitGymWrapper
from student_rl.env_factory import STATE_KEYS, STATE_SIZE
from student_rl.train_env import CAMERAS, REWARD_MODES, TrainEnvConfig, environment_fingerprint, make_train_env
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
    episode_limit: int = 2500                # same as the evaluator default
    randomize_domain: bool = False          # stage 1: fixed scene; stage 2: --randomize-domain
    reward_mode: str = "dense"           # potential-based shaping; "dense" = evaluator reward
    physics_dt: float = 0.001
    reward_scale: float = 1.0                # constant factor on the reward stored in replay

    # schedule (all counts are environment steps; action_repeat is 1)
    num_train_frames: int = 1_400_000
    num_seed_frames: int = 4_000             # steps before the first update (4 episodes)
    num_expl_steps: int = 4_000              # uniform-random actions for this many steps
    update_every_steps: int = 2              # one gradient update every 2 env steps (upstream DrM)
    eval_every_frames: int = 20_000
    num_eval_episodes: int = 1               # fixed scene + deterministic policy: 1 episode is exact
    eval_seed: int = 100_000                 # eval episode i resets with eval_seed + i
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
    encoder_views: int = 0                   # 0 = shared encoder run per camera; 1 = all channels in one pass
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

    use_tb: bool = True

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
        assert self.encoder_views in (0, 1, len(self.cameras))
        assert self.dormant_perturb_interval % self.update_every_steps == 0, \
            "perturbation is checked on update steps only"

    def env_config(self) -> TrainEnvConfig:
        return TrainEnvConfig(
            seed=self.seed, episode_limit=self.episode_limit, cameras=self.cameras,
            resolution=self.resolution, randomize_domain=self.randomize_domain,
            reward_mode=self.reward_mode, physics_dt=self.physics_dt,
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
            n_cams=len(self.cameras), state_dim=STATE_SIZE,
            encoder_views=self.encoder_views or None, use_bf16=self.use_bf16,
            dormant_log_every=self.dormant_log_every,
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cameras"] = list(self.cameras)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        names = {f.name for f in fields(cls)}
        cfg = cls(**{k: v for k, v in d.items() if k in names})
        cfg.cameras = tuple(cfg.cameras)
        return cfg


# ============================================================
# Workspace
# ============================================================

class Workspace:
    def __init__(self, cfg: Config, run_dir: Path, purge_step: int | None = None):
        self.cfg = cfg
        self.run_dir = run_dir
        self.reward_terms = REWARD_TERMS + (HYBRID_TERMS if cfg.reward_mode == "hybrid" else ())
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
        self.best_score = [-math.inf, -math.inf, -math.inf]  # (success_rate, ripe picked, return)
        self.next_eval = cfg.eval_every_frames
        self.next_save = cfg.save_every_frames
        self.time_offset = 0.0
        self.timer = utils.Timer()
        self.seed_rng = np.random.default_rng([cfg.seed, 0])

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
        return self.env.reset(seed=int(self.seed_rng.integers(2**31 - 1)))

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
        return {"randomize_domain": cfg.randomize_domain, "num_eval_episodes": cfg.num_eval_episodes,
                "eval_seed": cfg.eval_seed, "episode_limit": cfg.episode_limit,
                "reward_mode": cfg.reward_mode, "cameras": list(cfg.cameras), "physics_dt": cfg.physics_dt}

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

    def _load_best(self, fallback: list, fallback_protocol: dict | None = None) -> list:
        """Best score to beat after a resume. fallback/fallback_protocol: the score stored in the
        checkpoint and the protocol it was saved under (used when best.json is missing or unreadable)."""
        best_json, best_pt = self.run_dir / "best.json", self.run_dir / "best.pt"
        try:
            record = json.loads(best_json.read_text()) if best_json.is_file() else None
        except json.JSONDecodeError:
            record = None
        if record is not None and record.get("protocol") == self.eval_protocol():
            return list(record["score"])
        if record is None and not best_pt.is_file():
            return fallback if fallback_protocol == self.eval_protocol() else [-math.inf] * 3
        if record is None:  # best.json missing or unreadable: best.pt records its own protocol
            try:
                saved = torch.load(best_pt, map_location="cpu", weights_only=True)
                if saved.get("meta", {}).get("eval_protocol") == self.eval_protocol():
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

    # ---------------------------------------------------------------- evaluation
    def evaluate(self) -> None:
        cfg = self.cfg
        rows = []
        for i in range(cfg.num_eval_episodes):
            time_step = self.env.reset(seed=cfg.eval_seed + i)
            ret, length = 0.0, 0
            while not time_step.last():
                time_step = self.env.step(self._act(time_step, eval_mode=True))
                ret += time_step.raw_reward
                length += 1
            info = time_step.info
            rows.append((float(info.get("success", False)), float(info.get("ripe_fruits_picked", 0)),
                         float(info.get("unripe_fruits_picked", 0)), ret, length))
        success, ripe, unripe, ret, length = (float(np.mean(col)) for col in zip(*rows))
        with self.logger.log_and_dump_ctx(self.global_step, ty="eval") as log:
            log("success_rate", success)
            log("ripe_fruits_picked", ripe)
            log("unripe_fruits_picked", unripe)
            log("episode_reward", ret)
            log("episode_length", length)
            log("episode", self.global_episode)
            log("step", self.global_step)
            log("total_time", self.total_time())
        score = [success, ripe, ret]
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
        return {"ret": 0.0, "steps": 0, "env_s": 0.0, "act_s": 0.0, "update_s": 0.0, "updates": 0,
                "terms": defaultdict(float), "metrics": defaultdict(float)}

    def _log_episode(self, ep: dict, time_step) -> None:
        elapsed, _ = self.timer.reset()
        info = time_step.info
        with self.logger.log_and_dump_ctx(self.global_step, ty="train") as log:
            log("episode_reward", ep["ret"])  # raw environment return (not scaled)
            log("episode_length", ep["steps"])
            log("success", float(info.get("success", False)))
            log("ripe_fruits_picked", float(info.get("ripe_fruits_picked", 0)))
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

    def train(self) -> None:
        cfg = self.cfg
        ep = self._new_episode()
        time_step = self._reset_train()
        self.replay_storage.add(time_step)
        self.check_rendering()
        self.timer.reset()  # start-up and the rendering check are not part of the first episode's fps

        while self.global_step < cfg.num_train_frames:
            if time_step.last():
                self.global_episode += 1
                self._log_episode(ep, time_step)
                # evaluate before saving, so the checkpoint carries the current best score; advance the
                # thresholds first, so the saved checkpoint records the next pending save/eval
                if self.global_step >= self.next_eval:
                    self.evaluate()  # if interrupted, next_eval is unchanged and the evaluation reruns on resume
                    self.next_eval = self._next_multiple(cfg.eval_every_frames)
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
                metrics = self.agent.update(self.replay_iter, self.global_step)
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
            ep["ret"] += time_step.raw_reward
            ep["steps"] += 1
            for k in self.reward_terms:
                if k in time_step.info:
                    ep["terms"][k] += float(time_step.info[k])
            self.global_step += 1
            self.replay_storage.add(time_step)

        if time_step.last():  # an episode that ended exactly at the last step
            self.global_episode += 1
            self._log_episode(ep, time_step)
        print(f"training finished at step {self.global_step}; final evaluation and save")
        self.next_eval = self._next_multiple(cfg.eval_every_frames)
        self.next_save = self._next_multiple(cfg.save_every_frames)
        self.evaluate()
        self.save()

    def _next_multiple(self, every: int) -> int:
        return (self.global_step // every + 1) * every

    def close(self) -> None:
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


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Train DrM on Fruit Gym (one or two wrist cameras + arm state).")
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end run (a few minutes)")
    ap.add_argument("--resume", type=Path, help="run directory to continue")
    ap.add_argument("--frames", type=int, help="total number of environment steps for the run")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--cameras", nargs="+", choices=CAMERAS)
    ap.add_argument("--randomize-domain", action="store_true", help="randomized scenes (stage 2)")
    ap.add_argument("--reward-mode", choices=REWARD_MODES)
    ap.add_argument("--physics-dt", type=float)
    ap.add_argument("--update-every", type=int, dest="update_every_steps")
    ap.add_argument("--encoder-views", type=int)
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--tag", default=None)
    return ap.parse_args(argv)


def _trim_csv(path: Path, max_frame: int) -> None:
    """Drop rows logged after the checkpoint being resumed (from a process that crashed later)."""
    if not path.is_file():
        return
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    kept = [r for r in rows if float(r.get("frame") or 0) <= max_frame]
    if fields and len(kept) != len(rows):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(kept)
        print(f"{path.name}: dropped {len(rows) - len(kept)} rows logged after step {max_frame}")


def main(argv=None) -> None:
    args = parse_args(argv)
    resume_step = None
    if args.resume:
        run_dir = args.resume.resolve()
        ckpt_path = run_dir / "checkpoint.pt"
        if not ckpt_path.is_file():
            raise SystemExit(f"no checkpoint.pt in {run_dir}")
        for name in ("cameras", "reward_mode", "physics_dt", "encoder_views", "seed", "tag"):
            if getattr(args, name, None) is not None:
                raise SystemExit(f"--{name.replace('_', '-')} cannot change on --resume")
        if args.smoke:
            raise SystemExit("--smoke cannot be combined with --resume")
        # start from the configuration in effect at the last save (it includes earlier resume overrides)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if ckpt.get("format") != checkpointing.FORMAT or "cfg" not in ckpt.get("meta", {}):
            raise SystemExit(f"{ckpt_path} was not written by this trainer (format {ckpt.get('format')}); "
                             "it cannot be resumed")
        cfg, resume_step = Config.from_dict(ckpt["meta"]["cfg"]), int(ckpt["step"])
        del ckpt
        if args.randomize_domain and not cfg.randomize_domain:  # stage 2 switch
            cfg.randomize_domain = True
            cfg.num_eval_episodes = max(cfg.num_eval_episodes, 5)
    else:
        cfg = Config()
        if args.smoke:
            cfg.apply_smoke()
        if args.seed is not None:
            cfg.seed = args.seed
        if args.cameras:
            cfg.cameras = tuple(args.cameras)
        if args.randomize_domain:
            cfg.randomize_domain = True
            cfg.num_eval_episodes = 5
        if args.reward_mode:
            cfg.reward_mode = args.reward_mode
        if args.physics_dt:
            cfg.physics_dt = args.physics_dt
        if args.encoder_views is not None:
            cfg.encoder_views = args.encoder_views
        if args.tag:
            cfg.tag = args.tag
    if args.frames:
        cfg.num_train_frames = args.frames
    if args.update_every_steps:
        cfg.update_every_steps = args.update_every_steps
    if args.no_bf16:
        cfg.use_bf16 = False
    cfg.finalize()
    cfg.validate()

    if args.resume:
        if resume_step >= cfg.num_train_frames:
            raise SystemExit(f"the checkpoint is at step {resume_step:,}; pass --frames larger than that "
                             f"(the run's target is {cfg.num_train_frames:,})")
        _quarantine_unreadable(run_dir / "buffer")
        if not any((run_dir / "buffer").glob("*.npz")):
            raise SystemExit("resume needs the run's buffer/*.npz files")
        for name in ("train.csv", "eval.csv"):
            _trim_csv(run_dir / name, resume_step)
    else:
        cams = "-".join(cfg.cameras)
        name = f"{datetime.now():%Y%m%d_%H%M%S}_{cams}_seed{cfg.seed}" + (f"_{cfg.tag}" if cfg.tag else "")
        run_dir = RUNS_DIR / name
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
        (run_dir / "env_kwargs.json").write_text(json.dumps(cfg.env_config().env_kwargs(), indent=2))

    print(f"run directory: {run_dir}")
    print(f"utils module: {utils.__file__}")
    print(f"cameras {list(cfg.cameras)} | randomize_domain {cfg.randomize_domain} | reward {cfg.reward_mode} | "
          f"steps {cfg.num_train_frames:,} | replay {cfg.replay_buffer_size:,} transitions "
          f"({cfg.replay_buffer_size * cfg.frame_bytes / 1e9:.2f} GB)")

    # purge TensorBoard events logged after the checkpoint (the checkpoint's own step is kept)
    workspace = Workspace(cfg, run_dir, purge_step=None if resume_step is None else resume_step + 1)
    if args.resume:
        workspace.load()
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
