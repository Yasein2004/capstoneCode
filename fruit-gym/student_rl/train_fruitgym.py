"""
train_fruitgym.py

Fruit Gym training loop adapted from the DrM repo.

This file uses the existing DrM repo files:
- replay_buffer.py
- utils.py
- logger.py
- agents/drm.py
- agents/drqv2.py

It does NOT re-implement the DrM replay buffer or utility logic.
Instead, it adapts Fruit Gym to the DrM interface.

Usage:
- Put this file in: student_rl/train_fruitgym.py
- Make sure these files are also available in the Python path:
    replay_buffer.py
    utils.py
    logger.py
    agents/drm.py
    agents/drqv2.py
- Uncomment only ONE agent in Workspace.init
- Run: python student_rl/train_fruitgym.py
"""
import time
import warnings

from torch.utils.checkpoint import checkpoint

warnings.filterwarnings("ignore", category=DeprecationWarning)
from checkpointing import save_checkpoint
import os
##os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
##os.environ["MUJOCO_GL"] = "wgl"

from pathlib import Path
import numpy as np
import torch
from dm_env import specs
import checkpointing
from collected import plot_termination
# ============================================================
# Fruit Gym imports
# ============================================================
import sys
sys.path.append(r"C:\Users\ACER\Desktop\f_2\fruit-gym\student_rl")
from  env_factory import EnvConfig, make_env
import sys

# Append the DrM root directory so 'agents' is visible as a package
sys.path.append(r"C:\Users\ACER\Desktop\f_2\DrM")
sys.path.append(r"C:\Users\ACER\Desktop\f_2")

# ============================================================
# Import DrM repo utilities
# These are the existing files from the dormant ratio minimization repo.
# ============================================================
try:
    # FROM: replay_buffer.py
    from replay_buffer import ReplayBufferStorage, make_replay_loader

    # FROM: logger.py
    from logger import Logger

    # FROM: utils.py
    from DrM import utils
except ImportError as e:
    print(f"ERROR: Could not import DrM utilities: {e}")
    print("Make sure these files are in your PYTHONPATH:")
    print("  - replay_buffer.py")
    print("  - utils.py")
    print("  - logger.py")
    raise

torch.backends.cudnn.benchmark = True


# ============================================================
# TimeStep compatibility wrapper
# This matches the interfaces expected by replay_buffer.py
# ============================================================
term_log=[]
trunc_log=[]

class TimeStep:
    def __init__(self, observation, reward, discount, step_type, action=None, info=None):
        self.observation = observation
        self.reward = reward
        self.discount = discount
        self.step_type = step_type
        self.action = action
        self.info = info or {}

    def last(self):
        return self.step_type == 'last'

    def __getitem__(self, key):
        if key == 'observation':
            return np.ascontiguousarray(self.observation)
        elif key == 'action':
            return np.asarray(self.action, dtype=np.float32)
        elif key == 'reward':
            return np.full((1,), self.reward, dtype=np.float32)
        elif key == 'discount':
            return np.full((1,), self.discount, dtype=np.float32)
        raise KeyError(key)


# ============================================================
# Fruit Gym adapter for DrM repo
# This is the only new layer needed.
# It converts Fruit Gym observations to the image format expected by DrM.
# ============================================================

class FruitGymWrapper:
    """
    Converts Fruit Gym dictionary observations to DrM-compatible image tensors.

    Fruit Gym observation:
        {
            "image": (84, 84, 3) uint8,
            "state": (18,) float32
        }

    DrM encoder expects:
        image tensor of shape: (3, 84, 84)
    """
    def __init__(self, env):
        self.env = env

    def reset(self):
        obs_dict, info = self.env.reset()
        obs_image = np.transpose(obs_dict["image"], (2, 0, 1))
        return TimeStep(
            observation=obs_image,
            reward=0.0,
            discount=1.0,
            step_type='first',
            action=np.zeros(self.env.action_space.shape, dtype=np.float32),
            info=info,
        )

    def step(self, action):
        next_obs_dict, reward, terminated, truncated, info = self.env.step(action)
        if truncated or terminated:
            term_log.append(terminated)
            trunc_log.append(truncated)
        done = terminated or truncated
        obs_image = np.transpose(next_obs_dict["image"], (2, 0, 1))

        return TimeStep(
            observation=obs_image,
            reward=float(reward),
            discount=0.0 if terminated else 1.0,
            step_type='last' if done else 'mid',
            action=np.asarray(action, dtype=np.float32),
            info=info,
        )

    def observation_spec(self):
            return specs.Array((3, 84, 84), np.uint8, "observation")

    def action_spec(self):
            return specs.BoundedArray(
                self.env.action_space.shape,
                np.float32,
                self.env.action_space.low,
                self.env.action_space.high,
                "action"
            )

    # ============================================================
    # Config
    # Split: Paper-tunable vs environment-stable
    # ============================================================

class Config:
    def __init__(self):
        # ============================================================
        # PAPER-TUNABLE HYPERPARAMETERS
        # These are the main knobs you later change.
        # These values are repo-inspired and DrM-style defaults.
        # ============================================================

        # General training
        self.seed = 17
        self.device = "cuda"

        # Replay buffer
        self.batch_size = 256
        self.replay_buffer_size = 1000000
        self.replay_buffer_num_workers = 1  # Fruit Gym
        self.num_seed_frames = 3001
        self.num_train_frames = 20005
        self.nstep = 3
        self.discount = 0.99

        # Learning
        self.lr = 1e-4
        self.feature_dim = 50
        self.hidden_dim = 256
        self.critic_target_tau = 0.005

        # Evaluation
        self.eval_every_frames = 150000000
        self.num_eval_episodes = 1

        # Logging
        # Config
        self.save_snapshot = True  # keep buffer/*.npz on disk so a resume has data
        self.resume = False  # True only when continuing a crashed run
        self.ckpt_path = r"C:\Users\ACER\Desktop\f_2\fruit-gym\student_rl\checkpoint.pt"
        self.use_tb = True
        self.use_wandb = False
        self.checkpoint =True
        self.save_snapshot=False
        # DrM-specific tuning knobs
        # FROM: agents/drm.py constructor
        self.dormant_threshold = 0.025
        self.target_dormant_ratio = 0.2
        self.dormant_temp = 0.1
        self.target_lambda = 0.6
        self.lambda_temp = 0.02
        self.dormant_perturb_interval = 20000
        self.min_perturb_factor = 0.2
        self.max_perturb_factor = 0.9
        self.perturb_rate = 2
        self.expectile = 0.9
        self.num_expl_steps = 3001
        self.stddev_type = "dormant"
        self.stddev_schedule = "linear(0.9,0.1,500000)"
        self.stddev_clip = 0.3

        #for the environment
        self.camera = "wrist1"
        self.resolution = 84
        self.episode_limit = 3000
        self.action_repeat = 1

        self.action_dim = 5
        self.action_low = -1.0
        self.action_high = 1.0

        self.image_shape = (84, 84, 3)
        self.state_dim = 18

    def validate(self):
        ar = self.action_repeat
        seed_steps = self.num_seed_frames // ar
        train_steps = self.num_train_frames // ar
        workers = max(1, self.replay_buffer_num_workers)
        per_worker = self.replay_buffer_size // workers

        assert self.resolution == 84, "encoder hardcodes 84x84 input"
        assert workers == 1, "use 1 replay worker (episodes are split by index)"
        assert seed_steps > self.episode_limit, \
            "seed phase must cover >= 1 full episode (buffer is written per episode)"
        assert self.num_expl_steps >= seed_steps, \
            "num_expl_steps should cover the seed phase (random actions)"
        assert train_steps > seed_steps, "no updates will ever run"
        assert self.episode_limit >= self.nstep, "episodes shorter than nstep crash sampling"
        assert per_worker >= 2 * self.episode_limit, "buffer must hold several episodes"
        assert self.stddev_type in ("dormant", "awake"), "'max' is broken in drm.py"
        if self.eval_every_frames < self.episode_limit:
            print("WARNING: eval_every_frames < episode_limit, evaluation will dominate runtime")
        print(f"replay buffer RAM at full size: ~{self.replay_buffer_size * 84 * 84 * 3 / 1e9:.1f} GB")
# ============================================================
# Workspace
# adapted from train_mw.py structure
# ============================================================

class Workspace:
    def __init__(self, cfg ):
        self.work_dir = Path.cwd()
        print(f"workspace: {self.work_dir}")

        self.cfg = cfg
        utils.set_seed_everywhere(cfg.seed)
        self.device = torch.device(cfg.device)

        self._discount = cfg.discount
        self._nstep = cfg.nstep

        self.setup()
        self.agent = None
        # ============================================================
        # AGENT INITIALIZATION
        # Choose ONE of the following:
        # ============================================================
        # OPTION A: DrM agent
        # FROM: agents/drm.py
        try:
            from agents.drm import DrMAgent
        except ImportError as e:
            print("could not import agent ", e)
        self.agent = DrMAgent(
            obs_shape=self.train_env.observation_spec().shape,
            action_shape=self.train_env.action_spec().shape,
            device=self.device,
            lr=self.cfg.lr,
            feature_dim=self.cfg.feature_dim,
            hidden_dim=self.cfg.hidden_dim,
            critic_target_tau=self.cfg.critic_target_tau,
            dormant_threshold=self.cfg.dormant_threshold,
            target_dormant_ratio=self.cfg.target_dormant_ratio,
            dormant_temp=self.cfg.dormant_temp,
            target_lambda=self.cfg.target_lambda,
            lambda_temp=self.cfg.lambda_temp,
            dormant_perturb_interval=self.cfg.dormant_perturb_interval,
            min_perturb_factor=self.cfg.min_perturb_factor,
            max_perturb_factor=self.cfg.max_perturb_factor,
            perturb_rate=self.cfg.perturb_rate,
            num_expl_steps=self.cfg.num_expl_steps,
            stddev_type=self.cfg.stddev_type,
            stddev_schedule=self.cfg.stddev_schedule,
            stddev_clip=self.cfg.stddev_clip,
            expectile=self.cfg.expectile,
            use_tb=self.cfg.use_tb,
        )



        # OPTION B: DrQ-v2 agent
        # FROM: agents/drqv2.py
        # from agents.drqv2 import DrQV2Agent
        # self.agent = DrQV2Agent(
        #     obs_shape=self.train_env.observation_spec().shape,
        #     action_shape=self.train_env.action_spec().shape,
        #     device=self.device,
        #     lr=self.cfg.lr,
        #     feature_dim=self.cfg.feature_dim,
        #     hidden_dim=self.cfg.hidden_dim,
        #     critic_target_tau=self.cfg.critic_target_tau,
        #     num_expl_steps=self.cfg.num_expl_steps,
        #     update_every_steps=self.cfg.update_every_steps,
        #     stddev_schedule=self.cfg.stddev_schedule,
        #     stddev_clip=self.cfg.stddev_clip,
        #     use_tb=self.cfg.use_tb,
        # )


        if self.agent is None:
            raise RuntimeError(
                "Agent not initialized. Uncomment DrM or DrQ-v2 in Workspace.init."
            )

        # FROM: utils.py Timer() class
        self.timer = utils.Timer()
        self._global_step = 0
        self._global_episode = 0


    def save(self):
        save_checkpoint(self.cfg.ckpt_path, self.global_step, self.global_episode, self.agent)

    def load(self):
        self._global_step, self._global_episode = checkpointing.load_checkpoint(
            self.cfg.ckpt_path, self.agent, self.device)
    def setup(self):

        self.logger = Logger(
            self.work_dir,
            use_tb=self.cfg.use_tb,
            use_wandb=self.cfg.use_wandb,
        )

        # Fruit Gym environment setup
        fruit_cfg = EnvConfig(
            seed=self.cfg.seed,
            episode_limit=self.cfg.episode_limit,
            camera=self.cfg.camera,
            resolution=self.cfg.resolution,
            randomize_domain= True,
        )

        # Wrap Fruit Gym so DrM/DrQ-v2 can consume it
        self.train_env = FruitGymWrapper(make_env(fruit_cfg))
        self.eval_env = FruitGymWrapper(make_env(fruit_cfg))

        # FROM: replay_buffer.py ReplayBufferStorage (lines 32-74)
        data_specs = (
            self.train_env.observation_spec(),
            self.train_env.action_spec(),
            specs.Array((1,), np.float32, "reward"),
            specs.Array((1,), np.float32, "discount"),
        )

        self.replay_storage = ReplayBufferStorage(
            data_specs,
            self.work_dir / "buffer"
        )

        # FROM: replay_buffer.py make_replay_loader (lines 173-190)
        self.replay_loader, self.buffer = make_replay_loader(
            self.work_dir / "buffer",
            self.cfg.replay_buffer_size,
            self.cfg.batch_size,
            self.cfg.replay_buffer_num_workers,
            self.cfg.save_snapshot,
            self._nstep,
            self._discount,
        )

        self._replay_iter = None

    @property
    def global_step(self):
        return self._global_step

    @property
    def global_episode(self):
        return self._global_episode

    @property
    def global_frame(self):
        return self.global_step * self.cfg.action_repeat

    @property
    def replay_iter(self):
        # FROM: train_mw.py property replay_iter
        if self._replay_iter is None:
            self._replay_iter = iter(self.replay_loader)
        return self._replay_iter

    def eval(self):

        step = 0
        episode = 0
        total_reward = 0

        real_time = time.perf_counter()
        eval_until_episode = utils.Until(self.cfg.num_eval_episodes)
        while eval_until_episode(episode):
            time_step = self.eval_env.reset()
            print(real_time)
            while not time_step.last():
                with torch.no_grad(), utils.eval_mode(self.agent):
                    # FROM: agents/drm.py act(), agents/drqv2.py act()
                    action = self.agent.act(
                        time_step.observation,
                        self.global_step,
                        eval_mode=True,
                    )

                time_step = self.eval_env.step(action)
                total_reward += time_step.reward
                step += 1
            episode_t=time.perf_counter()
            print((episode_t-real_time)/60)
            episode += 1

            with self.logger.log_and_dump_ctx(self.global_frame, ty='eval') as log:
                log("episode_reward", total_reward / max(1, episode))
                log("episode_length", step / max(1, episode))
                log("episode", self.global_episode)
                log("step", self.global_step)

    def train(self):
        """
        Main training loop.
        Pattern borrowed from train_mw.py.
        """
        train_until_step = utils.Until(self.cfg.num_train_frames, self.cfg.action_repeat)
        seed_until_step = utils.Until(self.cfg.num_seed_frames, self.cfg.action_repeat)
        eval_every_step = utils.Every(self.cfg.eval_every_frames, self.cfg.action_repeat)

        episode_step = 0
        episode_reward = 0.0

        time_step = self.train_env.reset()
        self.replay_storage.add(time_step)

        metrics = None

        while train_until_step(self.global_step):
            if time_step.last():
                self._global_episode += 1

                if metrics is not None:
                    elapsed_time, total_time = self.timer.reset()
                    episode_frame = episode_step * self.cfg.action_repeat

                    with self.logger.log_and_dump_ctx(self.global_frame, ty='train') as log:
                        log("fps", episode_frame / elapsed_time)
                        log("total_time", total_time)
                        log("episode_reward", episode_reward)
                        log("episode_length", episode_frame)
                        log("episode", self.global_episode)
                        log("buffer_size", len(self.replay_storage))
                        log("step", self.global_step)

                        if self.cfg.checkpoint:
                            self.save()

                time_step = self.train_env.reset()
                self.replay_storage.add(time_step)



                episode_step = 0
                episode_reward = 0.0

            # Evaluate at intervals
            if eval_every_step(self.global_step):
                self.logger.log("eval_total_time", self.timer.total_time(), self.global_step)
                self.eval()

            # Sample action
            with torch.no_grad(), utils.eval_mode(self.agent):
                # FROM: agents/drm.py act(), agents/drqv2.py act()
                action = self.agent.act(
                    time_step.observation,
                    self.global_step,
                    eval_mode=False
                )

            # Update if past seed steps
            # FROM: agents/drm.py update(), agents/drqv2.py update()
            if not seed_until_step(self.global_step):
                metrics = self.agent.update(self.replay_iter, self.global_step)
                self.logger.log_metrics(metrics, self.global_frame, ty='train')
            # Take step
            time_step = self.train_env.step(action)
            episode_reward += time_step.reward
            episode_step += 1
            self._global_step += 1


            # Store transition
            self.replay_storage.add(time_step)

def main():
    cfg = Config()
    cfg.validate()
    workspace = Workspace(cfg)
    if cfg.resume:
        assert any((workspace.work_dir / "buffer").glob("*.npz")), "resume needs the old buffer/ files"
        workspace.load()
    workspace.train()
    print(trunc_log,'\n',term_log)
    plot_termination.plot_termination_rate(term_log, trunc_log, window=50, target=0.8)



if __name__ == '__main__':
    main()
