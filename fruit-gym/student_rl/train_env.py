"""Training-side environment factory: one or two wrist cameras plus the 18-d arm state.

``make_env`` (env_factory.py) is the stable student interface and always gives one
camera. This module bypasses it so the agent can see both wrist cameras. The student
guide allows that as long as every raw environment setting is recorded, so
``TrainEnvConfig.env_kwargs()`` returns the exact ``gym.make`` arguments; the trainer
stores them in the run directory and in every checkpoint.

Observation: {"images": {camera: (H, W, 3) uint8}, "state": (18,) float32}.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import fruit_gym
import gymnasium as gym
import numpy as np
import yaml

from .env_factory import ENV_ID, STATE_KEYS, STATE_SIZE, _InitialSeed

CAMERAS = ("wrist1", "wrist2")
REWARD_MODES = ("dense", "potential", "staged", "hybrid", "potential_v2", "potential_v3", "potential_v3b",
                "potential_v3ve", "potential_v3pro")
POTENTIAL_MODES = ("potential", "potential_v2", "potential_v3", "potential_v3b", "potential_v3ve",
                   "potential_v3pro")
# The stage-1 fixed scene (randomize_domain False). Domain-randomised scenes never use these overrides;
# they have settings of their own (RANDOM_SCENES).
# Runs store the scene NAME and --resume / the evaluators read this registry again, so never edit a
# scene that runs used: add a new name (tests/test_fixed_scene.py pins x02_bush).
# "original": the seed-17 scene of the YAML as it is (every run before 2026-12-19).
# "x02_bush": the same seed-17 draws with the plants' per-body depth (x) spread 0.06 -> 0.02 m, which
#   moves the deep ripe fruit 18 and 26 4-10 cm toward where v3 parked after its second pick, and the
#   five leaf plants moved (offsets in m, added to vine_root_leaves_<i> before the reset settles) into one
#   bush around the fruit: after the settle no leaf hides any part of a berry or ripe stem from the wrist
#   cameras, and no leaf touches a plant (analysis archive dec18_depth_spread_check, dec19_leaf_layout).
SCENES: dict[str, dict | None] = {
    "original": None,
    "x02_bush": {
        "position_deviation_std": [0.02, 0.06, 0.06],
        "leaf_offsets": {
            "0": [-0.02, 0.0, 0.06],
            # L1: the approved layout's (0.0827, -0.1543, 0.0744) settled 4.5 cm off and onto fruit 29's vine
            # in the reset settle; this one settles 3 cm from the approved spot, touching nothing
            "1": [0.1089, -0.1553, 0.0472],
            "2": [0.0, -0.06000000000000008, 0.04],
            "3": [0.02, -0.03, -0.06],
            "4": [-0.02, -0.12000000000000005, 0.07],
        },
    },
}


# "x02_bush_natural": the fixed scene is x02_bush; the random scenes have 5 backgrounds instead of 21 (one for
# each of the five evaluation scenes), and no plant hangs at the arm at its start.
SCENES["x02_bush_natural"] = SCENES["x02_bush"]

# The random scenes (randomize_domain True) that belong to a scene: their settings file in
# fruit_gym/configs, None = the environment's default multi_strawb.yaml (every randomised run before
# 2026-12-23). A run stores the scene NAME, so never change a file that a run used: add a new scene.
# x02_bush: only the run started on 2026-12-23 at 06:33; everything new gets x02_bush_natural
# (new_random_scene).
RANDOM_SCENES: dict[str, str | None] = {"original": None, "x02_bush": "x02_bush_random.yaml",
                                        "x02_bush_natural": "x02_bush_natural.yaml"}
CONFIG_DIR = Path(fruit_gym.__file__).resolve().parent / "configs"


def new_random_scene(scene: str) -> str:
    """The scene name of a new randomised run on `scene`, and for testing a run that was trained on this
    fixed scene on random scenes: on the bush the scenes with 5 backgrounds."""
    return "x02_bush_natural" if scene == "x02_bush" else scene


@dataclass(frozen=True)
class TrainEnvConfig:
    seed: int = 17
    episode_limit: int = 1000
    cameras: tuple[str, ...] = CAMERAS
    resolution: int = 84
    randomize_domain: bool = False
    # "potential": potential-based shaping (fruit_gym reward.py, use_potential_rewards=True).
    # "dense": the default environment reward that student_rl.evaluate reports.
    # "staged": per-fruit step cost with progress refunds (fruit_gym reward.py, _staged_terms).
    # "hybrid": staged plus progress shaping towards the stems (fruit_gym reward.py, _hybrid_phi).
    # "potential_v2": potential with r_grasp 50 and the alignment potential measured on the stem
    #   with the smallest d + rho (fruit_gym reward.py, RewardConfig.potential_stem_rule).
    # "potential_v3": potential_v2 with shaping_gamma 0.992 (adds -0.2 * min_i(d_i + rho_i) per
    #   step, so parking far from every stem costs), a 2.5 cm per-fruit tolerance in r_dist and
    #   no r_col for touching the nearest ripe fruit's own berry within 5 cm of its stem
    #   (RewardConfig.disp_tol_m / target_berry_grace_m).
    # "potential_v3b": potential_v3 with shaping_gamma 1.0 and r_grasp 100. In the agent's 0.99
    #   frame the shaping is the exact 0.99 shaping plus a cost of 1.0 * min_i(d_i + rho_i) per step
    #   (5x v3's 0.2), felt while parked away from the remaining ripe stems; the undiscounted shaping
    #   sum telescopes to Phi_T - Phi_0, so v3's standing reward of 0.8 * (d + rho) per step is gone.
    #   r_grasp 100 offsets the larger cost each pick then pays when the nearest stem moves farther.
    # "potential_v3ve": potential_v3 with d and rho measured to the vine-side end of each ripe stem capsule
    #   (centre + half-length along the stem, away from its berry) instead of the stem centre
    #   (RewardConfig.potential_stem_rule "min_d_plus_rho_vine_end").  That end is where the stem joins
    #   the vine; on forked plants it lies close to sibling stems.  Only r_red + r_alignment follows it:
    #   the nearest-stem distance, offset and id (r_red, the privileged observation, r_attempt_close's
    #   3 cm, the 5 cm r_col grace), r_in_box and r_green_in_box_penalty stay on the stem centres, and
    #   the pick credit is unchanged.
    # "potential_v3pro": potential_v3 unchanged plus two task terms that pay only new records
    #   (RewardConfig.task_records): r_progress, 100 per metre of new best min_i(d_i + rho_i) to the
    #   ripe stems still to pick (not while empty jaws are closed; restarts at each pick), and r_ready,
    #   up to 10 per ripe fruit per episode for bringing its stem, alone and clean, between open jaws.
    reward_mode: str = "potential_v3pro"  # the newest; also the trainer's default
    reward_scales: dict[str, float] = field(default_factory=dict)
    physics_dt: float = 0.001
    # the fixed scene (SCENES), or with randomize_domain the random scenes built on it (RANDOM_SCENES)
    scene: str = "original"

    def __post_init__(self) -> None:
        cams = tuple(self.cameras)
        object.__setattr__(self, "cameras", cams)
        if not cams or len(set(cams)) != len(cams) or not set(cams) <= set(CAMERAS):
            raise ValueError(f"cameras must be a non-empty subset of {CAMERAS}, got {cams}")
        if self.reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}")
        if self.scene not in SCENES:
            raise ValueError(f"scene must be one of {tuple(SCENES)}")
        if self.episode_limit <= 0 or self.resolution <= 0 or self.seed < 0:
            raise ValueError("seed must be >= 0, episode_limit and resolution > 0")

    def env_kwargs(self) -> dict[str, Any]:
        """Exact keyword arguments passed to gym.make (recorded with every run)."""
        kwargs: dict[str, Any] = dict(
            max_episode_steps=int(self.episode_limit),
            image_obs=True,
            cameras=list(self.cameras),
            width=int(self.resolution),
            height=int(self.resolution),
            ee_dof=4,
            reward_type=self.reward_mode if self.reward_mode in ("staged", "hybrid") else "dense",
            randomize_domain=bool(self.randomize_domain),
            include_privileged_obs=False,
            gripper_pause=False,
            discrete_gripper=True,
            render_mode="rgb_array",
            use_potential_rewards=self.reward_mode in POTENTIAL_MODES,
            physics_dt=float(self.physics_dt),
        )
        scales = dict(self.reward_scales)
        if self.reward_mode in ("potential_v2", "potential_v3", "potential_v3b", "potential_v3ve", "potential_v3pro"):
            # the trainer does not forward reward_scales, so the mode carries its r_grasp here
            kwargs["potential_stem_rule"] = "min_d_plus_rho"
            if self.reward_mode == "potential_v3ve":
                kwargs["potential_stem_rule"] = "min_d_plus_rho_vine_end"
            r_grasp = 100.0 if self.reward_mode == "potential_v3b" else 50.0
            scales = {"r_grasp": r_grasp, **scales}  # explicit reward_scales still win
        if self.reward_mode in ("potential_v3", "potential_v3b", "potential_v3ve", "potential_v3pro"):
            kwargs["shaping_gamma"] = 1.0 if self.reward_mode == "potential_v3b" else 0.992
            kwargs["disp_tol_m"] = 0.025
            kwargs["target_berry_grace_m"] = 0.05
        if self.reward_mode == "potential_v3pro":
            kwargs["task_records"] = True
        if scales:
            kwargs["reward_scales"] = {k: float(v) for k, v in scales.items()}
        fixed_scene = SCENES[self.scene]
        if fixed_scene is not None and not self.randomize_domain:
            kwargs["fixed_scene"] = json.loads(json.dumps(fixed_scene))  # a copy; the registry stays as it is
        if self.randomize_domain and RANDOM_SCENES[self.scene] is not None:
            kwargs["config_path"] = str(CONFIG_DIR / RANDOM_SCENES[self.scene])
        return kwargs

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cameras"] = list(self.cameras)
        return d


class MultiCameraStateObservation(gym.ObservationWrapper):
    """Expose the requested cameras by name plus the fixed-order 18-element state vector."""

    def __init__(self, env: gym.Env, cameras: tuple[str, ...]):
        super().__init__(env)
        self.cameras = tuple(cameras)
        image_spaces = env.observation_space["images"]
        self.observation_space = gym.spaces.Dict(
            {
                "images": gym.spaces.Dict(
                    {c: gym.spaces.Box(0, 255, image_spaces[c].shape, np.uint8) for c in self.cameras}
                ),
                "state": gym.spaces.Box(-np.inf, np.inf, (STATE_SIZE,), np.float32),
            }
        )

    def observation(self, observation):
        # Index by camera name: gymnasium Dict spaces sort their keys.
        images = {c: np.ascontiguousarray(observation["images"][c], dtype=np.uint8) for c in self.cameras}
        state = np.concatenate(
            [np.asarray(observation["state"][k], dtype=np.float32).reshape(-1) for k in STATE_KEYS]
        )
        if state.shape != (STATE_SIZE,):
            raise ValueError(f"state has shape {state.shape}; expected ({STATE_SIZE},)")
        return {"images": images, "state": state}


def config_sha256(cfg: dict) -> str:
    """Hash of the settings themselves, whatever the file's comments and line ends."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def random_scenes_file(scene: str) -> Path:
    """The settings file that --randomize-domain uses for this scene."""
    return CONFIG_DIR / (RANDOM_SCENES[scene] or "multi_strawb.yaml")


def random_scenes_sha256(scene: str) -> str:
    """config_sha256 of that file as it is now."""
    return config_sha256(yaml.safe_load(random_scenes_file(scene).read_text(encoding="utf-8")))


def environment_fingerprint(env: gym.Env) -> dict[str, Any]:
    """Effective raw-environment values, library versions and git state, recorded with each run.

    The guide asks experiments that bypass make_env to record all raw values; the constructor
    defaults that are not passed explicitly (control rate, action scales, reward configuration,
    settling, domain-randomisation YAML) are read back from the environment here.
    """
    import importlib.metadata as md
    import subprocess
    from dataclasses import asdict as dc_asdict
    from pathlib import Path

    u = env.unwrapped
    info: dict[str, Any] = {}
    for name in ("_control_dt", "_physics_dt", "_n_substeps", "_base_pos_scale", "_base_rot_scale",
                 "_reset_settle_steps", "_settle_extra_s", "_settle_v_tol", "ee_dof", "width", "height",
                 "randomize_domain", "cameras", "discrete_gripper", "gripper_pause"):
        if hasattr(u, name):
            value = getattr(u, name)
            info[name.lstrip("_")] = list(value) if isinstance(value, (list, tuple)) else value
    reward_cfg = getattr(u, "reward_cfg", None)
    if reward_cfg is not None:
        info["reward_config"] = dc_asdict(reward_cfg)
        info["reward_scales_effective"] = reward_cfg.scales()
    if isinstance(getattr(u, "cfg", None), dict):  # the domain-randomisation YAML the env loaded
        info["randomisation_config_sha256"] = config_sha256(u.cfg)
    versions = {}
    for dist in ("fruit_gym", "mujoco", "gymnasium", "numpy", "torch"):
        try:
            versions[dist] = md.version(dist)
        except md.PackageNotFoundError:
            pass
    info["versions"] = versions
    root = Path(__file__).resolve().parents[2]
    try:
        run = lambda *a: subprocess.run(["git", *a], cwd=root, capture_output=True, timeout=20).stdout  # noqa: E731
        info["git_commit"] = run("rev-parse", "HEAD").decode().strip()
        diff = run("diff", "HEAD", "--", "fruit-gym", "DrM")
        # new files are not in `git diff`: hash the untracked, non-ignored source files too
        untracked = sorted(run("ls-files", "--others", "--exclude-standard", "--", "fruit-gym", "DrM").decode().split())
        digest = hashlib.sha256(diff)
        for rel in untracked:
            path = root / rel
            if path.suffix in (".py", ".xml", ".yaml", ".yml") and path.is_file():
                digest.update(rel.encode() + b"\0" + path.read_bytes())
        info["git_dirty"] = bool(diff or untracked)
        info["git_worktree_sha256"] = digest.hexdigest() if (diff or untracked) else None
        info["git_untracked_files"] = len(untracked)
    except Exception:  # noqa: BLE001 - git is optional
        info["git_commit"] = None
    return json_safe(info)


def json_safe(value):
    """Plain JSON types only (numpy scalars and arrays converted)."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def make_train_env(config: TrainEnvConfig) -> gym.Env:
    env = gym.make(ENV_ID, **config.env_kwargs())
    env = MultiCameraStateObservation(env, config.cameras)
    env = _InitialSeed(env, seed=int(config.seed))
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env.action_space.seed(int(config.seed))
    return env
