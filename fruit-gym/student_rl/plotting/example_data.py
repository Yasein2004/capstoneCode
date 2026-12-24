"""Simulated run folders in the trainer's file formats: to see every plot before real runs exist, and for the tests.

    python fruit-gym/student_rl/plotting/make_plots.py --example      draws them; the run folders are deleted again

For every seed one run with the shared encoder and one with separate encoders; for the first seed also the two runs of
experiment 2 (threshold 0.1 with target 0.2 and 0.3) and, if asked for, the shared run once more. The same arguments
always give the same files. A shorter run learns the same in fewer steps.

ALL NUMBERS ARE INVENTED. Their size is that of the real runs of December 2026, but they are no forecast, and no encoder
mode is meant to win; of three seeds, one learns clearly later in each mode. The file SIMULATED_EXAMPLE_DATA.txt in every
folder marks every figure. Inside one run everything fits together:
  dormancy  every layer has an expected share of dormant units (LAYERS); dormancy.csv has whole numbers of units around it
  DrM       beta of every update is the actor's share at the run's own threshold; awakening, noise, lambda and perturbations
            follow from beta with DrM's formulas (DrM/agents/drm_mv.py); train.csv has the means over each episode
  episodes  train.csv, eval.csv, eval_episodes.csv, scenes.csv and picks.csv come from the same episodes; seeds, places and
            looks of the scenes are the trainer's (easy_start.py), so two runs with the same seed see the same scenes; the
            reward terms add up to episode_reward exactly
Left out, because the plots do not read it: the other columns of train.csv (also the shaping terms); in dormancy.csv the
target critic and, around a perturbation, all rows but actor, critic Q1 and value at threshold 0.025; most settings of the
two tests; the pictures in probe.npz; checkpoints and videos. All hashes are zeros.
"""
from __future__ import annotations

import json
import shutil
from collections import namedtuple
from datetime import datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from .. import diagnostics_log, easy_start, scene_log
from .runs import SIM_MARKER as MARKER

KEY, FAKE_SHA = 20270104, "0" * 64           # the first number of every random stream; every hash
CAMERAS = ["wrist1", "wrist2"]
SCENE_FILE = Path(__file__).resolve().parents[2] / "fruit_gym" / "configs" / "x02_bush_natural.yaml"
STEPS = 2_000_000
EASY_START = dict(first_places=0.2, places_episodes=400, first_looks=1, more_looks=0.5)    # 75 percent of 2,000,000 steps
FIRST, LIMIT, BLOCK = 4_000, 2_000, 100_000  # step of the first update, longest episode, steps between two perturbations
GRID, REF = (0.01, 0.025, 0.05, 0.1), 0.025  # the measuring thresholds of the log, and the common one
AROUND = {("actor", "all"), ("critic", "q1_path"), ("value", "all")}         # the parts kept around a perturbation

# The layers with 1,024 units: dormant share late in the training (at threshold 0.025), its growth with the threshold (share
# x (threshold / 0.025) ** growth), extra share at the first update, steps in which that falls to a third, extra share on the
# 512 fixed inputs. The layers with 100 units are never dormant, as in the real runs.
LAYERS = {
    ("actor", "state_mlp.0"): (0.250, 0.13, 0.70, 400, 0.040), ("actor", "fusion.0"): (0.001, 1.80, 0.60, 1_500, 0.030),
    ("actor", "policy.0"): (0.012, 1.30, 0.75, 1_500, 0.055), ("actor", "policy.1"): (0.040, 0.65, 0.40, 15_000, 0.050),
    ("critic", "state_mlp.0"): (0.137, 0.24, 0.08, 2_000, 0.040), ("critic", "fusion.0"): (0.001, 1.80, 0.06, 1_500, 0.025),
    ("critic", "q1.0"): (0.040, 1.10, 0.10, 12_000, 0.060), ("critic", "q1.1"): (0.170, 0.28, 0.25, 8_000, 0.010),
    ("critic", "q2.0"): (0.042, 1.10, 0.09, 12_000, 0.055), ("critic", "q2.1"): (0.160, 0.28, 0.25, 8_000, 0.010),
    ("value", "state_mlp.0"): (0.250, 0.17, 0.00, 1_000, 0.060), ("value", "fusion.0"): (0.001, 1.80, 0.17, 10_000, 0.025),
    ("value", "v.0"): (0.050, 1.05, 0.45, 15_000, 0.110), ("value", "v.1"): (0.430, 0.14, 0.20, 8_000, 0.000)}
# After a perturbation: the jump, the updates in which it falls to a third, and how far the share then sinks before it rises
# again until the next one (the encoder is never perturbed)
JUMP = {"encoder": (0.0, 1, 0.0), "actor": (0.20, 800, 0.12), "critic": (0.35, 60, 0.05), "value": (0.20, 150, 0.04)}

# Random scenes: the 5 backgrounds with how easy they are (the first one is that of the normal look); the progress of the
# training (0 to 1) at which picking begins, and the share of the ripe fruits that is picked at the end
BACKGROUNDS = {"field_2.png": 1.08, "field_3.png": 1.0, "field_5.png": 1.05, "forest.png": 0.85, "park.png": 0.95}
PICKING = {"normal look": (0.07, 0.58), "random look": (0.17, 0.48), "eval": (0.27, 0.37)}
FACTS = ("background", "fruit_plants", "berries", "ripe", "leaf_plants", "leaf_move_cm", "attempts")
EVALUATION = {100_000 + i: dict(zip(FACTS, row)) for i, row in enumerate((   # the five real evaluation scenes
    ("field_2.png", 11, 31, 12, 5, 13.1, 7), ("field_3.png", 10, 21, 5, 4, 3.9, 4), ("field_5.png", 10, 23, 8, 5, 7.7, 1),
    ("forest.png", 8, 25, 10, 7, 8.7, 1), ("park.png", 8, 11, 4, 6, 6.2, 6)))}
FIXED_SCENE = {"background": "campus.png", "berries": 20, "ripe": 4}


class Job(NamedTuple):
    """One run to write."""
    random: bool                             # random scenes or the fixed scene
    steps: int
    seed: int
    separate: bool = False
    threshold: float = 0.025
    target: float = 0.2
    repeated: bool = False

    @property
    def tag(self) -> str:
        return (("separate" if self.separate else "shared") + "_repeated" * self.repeated
                + f"_tau{self.threshold:g}_target{self.target:g}" * (self.threshold != REF))

    def rng(self, purpose: int) -> np.random.Generator:
        """A random stream of its own for every run and purpose."""
        return np.random.default_rng([KEY, purpose, self.random, self.seed, self.separate, round(1000 * self.threshold),
                                      round(1000 * self.target), self.repeated])


# ------------------------------------------------------------------------------------------------------ settings
def config(job: Job) -> dict:
    """config.json as the trainer writes it for a new run (Config.to_dict in train_fruitgym.py)."""
    scene = "x02_bush_natural" if job.random else "x02_bush"
    stage_2 = dict(easy_start_episode=0, **EASY_START, eval_offset_frames=10_000) if job.random else {}
    return dict(
        seed=job.seed, device="cuda", tag=job.tag, cameras=CAMERAS, resolution=84, episode_limit=LIMIT,
        randomize_domain=job.random, reward_mode="potential_v3pro", physics_dt=0.001, scene=scene, **stage_2,
        reward_scale=1.0, num_train_frames=job.steps, num_seed_frames=FIRST, num_expl_steps=FIRST, update_every_steps=2,
        eval_every_frames=100_000 if job.random else 20_000, num_eval_episodes=5 if job.random else 1, eval_seed=100_000,
        video_every_evals=1, video_width=480, video_height=360, save_every_frames=10_000, batch_size=256,
        replay_buffer_size=min(200_301, job.steps + LIMIT), replay_auto=True, replay_ram_gb=8.5,
        replay_buffer_num_workers=1, nstep=3, discount=0.99, lr=8e-05, feature_dim=100, hidden_dim=1024,
        critic_target_tau=0.01, separate_encoders=job.separate, use_bf16=True, dormant_threshold=job.threshold,
        target_dormant_ratio=job.target, dormant_temp=10.0, target_lambda=0.6, lambda_temp=50.0,
        dormant_perturb_interval=BLOCK, no_perturb_tail_frames=25_000, min_perturb_factor=0.2, max_perturb_factor=0.9,
        perturb_rate=2.0, stddev_type="awake", stddev_schedule="linear(1.0,0.1,500000)", stddev_clip=0.3, expectile=0.9,
        dormant_log_every=1000, dormancy_diagnostics=True, dormancy_every_updates=250, dormancy_taus=list(GRID),
        probe_path=f"probes/probe_{scene}_2cam.npz", probe_sha256=FAKE_SHA, probe_every_frames=10_000,
        perturb_dense_every=10, perturb_dense_updates=500, perturb_tail_every=250, perturb_tail_updates=5000, use_tb=True)


def environment(job: Job) -> tuple[dict, dict]:
    """env_kwargs.json (without the leaves of the fixed scene) and the main values of env_fingerprint.json (train_env.py)."""
    own = (dict(config_path=f"fruit_gym/configs/{SCENE_FILE.name}") if job.random else
           dict(fixed_scene={"position_deviation_std": [0.02, 0.06, 0.06]}))
    kwargs = dict(
        max_episode_steps=LIMIT, image_obs=True, cameras=CAMERAS, width=84, height=84, ee_dof=4, reward_type="dense",
        randomize_domain=job.random, include_privileged_obs=False, gripper_pause=False, discrete_gripper=True,
        render_mode="rgb_array", use_potential_rewards=True, physics_dt=0.001, potential_stem_rule="min_d_plus_rho",
        shaping_gamma=0.992, disp_tol_m=0.025, target_berry_grace_m=0.05, task_records=True,
        reward_scales={"r_grasp": 50.0}, **own)
    versions = dict(fruit_gym="0.2.0", mujoco="3.10.0", gymnasium="1.3.0", numpy="2.4.6", torch="2.6.0+cu124")
    return kwargs, dict(control_dt=0.05, physics_dt=0.001, randomize_domain=job.random, cameras=CAMERAS, versions=versions,
                        randomisation_config_sha256=FAKE_SHA, git_commit=FAKE_SHA[:40], git_dirty=False)


# ------------------------------------------------------------------------------------------------------ dormancy and DrM
class Dormancy:
    """The dormant units of one run: every layer has an expected share, and every measurement is drawn around it."""

    def __init__(self, job: Job):
        rng, self.joint = job.rng(1), not job.separate
        cams = ("cam0", "cam1", "joint") if self.joint else ("cam0", "cam1")   # joint: a filter seen through both cameras
        body = ("trunk", "state_mlp", "fusion")
        self.layers, self.rows = [], []      # rows: those of dormancy.csv in its order, with the layers that a row sums
        for net, parts in {"encoder": cams, "actor": (*body, "policy"), "critic": (*body, "q1", "q2"),
                           "value": (*body, "v")}.items():
            of = {}
            for part in parts:
                names = [f"conv{i}" for i in (1, 2, 3, 4)] if net == "encoder" else [f"{part}.0", f"{part}.1"]
                names = ["trunk"] if part == "trunk" else names
                of[part] = [len(self.layers) + i for i in range(len(names))]
                self.layers += [(net, name) for name in names]
                self.rows += [(net, part, name, [i]) for name, i in zip(names, of[part])] + [(net, part, "all", of[part])]
            own = of["joint"] if "joint" in of else sum(of.values(), [])       # a shared filter counts once
            if net == "actor":                                                 # DrM's ratio counts the 5 output units too
                self.layers.append((net, "output"))
                self.rows.append((net, "drm_control", "all", own + [len(self.layers) - 1]))
            elif net == "critic":
                self.rows += [(net, f"{q}_path", "all", [i for i in own if i not in of[other]])
                              for q, other in (("q1", "q2"), ("q2", "q1"))]
            self.rows.append((net, "all", "all", own))
        self.units = np.array([32 if net == "encoder" else 5 if name == "output" else 1024 if (net, name) in LAYERS else 100
                               for net, name in self.layers])
        self.numbers = [(rng.uniform(0, 0.014), 1.0, 0.03, 8_000, 0.0) if net == "encoder" else
                        LAYERS.get((net, name), (0.0, 1.0, 0.0, 1, 0.0)) for net, name in self.layers]
        # what differs from run to run: the level of a network and its slow ups and downs (one value every 200,000 steps)
        self.level = {net: np.exp(rng.normal(0, 0.06)) for net in JUMP}
        self.drift = {net: rng.normal(0, 0.06, 50) for net in JUMP}

    def share(self, i: int, step, since, mixed, tau: float, inputs: bool = False):
        """Expected dormant share of layer i. since: updates since the last perturbation; mixed: its share of random
        weights; inputs: on the 512 fixed inputs instead of the training batches."""
        net, (level, growth, early, fall, extra) = self.layers[i][0], self.numbers[i]
        (size, updates, sink), larger = JUMP[net], tau / REF
        drift = 1 + np.interp(step, np.arange(50) * 200_000, self.drift[net])
        late = level * self.level[net] * drift
        if net == "actor":
            late = late * (1 + 0.5 * step / (step + 500_000))                  # it rises slowly over the training
        late = late * (1 + sink * (since / (BLOCK / 2) - 1 + np.exp(-since / 2500)))
        late = late * (1 + size * mixed / 0.2 * np.exp(-since / updates))
        return np.minimum(late * larger ** (growth * drift) + extra * inputs * larger ** 0.4
                          + early * np.exp(-(step - FIRST) / fall) * larger ** 0.15, 0.98)

    def measure(self, rng, step, since, mixed, taus, inputs: bool = False) -> np.ndarray:
        """Dormant units (measurement x layer x threshold): whole numbers around the expected ones, never fewer at a larger
        threshold."""
        expected = np.stack([units * np.stack([self.share(i, step, since, mixed, tau, inputs) for tau in taus], axis=-1)
                             for i, units in enumerate(self.units)], axis=1)
        chance = 0.6 * rng.standard_normal(expected.shape[:2])[..., None]
        units = np.clip(np.rint(expected + chance * np.sqrt(expected)), 0, self.units[:, None]).astype(int)
        if self.joint:                                                         # dormant for both cameras
            units[:, 8:12] = np.minimum(units[:, 0:4], units[:, 4:8])
        return units


class DrM:
    """DrM's own numbers at every update: beta, sigma, lambda; the awakening and the perturbations."""

    def __init__(self, job: Job, nets: Dormancy):
        rng, self.job, self.nets = job.rng(2), job, nets
        self.step = np.arange(FIRST, job.steps, 2)                             # one update every 2 steps
        self.noise = 1 + (0.05 + 0.15 * np.exp(-(self.step - FIRST) / 3_000)) * rng.standard_normal(len(self.step))
        self.perturbed = np.arange(BLOCK, job.steps - 25_000, BLOCK)
        self.mixed = np.zeros(len(self.perturbed))
        self.last_beta = self._beta((self.perturbed - FIRST) // 2 - 1)         # at the update before each perturbation
        self.alpha = np.clip(1 - 2 * self.last_beta, 0.2, 0.9)
        self.mixed = 1 - self.alpha
        self.beta = self._beta(np.arange(len(self.step)))
        self.awaken = int(self.step[(self.step > FIRST) & (self.beta < job.target)][0])
        self.std = self.sigma(self.step, self.beta)
        self.lam = 0.6 / (1 + np.exp(50 * (self.beta - job.target)))

    def since(self, step, before: bool = False):
        """Updates since the last perturbation and its share of random weights. before: at its own step, just before it."""
        n = np.searchsorted(self.perturbed, step, side="left" if before else "right")
        return (step - np.append(0, self.perturbed)[n]) / 2, np.append(0.0, self.mixed)[n]

    def _beta(self, update: np.ndarray) -> np.ndarray:
        """DrM's actor ratio on the batches of these updates: dormant units / all units of the actor."""
        actor = next(members for _, part, _, members in self.nets.rows if part == "drm_control")
        step, total = self.step[update], int(self.nets.units[actor].sum())
        units = sum(self.nets.units[i] * self.nets.share(i, step, *self.since(step), self.job.threshold)
                    for i in actor if self.nets.numbers[i][0])                 # without the layers that are never dormant
        return np.rint(np.clip(units * self.noise[update], 0, total)) / total

    def sigma(self, step, beta):
        """The exploration noise: a function of beta; after the awakening at least the line from 1.0 to 0.1 in 500,000 steps."""
        own = 1 / (1 + np.exp(-10 * (beta - self.job.target)))
        return np.where(step < self.awaken, own, np.maximum(own, 1 - 0.9 * np.clip((step - self.awaken) / 500_000, 0, 1)))

    def state(self, step: int, after: bool = False) -> tuple[float, float]:
        """Beta of the latest update and sigma. after: the update at this step is done too."""
        i = (step - FIRST) // 2 - (not after)
        beta = float(self.beta[i]) if i >= 0 else 1.0                          # DrM starts with 1.0
        return beta, float(self.sigma(step, beta))

    def episode(self, begin: int, end: int) -> tuple[int, dict]:
        """The number of updates of an episode and DrM's columns of train.csv: the means over these updates."""
        a, b = (max(0, (s - FIRST + 1) // 2) for s in (begin, end))
        mean = lambda v: float(v[a:b].mean()) if b > a else np.nan  # noqa: E731
        awaken = np.nan if b == a else self.awaken if self.awaken < end else -1
        return b - a, {"actor_dormant_ratio": mean(self.beta), "actor_std": mean(self.std), "lambda": mean(self.lam),
                       "awaken_step": awaken}


def write_dormancy(log, job: Job, nets: Dormancy, drm: DrM, ends: np.ndarray) -> None:
    """dormancy.csv and events.csv, in the order of the steps. ends: the last step of every training episode."""
    rng, taus = job.rng(3), diagnostics_log.dormancy_taus(GRID, job.threshold)
    # training batches: every 250 updates; one set of rows per episode, the mean of its n measurements
    step = np.arange(FIRST, ends[-1], 500)
    episode, sums = np.searchsorted(ends, step, side="right"), np.zeros((len(ends), len(nets.layers), len(taus)), int)
    np.add.at(sums, episode, nets.measure(rng, step, *drm.since(step), taus))
    found = [(end, 0, "train", "regular", "", n, units)
             for end, n, units in zip(ends.tolist(), np.bincount(episode, minlength=len(ends)).tolist(), sums) if n]
    # the 512 fixed inputs: before the first update, every 10,000 steps, and u updates after every perturbation p
    measured = [(s, 1, "regular", "") for s in sorted({FIRST, *range(10_000, job.steps, 10_000), job.steps})]
    for p in drm.perturbed.tolist():
        after = [(p + 2 * (u - 1), u) for u in diagnostics_log.after_perturb_points(10, 500, 250, 5000)]
        measured += [(p, 2, "pre_perturb", ""), (p, 3, "post_perturb", 0)]
        measured += [(s, 4, "after_perturb", u) for s, u in after if s < job.steps]
    measured.sort(key=lambda m: m[:2])
    step, order = np.array([m[:2] for m in measured]).T
    since, mixed = (np.where(order <= 2, a, b) for a, b in zip(drm.since(step, before=True), drm.since(step)))
    units = nets.measure(rng, step, since + (order == 4), mixed, taus, inputs=True)
    units[order == 2] = units[np.flatnonzero(order == 2) - 1]                  # the same weights as in the row before it
    found += [(s, o, "probe", phase, u, 1, k) for (s, o, phase, u), k in zip(measured, units)]

    total = [int(nets.units[members].sum()) for *_, members in nets.rows]
    for s, _, source, phase, u, n, units in sorted(found, key=lambda f: f[:2]):
        log.write("dormancy", [
            (s, source, phase, u, n, net, part, layer, tau, int(units[members, t].sum()) / (size * n), size)
            for (net, part, layer, members), size in zip(nets.rows, total) for t, tau in enumerate(taus)
            if phase == "regular" or (layer == "all" and (net, part) in AROUND and tau == REF)])
    events = [(0, 0, "start", 512, "", f"{config(job)['probe_path']} sha256 {FAKE_SHA[:12]}"),
              (drm.awaken, 2, "awaken", "", drm.state(drm.awaken, after=True)[0], "")]
    events += [(s, 1, "drm_state", *drm.state(s, after=o == 4), "") for s, o, *_ in measured if o in (1, 4)]
    events += [(p, 2, "perturb", a, b, "") for p, a, b in zip(drm.perturbed.tolist(), drm.alpha, drm.last_beta)]
    log.write("events", [(s, *row) for s, _, *row in sorted(events, key=lambda e: e[:2])])


# ------------------------------------------------------------------------------------------------------ episodes
Episode = namedtuple("Episode", "length ripe unripe success terms reward")     # ripe, unripe: the steps of the picks


def scene(seed: int, places: float = 1.0, background: str = "", random_look: bool = True) -> dict:
    """The scene of one reset seed, the same in every run; numbers of plants and fruits as in the real random scenes."""
    rng = np.random.default_rng([KEY, seed])
    plants, drawn = int(rng.integers(7, 12)), str(rng.choice(list(BACKGROUNDS)))
    berries = int(rng.choice((1, 2, 4), plants).sum())                         # three kinds of plants
    row = {"seed": seed, "places": places, "random_look": int(random_look), "background": background or drawn,
           "fruit_plants": plants, "berries": berries, "ripe": int(np.clip(rng.binomial(berries, 1 / 3), 2, 15)),
           "leaf_plants": int(rng.integers(4, 9)), "leaf_plants_hidden": 0,
           "leaf_move_cm": round(float(np.clip(rng.normal(8.9, 2.5), 3, 16)), 1),
           "attempts": int(rng.geometric(1 - 0.6 * ((places - 0.2) / 0.8) ** 2))}
    return {**row, **EVALUATION.get(seed, {})}


def play(rng, x: float, picked: int, ripe: int, green: int, sigma: float = 0.0, limit: int = LIMIT) -> Episode:
    """One episode with this many ripe picks, at the progress x of the training. It ends early when all ripe fruits are
    picked; picks after the step limit do not happen. The reward terms have the size of the real potential_v3pro runs."""
    steps = np.cumsum(60 + rng.gamma(3.0, 55.0, picked)).astype(int)
    steps = steps[steps <= limit].tolist()
    n, length = len(steps), steps[-1] if len(steps) == ripe else limit
    wrong = np.sort(rng.integers(1, length + 1, min(green, rng.poisson(0.007 * min(green, 5) * (1 + picked))))).tolist()
    time, hit = length / LIMIT, np.minimum(rng.lognormal(np.log(6 + 5 * n), 1.7, 2), 1500)   # hit: now and then a crash
    terms = dict(                            # in the trainer's order, without the shaping terms
        r_grasp=50 * n, r_green_in_box_penalty=-rng.exponential(140) * len(wrong), r_col=-hit[0], r_dist=-hit[1],
        r_attempt_close=rng.poisson(0.5 + 1.5 * n), r_bad_grasp=-rng.exponential(50) * len(wrong),
        r_energy=-rng.normal(138, 10) * time, r_smooth=-rng.normal(1, 0.05) * (55 + 125 * sigma) * time,
        r_gripper=0, r_alive=-100 * time, r_progress=20 + 11 * n + rng.normal(0, 4),
        r_ready=9 * n + 8 * rng.binomial(ripe - n, 0.1 + 0.2 * x))
    terms = {k: float(np.rint(64 * v)) / 64 + 0.0 for k, v in terms.items()}   # 64ths add up without rounding errors
    return Episode(length, steps, wrong, n == ripe, terms, sum(terms.values()))


class Skill:
    """How many ripe fruits a run picks at a progress x of its training (0 to 1); every run is a little different."""

    def __init__(self, job: Job):
        rng, self.random = job.rng(4), job.random
        late = (job.seed - job.separate) % 3 == 0                              # of three seeds one learns clearly later
        self.level, self.delay = np.exp(rng.normal(0, 0.06)), 0.20 * late + np.clip(rng.normal(0, 0.025), -0.04, 0.04)
        self.steps = np.array([0.06, 0.35, 0.70]) + np.array([0.03, 0.15, 0.15]) * late + rng.normal(0, (0.008, 0.02, 0.02))

    def play(self, rng, x: float, where: dict, kind: str, sigma: float = 0.0) -> Episode:
        """One episode in the scene `where`. kind: "normal look", "random look" (training) or "eval"."""
        if self.random:
            begin, top = PICKING[kind]
            t = np.clip((x - self.delay - begin) / (1.05 - begin), 0, 1)
            mean = top * self.level * t * t * (3 - 2 * t) * BACKGROUNDS[where["background"]]
            picked = rng.binomial(where["ripe"], rng.beta(10 * mean, 10 * (1 - mean))) if mean > 0 else 0
        else:                                # the fixed scene: one fruit after the other is learned, the fourth never
            picked = np.cumprod(rng.random(3) < 0.97 / (1 + np.exp((self.steps - x) / 0.006))).sum()
        return play(rng, x, int(picked), where["ripe"], where["berries"] - where["ripe"], sigma)


def play_training(job: Job, drm: DrM, skill: Skill) -> dict[str, list]:
    """All training episodes and evaluations: the rows of train, eval, eval_episodes, scenes and picks.csv."""
    cfg, rng, seeds = config(job), job.rng(5), np.random.default_rng([job.seed, 0])   # seeds: the trainer's own stream
    names, every, offset = list(BACKGROUNDS), cfg["eval_every_frames"], cfg.get("eval_offset_frames", 0)
    out = {name: [] for name in ("train", "eval", "eval_episodes", "scenes", "picks")}
    begin, number, seconds, next_eval = 0, 0, 0.0, every - offset              # number: of finished training episodes

    def log(split: str, step: int, episode: int, where: dict, e: Episode) -> None:
        out["scenes"].append({**where, "frame": step, "split": split, "episode": episode, "steps": e.length,
                              "ripe_picked": len(e.ripe), "unripe_picked": len(e.unripe)})
        rows = sorted((t, kind, i + 1) for kind in ("ripe", "unripe") for i, t in enumerate(getattr(e, kind)))
        out["picks"] += [(split, step - e.length + t if split == "train" else step, episode, t, *row) for t, *row in rows]

    def evaluate(step: int) -> None:
        nonlocal seconds
        rows = []
        for i in range(cfg["num_eval_episodes"]):
            seed = cfg["eval_seed"] + i
            where = scene(seed) if job.random else FIXED_SCENE
            e = skill.play(rng, step / job.steps, where, "eval")
            log("eval", step, i, where, e)
            rows.append({"frame": step, "episode": i, "seed": seed, "success": int(e.success), "ripe_picked": len(e.ripe),
                         "unripe_picked": len(e.unripe), "episode_reward": e.reward,
                         "raw_episode_reward": e.reward + rng.normal(250, 120), "episode_length": e.length, **e.terms})
            seconds += 0.09 * e.length
        mean = pd.DataFrame(rows).mean()
        out["eval_episodes"] += rows
        out["eval"].append({"step": step, "episode": number, "success_rate": mean.success, "total_time": seconds,
                            "ripe_fruits_picked": mean.ripe_picked, "unripe_fruits_picked": mean.unripe_picked,
                            **mean[["episode_reward", "raw_episode_reward", "episode_length"]].to_dict()})

    while begin < job.steps:
        where, kind = FIXED_SCENE, ""
        if job.random:
            options = easy_start.scene_options(number, seed=job.seed, backgrounds=(len(names), 0), **EASY_START)
            kind = "random look" if options["random_look"] else "normal look"
            where = scene(int(seeds.integers(1_000_000, 2**31 - 1)), options["places"],
                          names[options.get("background", 0)], options["random_look"])
        e = skill.play(rng, begin / job.steps, where, kind, sigma=drm.state(begin)[1])
        end = begin + e.length
        if end > job.steps:                  # the training ends in the middle of an episode, which is not logged
            break
        number += 1
        updates, columns = drm.episode(begin, end)
        ms = (109.0 if job.separate else 102.5) + abs(rng.normal(0, 1.5))      # two encoders take a little longer
        spent = 1e-3 * (updates * ms + e.length * rng.normal(83.0, 4.0))
        seconds += spent
        out["train"].append({
            **columns, "step": end, "episode": number, "episode_length": e.length, "success": e.success,
            "ripe_fruits_picked": len(e.ripe), "unripe_fruits_picked": len(e.unripe), "episode_reward": e.reward, **e.terms,
            "raw_episode_reward": e.reward + 340 * e.length / LIMIT,           # with the shaping
            "update_ms": ms if updates else np.nan, "fps": e.length / spent, "total_time": seconds})
        log("train", end, number, where, e)
        begin = end
        if next_eval <= end < job.steps:
            evaluate(end)
            next_eval = ((end + offset) // every + 1) * every - offset
    evaluate(job.steps)                      # the last one, at the end of the training
    return out


# ------------------------------------------------------------------------------------------------------ tests
def write_test(job: Job, folder: Path, skill: Skill, when: datetime) -> None:
    """The test after training (evaluate_record.py), 30 trials: 30 new random scenes without noise, or the fixed scene with
    the policy's own noise."""
    rng, first, rows = job.rng(6), 110_000 if job.random else 17, []
    for i in range(30):
        where = scene(first + i) if job.random else FIXED_SCENE
        e = skill.play(rng, 1.0, where, "eval", 0.0 if job.random else 0.27)
        rows.append({"episode": i, "seed": first + i, "return": e.reward, "raw_return": e.reward + rng.normal(250, 120),
                     "length": e.length, "success": e.success, "ripe_fruits_picked": len(e.ripe),
                     "unripe_fruits_picked": len(e.unripe), "ripe_fruits_at_start": where["ripe"],
                     "unripe_fruits_at_start": where["berries"] - where["ripe"],
                     "ripe_fruit_ids": " ".join(map(str, range(where["ripe"]))), "background": where["background"]})
    out = folder / "evaluations" / f"{when:%Y%m%d_%H%M%S}_checkpoint"
    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out / "episodes.csv", index=False)
    (out / "summary.json").write_text(json.dumps(dict(
        type="summary", episodes=len(rows), successes=sum(r["success"] for r in rows), run=f"runs/{folder.name}",
        checkpoint=f"runs/{folder.name}/checkpoint.pt", checkpoint_step=job.steps, seed=first, deterministic=job.random,
        reward_mode="potential_v3pro", randomize_domain=job.random, episode_limit=LIMIT, scene=config(job)["scene"],
        ripe_fruits=None, green_fruits=None), indent=2))


def write_final_test(job: Job, folder: Path, skill: Skill, when: datetime) -> None:
    """The final test (final_test.py): 1 to 4 ripe x 0 to 5 unripe fruits x 30 trials, the same scenes for every run. A run
    on the fixed scene has never seen such scenes and picks much less."""
    rng, near, rows = job.rng(7), job.rng(17), []                  # near: how many of the other ripe stems were reached
    good = (0.5 if job.random else -1.5) - 2 * skill.delay + rng.normal(0, 0.1)
    for ripe, unripe, trial in ((r, u, t) for r in (1, 2, 3, 4) for u in range(6) for t in range(30)):
        seed = 200_000 + 10_000 * ripe + 1_000 * unripe + trial                # trial_seed in final_test.py
        same = np.random.default_rng([KEY, seed])                              # what the scene decides, not the run
        hard, background, redraws = same.normal(0, 0.8), str(same.choice(list(BACKGROUNDS))), int(same.geometric(0.9) - 1)
        chance = 1 / (1 + np.exp(-(good - 0.15 * unripe - 0.15 * (ripe - 1) - hard)))
        e = play(rng, 1.0, int(rng.binomial(ripe, chance)), ripe, unripe, limit=500 * ripe)
        rows.append(dict(
            ripe=ripe, unripe=unripe, trial=trial, seed=seed, success=int(e.success),
            success_clean=int(e.success and not e.unripe), ripe_picked=len(e.ripe), unripe_grasped=len(e.unripe),
            steps=e.length, limit=500 * ripe, pick_steps=";".join(map(str, e.ripe)),
            first_unripe_step=e.unripe[0] if e.unripe else "",
            stems_reached=f"{len(e.ripe) + 0.45 * near.random(ripe - len(e.ripe)).round(1).sum():.2f}",
            background=background, redraws=redraws))
    out = folder / "evaluations" / f"{when:%Y%m%d_%H%M%S}_final_test_checkpoint"
    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out / "trials.csv", index=False)
    (out / "settings.json").write_text(json.dumps(dict(
        test="final_test", checkpoint=f"runs/{folder.name}/checkpoint.pt", checkpoint_step=job.steps,
        checkpoint_sha256=FAKE_SHA, ripe=[1, 2, 3, 4], unripe=[0, 1, 2, 3, 4, 5], trials=30, steps_per_ripe=500,
        seed=200_000, deterministic=True, cameras=CAMERAS, physics_dt=0.001, scene_config="final_test.yaml",
        scene_config_sha256=FAKE_SHA, started=f"{when:%Y-%m-%d %H:%M:%S}"), indent=2))


# ------------------------------------------------------------------------------------------------------ one run, all runs
def write_run(job: Job, out: Path, start: datetime, test: bool, final_test: bool) -> Path:
    """One run folder with all its files."""
    folder = out / f"{start:%Y%m%d_%H%M%S}_{'-'.join(CAMERAS)}_seed{job.seed}_{job.tag}"
    if folder.exists():
        raise SystemExit(f"STOP: {folder} exists already; choose another folder or delete it")
    folder.mkdir(parents=True)
    (folder / MARKER).write_text("SIMULATED EXAMPLE DATA of plotting/example_data.py: all numbers in this folder are "
                                 "invented, none is a measurement.\n")
    cfg = config(job)
    for name, data in zip(("config", "env_kwargs", "env_fingerprint"), (cfg, *environment(job))):
        (folder / f"{name}.json").write_text(json.dumps(data, indent=2))
    source = {k: cfg[k] for k in ("cameras", "scene", "randomize_domain")}     # where the 512 fixed inputs come from
    np.savez_compressed(folder / "probe.npz", meta_json=np.array(json.dumps({"n": 512, "source_config": source})))
    nets, skill = Dormancy(job), Skill(job)
    drm = DrM(job, nets)
    rows = play_training(job, drm, skill)
    for name in ("train", "eval"):
        d = pd.DataFrame(rows[name]).astype(float)
        d.assign(frame=d.step.astype(int)).sort_index(axis=1).to_csv(folder / f"{name}.csv", index=False, na_rep="nan")
    pd.DataFrame(rows["eval_episodes"]).to_csv(folder / scene_log.EVAL_FILE, index=False)
    if job.random:
        shutil.copyfile(SCENE_FILE, folder / SCENE_FILE.name)
        pd.DataFrame(rows["scenes"], columns=scene_log.COLUMNS).to_csv(folder / scene_log.FILE, index=False)
    log = diagnostics_log.DiagnosticsLog(folder)                               # the trainer's own writer
    write_dormancy(log, job, nets, drm, np.array([row["step"] for row in rows["train"]]))
    log.write("picks", rows["picks"])
    log.close()
    end = start + timedelta(seconds=round(rows["train"][-1]["total_time"]) + 3600)
    if test:
        write_test(job, folder, skill, end)
    if final_test:
        write_final_test(job, folder, skill, end + timedelta(hours=3))
    return folder


def write_examples(out, scenes: str = "random", seeds=(17,), steps: int | None = None, experiment2: bool = True,
                   repeated: bool = False, tests: bool = True, final_tests: bool = True) -> list[Path]:
    """Write the run folders into `out` and return them. scenes: "random" or "fixed"; steps: None = 2M; experiment2:
    also the two runs with threshold 0.1; repeated: also a second shared run (both with the first seed only)."""
    steps = steps or STEPS
    if steps < 20_000:
        raise SystemExit("STOP: a run needs 20,000 steps or more")
    jobs = [Job(scenes == "random", steps, seed, separate) for seed in seeds for separate in (False, True)]
    jobs += [jobs[0]._replace(repeated=True)] * repeated
    jobs += [jobs[0]._replace(threshold=0.1, target=target) for target in (0.2, 0.3)] * experiment2
    start, pause = datetime(2027, 1, 4, 9, 12, 5), timedelta(hours=50, minutes=10)
    return [write_run(job, Path(out), start + i * pause, tests, final_tests) for i, job in enumerate(jobs)]
